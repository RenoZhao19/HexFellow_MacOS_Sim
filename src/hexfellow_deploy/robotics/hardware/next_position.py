"""Native POSITION replay with per-arm SDK validation and wire receipts."""

from contextlib import ExitStack
import time
from types import MethodType

import numpy as np

from hexfellow_deploy.next.events import EpisodeLog
from hexfellow_deploy.next.feedback import ArmFeedbackCapture
from hexfellow_deploy.robot.joints import JOINTS

from .direct_quest import DirectDownlinkGate, gated_api_type
from .hexfellow_endpoint import TelemetryTap, install_ingress_clock
from .sdk_transport import immediate_api_type
from .whole_body import RobotMapping
from .x7 import HardwareSafetyError
from .x7_sdk_smoke import (_device_identity, _load_vendor_sdk, _parking_stop_active,
                           _StateTracker, _wait_for_control_session, _wait_for_x7,
                           MAX_FOLLOWING_ERROR_RAD, MAX_START_VELOCITY_RAD_S,
                           POSITION_MARGIN_RAD)

PARTS = {'left': slice(0, 7), 'right': slice(7, 14)}
FEEDBACK_TTL_S = .04
COMMAND_TTL_S = .045
PILOT_TRAVEL_RAD = .020
SEND_RECEIPT_TIMEOUT_S = .020
MIN_FRAME_INTERVAL_S = .008


def sdk_positions(mapping, side, model_q):
    arm = mapping.data['arms'][side]
    out = np.empty(7)
    out[arm['sdk_indices']] = (model_q-arm['offsets_rad'])*arm['signs']
    return out


def position_targets(packet):
    if packet.WhichOneof('down') != 'arm_command':
        return None
    command = packet.arm_command
    if command.WhichOneof('command') != 'arm_exclusive_command':
        return None
    exclusive = command.arm_exclusive_command
    if exclusive.WhichOneof('exclusive_command') != 'arm_api_control_command':
        return None
    control = exclusive.arm_api_control_command
    if control.WhichOneof('command') != 'motor_targets':
        return None
    targets = control.motor_targets.targets
    if len(targets) == 7 and all(t.WhichOneof('target') == 'position' for t in targets):
        return np.array([t.position for t in targets])
    return None


def install_position_validator(device):
    """Use the SDK's own limits with separate position history for each arm.

    SDK 1.4.10's default history is process-global, keyed by robot series.
    Both Archer X7 H1 devices would otherwise share the same previous target.
    """
    from hex_device.arm_config import ArmConfigManager, arm_config_manager

    series = device.get_arm_series()
    manager = ArmConfigManager()
    if device.get_joint_limits() != manager.get_joint_limits(series):
        raise HardwareSafetyError('SDK joint limits differ from the pinned default validator')

    def validate(self, positions, dt=.002):
        if manager.get_last_positions(series) is None:
            manager.set_last_positions(series, self.cache_positions.tolist())
        return manager.validate_joint_positions(series, positions, dt)

    if arm_config_manager.get_joint_limits(series) is None:
        raise HardwareSafetyError('SDK POSITION validator has no arm limits')
    device.validate_joint_positions = MethodType(validate, device)


class PositionGate(DirectDownlinkGate):
    checked_transport = True

    def __init__(self, side, clock=time.monotonic):
        super().__init__(side)
        self.clock = clock
        self.frame = None
        self.sent_sequence = None
        self.receipt = None
        self.receipt_time = None
        self.last_completed_sequence = None
        self.following_target = None
        self.log = None
        self.record_from_index = 0
        self.decode = None

    def authorize(self, sequence, target, slack, expires):
        with self.lock:
            if self.fault or self.phase != 'active' or expires <= self.clock():
                raise HardwareSafetyError(f'{self.name} POSITION authorization is invalid: {self.fault}')
            self.frame = (sequence, target.copy(), slack, expires)
            self.receipt = None
            self.receipt_time = None

    def filter(self, packet):
        raw = position_targets(packet)
        with self.lock:
            if raw is None:
                path = [packet.WhichOneof('down')]
                if path[0] == 'arm_command':
                    arm = packet.arm_command
                    path.append(arm.WhichOneof('command'))
                    if path[-1] == 'arm_exclusive_command':
                        exclusive = arm.arm_exclusive_command
                        path.append(exclusive.WhichOneof('exclusive_command'))
                        if path[-1] == 'arm_api_control_command':
                            control = exclusive.arm_api_control_command
                            path.append(control.WhichOneof('command'))
                            if path[-1] == 'motor_targets':
                                path.extend(t.WhichOneof('target') for t in control.motor_targets.targets)
                previous_fault = self.fault
                allowed = self.reject() if path[-1] == 'calibrate' else super().filter(packet)
                if previous_fault is not None:
                    self.fault = previous_fault
                elif allowed is None and self.fault is not None:
                    self.fault = 'Blocked SDK packet: ' + '/'.join(str(field) for field in path)
                return allowed
            reason = self.fault or f'POSITION frame not authorized in phase {self.phase}'
            if not self.fault and self.phase == 'active' and self.frame is not None:
                sequence, target, slack, expires = self.frame
                time_left = expires-self.clock()
                if time_left <= 0:
                    reason = f'POSITION command {sequence} expired {-time_left*1000:.1f} ms before SDK send'
                else:
                    delta = float(np.max(abs(self.decode(raw)-target)))
                    if delta <= slack:
                        self.sent_sequence = sequence
                        return packet
                    reason = f'POSITION command {sequence} wire target differs by {delta:.6f} rad (limit {slack:.6f})'
            self.reject()
            if self.fault is not None:
                self.fault = reason
            if self.phase == 'active':
                from .mit_wire import brake_packet
                return brake_packet(self.name, packet)
            return None

    def record_dispatch(self, packet, started, completed, *, sequence):
        raw = position_targets(packet)
        if raw is None or sequence is None:
            return
        with self.lock:
            active_sequence = self.frame[0] if self.frame is not None else None
            if sequence != self.sent_sequence or sequence not in {active_sequence, self.last_completed_sequence}:
                self.fault = self.fault or 'SDK returned a POSITION send with unknown authorization'
                return
            decoded = self.decode(raw)
            # The SDK can have a resend in flight when the next control tick
            # authorizes a new reference. Keep that resend tied to its old ID,
            # and let the next tick proceed only on its own first send receipt.
            if self.log is not None and sequence >= self.record_from_index and (
                    self.last_completed_sequence != sequence or not np.array_equal(self.following_target, decoded)):
                self.log.applied(sequence, completed, arm=self.name, confirmed=False,
                                 wire_q_ref=decoded, wire_position_counts=raw, t_send_started=started)
            self.following_target = decoded
            self.last_completed_sequence = sequence
            if sequence == active_sequence and self.receipt != sequence:
                self.receipt = sequence
                self.receipt_time = completed

    def check(self, *, deadline=None):
        with self.lock:
            if self.fault:
                raise HardwareSafetyError(f'{self.name}: {self.fault}')
            receipt = self.receipt
            if deadline is not None and self.receipt_time is not None and self.receipt_time > deadline:
                receipt = None
            return receipt, self.following_target


def read_arm(arm, mapping, *, now=time.monotonic):
    side = arm['side']
    row = arm['tap'].read()
    age = now()-row['received']
    if not 0 <= age < FEEDBACK_TTL_S*0.75:
        raise HardwareSafetyError(f'{side}: stale POSITION feedback ({age:.3f}s)')
    states = row['motor_states']
    if states is None or len(states) != 7 or any(state != 'normal' for state in states):
        raise HardwareSafetyError(f'{side}: motor health is not normal')
    if _parking_stop_active(arm['device'].get_parking_stop_detail()):
        raise HardwareSafetyError(f'{side}: parking/emergency stop active')
    q, v = mapping.arm_state(side, row['pos'], row['vel'])
    q_sdk = np.asarray(row['pos'])
    if np.any(q_sdk < arm['low']) or np.any(q_sdk > arm['high']):
        raise HardwareSafetyError(f'{side}: measured position outside the SDK limit margin')
    if not np.isfinite(q).all() or not np.isfinite(v).all() or np.max(abs(v)) > .6:
        raise HardwareSafetyError(f'{side}: measured speed outside playback envelope')
    return row, q, v


def check_plan(arms, mapping, positions, pilot, *, clock=time.monotonic):
    if positions.ndim != 2 or positions.shape[1] != 14 or len(positions) < 2 or not np.isfinite(positions).all():
        raise HardwareSafetyError('Replay requires at least two finite 14-joint references')
    result = positions.copy()
    report = {}
    for arm in arms:
        side = arm['side']
        part = PARTS[side]
        row, q, v = read_arm(arm, mapping, now=clock)
        if np.max(abs(v)) > MAX_START_VELOCITY_RAD_S:
            raise HardwareSafetyError(f'{side}: arm must be stationary before playback')
        if pilot:
            if len(arms) != 1 or side != 'left' or np.any(abs(result[:, 6]) > PILOT_TRAVEL_RAD+1e-10) or np.any(
                    np.delete(result, 6, axis=1) != 0):
                raise HardwareSafetyError('Pilot is limited to a relative left J7 motion')
            result[:, part] += q
        targets = np.array([sdk_positions(mapping, side, sample) for sample in result[:, part]])
        if np.any(targets < arm['low']) or np.any(targets > arm['high']):
            raise HardwareSafetyError(f'{side}: plan enters the SDK limit margin')
        if np.max(abs(np.diff(targets, axis=0)))*100 > .45:
            raise HardwareSafetyError(f'{side}: plan exceeds the 0.45 rad/s replay envelope')
        mismatch = float(np.max(abs(q-result[0, part])))
        report[side] = dict(sdk_q_rad=row['pos'].tolist(), model_q_rad=q.tolist(),
                            model_q_deg=np.rad2deg(q).tolist(), qdot_rad_s=v.tolist(),
                            tau_sdk_nm=None if row['effort_sdk_nm'] is None else list(row['effort_sdk_nm']),
                            session_holder=row['session_holder'], calibrated=row['calibrated'],
                            first_target_error_rad=mismatch, wire_joint_names=row['joint_names'])
    return result, report


def execute(arms, mapping, times, positions, log, config, command_type, *,
            clock=time.monotonic, sleep=time.sleep, record_from_index=0):
    started = []
    failure = None
    capture = None
    cancelled = getattr(config, 'cancelled', lambda: False)
    try:
        if cancelled():
            raise HardwareSafetyError('POSITION replay cancelled by operator')
        if (times.shape != (len(positions),) or times[0] != 0 or not np.isfinite(times).all() or
                not np.allclose(np.diff(times), .01, atol=1e-8, rtol=0)):
            raise HardwareSafetyError('POSITION replay requires an explicit 100 Hz reference grid')
        if type(record_from_index) is not int or not 0 <= record_from_index < len(times):
            raise HardwareSafetyError('POSITION recording start index is outside the reference grid')
        _, report = check_plan(arms, mapping, positions, config.pilot, clock=clock)
        for arm in arms:
            side = arm['side']
            if not report[side]['calibrated'] or report[side]['session_holder']:
                raise HardwareSafetyError(f'{side}: replay requires calibrated API status and no other owner; automatic calibration is blocked')
            if report[side]['first_target_error_rad'] > .01:
                raise HardwareSafetyError(f'{side}: align to the planned initial pose before executing')
        for arm in arms:
            if cancelled():
                raise HardwareSafetyError('POSITION replay cancelled by operator')
            device, gate = arm['device'], arm['gate']
            gate.transition('initializing')
            started.append(arm)
            device.start()
        for arm in arms:
            _wait_for_control_session(arm['device'], _StateTracker(), config, clock=clock, sleep=sleep)
        actual, acquired = check_plan(arms, mapping, positions, config.pilot, clock=clock)
        for side, state in acquired.items():
            movement = np.asarray(state['sdk_q_rad']) - report[side]['sdk_q_rad']
            if np.max(abs(movement)) > .005 or state['first_target_error_rad'] > .01:
                raise HardwareSafetyError(f'{side}: starting posture changed during acquisition')
        for arm in arms:
            arm['gate'].log = log
            arm['gate'].record_from_index = record_from_index
            arm['gate'].transition('active')
        start = clock()
        capture = ArmFeedbackCapture(log, mapping, {arm['side']: arm['tap'] for arm in arms})
        capture.start(start+float(times[record_from_index]))
        submitted = None
        for seq, t in enumerate(times):
            due = start+t
            earliest = due if submitted is None else max(due, submitted+MIN_FRAME_INTERVAL_S)
            sleep(max(0., earliest-clock()))
            if cancelled():
                raise HardwareSafetyError('POSITION replay cancelled by operator')
            if submitted is not None:
                wait_for_position_send(arms, seq-1, submitted+SEND_RECEIPT_TIMEOUT_S,
                                       cancelled=cancelled, clock=clock, sleep=sleep)
            now = clock()
            capture.check()
            if now-due > .025:
                raise HardwareSafetyError('POSITION schedule missed its deadline')
            expiry = now+COMMAND_TTL_S
            for arm in arms:
                side = arm['side']
                row, q, v = read_arm(arm, mapping, now=clock)
                if not row['initialized'] or not row['calibrated'] or row['mine'] == 0 or row['session_holder'] != row['mine']:
                    raise HardwareSafetyError(f'{side}: POSITION session lost readiness')
                _, reference = arm['gate'].check()
                if reference is not None and np.max(abs(q-reference)) > MAX_FOLLOWING_ERROR_RAD:
                    raise HardwareSafetyError(f'{side}: excessive POSITION tracking error')
                raw_torque = row['effort_sdk_nm']
                if raw_torque is None or not np.isfinite(raw_torque).all():
                    raise HardwareSafetyError(f'{side}: no valid measured effort')
                expiry = min(expiry, row['received']+FEEDBACK_TTL_S)
            q_ref = actual[seq]
            if seq >= record_from_index:
                log.event('command', command_id=seq, t_generated=float(due), t_submit=float(now),
                          q_target_available=True, q_target=q_ref, q_ref=q_ref)
            submitted = now
            for arm in arms:
                side = arm['side']
                target = q_ref[PARTS[side]]
                arm['gate'].authorize(seq, target, .003, expiry)
                arm['device'].motor_command(command_type.POSITION, sdk_positions(mapping, side, target).tolist())
                wake = getattr(arm['device'], '_policy_wake', None)
                if wake:
                    wake()
        wait_for_position_send(arms, len(times)-1, submitted+SEND_RECEIPT_TIMEOUT_S,
                               cancelled=cancelled, clock=clock, sleep=sleep)
    except BaseException as error:
        failure = f'{type(error).__name__}: {error}'
    finally:
        if capture is not None:
            capture_metadata = capture.close()
            if capture_metadata['feedback_capture_error']:
                failure = failure or capture_metadata['feedback_capture_error']
            log.metadata.update(capture_metadata)
        for arm in started:
            arm['gate'].transition('stopping')
        stopped_at = clock()
        stop_errors = []
        for arm in started:
            try:
                arm['device'].motor_command(command_type.BRAKE, [True]*7)
            except Exception as error:
                stop_errors.append(f'{arm["side"]} brake: {error}')
        if started:
            sleep(.05)
        for arm in started:
            try:
                arm['device'].stop()
            except Exception as error:
                stop_errors.append(f'{arm["side"]} release: {error}')
        if started:
            deadline = clock()+.20
            while clock() < deadline:
                if all(arm['device'].get_session_holder() == 0 for arm in started):
                    break
                sleep(.01)
            for arm in started:
                if arm['device'].get_session_holder() != 0:
                    stop_errors.append(f'{arm["side"]}: release not confirmed')
        # Fence an SDK resend already in flight before the event writer closes.
        for arm in started:
            with arm['gate'].lock:
                arm['gate'].log = None
        log.event('fault' if failure or stop_errors else 'stop', time_s=stopped_at,
                  reason=failure, stop_errors=stop_errors)
    return dict(completed=not failure and not stop_errors, failure=failure, stop_errors=stop_errors)


def wait_for_position_send(arms, sequence, deadline, *, cancelled, clock, sleep):
    while True:
        if cancelled():
            raise HardwareSafetyError('POSITION replay cancelled by operator')
        pending = [arm['side'] for arm in arms if arm['gate'].check(deadline=deadline)[0] != sequence]
        if not pending:
            return
        remaining = deadline-clock()
        if remaining <= 0:
            raise HardwareSafetyError(f'{", ".join(pending)}: POSITION frame {sequence} had no SDK send receipt after 20 ms')
        sleep(min(.001, remaining))


def run_hardware(config, times, positions, metadata):
    config.timeout_s = 5.
    sdk, command_type, robot_type = _load_vendor_sdk()
    mapping = RobotMapping.load(config.mapping)
    if config.execute and not all((config.confirm_zero_checked, config.confirm_workspace_clear,
                                   config.confirm_estop_ready)):
        raise HardwareSafetyError('On-site motion confirmations are required')
    if config.execute and not config.pilot and not mapping.effective_review.get('mapping_checked'):
        raise HardwareSafetyError('Full dual-arm playback requires a locally verified joint mapping')
    endpoints = {'left': config.left_url}
    if not config.pilot or (config.probe and config.right_url):
        endpoints['right'] = config.right_url
    with ExitStack() as stack:
        arms = []
        for side, url in endpoints.items():
            gate = PositionGate(side)
            guarded_api = gated_api_type(immediate_api_type(sdk), gate)
            class ArmOnlyApi(guarded_api):
                async def _device_periodic_runner(self, device_id):
                    device = self._device_id_map.get(device_id)
                    if not config.probe and getattr(device, 'robot_type', None) == robot_type:
                        return await super()._device_periodic_runner(device_id)
            api = ArmOnlyApi(ws_url=url, control_hz=250, enable_kcp=False, local_port=0)
            stack.callback(api.close)
            ingress = install_ingress_clock(api)
            device = _wait_for_x7(api, robot_type, config.timeout_s, clock=time.monotonic, sleep=time.sleep)
            names, low, high = _device_identity(device)
            if list(names) != mapping.data['arms'][side]['sdk_joint_names']:
                raise HardwareSafetyError(f'{side}: SDK joint order disagrees with the supplied mapping')
            tap = TelemetryTap(side, device, ingress=ingress)
            until = time.monotonic()+2
            while tap.value is None and time.monotonic() < until:
                time.sleep(.004)
            arm = dict(side=side, device=device, gate=gate, tap=tap,
                       low=low+POSITION_MARGIN_RAD, high=high-POSITION_MARGIN_RAD)
            def decode(raw, device=device, side=side):
                pulse = device.get_motor_pulse_per_rotations()
                sdk_q = device.convert_positions_to_rad(raw, pulse)
                return mapping.arm_state(side, sdk_q, np.zeros(7))[0]
            gate.decode = decode
            if config.execute:
                install_position_validator(device)
            arms.append(arm)
        if config.probe:
            # Pilot admission targets only left J7; optionally report the right as measured context.
            _, report = check_plan(arms[:1] if config.pilot else arms, mapping, positions, config.pilot)
            if config.pilot and len(arms) == 2:
                row = arms[1]['tap'].read()
                q, v = mapping.arm_state('right', row['pos'], row['vel'])
                report['right'] = dict(sdk_q_rad=row['pos'].tolist(), model_q_rad=q.tolist(),
                    model_q_deg=np.rad2deg(q).tolist(), qdot_rad_s=v.tolist(),
                    session_holder=row['session_holder'], calibrated=row['calibrated'],
                    wire_joint_names=row['joint_names'])
            return dict(completed=True, mode='read_only', arms=report, mapping_sha256=mapping.sha256)
        log = EpisodeLog(config.output/'next_raw', JOINTS[1:], backend='hardware', metadata=dict(
            controller_mode='native_position', training_eligible=False, commissioning_pilot=config.pilot, qp_enabled=False,
            mapping_sha256=mapping.sha256, torque_source='SDK feedback effort, mapped to model joint axes',
            reference_source='post-validation POSITION wire target decoded from encoder counts',
            feedback_time_basis='host monotonic receive', plan=metadata))
        try:
            result = execute(arms, mapping, times, positions, log, config, command_type,
                             record_from_index=metadata.get('record_from_index', 0))
            log.update_metadata(training_eligible=not config.pilot and not metadata.get('setup_only', False)
                                and result['completed'])
            return result
        finally:
            log.close()
