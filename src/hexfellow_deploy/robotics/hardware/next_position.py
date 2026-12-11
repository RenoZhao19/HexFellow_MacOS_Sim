"""Native POSITION replay with per-arm SDK validation and wire receipts."""

from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import threading
import time
from types import MethodType

import numpy as np

from hexfellow_deploy.next.events import EpisodeLog
from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.scheduling import python_scheduling, runtime_state

from .direct_quest import DirectDownlinkGate, gated_api_type
from .hexfellow_endpoint import TelemetryTap
from .sdk_transport import immediate_api_type
from .whole_body import RobotMapping
from .x7 import HardwareSafetyError
from .x7_sdk_smoke import (_device_identity, _load_vendor_sdk, _parking_stop_active,
                           _StateTracker, _wait_for_control_session, _wait_for_x7,
                           MAX_FOLLOWING_ERROR_RAD, MAX_START_VELOCITY_RAD_S,
                           POSITION_MARGIN_RAD)

PARTS = {'left': slice(0, 7), 'right': slice(7, 14)}
# Host stalls of 20-45 ms were measured on the collection computer. In POSITION
# mode a late host leaves the arm holding its last target, and every frame and
# send time is still recorded, so these leases only bound how long the robot
# runs without the host's checks. A longer stall still brakes.
FEEDBACK_TTL_S = .15
COMMAND_TTL_S = .15
PILOT_TRAVEL_RAD = .020
SEND_RECEIPT_TIMEOUT_S = .100
MIN_FRAME_INTERVAL_S = .008
# Host limits, not hardware ones: the SDK clamps at 3.77 rad/s (J1-J4) and 12.56
# (J5-J7). A run brakes at a measured 0.6 rad/s, or 1.2 times its own planned peak.
PLAN_SPEED_RAD_S = .70
MEASURED_SPEED_RAD_S, MEASURED_SPEED_FACTOR = .6, 1.2
# Ceilings for ReplayLimits, an opt-in for the graded tracking test. Up to 1 rad/s a
# 100 Hz plan stays below the SDK validator's 0.015 rad step on J1-J4. The firmware
# tracks as error = torque/Kp + lag*speed (Kp 312, 249, 150 Nm/rad; lag 0.048, 0.046,
# 0.021 s), so a raised tracking limit also raises the torque a blocked joint reaches
# before the host brakes: 0.090 rad is 28 Nm on J1/J2 and 0.075 rad 19 Nm on J3/J4.
# The wrist needs no more than 0.050 at 1 rad/s, so it cannot be raised.
PLAN_SPEED_CEILING_RAD_S = 1.
TRACKING_LIMIT_CEILING_RAD = (.090, .090, .075, .075, MAX_FOLLOWING_ERROR_RAD, MAX_FOLLOWING_ERROR_RAD,
                              MAX_FOLLOWING_ERROR_RAD)
POSITION_SCHEDULING = {'gil_switch_s': .0002, 'cyclic_gc': False}


@dataclass(frozen=True)
class ReplayLimits:
    """Plan speed and per-joint tracking-error limits of one replay (J1-J7, both arms).

    The defaults are the module limits. A raised value is recorded with the run.
    """
    plan_speed_rad_s: float = PLAN_SPEED_RAD_S
    tracking_error_rad: tuple = (MAX_FOLLOWING_ERROR_RAD,)*7

    def __post_init__(self):
        speed = float(self.plan_speed_rad_s)
        tracking = tuple(float(x) for x in self.tracking_error_rad)
        if not np.isfinite(speed) or not .05 <= speed <= PLAN_SPEED_CEILING_RAD_S:
            raise ValueError(f'Plan speed limit must be within 0.05..{PLAN_SPEED_CEILING_RAD_S:.2f} rad/s')
        if len(tracking) != 7 or any(not np.isfinite(x) or not .010 <= x <= ceiling+1e-12
                                     for x, ceiling in zip(tracking, TRACKING_LIMIT_CEILING_RAD)):
            raise ValueError('Tracking-error limits need seven values (J1-J7), each from 0.010 rad up to '
                             + ', '.join(f'{c:.3f}' for c in TRACKING_LIMIT_CEILING_RAD)+' rad')
        object.__setattr__(self, 'plan_speed_rad_s', speed)
        object.__setattr__(self, 'tracking_error_rad', tracking)

    @property
    def raised(self):
        return self.plan_speed_rad_s > PLAN_SPEED_RAD_S or max(self.tracking_error_rad) > MAX_FOLLOWING_ERROR_RAD

    def as_dict(self):
        return dict(plan_speed_rad_s=self.plan_speed_rad_s, tracking_error_rad=list(self.tracking_error_rad),
                    raised=self.raised)


def replay_limits(config):
    limits = getattr(config, 'replay_limits', None)
    if limits is None:
        return ReplayLimits()
    if not isinstance(limits, ReplayLimits):
        raise HardwareSafetyError('Replay limits must be a checked ReplayLimits')
    return limits


class HostTimingFault(HardwareSafetyError):
    """The host missed a command or feedback lease; no check of the robot failed.

    The arms are braked exactly as for any other fault. Only this class leaves
    the frames recorded before the fault admissible for reviewed export.
    """


def wait_for_position_tick(deadline, *, cancelled, clock, sleep):
    """Bound timer-coalescing overshoot without spinning or shifting the grid.

    On macOS a single 8 ms sleep can wake 4 ms late. With the required 8 ms
    minimum frame spacing that accumulates lag on a 10 ms reference grid.
    Recheck the absolute target after short blocking sleeps instead. These are
    only wakeups: no command is sent before the original target/minimum interval.
    """
    while True:
        if cancelled():
            raise HardwareSafetyError('POSITION replay cancelled by operator')
        remaining = deadline-clock()
        if remaining <= 0:
            return
        sleep(min(.001, remaining))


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
        self.previous_frame = None
        self.host_timing = False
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
            # A delayed control tick may not revive an expired authorization,
            # even if the SDK sender has not yet observed the expiry itself.
            self.check()
            if self.fault or self.phase != 'active':
                raise HardwareSafetyError(f'{self.name} POSITION authorization is invalid: {self.fault}')
            if expires <= self.clock():
                raise HostTimingFault(f'{self.name} POSITION authorization is invalid: its lease already expired')
            self.previous_frame = self.frame
            self.frame = (sequence, target.copy(), slack, expires)
            self.receipt = None
            self.receipt_time = None

    def submit(self, sequence, target, slack, expires, send):
        # Publish authorization and update the SDK's cached target together.
        # Otherwise its periodic resend can acquire the new command ID before
        # motor_command has even started. The pinned SDK call only caches the
        # request; it does not wait for network I/O or a send receipt.
        with self.lock:
            self.authorize(sequence, target, slack, expires)
            submitted = self.clock()
            send()
            return submitted

    def is_resend(self, decoded):
        """Whether this is the previous target, built before the new one was published.

        The SDK thread builds its periodic resend outside the gate lock, so it
        can reach the wire just after the next authorization. It is accepted
        only under its own unexpired lease and before the new frame's first send.
        """
        if self.previous_frame is None or self.sent_sequence != self.previous_frame[0]:
            return False
        _, target, slack, expires = self.previous_frame
        return self.clock() < expires and bool(np.max(abs(decoded-target)) <= slack)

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
            first_fault, expired = self.fault is None, False
            if not self.fault and self.phase == 'active' and self.frame is not None:
                sequence, target, slack, expires = self.frame
                time_left = expires-self.clock()
                if time_left <= 0:
                    reason = f'POSITION command {sequence} expired {-time_left*1000:.1f} ms before SDK send'
                    expired = True
                else:
                    decoded = self.decode(raw)
                    delta = float(np.max(abs(decoded-target)))
                    if delta <= slack:
                        self.sent_sequence = sequence
                        return packet
                    if self.is_resend(decoded):
                        # sent_sequence keeps the old ID: no receipt for the new frame.
                        return packet
                    reason = f'POSITION command {sequence} wire target differs by {delta:.6f} rad (limit {slack:.6f})'
            self.reject()
            if self.fault is not None:
                self.fault = reason
                if first_fault:
                    self.host_timing = expired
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
            record = sequence >= self.record_from_index and (
                self.last_completed_sequence != sequence or not np.array_equal(self.following_target, decoded))
            self.following_target = decoded
            self.last_completed_sequence = sequence
            if sequence == active_sequence and self.receipt != sequence:
                self.receipt = sequence
                self.receipt_time = completed
        # Receipts and the gate lock must not wait for evidence serialization.
        if record:
            try:
                self.log.applied(sequence, completed, arm=self.name, confirmed=False,
                                 wire_q_ref=decoded, wire_position_counts=raw, t_send_started=started)
            except BaseException as error:
                with self.lock:
                    self.fault = self.fault or f'POSITION evidence failed: {error}'
                raise

    def check(self, *, deadline=None):
        with self.lock:
            if (not self.fault and self.phase == 'active' and self.frame is not None
                    and self.clock() >= self.frame[3]):
                self.fault = f'POSITION command {self.frame[0]} expired before control update'
                self.host_timing = True
            if self.fault:
                raise (HostTimingFault if self.host_timing else HardwareSafetyError)(f'{self.name}: {self.fault}')
            receipt = self.receipt
            if deadline is not None and self.receipt_time is not None and self.receipt_time > deadline:
                receipt = None
            return receipt, self.following_target

    def send_receipt(self, deadline):
        with self.lock:
            receipt, _ = self.check(deadline=deadline)
            return receipt, self.receipt_time


def read_arm(arm, mapping, *, now=time.monotonic, max_speed=MEASURED_SPEED_RAD_S):
    side = arm['side']
    row = arm['tap'].read()
    age = now()-row['received']
    if not 0 <= age < FEEDBACK_TTL_S*0.75:
        raise HostTimingFault(f'{side}: stale POSITION feedback ({age:.3f}s)')
    states = row['motor_states']
    if states is None or len(states) != 7 or any(state != 'normal' for state in states):
        raise HardwareSafetyError(f'{side}: motor health is not normal')
    if _parking_stop_active(arm['device'].get_parking_stop_detail()):
        raise HardwareSafetyError(f'{side}: parking/emergency stop active')
    q, v = mapping.arm_state(side, row['pos'], row['vel'])
    q_sdk = np.asarray(row['pos'])
    if np.any(q_sdk < arm['low']) or np.any(q_sdk > arm['high']):
        raise HardwareSafetyError(f'{side}: measured position outside the SDK limit margin')
    if not np.isfinite(q).all() or not np.isfinite(v).all() or np.max(abs(v)) > max_speed:
        raise HardwareSafetyError(f'{side}: measured speed outside playback envelope')
    return row, q, v


def check_plan(arms, mapping, positions, pilot, *, clock=time.monotonic, plan_speed=PLAN_SPEED_RAD_S):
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
        if np.max(abs(np.diff(targets, axis=0)))*100 > plan_speed:
            raise HardwareSafetyError(f'{side}: plan exceeds the {plan_speed:.2f} rad/s replay envelope')
        mismatch = float(np.max(abs(q-result[0, part])))
        report[side] = dict(sdk_q_rad=row['pos'].tolist(), model_q_rad=q.tolist(),
                            model_q_deg=np.rad2deg(q).tolist(), qdot_rad_s=v.tolist(),
                            tau_sdk_nm=None if row['effort_sdk_nm'] is None else list(row['effort_sdk_nm']),
                            session_holder=row['session_holder'], calibrated=row['calibrated'],
                            first_target_error_rad=mismatch, wire_joint_names=row['joint_names'])
    return result, report


class FeedbackRecorder:
    """Record every accepted telemetry frame, independently of the control tick.

    SDK receive threads and the control loop only append detached snapshots.
    A separate thread maps them to model joints and enqueues the evidence, so
    control timing decides neither which frames are kept nor when they are
    written. Overflow or a logging failure is latched for the control loop.
    """

    def __init__(self, mapping, log, *, capacity=8192, period_s=.01):
        self.mapping, self.log = mapping, log
        self.capacity, self.period_s = capacity, period_s
        self.lock = threading.Lock()
        self.pending = deque()
        self.last = {}
        self.recording = False
        self.error = None
        self.worker = None
        self._stop = threading.Event()

    def push(self, side, row):
        """Constant-time append from any thread; the snapshot is not copied or changed."""
        if row is None:
            return
        with self.lock:
            # One frame can arrive from the SDK hook and from a control-tick read.
            if not self.recording or row['received'] <= self.last.get(side, -np.inf):
                return
            if len(self.pending) >= self.capacity:
                self.error = self.error or 'feedback frame buffer overflow'
                self.recording = False
                return
            self.last[side] = row['received']
            self.pending.append((side, row))

    def start(self):
        with self.lock:
            if self.worker is not None:
                return
            self.recording = True
            self.worker = threading.Thread(target=self._run, name='next-feedback-recorder', daemon=True)
        self.worker.start()

    def _run(self):
        while not self._stop.wait(self.period_s):
            self.flush()

    def flush(self):
        with self.lock:
            rows, self.pending = self.pending, deque()
        try:
            for side, row in rows:
                q, v = self.mapping.arm_state(side, row['pos'], row['vel'])
                effort = row.get('effort_sdk_nm')
                measured = effort is not None and bool(np.isfinite(effort).all())
                # A frame without effort stays in the evidence, never as a label.
                self.log.feedback(arm=side, sample_time=row['received'], receive_time=row['received'],
                    device_time=row.get('timestamp'), q=q, qdot=v, raw_effort=effort if measured else None,
                    tau_motor=self.mapping.arm_effort(side, effort) if measured else None)
        except BaseException as error:
            with self.lock:
                self.error = self.error or f'{type(error).__name__}: {error}'
                self.recording = False

    def check(self):
        with self.lock:
            error = self.error
        if error:
            raise HardwareSafetyError(f'NEXT feedback recording failed: {error}')

    def stop(self):
        with self.lock:
            self.recording = False

    def close(self):
        """Write all accepted frames; return the latched error, if any."""
        self.stop()
        self._stop.set()
        if self.worker is not None:
            self.worker.join(5.)
            if self.worker.is_alive():
                with self.lock:
                    self.error = self.error or 'feedback recorder did not stop'
                    return self.error
        self.flush()
        with self.lock:
            return self.error


def execute(arms, mapping, times, positions, log, config, command_type, *,
            clock=time.monotonic, sleep=time.sleep, record_from_index=0, recorder=None):
    started = []
    failure = None
    host_timing = False
    timing_window = deque(maxlen=32)
    max_lateness_s = 0.
    max_receipt_wait_s = 0.
    measured_speed = MEASURED_SPEED_RAD_S
    start = None
    submitted = None
    submitted_count = 0
    recorded_start = None
    cancelled = getattr(config, 'cancelled', lambda: False)
    limits = replay_limits(config)
    tracking_limit = np.array(limits.tracking_error_rad)
    # Hardware sessions pass a recorder already fed by every telemetry frame.
    # Each control-tick read is offered too; it is the only source without one.
    recorder = recorder or FeedbackRecorder(mapping, log)

    def feedback(timing):
        recorder.check()
        expiry = np.inf
        received = {}
        for arm in arms:
            side = arm['side']
            row, q, v = read_arm(arm, mapping, now=clock, max_speed=measured_speed)
            if not row['initialized'] or not row['calibrated'] or row['mine'] == 0 or row['session_holder'] != row['mine']:
                raise HardwareSafetyError(f'{side}: POSITION session lost readiness')
            _, reference = arm['gate'].check()
            if reference is not None:
                error = abs(q-reference)
                over = np.flatnonzero(error > tracking_limit)
                if over.size:
                    k = int(over[0])
                    raise HardwareSafetyError(f'{side}: excessive POSITION tracking error on J{k+1} '
                                              f'({error[k]:.3f} rad, limit {tracking_limit[k]:.3f})')
            raw_torque = row['effort_sdk_nm']
            if raw_torque is None or not np.isfinite(raw_torque).all():
                raise HardwareSafetyError(f'{side}: no valid measured effort')
            timing[f'{side}_read_completed_s'] = clock()
            recorder.push(side, row)
            timing[f'{side}_log_completed_s'] = clock()
            received[side] = row['received']
            expiry = min(expiry, row['received']+FEEDBACK_TTL_S)
        return expiry, received

    try:
        if cancelled():
            raise HardwareSafetyError('POSITION replay cancelled by operator')
        if (times.shape != (len(positions),) or times[0] != 0 or not np.isfinite(times).all() or
                not np.allclose(np.diff(times), .01, atol=1e-8, rtol=0)):
            raise HardwareSafetyError('POSITION replay requires an explicit 100 Hz reference grid')
        if type(record_from_index) is not int or not 0 <= record_from_index < len(times):
            raise HardwareSafetyError('POSITION recording start index is outside the reference grid')
        _, report = check_plan(arms, mapping, positions, config.pilot, clock=clock, plan_speed=limits.plan_speed_rad_s)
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
        actual, acquired = check_plan(arms, mapping, positions, config.pilot, clock=clock,
                                      plan_speed=limits.plan_speed_rad_s)
        measured_speed = max(measured_speed, MEASURED_SPEED_FACTOR*float(np.max(abs(np.diff(actual, axis=0))))*100)
        for side, state in acquired.items():
            movement = np.asarray(state['sdk_q_rad']) - report[side]['sdk_q_rad']
            if np.max(abs(movement)) > .005 or state['first_target_error_rad'] > .01:
                raise HardwareSafetyError(f'{side}: starting posture changed during acquisition')
        for arm in arms:
            arm['gate'].log = log
            arm['gate'].record_from_index = record_from_index
            arm['gate'].transition('active')
        start = clock()
        due = start
        for seq, t in enumerate(times):
            # Advance every reference once, on an elastic clock. Never skip
            # points or burst commands to catch up with the nominal plan.
            if submitted is not None:
                waiting = clock()
                receipts = wait_for_position_send(arms, seq-1, deadlines,
                    cancelled=cancelled, clock=clock, sleep=sleep)
                max_receipt_wait_s = max(max_receipt_wait_s, clock()-waiting)
                due = max(submitted+float(times[seq]-times[seq-1]),
                          max(receipts.values())+MIN_FRAME_INTERVAL_S)
            timing = dict(sequence=seq, planned_time_s=float(t), due_s=float(due), wake_target_s=float(due))
            timing_window.append(timing)
            wait_for_position_tick(due, cancelled=cancelled, clock=clock, sleep=sleep)
            woke = clock()
            timing['woke_s'] = woke
            if cancelled():
                raise HardwareSafetyError('POSITION replay cancelled by operator')
            now = clock()
            timing['receipts_ready_s'] = now
            max_lateness_s = max(max_lateness_s, now-(start+t))
            timing['feedback_started_s'] = clock()
            timing['feedback_cpu_started_s'] = time.thread_time()
            if seq == record_from_index:
                recorder.start()
            expiry, _ = feedback(timing)
            q_ref = actual[seq]
            generated = clock()
            expiry = min(expiry, generated+COMMAND_TTL_S)
            timing['dispatch_started_s'] = clock()
            timing['feedback_cpu_ms'] = (time.thread_time()-timing.pop('feedback_cpu_started_s'))*1000
            submit_by_arm = {}
            deadlines = {}
            for arm in arms:
                if cancelled():
                    raise HardwareSafetyError('POSITION replay cancelled by operator')
                side = arm['side']
                target = q_ref[PARTS[side]]
                wire = sdk_positions(mapping, side, target).tolist()
                submit_by_arm[side] = arm['gate'].submit(seq, target, .003, expiry,
                    lambda: arm['device'].motor_command(command_type.POSITION, wire))
                deadlines[side] = submit_by_arm[side]+SEND_RECEIPT_TIMEOUT_S
                wake = getattr(arm['device'], '_policy_wake', None)
                if wake:
                    wake()
            timing['dispatch_completed_s'] = clock()
            submitted = max(submit_by_arm.values())
            submitted_count += 1
            if seq == record_from_index:
                recorded_start = min(submit_by_arm.values())
            if seq >= record_from_index:
                log.event('command', command_id=seq, t_generated=generated,
                          t_submit=min(submit_by_arm.values()), t_submit_by_arm=submit_by_arm,
                          planned_time_s=float(t-times[record_from_index]), t_scheduled=float(due),
                          q_target_available=True, q_target=q_ref, q_ref=q_ref)
        receipts = wait_for_position_send(arms, len(times)-1, deadlines,
            cancelled=cancelled, clock=clock, sleep=sleep)
        # Keep recording through a fresh observation after the final send.
        # The existing feedback/command leases also bound this final wait.
        wait_for_position_tick(max(receipts.values())+.01,
                               cancelled=cancelled, clock=clock, sleep=sleep)
        while True:
            if cancelled():
                raise HardwareSafetyError('POSITION replay cancelled by operator')
            _, received = feedback({})
            if all(received[side] > receipt for side, receipt in receipts.items()):
                break
            sleep(.001)
    except BaseException as error:
        failure = f'{type(error).__name__}: {error}'
        host_timing = isinstance(error, HostTimingFault)
    finally:
        for arm in started:
            arm['gate'].transition('stopping')
        stopped_at = clock()
        stop_errors = []
        for arm in started:
            try:
                arm['device'].motor_command(command_type.BRAKE, [True]*7)
            except Exception as error:
                stop_errors.append(f'{arm["side"]} brake: {error}')
        # Braking never waits for evidence. Frames after stopped_at are cut on export.
        recorder.stop()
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
        recording_error = recorder.close()
        if recording_error and failure is None:
            failure = f'NEXT feedback recording failed: {recording_error}'
        log.event('fault' if failure or stop_errors else 'stop', time_s=stopped_at,
                  reason=failure, host_timing=host_timing, stop_errors=stop_errors,
                  timing_window=list(timing_window))
    # Frames before a fault stay reviewable only when the host merely ran late:
    # the evidence is whole, recording had begun, and braking and release were confirmed.
    recorded_until_fault = bool(host_timing and not recording_error and not stop_errors
                                and recorded_start is not None)
    return dict(completed=not failure and not stop_errors, failure=failure, stop_errors=stop_errors,
                recorded_until_fault=recorded_until_fault, limits=limits.as_dict(),
                execution=dict(policy='elastic_full_trajectory', submitted_frames=submitted_count,
                               planned_frames=len(times),
                               planned_duration_s=float(times[-1]-times[record_from_index])
                                   if type(record_from_index) is int and 0 <= record_from_index < len(times) else None,
                               recorded_duration_s=None if recorded_start is None else stopped_at-recorded_start,
                               actual_duration_s=None if start is None else stopped_at-start),
                timing=dict(max_lateness_ms=max_lateness_s*1000,
                            max_receipt_wait_ms=max_receipt_wait_s*1000,
                            window=list(timing_window)))


def wait_for_position_send(arms, sequence, deadline, *, cancelled, clock, sleep):
    deadlines = deadline if isinstance(deadline, dict) else {arm['side']: deadline for arm in arms}
    while True:
        if cancelled():
            raise HardwareSafetyError('POSITION replay cancelled by operator')
        receipts = {arm['side']: arm['gate'].send_receipt(deadlines[arm['side']]) for arm in arms}
        pending = [side for side, (received, _) in receipts.items() if received != sequence]
        if not pending:
            return {side: stamp for side, (_, stamp) in receipts.items()}
        remaining = min(deadlines[side] for side in pending)-clock()
        if remaining <= 0:
            raise HostTimingFault(f'{", ".join(pending)}: POSITION frame {sequence} had no SDK send receipt after {SEND_RECEIPT_TIMEOUT_S*1000:.0f} ms '
                                      f'(checked {-remaining*1000:.3f} ms past deadline)')
        sleep(min(.001, remaining))


CONNECT_ATTEMPTS, CONNECT_RETRY_WAIT_S = 3, 1.


def connect_arm(side, make_api, robot_type, timeout_s, *, attempts=CONNECT_ATTEMPTS, wait_s=CONNECT_RETRY_WAIT_S,
                clock=time.monotonic, sleep=time.sleep, report=print):
    """Open one arm's SDK session and wait for its first data; open a new session when none arrives.

    A session opened right after another one closed sometimes never receives data. Only this step is
    repeated: nothing has been commanded and no validator is installed yet. Returns the open API, the
    device, and the number of attempts used. A session that failed is closed before the next one opens.
    """
    for attempt in range(1, attempts+1):
        api = make_api()
        try:
            return api, _wait_for_x7(api, robot_type, timeout_s, clock=clock, sleep=sleep), attempt
        except (TimeoutError, ConnectionError) as error:
            api.close()
            if attempt == attempts:
                raise type(error)(f'{side} arm: {error} ({attempts} connection attempts)') from error
            report(f'{side} arm: {error}; connecting again ({attempt + 1} of {attempts})', flush=True)
            sleep(wait_s)
        except BaseException:
            api.close()
            raise


def run_hardware(config, times, positions, metadata):
    config.timeout_s = 5.
    sdk, command_type, robot_type = _load_vendor_sdk()
    mapping = RobotMapping.load(config.mapping)
    limits = replay_limits(config)
    if config.pilot and limits.raised:
        raise HardwareSafetyError('The pilot runs only under the default replay limits')
    if config.execute and not all((config.confirm_zero_checked, config.confirm_workspace_clear,
                                   config.confirm_estop_ready)):
        raise HardwareSafetyError('On-site motion confirmations are required')
    if config.execute and not config.pilot and not mapping.effective_review.get('mapping_checked'):
        raise HardwareSafetyError('Full dual-arm playback requires a locally verified joint mapping')
    endpoints = {'left': config.left_url}
    if not config.pilot or (config.probe and config.right_url):
        endpoints['right'] = config.right_url
    with ExitStack() as stack:
        # This path runs outside the DA workers that normally set this policy.
        # Collect before creating SDK threads; restore only after api.close().
        # GC and GIL settings are process-wide, including the web/logger threads.
        # Hardware freshness and send-receipt deadlines remain enforced.
        stack.enter_context(python_scheduling(POSITION_SCHEDULING))
        if not config.probe:
            log = EpisodeLog(config.output/'next_raw', JOINTS[1:], backend='hardware', writer_process=True, metadata=dict(
                controller_mode='native_position', training_eligible=False, commissioning_pilot=config.pilot, qp_enabled=False,
                mapping_sha256=mapping.sha256, torque_source='SDK feedback effort, mapped to model joint axes',
                reference_source='post-validation POSITION wire target decoded from encoder counts',
                feedback_time_basis='device monotonic stamp with the SDK fixed offset; host monotonic receive retained',
                feedback_sampling='device_frames', plan=metadata, replay_limits=limits.as_dict(),
                execution_policy='elastic_full_trajectory',
                python_scheduling=runtime_state()))
            # Start/warm the writer before SDK acquisition and close it after
            # SDK shutdown so no in-flight receipt can arrive after its sentinel.
            stack.callback(log.close)
            recorder = FeedbackRecorder(mapping, log)
        arms, connection_attempts = [], {}
        for side, url in endpoints.items():
            gate = PositionGate(side)
            guarded_api = gated_api_type(immediate_api_type(sdk), gate)
            class ArmOnlyApi(guarded_api):
                async def _device_periodic_runner(self, device_id):
                    device = self._device_id_map.get(device_id)
                    if not config.probe and getattr(device, 'robot_type', None) == robot_type:
                        return await super()._device_periodic_runner(device_id)
            api, device, attempts = connect_arm(
                side, lambda: ArmOnlyApi(ws_url=url, control_hz=250, enable_kcp=False, local_port=0),
                robot_type, config.timeout_s)
            stack.callback(api.close)
            connection_attempts[side] = attempts
            names, low, high = _device_identity(device)
            if list(names) != mapping.data['arms'][side]['sdk_joint_names']:
                raise HardwareSafetyError(f'{side}: SDK joint order disagrees with the supplied mapping')
            tap = TelemetryTap(side, device)
            until = time.monotonic()+2
            while tap.value is None and time.monotonic() < until:
                time.sleep(.004)
            if not config.probe:
                # Every accepted frame, on the SDK receive thread. Inactive until recording starts.
                tap.on_update = lambda side=side, tap=tap: recorder.push(side, tap.value)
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
            _, report = check_plan(arms[:1] if config.pilot else arms, mapping, positions, config.pilot,
                                   plan_speed=limits.plan_speed_rad_s)
            if config.pilot and len(arms) == 2:
                row = arms[1]['tap'].read()
                q, v = mapping.arm_state('right', row['pos'], row['vel'])
                report['right'] = dict(sdk_q_rad=row['pos'].tolist(), model_q_rad=q.tolist(),
                    model_q_deg=np.rad2deg(q).tolist(), qdot_rad_s=v.tolist(),
                    session_holder=row['session_holder'], calibrated=row['calibrated'],
                    wire_joint_names=row['joint_names'])
            return dict(completed=True, mode='read_only', arms=report, mapping_sha256=mapping.sha256,
                        limits=limits.as_dict(), connection_attempts=connection_attempts)
        result = execute(arms, mapping, times, positions, log, config, command_type,
                         record_from_index=metadata.get('record_from_index', 0), recorder=recorder)
        result['connection_attempts'] = connection_attempts
        admitted = not config.pilot and not metadata.get('setup_only', False)
        until_fault = admitted and bool(result.get('recorded_until_fault'))
        result['recorded_until_fault'] = until_fault
        log.update_metadata(training_eligible=admitted and (result['completed'] or until_fault),
                            recorded_until_fault=until_fault, failure=result.get('failure'),
                            execution=result.get('execution'))
        return result
