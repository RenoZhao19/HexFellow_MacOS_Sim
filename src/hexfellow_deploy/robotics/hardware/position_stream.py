"""Streaming native POSITION control from a live joint-target source.

The wire gate, SDK validator, feedback checks, leases and stop sequence are those
of the POSITION replay. NEXT recording is optional and the operator starts and stops
it during the session (``stream_recording``); it never decides how the arms move.
"""

from contextlib import ExitStack
import copy
from dataclasses import asdict
import math
import time
from typing import NamedTuple

import numpy as np

from hexfellow_deploy.scheduling import python_scheduling

from .direct_quest import gated_api_type
from .hexfellow_endpoint import TelemetryTap
from .next_position import (COMMAND_TTL_S, FEEDBACK_TTL_S, MEASURED_SPEED_FACTOR, MEASURED_SPEED_RAD_S,
                            MIN_FRAME_INTERVAL_S, PARTS, PILOT_TRAVEL_RAD,
                            POSITION_SCHEDULING, SEND_RECEIPT_TIMEOUT_S, TRACKING_LIMIT_CEILING_RAD,
                            HostTimingFault, PositionGate,
                            install_position_validator, read_arm, sdk_positions, wait_for_position_send,
                            wait_for_position_tick)
from .reference_shaper import ReferenceShaper, ShaperSettings
from .sdk_transport import immediate_api_type
from .stream_recording import TakeRecorder
from .whole_body import RobotMapping
from .x7 import HardwareSafetyError
from .x7_sdk_smoke import (_device_identity, _load_vendor_sdk, _StateTracker, _wait_for_control_session,
                           _wait_for_x7, MAX_FOLLOWING_ERROR_RAD, MAX_START_VELOCITY_RAD_S,
                           POSITION_MARGIN_RAD)

PERIOD_S = .01
ALIGN_TOLERANCE_RAD = math.radians(5.)
# A wider window only lengthens the first, rate-limited move onto the leader.
MAX_ALIGN_TOLERANCE_RAD = math.radians(30.)
ALIGN_DWELL_S = .3
# One repeated leader read (about 50 ms) is tolerated; a second one holds.
TARGET_TTL_S = .1
TARGET_JUMP_RAD = math.radians(20.)
# read_arm faults once the measured joint leaves the SDK limit margin, so the
# reference stops this far inside it and leaves room for tracking overshoot.
LIMIT_APPROACH_RAD = .02
SETTLE_TIMEOUT_S = 1.
SHADOW_PERIOD_S = .05


class TargetSample(NamedTuple):
    """One reading of the 14 model arm joints (left J1..J7, right J1..J7)."""
    time_s: float  # time.monotonic() when it was read
    positions: np.ndarray
    fault: str | None = None  # the source cannot continue


class TargetMonitor:
    """Latest source sample, accepted only when fresh, finite and continuous."""

    def __init__(self, source, sides, clock=time.monotonic):
        self.source, self.clock = source, clock
        self.index = np.concatenate([np.arange(14)[PARTS[side]] for side in sides])
        self.previous = None
        self.age_s = None

    def read(self):
        """Return (14 joint targets or None, why not, whether the source failed)."""
        sample = self.source.latest()
        if sample is None:
            return None, 'no leader sample', False
        if sample.fault:
            return None, sample.fault, True
        self.age_s = self.clock()-sample.time_s
        q = np.asarray(sample.positions, dtype=float)
        if q.shape != (14,) or not np.isfinite(q[self.index]).all():
            return None, 'invalid leader sample', False
        if not -.005 <= self.age_s <= TARGET_TTL_S:
            return None, 'stale leader sample', False
        previous, self.previous = self.previous, (sample.time_s, q)
        if (previous is not None and sample.time_s-previous[0] <= .1
                and np.max(abs(q-previous[1])[self.index]) > TARGET_JUMP_RAD):
            return None, 'leader sample jumped', False
        return q, None, False


def align_tolerance(config):
    """Per-joint window (14 model joints) inside which following may start."""
    value = getattr(config, 'align_tolerance_rad', None)
    tolerance = np.full(14, ALIGN_TOLERANCE_RAD) if value is None else np.array(value, dtype=float)
    if tolerance.shape != (14,) or not np.isfinite(tolerance).all() or np.any(tolerance <= 0) or np.any(
            tolerance > MAX_ALIGN_TOLERANCE_RAD+1e-12):
        raise ValueError('The alignment tolerance needs 14 values within (0, 30] degrees')
    return tolerance


def model_bounds(arm, mapping):
    """Reference bounds in model joint coordinates, inside the SDK limit margin."""
    side = arm['side']
    a = mapping.arm_state(side, arm['low'], np.zeros(7))[0]
    b = mapping.arm_state(side, arm['high'], np.zeros(7))[0]
    return np.minimum(a, b)+LIMIT_APPROACH_RAD, np.maximum(a, b)-LIMIT_APPROACH_RAD


def check_start(arms, mapping, *, clock=time.monotonic):
    """Each arm is healthy, at rest and far enough from its limits to start."""
    result = {}
    for arm in arms:
        side = arm['side']
        row, q, v = read_arm(arm, mapping, now=clock)
        if np.max(abs(v)) > MAX_START_VELOCITY_RAD_S:
            raise HardwareSafetyError(f'{side}: arm must be stationary before streaming')
        low, high = model_bounds(arm, mapping)
        outside = np.flatnonzero((q < low) | (q > high))
        if len(outside):
            joints = ', '.join(f'J{i+1}' for i in outside)
            raise HardwareSafetyError(f'{side}: {joints} within {LIMIT_APPROACH_RAD:g} rad of the limit margin; '
                                      'move the arm away before streaming')
        result[side] = dict(row=row, q=q, low=low, high=high)
    return result


def _labels(side, flags):
    return [f'{side[0].upper()}J{i+1}' for i in np.flatnonzero(flags)]


def _brake_and_release(started, command_type, *, clock, sleep):
    for arm in started:
        arm['gate'].transition('stopping')
    errors = []
    for arm in started:
        try:
            arm['device'].motor_command(command_type.BRAKE, [True]*7)
        except Exception as error:
            errors.append(f'{arm["side"]} brake: {error}')
    if started:
        sleep(.05)
    for arm in started:
        try:
            arm['device'].stop()
        except Exception as error:
            errors.append(f'{arm["side"]} release: {error}')
    if started:
        deadline = clock()+.20
        while clock() < deadline:
            if all(arm['device'].get_session_holder() == 0 for arm in started):
                break
            sleep(.01)
        for arm in started:
            if arm['device'].get_session_holder() != 0:
                errors.append(f'{arm["side"]}: release not confirmed')
    return errors


def tracking_limits(config):
    """Tracking-error fault limit of each joint, rad; 0.050 unless the session raises it.

    ``config.tracking_error_rad`` may ask for more, up to the replay's ceilings.
    Here the reference never leaves the measured joint by more than the shaper's
    leash, so the limit does not set the torque a blocked joint reaches. It bounds
    how far a joint a hand moves gets ahead of the reference: the leash, the joint's
    travel during the feedback delay (about 22 ms) and what the step cap loses.
    """
    limits = getattr(config, 'tracking_error_rad', None)
    if limits is None:
        return np.full(7, MAX_FOLLOWING_ERROR_RAD)
    limits = np.asarray(limits, dtype=float)
    if (limits.shape != (7,) or not np.isfinite(limits).all() or np.any(limits < .010)
            or np.any(limits > np.array(TRACKING_LIMIT_CEILING_RAD)+1e-12)):
        raise HardwareSafetyError('Tracking-error limits need seven values (J1-J7), each from 0.010 rad up to '
                                  + ', '.join(f'{c:.3f}' for c in TRACKING_LIMIT_CEILING_RAD)+' rad')
    return limits


def stream(arms, mapping, source, config, command_type, *, clock=time.monotonic, sleep=time.sleep):
    """Follow ``source`` until the operator finishes, then brake and release.

    The session starts in HOLD on the measured posture. ``config.poll()`` yields
    operator events: 'resume' arms alignment, 'hold' stops, 'finish' ends,
    'record-start' and 'record-stop' bound a take of ``config.recording``.
    Following starts once every followed joint of the source stays within its
    alignment tolerance of the reference; the reference then closes the
    remaining offset at the shaper's limits. A fault never rearms: it brakes
    and ends the session.

    A feedback-driven source may implement ``on_session_start(acquired, mapping)``
    and ``on_feedback(frames, *, now, reference, state)``. These hooks receive
    detached snapshots and must only enqueue work, never block the control loop.
    ``on_frame(side, row)`` gets every telemetry frame on the SDK receive thread.
    They do not replace any feedback, target, lease or wire validation.
    """
    settings = getattr(config, 'settings', None) or ShaperSettings()
    tolerance = align_tolerance(config)
    measured_speed = max(MEASURED_SPEED_RAD_S, MEASURED_SPEED_FACTOR*settings.max_speed_rad_s)
    tracking_limit = None
    cancelled = getattr(config, 'cancelled', lambda: False)
    poll = getattr(config, 'poll', lambda: ())
    report = getattr(config, 'report', lambda status: None)
    max_seconds = getattr(config, 'max_seconds', None)
    on_feedback = getattr(source, 'on_feedback', None)
    pilot = bool(getattr(config, 'pilot', False))
    recording = getattr(config, 'recording', None)
    sides = [arm['side'] for arm in arms]
    started, transitions = [], []
    failure, host_timing = None, False
    tracking = dict.fromkeys(sides, 0.)
    stats = dict(frames=0, followed_frames=0, limited_frames=0, leashed_frames=0, max_tick_interval_ms=0.,
                 max_receipt_wait_ms=0., max_tracking_error_rad=dict.fromkeys(sides, 0.))
    start = None
    try:
        settings.validate()
        tracking_limit = tracking_limits(config)
        stats['tracking_error_limit_rad'] = tracking_limit.tolist()
        if cancelled():
            raise HardwareSafetyError('POSITION stream cancelled by operator')
        if pilot and sides != ['left']:
            raise HardwareSafetyError('Pilot is limited to left J7')
        before = check_start(arms, mapping, clock=clock)
        for side, state in before.items():
            if not state['row']['calibrated'] or state['row']['session_holder']:
                raise HardwareSafetyError(f'{side}: streaming requires calibrated API status and no other owner; '
                                          'automatic calibration is blocked')
        for arm in arms:
            if cancelled():
                raise HardwareSafetyError('POSITION stream cancelled by operator')
            arm['gate'].transition('initializing')
            started.append(arm)
            arm['device'].start()
        for arm in arms:
            _wait_for_control_session(arm['device'], _StateTracker(), config, clock=clock, sleep=sleep)
        acquired = check_start(arms, mapping, clock=clock)
        shapers = {}
        reference = np.full(14, np.nan)
        measured_v, reference_v = np.full(14, np.nan), np.full(14, np.nan)
        limits = dict(speed=settings.max_speed_rad_s, accel=settings.max_accel_rad_s2,
                      stop_accel=settings.stop_accel_rad_s2, brake_speed=measured_speed)
        measured, speed = {}, {}
        for side, state in acquired.items():
            if np.max(abs(np.asarray(state['row']['pos'])-before[side]['row']['pos'])) > .005:
                raise HardwareSafetyError(f'{side}: starting posture changed during acquisition')
            q, low, high = state['q'], state['low'].copy(), state['high'].copy()
            follow = None
            if pilot:
                follow = np.arange(7) == 6
                low[6], high[6] = max(low[6], q[6]-PILOT_TRAVEL_RAD), min(high[6], q[6]+PILOT_TRAVEL_RAD)
            shapers[side] = ReferenceShaper(q, low, high, settings, follow)
            reference[PARTS[side]] = q
        active = np.concatenate([np.arange(14)[PARTS[side]][shapers[side].follow] for side in sides])
        on_session_start = getattr(source, 'on_session_start', None)
        if on_session_start is not None:
            on_session_start(copy.deepcopy(acquired), mapping)
        for arm in arms:
            # Send receipts are evidence only while a take is being recorded.
            arm['gate'].log = recording
            arm['gate'].record_from_index = math.inf if recording is None else 0
            arm['gate'].transition('active')

        def feedback():
            expiry = np.inf
            frames = {}
            for arm in arms:
                side = arm['side']
                row, q, v = read_arm(arm, mapping, now=clock, max_speed=measured_speed)
                if (not row['initialized'] or not row['calibrated'] or row['mine'] == 0
                        or row['session_holder'] != row['mine']):
                    raise HardwareSafetyError(f'{side}: POSITION session lost readiness')
                _, sent = arm['gate'].check()
                if sent is not None:
                    error = abs(q-sent)
                    tracking[side] = float(np.max(error))
                    stats['max_tracking_error_rad'][side] = max(stats['max_tracking_error_rad'][side], tracking[side])
                    if np.any(error > tracking_limit):
                        raise HardwareSafetyError(f'{side}: excessive POSITION tracking error '
                                                  f'({tracking[side]:.3f} rad)')
                if recording is not None:
                    recording.push(side, row)
                measured[side], speed[side] = q, v
                expiry = min(expiry, row['received']+FEEDBACK_TTL_S)
                if on_feedback is not None:
                    frames[side] = dict(row=copy.deepcopy(row), q=q.copy(), qdot=v.copy())
            return expiry, frames

        monitor = TargetMonitor(source, sides, clock)
        state, reason = 'hold', 'waiting to be armed'
        aligned_since = finishing_since = ending = None
        start = last = due = clock()

        def enter(new, why=None):
            nonlocal state, reason, aligned_since, finishing_since
            state, reason, aligned_since = new, why, None
            if new == 'finishing':
                finishing_since = clock()
            if len(transitions) < 200:
                transitions.append(dict(time_s=clock()-start, state=new, reason=why))

        submitted, deadlines, sequence = None, {}, 0
        while True:
            # One reference per tick on an elastic clock, as in the replay:
            # wait for the previous frame's send receipts, never burst.
            if submitted is not None:
                waiting = clock()
                receipts = wait_for_position_send(arms, sequence-1, deadlines,
                                                  cancelled=cancelled, clock=clock, sleep=sleep)
                stats['max_receipt_wait_ms'] = max(stats['max_receipt_wait_ms'], (clock()-waiting)*1000)
                due = max(submitted+PERIOD_S, max(receipts.values())+MIN_FRAME_INTERVAL_S)
            wait_for_position_tick(due, cancelled=cancelled, clock=clock, sleep=sleep)
            now = clock()
            expiry, frames = feedback()
            dt = now-last if sequence else PERIOD_S
            last = now
            if sequence:
                stats['max_tick_interval_ms'] = max(stats['max_tick_interval_ms'], dt*1000)

            events = set(poll())
            if on_feedback is not None:
                on_feedback(frames, now=clock(), reference=reference.copy(), state=state)
            target, problem, source_failed = monitor.read()
            if state != 'finishing':
                if source_failed:
                    ending = f'Leader source failed: {problem}'
                    enter('finishing', ending)
                elif 'finish' in events:
                    enter('finishing', 'operator finished')
                elif max_seconds is not None and now-start >= max_seconds:
                    enter('finishing', 'time limit reached')
                elif 'hold' in events and state != 'hold':
                    enter('hold', 'operator hold')
                elif state == 'follow' and problem:
                    enter('hold', problem)
                elif state == 'hold' and 'resume' in events:
                    enter('align', 'match the leader to the robot')
            offsets = None if target is None else target-reference
            if state == 'align':
                if offsets is None or np.any(abs(offsets[active]) > tolerance[active]):
                    aligned_since = None
                elif aligned_since is None:
                    aligned_since = now
                elif now-aligned_since >= ALIGN_DWELL_S:
                    enter('follow')

            if recording is not None:
                if state == 'finishing' or 'record-stop' in events:
                    recording.stop(now)
                elif 'record-start' in events:
                    recording.start()
                recording.tick(sequence, now)

            generated = clock()
            expiry = min(expiry, generated+COMMAND_TTL_S)
            submit_by_arm, limited, leashed = {}, [], []
            for arm in arms:
                if cancelled():
                    raise HardwareSafetyError('POSITION stream cancelled by operator')
                side = arm['side']
                shaper = shapers[side]
                q_ref = shaper.step(target[PARTS[side]] if state == 'follow' else None, measured[side], dt)
                reference[PARTS[side]] = q_ref
                measured_v[PARTS[side]], reference_v[PARTS[side]] = speed[side], shaper.v
                limited += _labels(side, shaper.limited)
                leashed += _labels(side, shaper.leashed)
                wire = sdk_positions(mapping, side, q_ref).tolist()
                submit_by_arm[side] = arm['gate'].submit(sequence, q_ref, .003, expiry,
                    lambda: arm['device'].motor_command(command_type.POSITION, wire))
                deadlines[side] = submit_by_arm[side]+SEND_RECEIPT_TIMEOUT_S
                wake = getattr(arm['device'], '_policy_wake', None)
                if wake:
                    wake()
            submitted = max(submit_by_arm.values())
            status = None
            if recording is not None:
                recording.command(sequence, generated=generated, submit_by_arm=submit_by_arm, due=due,
                                  reference=reference, leader=target, state=state,
                                  leashed=np.concatenate([shapers[side].leashed for side in sides]))
                status = recording.status(now)
            sequence += 1
            stats['frames'] = sequence
            stats['followed_frames'] += state == 'follow'
            stats['limited_frames'] += bool(limited)
            stats['leashed_frames'] += bool(leashed)
            report(dict(state=state, reason=reason or problem, elapsed_s=now-start, offsets_rad=offsets,
                        tolerance_rad=tolerance, tracking_error_rad=dict(tracking), limited=limited,
                        leashed=leashed, leader_age_s=monitor.age_s, time_s=now, limits=limits,
                        speed_rad_s=measured_v.copy(), reference_speed_rad_s=reference_v.copy(),
                        recording=status))
            if state == 'finishing' and all(shaper.stopped for shaper in shapers.values()) and (
                    now-finishing_since >= SETTLE_TIMEOUT_S
                    or all(np.max(abs(v)) <= MAX_START_VELOCITY_RAD_S for v in speed.values())):
                break
        wait_for_position_send(arms, sequence-1, deadlines, cancelled=cancelled, clock=clock, sleep=sleep)
        if ending:
            raise HardwareSafetyError(ending)
    except BaseException as error:
        failure = f'{type(error).__name__}: {error}'
        host_timing = isinstance(error, HostTimingFault)
    finally:
        stopped_at = clock()
        stop_errors = _brake_and_release(started, command_type, clock=clock, sleep=sleep)
        if recording is not None:
            recording.stop(stopped_at, fault=failure, host_timing=host_timing, stop_errors=stop_errors)
    return dict(completed=not failure and not stop_errors, failure=failure, host_timing=host_timing,
                stop_errors=stop_errors, mode='pilot' if pilot else 'follow', arms=sides,
                settings=asdict(settings), measured_speed_limit_rad_s=measured_speed, align_tolerance_deg=np.rad2deg(tolerance).tolist(),
                duration_s=None if start is None else stopped_at-start,
                transitions=transitions, **stats)


def shadow(arms, mapping, source, config, *, clock=time.monotonic, sleep=time.sleep):
    """Compare the source with the measured arms. Takes no ownership; sends nothing.

    ``observe_motion=True`` admits healthy moving feedback instead of applying
    the stationary start check. Optional feedback hooks get ``reference=None``:
    this observer has neither commanded nor witnessed a POSITION reference.
    """
    cancelled = getattr(config, 'cancelled', lambda: False)
    poll = getattr(config, 'poll', lambda: ())
    report = getattr(config, 'report', lambda status: None)
    max_seconds = getattr(config, 'max_seconds', None)
    observe_motion = bool(getattr(config, 'observe_motion', False))
    period = getattr(config, 'shadow_period_s', SHADOW_PERIOD_S)
    if not np.isfinite(period) or not PERIOD_S <= period <= 1.:
        raise ValueError('shadow_period_s must be within [0.01, 1] seconds')
    on_feedback = getattr(source, 'on_feedback', None)
    sides = [arm['side'] for arm in arms]
    tolerance = align_tolerance(config)
    monitor = TargetMonitor(source, sides, clock)
    index = monitor.index
    samples = aligned_samples = 0
    problems, robot = {}, {}
    worst = np.zeros(14)
    failure = None
    start = clock()
    while not cancelled() and 'finish' not in set(poll()):
        now = clock()
        if max_seconds is not None and now-start >= max_seconds:
            break
        measured = np.full(14, np.nan)
        problem = None
        frames = {}
        try:
            if observe_motion:
                states = {}
                for arm in arms:
                    row, q, v = read_arm(arm, mapping, now=clock)
                    states[arm['side']] = dict(row=row, q=q, qdot=v)
            else:
                states = check_start(arms, mapping, clock=clock)
            for side, state in states.items():
                measured[PARTS[side]] = state['q']
                robot[side] = dict(model_q_deg=np.rad2deg(state['q']).tolist(),
                                   calibrated=state['row']['calibrated'],
                                   session_holder=state['row']['session_holder'])
                if on_feedback is not None:
                    row = state['row']
                    v = state.get('qdot')
                    if v is None:
                        v = mapping.arm_state(side, row['pos'], row['vel'])[1]
                    frames[side] = dict(row=copy.deepcopy(row), q=state['q'].copy(), qdot=v.copy())
        except HardwareSafetyError as error:
            problem = str(error)
        if problem is None and on_feedback is not None:
            try:
                on_feedback(frames, now=clock(), reference=None, state='shadow')
            except Exception as error:
                failure = f'{type(error).__name__}: {error}'
                break
        target, leader_problem, source_failed = monitor.read()
        if source_failed:
            failure = f'Leader source failed: {leader_problem}'
            break
        problem = problem or leader_problem
        offsets = None if target is None else target-measured
        aligned = problem is None and bool(np.all(abs(offsets[index]) <= tolerance[index]))
        samples += 1
        aligned_samples += aligned
        if problem:
            problems[problem] = problems.get(problem, 0)+1
        elif offsets is not None:
            worst[index] = np.maximum(worst[index], abs(offsets[index]))
        report(dict(state='shadow', reason=problem or ('aligned' if aligned else 'not aligned'),
                    elapsed_s=now-start, offsets_rad=offsets, tolerance_rad=tolerance, tracking_error_rad={},
                    limited=[], leashed=[], leader_age_s=monitor.age_s))
        sleep(period)
    return dict(completed=failure is None, failure=failure, mode='read_only', arms=sides, samples=samples,
                aligned_samples=aligned_samples, problems=problems, robot=robot,
                max_offset_deg=np.rad2deg(worst[index]).tolist(), duration_s=clock()-start)


def run_stream_hardware(config, source):
    """Connect the selected arms and shadow (default) or follow ``source``."""
    config.timeout_s = 5.
    sides = list(config.arms)
    if config.pilot and sides != ['left']:
        raise HardwareSafetyError('Pilot is limited to left J7')
    sdk, command_type, robot_type = _load_vendor_sdk()
    mapping = RobotMapping.load(config.mapping)
    expected_mapping_sha256 = getattr(config, 'expected_mapping_sha256', None)
    if expected_mapping_sha256 is not None and mapping.sha256 != expected_mapping_sha256:
        raise HardwareSafetyError('Robot mapping changed since source initialization; '
                                  'restart using one reviewed mapping revision')
    if config.execute and not all((config.confirm_zero_checked, config.confirm_workspace_clear,
                                   config.confirm_estop_ready)):
        raise HardwareSafetyError('On-site motion confirmations are required')
    if config.execute and not config.pilot and not mapping.effective_review.get('mapping_checked'):
        raise HardwareSafetyError('Following with whole arms requires a locally verified joint mapping')
    config.recording = None
    if config.execute and getattr(config, 'record_dir', None):
        if config.pilot or sides != ['left', 'right']:
            raise HardwareSafetyError('Recording needs both arms')
        config.recording = TakeRecorder(config.record_dir, mapping, metadata=dict(
            shaper=asdict(getattr(config, 'settings', None) or ShaperSettings())))
    urls = {'left': config.left_url, 'right': config.right_url}
    on_frame = getattr(source, 'on_frame', None)
    with ExitStack() as stack:
        # Same process-wide policy as the POSITION replay; restored after api.close().
        stack.enter_context(python_scheduling(POSITION_SCHEDULING))
        arms = []
        for side in sides:
            if not urls[side]:
                raise HardwareSafetyError(f'{side}: supply the actual arm endpoint URL')
            gate = PositionGate(side)
            guarded_api = gated_api_type(immediate_api_type(sdk), gate)

            class ArmOnlyApi(guarded_api):
                async def _device_periodic_runner(self, device_id):
                    device = self._device_id_map.get(device_id)
                    if config.execute and getattr(device, 'robot_type', None) == robot_type:
                        return await super()._device_periodic_runner(device_id)
            api = ArmOnlyApi(ws_url=urls[side], control_hz=250, enable_kcp=False, local_port=0)
            stack.callback(api.close)
            device = _wait_for_x7(api, robot_type, config.timeout_s, clock=time.monotonic, sleep=time.sleep)
            names, low, high = _device_identity(device)
            if list(names) != mapping.data['arms'][side]['sdk_joint_names']:
                raise HardwareSafetyError(f'{side}: SDK joint order disagrees with the supplied mapping')
            tap = TelemetryTap(side, device)
            until = time.monotonic()+2
            while tap.value is None and time.monotonic() < until:
                time.sleep(.004)

            def decode(raw, device=device, side=side):
                pulse = device.get_motor_pulse_per_rotations()
                sdk_q = device.convert_positions_to_rad(raw, pulse)
                return mapping.arm_state(side, sdk_q, np.zeros(7))[0]
            gate.decode = decode
            # Every accepted frame, on the SDK receive thread, goes to the source and to the take
            # recorder (which drops it unless a take is open). The tap has one hook: when the
            # recorder's replaced the source's, a force-feedback session started from the panel
            # gave its estimator only the control loop's frames, and it never became ready.
            listeners = tuple(listener for listener in (
                on_frame, None if config.recording is None else config.recording.push) if listener is not None)
            if listeners:
                def on_update(side=side, tap=tap):
                    frame = tap.value
                    for listener in listeners:
                        listener(side, frame)
                tap.on_update = on_update
            if config.execute:
                install_position_validator(device)
            arms.append(dict(side=side, device=device, gate=gate, tap=tap,
                             low=low+POSITION_MARGIN_RAD, high=high-POSITION_MARGIN_RAD))
        result = (stream(arms, mapping, source, config, command_type) if config.execute
                  else shadow(arms, mapping, source, config))
        result['mapping_sha256'] = mapping.sha256
        if config.recording is not None:
            result['takes'] = config.recording.close()
        return result
