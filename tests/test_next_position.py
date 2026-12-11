import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hexfellow_deploy.next.events import EpisodeLog, export_episode
from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.robotics.hardware.next_position import (
    HostTimingFault, PositionGate, ReplayLimits, check_plan, execute, install_position_validator, position_targets,
    sdk_positions,
)
from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping


ROOT = Path(__file__).resolve().parents[1]


def mapping():
    return RobotMapping.load(ROOT/'robot_resources/config/hardware/hexfellow_gp80_highspeed_both_j6.json')


def test_sdk_mapping_round_trip_and_nominal_offset():
    m = mapping()
    q = np.arange(7)*.2
    for side in ('left', 'right'):
        wire = sdk_positions(m, side, q)
        recovered, _ = m.arm_state(side, wire, np.zeros(7))
        np.testing.assert_allclose(recovered, q, atol=1e-15)
    assert sdk_positions(m, 'left', q)[0] == pytest.approx(-np.pi/2)


def packet(kind, value):
    pb = pytest.importorskip('hex_device.generated.public_api_down_pb2')
    p = pb.APIDown()
    targets = p.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets
    for _ in range(7):
        setattr(targets.targets.add(), kind, value)
    return p


def test_position_wire_gate_blocks_calibration_and_replaces_expired_position():
    now = [1.]
    gate = PositionGate('left', clock=lambda: now[0])
    gate.decode = lambda counts: counts/1e3
    raw = packet('position', 200)
    assert gate.filter(raw) is None
    gate.transition('active')
    gate.authorize(3, np.full(7, .2), .003, 1.02)
    assert gate.filter(raw) == raw
    assert gate.sent_sequence == 3
    now[0] = 1.03
    filtered = gate.filter(raw)
    assert position_targets(filtered) is None
    assert filtered.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets.targets[0].brake
    assert 'expired' in gate.fault
    # A missed lease is the host running late, not a failed check of the robot.
    with pytest.raises(HostTimingFault, match='expired'):
        gate.check()
    other = PositionGate('right')
    other.transition('initializing')
    pb = pytest.importorskip('hex_device.generated.public_api_down_pb2')
    calibration = pb.APIDown()
    calibration.arm_command.arm_exclusive_command.calibrate = True
    assert other.filter(calibration) is None
    assert other.fault.endswith('/calibrate')
    with pytest.raises(RuntimeError) as blocked:
        other.check()
    assert not isinstance(blocked.value, HostTimingFault)


def test_sdk_position_history_isolated_by_arm():
    manager_module = pytest.importorskip('hex_device.arm_config')
    source = manager_module.ArmConfigManager()
    assert source.get_joint_limits(29) is not None

    def sdk(q):
        return SimpleNamespace(get_arm_series=lambda: 29, get_joint_limits=lambda: source.get_joint_limits(29),
                               cache_positions=np.full(7, q))

    left, right = sdk(.1), sdk(.3)
    install_position_validator(left)
    install_position_validator(right)
    np.testing.assert_allclose(left.validate_joint_positions([.1]*7), .1)
    np.testing.assert_allclose(right.validate_joint_positions([.3]*7), .3)
    np.testing.assert_allclose(left.validate_joint_positions([.1]*7), .1)


@pytest.mark.parametrize('right_submit', [.0002, .003])
def test_position_export_uses_wire_reference_and_omits_mit_fields(tmp_path, right_submit):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware',
                     metadata={'controller_mode': 'native_position'})
    log.event('command', command_id=1, t_generated=.0, t_submit=.0,
              t_submit_by_arm={'left': .0001, 'right': right_submit}, planned_time_s=0.,
              q_target_available=True, q_target=[.2]*14, q_ref=[.2]*14)
    # The SDK position validator sent a smaller reference during the slew.
    log.applied(1, .001, arm='left', confirmed=False, wire_q_ref=[.1]*7)
    log.applied(1, .002, arm='right', confirmed=False, wire_q_ref=[.12]*7)
    log.applied(1, .015, arm='left', confirmed=False, wire_q_ref=[.15]*7)
    for t in [.01, .02]:
        for side in ('left', 'right'):
            log.feedback(arm=side, sample_time=t, receive_time=t, q=[0.]*7,
                         qdot=[0.]*7, tau_motor=[.7]*7)
    log.close()
    quality = export_episode(tmp_path/'raw', tmp_path/'data', min_samples=1)
    if right_submit > .002:
        assert quality['invalid_rows'] == 2
        assert quality['episodes'] == []
        return
    assert quality['invalid_rows'] == 0
    with np.load(tmp_path/'data/episode_0000.npz') as d:
        np.testing.assert_allclose(d['q_cmd'][:, 0], [.1, .15])
        np.testing.assert_allclose(d['q_cmd'][:, -1], [.12, .12])
        np.testing.assert_allclose(d['tau_motor'], .7)
        assert not d['application_confirmed_left'].any()
        np.testing.assert_allclose(d['command_submit_time_left'], .0001)
        np.testing.assert_allclose(d['command_submit_time_right'], .0002)
        assert not set(d.files) & {'kp', 'kd', 'tau_ff', 'qdot_ref'}


def fake_arm(side='left', calibrated=False, now=time.monotonic):
    def row():
        return dict(received=now(), pos=np.zeros(7), vel=np.zeros(7), motor_states=['normal']*7,
                    effort_sdk_nm=[0.]*7, joint_names=[f'joint_{j}' for j in range(1,8)],
                    session_holder=0, calibrated=calibrated)
    device = SimpleNamespace(get_parking_stop_detail=lambda: False)
    return dict(side=side, tap=SimpleNamespace(read=row), device=device, gate=PositionGate(side, now),
                low=np.full(7, -2.), high=np.full(7, 2.))


def test_live_pilot_with_unconfirmed_calibration_does_not_acquire(tmp_path):
    arm = fake_arm()
    def unsafe():
        pytest.fail('Device ownership requested before calibration')
    arm['device'].start = unsafe
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    try:
        result = execute([arm], mapping(), np.array([0., .01]), np.zeros((2,14)),
                         log, SimpleNamespace(pilot=True), None)
    finally:
        log.close()
    assert not result['completed']
    assert 'calibrated API status' in result['failure']
    assert not result['recorded_until_fault']


def test_pilot_rejects_another_joint():
    q = np.zeros((2,14))
    q[1, 0] = .001
    with pytest.raises(RuntimeError, match='relative left J7'):
        check_plan([fake_arm()], mapping(), q, True)


@pytest.mark.parametrize('speed,accepted', [(.65, True), (.69, True), (.72, False)])
def test_plan_speed_envelope(speed, accepted):
    q = np.zeros((2, 14))
    q[1, 4] = speed/100
    arms = [fake_arm('left'), fake_arm('right')]
    if accepted:
        check_plan(arms, mapping(), q, False)
    else:
        with pytest.raises(RuntimeError, match='0.70 rad/s'):
            check_plan(arms, mapping(), q, False)


@pytest.mark.parametrize('speed,accepted', [(.95, True), (1.05, False)])
def test_raised_plan_speed_envelope(speed, accepted):
    q = np.zeros((2, 14))
    q[1, 4] = speed/100
    arms = [fake_arm('left'), fake_arm('right')]
    if accepted:
        check_plan(arms, mapping(), q, False, plan_speed=ReplayLimits(plan_speed_rad_s=1.).plan_speed_rad_s)
    else:
        with pytest.raises(RuntimeError, match='1.00 rad/s'):
            check_plan(arms, mapping(), q, False, plan_speed=1.)


def test_replay_limits_default_and_ceilings():
    default = ReplayLimits()
    assert default.plan_speed_rad_s == .70 and default.tracking_error_rad == (.05,)*7 and not default.raised
    raised = ReplayLimits(1., (.085, .085, .07, .07, .05, .05, .05))
    assert raised.raised and raised.as_dict()['tracking_error_rad'] == [.085, .085, .07, .07, .05, .05, .05]
    assert ReplayLimits(tracking_error_rad=(.04,)*7).raised is False  # lowering is not raising
    for bad in (dict(plan_speed_rad_s=1.01), dict(plan_speed_rad_s=float('nan')),
                dict(tracking_error_rad=(.091, .05, .05, .05, .05, .05, .05)),
                dict(tracking_error_rad=(.05, .05, .076, .05, .05, .05, .05)),
                dict(tracking_error_rad=(.05, .05, .05, .05, .051, .05, .05)),  # the wrist cannot be raised
                dict(tracking_error_rad=(.05,)*6), dict(tracking_error_rad=(.005,)*7)):
        with pytest.raises(ValueError):
            ReplayLimits(**bad)


def test_pilot_refuses_raised_limits(monkeypatch, tmp_path):
    from hexfellow_deploy.robotics.hardware import next_position
    monkeypatch.setattr(next_position, '_load_vendor_sdk', lambda: (None, None, None))
    config = SimpleNamespace(mapping=ROOT/'robot_resources/config/hardware/hexfellow_gp80_highspeed_both_j6.json',
                             pilot=True, execute=False, probe=True, replay_limits=ReplayLimits(plan_speed_rad_s=.9))
    with pytest.raises(RuntimeError, match='default replay limits'):
        next_position.run_hardware(config, np.arange(2)*.01, np.zeros((2, 14)), {})


@pytest.mark.parametrize('wake_delay,receipt_delay,record_from_index,feedback_delay,fault', [
    (0., 0., 0, 0., None), (0., .013, 0, 0., None), (0., .021, 0, 0., None), (0., .101, 0, 0., None),
    (0., 0., 2, 0., None), (.019, 0., 0, 0., None), (.040, 0., 0, 0., None), (.160, 0., 0, 0., None),
    (0., 0., 0, .019, None), (0., 0., 0, .045, None),
    (0., 0., 0, 0., 'session'), (0., 0., 0, 0., 'tracking'), (0., 0., 0, 0., 'effort'),
    (0., 0., 0, 0., 'cancel'), (0., 0., 0, 0., 'final_receipt'),
    (0., 0., 0, 0., 'speed'), (0., 0., 0, 0., 'fast_plan'), (0., 0., 0, 0., 'fast_plan_speed'),
    (0., 0., 0, 0., 'raised_tracking'), (0., 0., 0, 0., 'raised_tracking_wrist'), (0., 0., 0, 0., 'default_tracking_j1'),
])
def test_replay_dispatches_position_and_brakes_in_mocked_full_session(monkeypatch, tmp_path, receipt_delay,
                                                                     record_from_index, wake_delay, feedback_delay, fault):
    from hexfellow_deploy.next.events import read_events
    from hexfellow_deploy.robotics.hardware import next_position
    m = mapping()
    now = [1.]
    commands = []
    scheduled = []
    wake_injected = False
    def clock():
        return now[0]
    def sleep(seconds):
        nonlocal wake_injected
        now[0] += seconds
        if len(commands) == 2 and not wake_injected:
            now[0] += wake_delay
            wake_injected = True
        while scheduled and scheduled[0][0] <= clock():
            _, send_receipt = scheduled.pop(0)
            send_receipt()

    arms = []
    for side in ('left', 'right'):
        gate = PositionGate(side, clock)
        gate.decode = lambda raw, side=side: m.arm_state(side, raw/1e6, np.zeros(7))[0]
        state = dict(owned=False)
        def read(side=side, state=state):
            if side == 'left' and 2 <= len(commands) < 10:
                now[0] += feedback_delay
            row = dict(received=clock(), timestamp={'s': 0, 'ns': 0}, pos=sdk_positions(m, side, np.zeros(7)), vel=np.zeros(7),
                        motor_states=['normal']*7, effort_sdk_nm=[.1]*7, joint_names=[f'joint_{j}' for j in range(1,8)],
                        session_holder=int(state['owned']), mine=1, calibrated=True, initialized=state['owned'])
            if len(commands) >= 4:
                if fault == 'session':
                    row['session_holder'] = 2
                elif fault == 'tracking':
                    row['pos'] = sdk_positions(m, side, np.full(7, .1))
                elif fault in ('raised_tracking', 'default_tracking_j1'):
                    row['pos'] = sdk_positions(m, side, np.r_[.07, -.08, .06, -.06, .04, 0., 0.])
                elif fault == 'raised_tracking_wrist':
                    row['pos'] = sdk_positions(m, side, np.r_[0., 0., 0., 0., .06, 0., 0.])
                elif fault == 'effort':
                    row['effort_sdk_nm'] = None
                elif fault in ('speed', 'fast_plan'):
                    row['vel'] = np.full(7, .7)
                elif fault == 'fast_plan_speed':
                    row['vel'] = np.full(7, .9)
            return row
        def send(mode, values, side=side, gate=gate):
            commands.append((side, mode))
            if mode == 'POSITION':
                p = packet('position', 0)
                motors = p.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets.targets
                for target, value in zip(motors, values, strict=True):
                    target.position = round(value*1e6)
                allowed = gate.filter(p)
                assert position_targets(allowed) is not None
                sequence, sent_at = gate.sent_sequence, clock()
                if fault == 'final_receipt' and sequence == 4 and side == 'right':
                    return
                delay = receipt_delay if side == 'left' and sequence == 0 else 0.
                if delay:
                    scheduled.append((sent_at+delay, lambda: gate.record_dispatch(
                        allowed, sent_at, sent_at+delay, sequence=sequence)))
                else:
                    gate.record_dispatch(allowed, sent_at, sent_at, sequence=sequence)
        device = SimpleNamespace(start=lambda state=state: state.update(owned=True),
                                 stop=lambda state=state: state.update(owned=False),
                                 get_session_holder=lambda state=state: int(state['owned']),
                                 get_parking_stop_detail=lambda: False, motor_command=send)
        arms.append(dict(side=side, device=device, gate=gate, tap=SimpleNamespace(read=read),
                         low=np.full(7,-2.), high=np.full(7,2.)))
    monkeypatch.setattr(next_position, '_wait_for_control_session', lambda *args, **kwargs: None)
    target = np.zeros((5, 14))
    target[:, 6] = np.arange(5)*(.0065 if fault in ('fast_plan', 'fast_plan_speed') else .001)
    raw = tmp_path/'raw'
    log = EpisodeLog(raw, JOINTS[1:], backend='hardware', metadata={'controller_mode':'native_position'})
    raised = ReplayLimits(1., (.085, .085, .07, .07, .05, .05, .05))
    result = execute(arms, m, np.arange(5)*.01, target, log,
                     SimpleNamespace(pilot=False, cancelled=lambda: fault == 'cancel' and len(commands) >= 4,
                                     replay_limits=raised if fault and fault.startswith('raised') else None),
                     SimpleNamespace(POSITION='POSITION', BRAKE='BRAKE'), clock=clock, sleep=sleep,
                     record_from_index=record_from_index)
    log.close()
    if fault == 'fast_plan':
        # 0.65 rad/s planned: 0.7 measured is inside 1.2 times the plan.
        assert result['completed'], result
        assert result['limits'] == ReplayLimits().as_dict()
        return
    if fault == 'raised_tracking':
        # Errors of 0.04-0.08 rad on J1-J5 stay inside the raised per-joint limits.
        assert result['completed'], result
        assert result['limits']['raised'] and result['limits']['tracking_error_rad'][0] == .085
        return
    if fault:
        assert not result['completed']
        reason = {'session': 'lost readiness', 'tracking': 'tracking error', 'effort': 'measured effort',
                  'speed': 'speed outside', 'fast_plan_speed': 'speed outside',
                  'raised_tracking_wrist': 'tracking error on J5 (0.060 rad, limit 0.050)',
                  'default_tracking_j1': 'tracking error on J1 (0.070 rad, limit 0.050)',
                  'cancel': 'cancelled', 'final_receipt': 'right: POSITION frame 4 had no SDK send receipt'}[fault]
        assert reason in result['failure']
        # Only a missed host deadline leaves the earlier frames reviewable.
        assert result['recorded_until_fault'] == (fault == 'final_receipt')
        assert [row['host_timing'] for row in read_events(raw) if row['kind'] == 'fault'] == [fault == 'final_receipt']
        assert commands[-2:] == [('left','BRAKE'),('right','BRAKE')]
        assert all(arm['device'].get_session_holder() == 0 for arm in arms)
        assert any(row['kind'] == 'fault' for row in read_events(raw))
        return
    # A host stall of tens of milliseconds only holds the last target; 150 ms still brakes.
    if wake_delay >= .150:
        assert not result['completed']
        assert 'expired' in result['failure']
        assert result['recorded_until_fault']
        assert commands == [('left','POSITION'),('right','POSITION'),('left','BRAKE'),('right','BRAKE')]
        return
    if receipt_delay > .100:
        assert not result['completed']
        assert 'left: POSITION frame 0 had no SDK send receipt' in result['failure']
        assert result['recorded_until_fault']
        assert commands == [('left','POSITION'),('right','POSITION'),('left','BRAKE'),('right','BRAKE')]
        return
    assert result['completed'], result
    assert not result['recorded_until_fault']
    assert commands.count(('left','POSITION')) == commands.count(('right','POSITION')) == 5
    assert commands[-2:] == [('left','BRAKE'),('right','BRAKE')]
    events = list(read_events(raw))
    assert [r['command_id'] for r in events if r['kind'] == 'command'] == list(range(record_from_index, 5))
    assert sum(r['kind'] == 'sdk_accepted' for r in events) == 2*(5-record_from_index)
    assert sum(r['kind'] == 'feedback' for r in events) == 2*(6-record_from_index)
    submit = [r['t_submit'] for r in events if r['kind'] == 'command']
    assert min(np.diff(submit)) >= .01-1e-8
    for side in ('left', 'right'):
        receipts = [r['time_s'] for r in events if r['kind'] == 'sdk_accepted' and r['arm'] == side]
        observed = [r['time_s'] for r in events if r['kind'] == 'feedback' and r['arm'] == side]
        assert observed[-1] > receipts[-1]
        assert min(np.diff(receipts)) >= .008-1e-8
    assert result['execution']['submitted_frames'] == result['execution']['planned_frames'] == 5
    if feedback_delay:
        assert result['timing']['max_lateness_ms'] > 25
        assert result['execution']['recorded_duration_s'] > .1
        assert result['timing']['max_receipt_wait_ms'] == 0
    exported = export_episode(raw, tmp_path/'out', min_samples=1)
    assert exported['episodes']
    command_by_id = {r['command_id']: r for r in events if r['kind'] == 'command'}
    end = 0.
    for segment in exported['episodes']:
        with np.load(tmp_path/'out'/segment['path']) as data:
            end = max(end, data['time_s'][-1])
            for side in ('left', 'right'):
                assert np.all(data['command_accept_time_'+side] <= data['feedback_time_'+side]+1e-10)
                assert np.all(data['feedback_time_'+side] <= data['time_s']+1e-10)
                np.testing.assert_allclose(data['command_submit_time_'+side], [
                    command_by_id[cid]['t_submit_by_arm'][side] for cid in data['command_id_'+side]])
    if feedback_delay:
        # Export stays on the actual clock; it is not squeezed back to 40 ms.
        assert end > submit[0]+.1


def test_expired_authorization_cannot_be_renewed_by_late_control_tick():
    now = [1.]
    gate = PositionGate('left', lambda: now[0])
    gate.transition('active')
    gate.authorize(0, np.zeros(7), .003, 1.04)
    now[0] = 1.041
    with pytest.raises(RuntimeError, match='expired'):
        gate.authorize(1, np.zeros(7), .003, 1.08)
    assert gate.frame[0] == 0
    assert gate.fault is not None


def test_sdk_resend_cannot_receive_new_id_before_submission():
    import threading
    gate = PositionGate('left', lambda: 1.)
    gate.decode = lambda raw: raw/1e3
    gate.log = SimpleNamespace(applied=lambda *args, **kwargs: None)
    gate.transition('active')
    trying, filtered = threading.Event(), threading.Event()
    cached = [packet('position', 100)]
    def sender():
        trying.set()
        with gate.lock:
            allowed = gate.filter(cached[0])
        filtered.set()
        gate.record_dispatch(allowed, 1.001, 1.002, sequence=gate.sent_sequence)
    thread = threading.Thread(target=sender)
    def submit():
        thread.start()
        assert trying.wait(2)
        # An SDK resend must not acknowledge the new authorization while the
        # caller has not yet published the new cached target.
        assert not filtered.wait(.01)
        cached[0] = packet('position', 200)
    assert gate.submit(1, np.full(7, .2), .003, 1.04, submit) == 1.
    thread.join(2)
    assert not thread.is_alive()
    assert gate.check()[0] == 1
    assert gate.receipt_time == 1.002


@pytest.mark.parametrize('fault,reason', [
    ('received', 'stale'), ('motor_states', 'motor health'), ('stop', 'emergency stop'),
    ('pos', 'position outside'), ('vel', 'speed outside'),
])
def test_elastic_execution_retains_feedback_hardware_limits(fault, reason):
    from hexfellow_deploy.robotics.hardware.next_position import read_arm
    arm = fake_arm(now=lambda: 1.)
    row = arm['tap'].read()
    if fault == 'received':
        row[fault] = .885  # 115 ms old; a tick refuses feedback older than 112 ms
    elif fault == 'motor_states':
        row[fault] = ['error']*7
    elif fault == 'stop':
        arm['device'].get_parking_stop_detail = lambda: True
    else:
        row[fault] = np.full(7, 3.)
    arm['tap'].read = lambda: row
    with pytest.raises(RuntimeError, match=reason):
        read_arm(arm, mapping(), now=lambda: 1.)


def test_tick_wait_bounds_coalescing_without_early_or_burst_commands():
    from hexfellow_deploy.robotics.hardware.next_position import wait_for_position_tick
    now = [0.]
    sleeps = []
    def sleep(seconds):
        sleeps.append(seconds)
        # Reproduce the observed macOS timer slack: an 8 ms sleep takes 12 ms.
        now[0] += seconds*1.5
    sent = []
    for index in range(6501):
        due = index*.01
        earliest = max(due, sent[-1]+.008) if sent else due
        wait_for_position_tick(earliest, cancelled=lambda: False, clock=lambda: now[0], sleep=sleep)
        assert now[0] >= earliest
        assert now[0]-due <= .0005+1e-10
        sent.append(now[0])
    assert min(np.diff(sent)) >= .008
    assert min(sleeps) > 0
    assert max(sleeps) <= .001


def test_tick_wait_checks_cancellation_between_sleeps():
    from hexfellow_deploy.robotics.hardware.next_position import wait_for_position_tick
    now = [0.]
    def sleep(seconds):
        now[0] += seconds
    with pytest.raises(RuntimeError, match='cancelled by operator'):
        wait_for_position_tick(.01, cancelled=lambda: now[0] >= .001,
                               clock=lambda: now[0], sleep=sleep)
    assert now[0] == .001


@pytest.mark.parametrize('failure', [None, 'connect', 'execute', 'logger', 'late', 'late setup', 'unsafe'])
def test_position_runtime_policy_covers_sdk_lifetime_and_restores(monkeypatch, tmp_path, failure):
    """The standalone web route must enter the policy before any SDK thread exists."""
    import gc
    import sys
    from hexfellow_deploy.robotics.hardware import next_position as module

    before = (gc.isenabled(), sys.getswitchinterval())
    closed = []

    def assert_policy():
        assert not gc.isenabled()
        assert sys.getswitchinterval() == pytest.approx(.0002)

    class API:
        def __init__(self, **kwargs):
            assert_policy()
            if failure == 'connect' and kwargs['ws_url'] == 'right':
                raise RuntimeError('connect failed')
            self.url = kwargs['ws_url']

        def close(self):
            assert_policy()
            closed.append(self.url)

    m = mapping()
    # All devices are local fakes; no live connection or motion is possible.
    monkeypatch.setattr(module, '_load_vendor_sdk', lambda: (API, None, None))
    monkeypatch.setattr(module.RobotMapping, 'load', lambda _: m)
    monkeypatch.setattr(module, 'gated_api_type', lambda base, gate: base)
    monkeypatch.setattr(module, 'immediate_api_type', lambda base: base)
    monkeypatch.setattr(module, '_wait_for_x7', lambda api, *a, **kw: api)
    monkeypatch.setattr(module, '_device_identity', lambda api: (
        m.data['arms'][api.url]['sdk_joint_names'], np.full(7, -3.), np.full(7, 3.)))
    monkeypatch.setattr(module, 'TelemetryTap', lambda *a: SimpleNamespace(value={}))
    monkeypatch.setattr(module, 'install_position_validator', lambda device: assert_policy())
    monkeypatch.setattr(module, 'check_plan', lambda *a: (None, {}))

    def execute(*args, **kwargs):
        assert_policy()
        if failure == 'execute':
            raise RuntimeError('execute failed')
        if failure in ('late', 'late setup', 'unsafe'):
            return dict(completed=False, failure=failure, recorded_until_fault=failure != 'unsafe')
        return dict(completed=True)

    monkeypatch.setattr(module, 'execute', execute)
    real_log = module.EpisodeLog

    class Log(real_log):
        def close(self):
            assert_policy()
            super().close()
            if failure == 'logger':
                raise RuntimeError('logger failed')

    monkeypatch.setattr(module, 'EpisodeLog', Log)
    config = SimpleNamespace(output=tmp_path, mapping='unused', pilot=False, probe=False,
        execute=True, confirm_zero_checked=True, confirm_workspace_clear=True, confirm_estop_ready=True,
        left_url='left', right_url='right')
    # Use an explicit reviewed mock rather than the machine's live mapping.
    monkeypatch.setattr(type(m), 'effective_review', property(lambda self: {'mapping_checked': True}))
    stopped = failure in ('late', 'late setup', 'unsafe')
    if stopped:
        # Frames before a host timing fault are admitted for review, except in setup motions.
        result = module.run_hardware(config, None, None, {'setup_only': failure == 'late setup'})
        assert not result['completed'] and result['recorded_until_fault'] == (failure == 'late')
    elif failure:
        with pytest.raises(RuntimeError, match=f'{failure} failed'):
            module.run_hardware(config, None, None, {})
    else:
        assert module.run_hardware(config, None, None, {})['completed']
    assert closed == (['left'] if failure == 'connect' else ['right', 'left'])
    assert (gc.isenabled(), sys.getswitchinterval()) == before
    if failure != 'connect':
        import json
        meta = json.loads((tmp_path/'next_raw/metadata.json').read_text())
        if failure in (None, 'late', 'late setup', 'unsafe'):
            assert meta['training_eligible'] == (failure in (None, 'late'))
            assert meta['recorded_until_fault'] == (failure == 'late')
        assert meta['python_scheduling']['cyclic_gc'] is False
        assert meta['python_scheduling']['gil_switch_s'] == pytest.approx(.0002)


def test_inflight_resend_cannot_acknowledge_next_position_reference(tmp_path):
    now = [1.]
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    gate = PositionGate('left', clock=lambda: now[0])
    gate.log = log
    gate.decode = lambda raw: raw/1e3
    gate.transition('active')
    gate.authorize(12, np.full(7, .2), .003, 1.03)
    first = packet('position', 200)
    assert gate.filter(first) == first
    gate.record_dispatch(first, 1., 1.001, sequence=12)
    assert gate.check()[0] == 12
    resend = packet('position', 201)
    assert gate.filter(resend) == resend
    gate.authorize(13, np.full(7, .22), .003, 1.04)
    gate.record_dispatch(resend, 1.009, 1.011, sequence=12)
    receipt, following_target = gate.check()
    assert receipt is None
    np.testing.assert_allclose(following_target, .201)
    next_packet = packet('position', 220)
    assert gate.filter(next_packet) == next_packet
    gate.record_dispatch(next_packet, 1.013, 1.014, sequence=13)
    assert gate.check()[0] == 13
    log.close()
    from hexfellow_deploy.next.events import read_events
    assert [row['command_id'] for row in read_events(tmp_path/'raw')] == [12, 12, 13]


def test_wire_receipt_does_not_hold_gate_lock_during_logging():
    import threading
    entered, release, checked = threading.Event(), threading.Event(), threading.Event()
    gate = PositionGate('left', clock=lambda: 1.)
    gate.decode = lambda raw: raw/1e3
    def applied(*args, **kwargs):
        entered.set()
        assert release.wait(5)
    gate.log = SimpleNamespace(applied=applied)
    gate.transition('active')
    gate.authorize(1, np.full(7, .2), .003, 1.04)
    p = packet('position', 200)
    gate.filter(p)
    sender = threading.Thread(target=lambda: gate.record_dispatch(p, 1., 1.001, sequence=1))
    observed = []
    def check():
        observed.append(gate.check()[0])
        checked.set()
    sender.start()
    reader = threading.Thread(target=check)
    try:
        assert entered.wait(5)
        reader.start()
        assert checked.wait(1), 'Gate lock was held while evidence logging blocked'
        assert observed == [1]
    finally:
        release.set()
        sender.join(5)
        if reader.ident is not None:
            reader.join(5)


def test_wire_evidence_failure_still_latches_a_fault():
    gate = PositionGate('left', clock=lambda: 1.)
    gate.decode = lambda raw: raw/1e3
    def fail(*args, **kwargs):
        raise RuntimeError('writer unavailable')
    gate.log = SimpleNamespace(applied=fail)
    gate.transition('active')
    gate.authorize(1, np.full(7, .2), .003, 1.04)
    p = packet('position', 200)
    gate.filter(p)
    with pytest.raises(RuntimeError, match='writer unavailable'):
        gate.record_dispatch(p, 1., 1.001, sequence=1)
    with pytest.raises(RuntimeError, match='POSITION evidence failed'):
        gate.check()


def recorder_frame(m, k, effort=True):
    return dict(received=1.+k*.004, timestamp={'s': 7, 'ns': k*4_000_000},
                pos=sdk_positions(m, 'left', np.full(7, k*.001)), vel=np.zeros(7),
                effort_sdk_nm=[.1]*7 if effort else None)


def test_feedback_recorder_keeps_every_frame_independently_of_control_ticks(tmp_path):
    from hexfellow_deploy.next.events import read_events
    from hexfellow_deploy.robotics.hardware.next_position import FeedbackRecorder
    m = mapping()
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    recorder = FeedbackRecorder(m, log)
    recorder.push('left', recorder_frame(m, 0))  # setup motion, before the episode
    recorder.start()
    frames = [recorder_frame(m, k, effort=k != 3) for k in range(1, 6)]
    for row in frames:
        recorder.push('left', row)  # SDK receive thread, several per control tick
    recorder.push('left', dict(frames[-1]))  # the control tick reads the same latest frame
    recorder.push('left', frames[1])
    recorder.check()
    assert recorder.close() is None
    recorder.push('left', recorder_frame(m, 9))  # after the stop
    log.close()
    rows = [r for r in read_events(tmp_path/'raw') if r['kind'] == 'feedback']
    assert [r['t_device']['ns'] for r in rows] == [k*4_000_000 for k in range(1, 6)]
    np.testing.assert_allclose([r['q'][0] for r in rows], np.arange(1, 6)*.001, atol=1e-12)
    # A frame without effort remains evidence; it never becomes a torque label.
    assert rows[2]['tau_motor'] is None and rows[2]['raw_effort'] is None
    assert all(r['tau_motor'] is not None for r in rows[:2]+rows[3:])


@pytest.mark.parametrize('failure', ['overflow', 'writer'])
def test_feedback_recorder_failure_reaches_the_control_loop(tmp_path, failure):
    from hexfellow_deploy.robotics.hardware.next_position import FeedbackRecorder
    from hexfellow_deploy.robotics.hardware.x7 import HardwareSafetyError
    m = mapping()
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    recorder = FeedbackRecorder(m, log, capacity=2 if failure == 'overflow' else 8, period_s=60.)
    recorder.start()
    if failure == 'writer':
        log.close()
    for k in range(3):
        recorder.push('left', recorder_frame(m, k))
    if failure == 'writer':
        recorder.flush()
    with pytest.raises(HardwareSafetyError, match='overflow' if failure == 'overflow' else 'closed'):
        recorder.check()
    assert recorder.close()
    if failure == 'overflow':
        log.close()


def test_connect_arm_opens_a_new_session_when_no_data_arrives(monkeypatch):
    """Only the connection is repeated; every failed session is closed first, and other errors are not retried."""
    from hexfellow_deploy.robotics.hardware import next_position as module

    opened, closed, waits, messages = [], [], [], []

    class API:
        def __init__(self):
            self.index = len(opened)
            opened.append(self)

        def close(self):
            closed.append(self.index)

    def wait_for(outcomes):
        def wait(api, robot_type, timeout_s, **_):
            outcome = outcomes[api.index]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        return wait

    def connect(outcomes, **options):
        opened.clear(); closed.clear(); waits.clear(); messages.clear()
        monkeypatch.setattr(module, '_wait_for_x7', wait_for(outcomes))
        return module.connect_arm('left', API, 7, 5., sleep=waits.append,
                                  report=lambda text, **_: messages.append(text), **options)

    api, device, attempts = connect(['device'])
    assert (api.index, device, attempts, closed, waits, messages) == (0, 'device', 1, [], [], [])

    api, device, attempts = connect([TimeoutError('timed out waiting for an Archer X7 H1'),
                                     ConnectionError('vendor API exited'), 'device'])
    assert (api.index, device, attempts) == (2, 'device', 3)
    assert closed == [0, 1] and waits == [module.CONNECT_RETRY_WAIT_S]*2
    assert messages == ['left arm: timed out waiting for an Archer X7 H1; connecting again (2 of 3)',
                        'left arm: vendor API exited; connecting again (3 of 3)']

    with pytest.raises(TimeoutError, match=r'left arm: no data \(3 connection attempts\)'):
        connect([TimeoutError('no data')]*4)
    assert len(opened) == 3 and closed == [0, 1, 2] and len(waits) == 2

    # Anything else, an identity or safety error for example, stops at once.
    with pytest.raises(module.HardwareSafetyError, match='wrong arm'):
        connect([module.HardwareSafetyError('wrong arm'), 'device'])
    assert len(opened) == 1 and closed == [0] and not waits
