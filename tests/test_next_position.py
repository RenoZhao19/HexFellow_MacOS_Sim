import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hexfellow_deploy.next.events import EpisodeLog, export_episode
from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.robotics.hardware.next_position import (
    PositionGate, check_plan, execute, install_position_validator, position_targets, sdk_positions,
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
    other = PositionGate('right')
    other.transition('initializing')
    pb = pytest.importorskip('hex_device.generated.public_api_down_pb2')
    calibration = pb.APIDown()
    calibration.arm_command.arm_exclusive_command.calibrate = True
    assert other.filter(calibration) is None
    assert other.fault.endswith('/calibrate')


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


def test_position_export_uses_wire_reference_and_omits_mit_fields(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware',
                     metadata={'controller_mode': 'native_position'})
    log.event('command', command_id=1, t_generated=.0, t_submit=.0,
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
    assert export_episode(tmp_path/'raw', tmp_path/'data', min_samples=1)['invalid_rows'] == 0
    with np.load(tmp_path/'data/episode_0000.npz') as d:
        np.testing.assert_allclose(d['q_cmd'][:, 0], [.1, .15])
        np.testing.assert_allclose(d['q_cmd'][:, -1], [.12, .12])
        np.testing.assert_allclose(d['tau_motor'], .7)
        assert not d['application_confirmed_left'].any()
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


def test_pilot_rejects_another_joint():
    q = np.zeros((2,14))
    q[1, 0] = .001
    with pytest.raises(RuntimeError, match='relative left J7'):
        check_plan([fake_arm()], mapping(), q, True)


@pytest.mark.parametrize('receipt_delay,record_from_index,reset_device_clock',
                         [(0., 0, False), (.013, 0, False), (.021, 0, False),
                          (0., 2, False), (0., 0, True)])
def test_replay_dispatches_position_and_brakes_in_mocked_full_session(monkeypatch, tmp_path, receipt_delay,
                                                                     record_from_index, reset_device_clock):
    from hexfellow_deploy.next.events import read_events
    from hexfellow_deploy.robotics.hardware import next_position
    m = mapping()
    now = [1.]
    commands = []
    dispatched = {}
    scheduled = []
    delivered = []
    next_feedback = [1.004]
    def clock():
        return now[0]
    def sleep(seconds):
        deadline = clock()+seconds
        # Real feedback is an independent 250-Hz producer. Reads below return
        # a cached frame and do not synthesize a newer sample timestamp.
        while min(next_feedback[0], scheduled[0][0] if scheduled else np.inf) <= deadline+1e-12:
            now[0] = min(next_feedback[0], scheduled[0][0] if scheduled else np.inf)
            while scheduled and scheduled[0][0] <= clock()+1e-12:
                _, send_receipt = scheduled.pop(0)
                send_receipt()
            if next_feedback[0] <= clock()+1e-12:
                for arm in arms:
                    tap = arm['tap']
                    tap.sequence += 1
                    tap.received = clock()
                    callback = getattr(tap, 'on_feedback', None)
                    if callback is not None:
                        row = tap.read()
                        if reset_device_clock and arm['side'] == 'left' and tap.sequence == 3:
                            row['raw_timestamp']['nanoseconds'] = 0
                        delivered.append((arm['side'], row['sequence'], row['received']))
                        callback(row)
                next_feedback[0] += .004
        now[0] = deadline

    arms = []
    for side in ('left', 'right'):
        gate = PositionGate(side, clock)
        gate.decode = lambda raw, side=side: m.arm_state(side, raw/1e6, np.zeros(7))[0]
        state = dict(owned=False)
        tap = SimpleNamespace(received=clock(), sequence=0, on_feedback=None)
        def read(side=side, state=state, tap=tap):
            stamp = {'s': 1, 'ns': tap.sequence*4_000_000}
            return dict(received=tap.received, sequence=tap.sequence, timestamp=stamp,
                        status_sdk_timestamp=stamp,
                        raw_timestamp={'seconds': 0, 'nanoseconds': tap.sequence*4_000_000},
                        pos=sdk_positions(m, side, np.zeros(7)), vel=np.zeros(7),
                        motor_states=['normal']*7, effort_sdk_nm=[.1]*7, joint_names=[f'joint_{j}' for j in range(1,8)],
                        session_holder=int(state['owned']), mine=1, calibrated=True, initialized=state['owned'])
        tap.read = read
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
                dispatched[side] = (allowed, sequence)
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
        arms.append(dict(side=side, device=device, gate=gate, tap=tap,
                         low=np.full(7,-2.), high=np.full(7,2.)))
    monkeypatch.setattr(next_position, '_wait_for_control_session', lambda *args, **kwargs: None)
    target = np.zeros((5, 14))
    target[:, 6] = np.arange(5)*.001
    raw = tmp_path/'raw'
    log = EpisodeLog(raw, JOINTS[1:], backend='hardware', metadata={'controller_mode':'native_position'})
    result = execute(arms, m, np.arange(5)*.01, target, log, SimpleNamespace(pilot=False),
                     SimpleNamespace(POSITION='POSITION', BRAKE='BRAKE'), clock=clock, sleep=sleep,
                     record_from_index=record_from_index)
    log.close()
    closed_events = list(read_events(raw))
    # A resend can finish after the replay has stopped and closed its writer.
    # Changed decoded reference ensures this would otherwise append a receipt.
    for arm in arms:
        gate = arm['gate']
        assert gate.log is None
        late_packet, sequence = dispatched[arm['side']]
        late_packet.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets.targets[0].position += 1
        gate.record_dispatch(late_packet, clock(), clock()+.001, sequence=sequence)
        np.testing.assert_allclose(gate.following_target, gate.decode(position_targets(late_packet)))
    assert list(read_events(raw)) == closed_events
    if reset_device_clock:
        assert not result['completed']
        assert 'raw device clock did not advance' in result['failure']
        assert commands[-2:] == [('left','BRAKE'),('right','BRAKE')]
        assert 'raw device clock did not advance' in log.metadata['feedback_capture_error']
        assert list(read_events(raw))[-1]['kind'] == 'fault'
        return
    if receipt_delay > .020:
        assert not result['completed']
        assert 'left: POSITION frame 0 had no SDK send receipt' in result['failure']
        assert commands == [('left','POSITION'),('right','POSITION'),('left','BRAKE'),('right','BRAKE')]
        return
    assert result['completed'], result
    assert commands.count(('left','POSITION')) == commands.count(('right','POSITION')) == 5
    assert commands[-2:] == [('left','BRAKE'),('right','BRAKE')]
    events = list(read_events(raw))
    assert [r['command_id'] for r in events if r['kind'] == 'command'] == list(range(record_from_index, 5))
    assert sum(r['kind'] == 'sdk_accepted' for r in events) == 2*(5-record_from_index)
    feedback = [r for r in events if r['kind'] == 'feedback']
    stop_time = next(r['time_s'] for r in events if r['kind'] == 'stop')
    expected = [(side, seq, stamp) for side, seq, stamp in delivered
                if stamp >= 1.+.01*record_from_index and stamp <= stop_time+1e-12]
    assert [(r['arm'], r['frame_sequence'], r['time_s']) for r in feedback] == expected
    assert len(feedback) > 2*(5-record_from_index)
    assert all(r['t_device']['nanoseconds'] == r['frame_sequence']*4_000_000 for r in feedback)
    submit = [r['t_submit'] for r in events if r['kind'] == 'command']
    assert min(np.diff(submit)) >= .008-1e-8
    assert export_episode(raw, tmp_path/'out', min_samples=1)['episodes']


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
