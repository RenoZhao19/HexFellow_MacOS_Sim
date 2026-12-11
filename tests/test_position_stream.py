"""Mocked streaming POSITION sessions. No device, serial port or socket is opened."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hexfellow_deploy.robotics.hardware import position_stream
from hexfellow_deploy.robotics.hardware.next_position import PARTS, PositionGate, position_targets, sdk_positions
from hexfellow_deploy.robotics.hardware.position_stream import (
    ALIGN_TOLERANCE_RAD, TargetMonitor, TargetSample, run_stream_hardware, shadow, stream,
)
from hexfellow_deploy.robotics.hardware.reference_shaper import ShaperSettings
from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT/'robot_resources/config/hardware/hexfellow_gp80_highspeed_both_j6.json'
COMMANDS = SimpleNamespace(POSITION='POSITION', BRAKE='BRAKE')


def position_packet(values):
    pb = pytest.importorskip('hex_device.generated.public_api_down_pb2')
    packet = pb.APIDown()
    targets = packet.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets
    for value in values:
        targets.targets.add().position = round(value*1e6)
    return packet


class Rig:
    """Two simulated arms that follow their POSITION wire target with a first-order lag."""

    def __init__(self, monkeypatch, sides=('left', 'right'), *, calibrated=True, follow_rate=.4):
        self.mapping = RobotMapping.load(MAPPING)
        self.now = 1.
        self.sides = sides
        self.follow_rate = follow_rate
        self.commands = []
        self.wire = {side: [] for side in sides}
        self.events = []
        self.reports = []
        self.stall = None  # (after this many POSITION commands, seconds)
        self.resend = False  # an SDK resend of the previous target reaches the wire after each submit
        self.built = {}
        self.leader = lambda t: self.start()
        self.leader_age = lambda t: 0.
        self.leader_fault = lambda t: None
        self.arms = []
        self.state = {}
        for side in sides:
            start = self.mapping.arm_state(side, np.zeros(7), np.zeros(7))[0]
            state = dict(owned=False, q=start.copy(), target=None, read_at=self.now, v=np.zeros(7),
                         calibrated=calibrated, started=0)
            self.state[side] = state
            gate = PositionGate(side, self.clock)
            gate.decode = lambda raw, side=side: self.mapping.arm_state(side, raw/1e6, np.zeros(7))[0]
            device = SimpleNamespace(
                start=lambda state=state: state.update(owned=True, started=state['started']+1),
                stop=lambda state=state: state.update(owned=False),
                get_session_holder=lambda state=state: int(state['owned']),
                get_parking_stop_detail=lambda: False,
                motor_command=lambda mode, values, side=side, gate=gate: self.send(side, gate, mode, values))
            self.arms.append(dict(side=side, device=device, gate=gate, tap=SimpleNamespace(
                read=lambda side=side: self.read(side)), low=np.full(7, -2.), high=np.full(7, 2.)))
        monkeypatch.setattr(position_stream, '_wait_for_control_session', lambda *args, **kwargs: None)

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def start(self):
        q = np.full(14, np.nan)
        for side in self.sides:
            q[PARTS[side]] = self.mapping.arm_state(side, np.zeros(7), np.zeros(7))[0]
        return q

    def read(self, side):
        state = self.state[side]
        elapsed = self.now-state['read_at']
        if elapsed > 0 and state['target'] is not None and self.follow_rate:
            moved = self.follow_rate*(state['target']-state['q'])
            state['q'] = state['q']+moved
            state['v'] = moved/elapsed
        state['read_at'] = self.now
        return dict(received=self.now, pos=sdk_positions(self.mapping, side, state['q']),
                    vel=sdk_positions(self.mapping, side, state['v']+self.mapping.data['arms'][side]['offsets_rad']),
                    motor_states=['normal']*7, effort_sdk_nm=[0.]*7, joint_names=[f'joint_{j}' for j in range(1, 8)],
                    session_holder=int(state['owned']), mine=1, calibrated=state['calibrated'],
                    initialized=state['owned'])

    def send(self, side, gate, mode, values):
        self.commands.append((side, mode))
        if mode != 'POSITION':
            return
        packet = position_packet(values)
        if self.resend and side in self.built:
            self.dispatch(side, gate, self.built[side])
        self.built[side] = packet
        allowed = gate.filter(packet)
        assert position_targets(allowed) is not None, gate.fault
        target = self.mapping.arm_state(side, np.asarray(values), np.zeros(7))[0]
        self.state[side]['target'] = target
        self.wire[side].append(target)
        gate.record_dispatch(allowed, self.now, self.now, sequence=gate.sent_sequence)
        if self.stall and len(self.commands) == self.stall[0]:
            self.now += self.stall[1]

    def dispatch(self, side, gate, packet):
        allowed = gate.filter(packet)
        assert position_targets(allowed) is not None, gate.fault
        gate.record_dispatch(allowed, self.now, self.now, sequence=gate.sent_sequence)

    def latest(self):
        t = self.now-1.
        fault = self.leader_fault(t)
        return TargetSample(self.now-self.leader_age(t), np.asarray(self.leader(t), dtype=float), fault)

    def poll(self):
        t = self.now-1.
        due = [event for at, event in self.events if at <= t]
        self.events = [(at, event) for at, event in self.events if at > t]
        return due

    def config(self, **extra):
        return SimpleNamespace(poll=self.poll, report=self.reports.append, cancelled=lambda: False,
                               pilot=False, settings=ShaperSettings(), max_seconds=None, **extra)

    def run(self, **extra):
        arms = self.arms
        return stream(arms, self.mapping, self, self.config(**extra), COMMANDS, clock=self.clock, sleep=self.sleep)

    def states(self, result):
        return [row['state'] for row in result['transitions']]

    def assert_released(self):
        assert self.commands[-len(self.sides):] == [(side, 'BRAKE') for side in self.sides]
        assert all(arm['device'].get_session_holder() == 0 for arm in self.arms)
        assert all(arm['gate'].phase == 'stopping' for arm in self.arms)


def offset(rig, degrees):
    """A leader held ``degrees`` away from the starting posture on every joint."""
    return lambda t: rig.start()+np.radians(degrees)


def test_follows_a_moving_leader_and_releases(monkeypatch):
    rig = Rig(monkeypatch)
    swing = np.r_[0., 0., 0., .25, 0., 0., .1, 0., 0., 0., -.25, 0., 0., -.1]
    rig.leader = lambda t: rig.start()+np.radians(3.)+swing*np.sin(.8*max(0., t-.6))**2
    rig.events = [(.05, 'resume'), (6., 'finish')]
    result = rig.run()
    assert result['completed'], result
    assert rig.states(result) == ['align', 'follow', 'finishing']
    rig.assert_released()
    assert result['followed_frames'] > 400
    assert result['limited_frames'] == result['leashed_frames'] == 0
    final = rig.leader(6.)
    for side in rig.sides:
        wire = np.array(rig.wire[side])
        # The arm is held on its starting posture until the leader is matched.
        np.testing.assert_allclose(wire[0], rig.start()[PARTS[side]], atol=1e-6)
        assert np.max(abs(np.diff(wire, axis=0))) <= ShaperSettings().max_step_rad+2e-6
        assert result['max_tracking_error_rad'][side] < .02
        np.testing.assert_allclose(rig.state[side]['q'], final[PARTS[side]], atol=.03)
    following = [row for row in rig.reports if row['state'] == 'follow']
    assert following and following[-1]['leader_age_s'] == 0.
    for row in following:
        assert row['speed_rad_s'].shape == row['reference_speed_rad_s'].shape == (14,)
        assert np.max(abs(row['reference_speed_rad_s'])) <= row['limits']['speed']+1e-9


def test_unmatched_leader_never_moves_the_arm(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = lambda t: rig.start()+np.r_[np.zeros(5), np.radians(10.), np.zeros(8)]
    rig.events = [(.05, 'resume'), (1., 'finish')]
    result = rig.run()
    assert result['completed'], result
    assert rig.states(result) == ['align', 'finishing']
    assert result['followed_frames'] == 0
    for side in rig.sides:
        np.testing.assert_allclose(np.ptp(rig.wire[side], axis=0), 0., atol=1e-12)
    waiting = [row for row in rig.reports if row['state'] == 'align'][-1]
    assert np.degrees(waiting['offsets_rad'][5]) == pytest.approx(10.)
    rig.assert_released()


@pytest.mark.parametrize('j6_offset_deg,follows', [(24., True), (26., False)])
def test_wider_start_window_closes_the_offset_at_the_shaper_limits(monkeypatch, j6_offset_deg, follows):
    rig = Rig(monkeypatch)
    tolerance = np.radians([5., 5., 5., 5., 5., 25., 5.]*2)
    rig.leader = lambda t: rig.start()+np.radians(np.tile(np.r_[np.zeros(5), j6_offset_deg, 0.], 2))
    rig.events = [(.05, 'resume'), (5., 'finish')]
    config = rig.config()
    config.align_tolerance_rad = tolerance
    result = stream(rig.arms, rig.mapping, rig, config, COMMANDS, clock=rig.clock, sleep=rig.sleep)
    assert result['completed'], result
    np.testing.assert_allclose(result['align_tolerance_deg'], np.degrees(tolerance))
    assert rig.states(result) == (['align', 'follow', 'finishing'] if follows else ['align', 'finishing'])
    for side in rig.sides:
        wire = np.array(rig.wire[side])
        moved = np.degrees(wire[-1]-wire[0])
        np.testing.assert_allclose(moved, np.r_[np.zeros(5), j6_offset_deg if follows else 0., 0.], atol=1e-3)
        # No snap onto the leader: the same speed limit as ordinary following.
        assert np.max(abs(np.diff(wire, axis=0))) <= .30*.0105
        assert result['max_tracking_error_rad'][side] < .02


@pytest.mark.parametrize('tolerance', [np.full(14, .6), np.zeros(14), np.full(7, .1), np.full(14, np.nan)])
def test_invalid_start_window_is_rejected_before_acquisition(monkeypatch, tolerance):
    rig = Rig(monkeypatch)
    config = rig.config()
    config.align_tolerance_rad = tolerance
    with pytest.raises(ValueError, match='alignment tolerance'):
        stream(rig.arms, rig.mapping, rig, config, COMMANDS, clock=rig.clock, sleep=rig.sleep)
    assert rig.commands == [] and all(state['started'] == 0 for state in rig.state.values())


def test_nothing_moves_before_the_operator_arms(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = offset(rig, 2.)
    rig.events = [(1., 'finish')]
    result = rig.run()
    assert result['completed'] and rig.states(result) == ['finishing']
    assert rig.reports[0]['state'] == 'hold'
    for side in rig.sides:
        np.testing.assert_allclose(np.ptp(rig.wire[side], axis=0), 0., atol=1e-12)


def test_hold_stops_and_resume_needs_a_matched_leader(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = lambda t: rig.start()+(np.radians(3.) if t < 2.5 else np.radians(20.))
    rig.events = [(.05, 'resume'), (2., 'hold'), (3., 'resume'), (4., 'finish')]
    result = rig.run()
    assert result['completed'], result
    assert rig.states(result) == ['align', 'follow', 'hold', 'align', 'finishing']
    held = [row for row in result['transitions'] if row['state'] == 'hold'][0]
    assert held['reason'] == 'operator hold'
    # The leader moved 17 degrees away during the hold; the arm stays where it stopped.
    for side in rig.sides:
        np.testing.assert_allclose(rig.wire[side][-1], rig.start()[PARTS[side]]+np.radians(3.), atol=1e-6)


@pytest.mark.parametrize('problem', ['stale leader sample', 'leader sample jumped', 'invalid leader sample'])
def test_bad_leader_sample_holds_until_rearmed(monkeypatch, problem):
    rig = Rig(monkeypatch)
    bad = lambda t: 1.5 <= t < 1.7
    if problem == 'stale leader sample':
        rig.leader = offset(rig, 3.)
        rig.leader_age = lambda t: .2 if bad(t) else 0.
    elif problem == 'leader sample jumped':
        rig.leader = lambda t: rig.start()+np.radians(3. if t < 1.5 else 4.)+(t >= 1.5)*np.r_[.5, np.zeros(13)]
    else:
        rig.leader = lambda t: rig.start()+np.radians(3.)+(np.nan if bad(t) else 0.)
    rig.events = [(.05, 'resume'), (3., 'finish')]
    result = rig.run()
    assert result['completed'], result
    assert rig.states(result) == ['align', 'follow', 'hold', 'finishing']
    assert result['transitions'][2]['reason'] == problem
    rig.assert_released()


def test_failed_leader_source_stops_and_releases(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = lambda t: rig.start()+np.radians(3.)+np.r_[0., 0., 0., min(max(t-.6, 0.), 1.)*.2, np.zeros(10)]
    rig.leader_fault = lambda t: 'serial port closed' if t >= 1. else None
    rig.events = [(.05, 'resume')]
    result = rig.run()
    assert not result['completed']
    assert 'Leader source failed: serial port closed' in result['failure']
    assert rig.states(result) == ['align', 'follow', 'finishing']
    # A controlled stop: the reference came to rest before the brake.
    np.testing.assert_allclose(rig.wire['left'][-1], rig.wire['left'][-2], atol=1e-12)
    rig.assert_released()


def test_blocked_arm_holds_the_reference_on_the_leash(monkeypatch):
    rig = Rig(monkeypatch, follow_rate=0.)
    rig.leader = offset(rig, 4.)
    rig.events = [(.05, 'resume'), (2., 'finish')]
    result = rig.run()
    assert result['completed'], result
    assert result['leashed_frames'] > 50
    for side in rig.sides:
        assert np.max(abs(np.array(rig.wire[side])-rig.start()[PARTS[side]])) <= .040+1e-6
        assert result['max_tracking_error_rad'][side] <= .040+1e-6
    assert any(row['leashed'] == ['LJ1', 'LJ2', 'LJ3', 'LJ4', 'LJ5', 'LJ6', 'LJ7']+[f'RJ{i}' for i in range(1, 8)]
               for row in rig.reports)


def test_excessive_tracking_error_brakes(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = offset(rig, 3.)
    rig.events = [(.05, 'resume')]
    original = rig.read

    def displaced(side):
        row = original(side)
        if rig.now > 2. and side == 'right':
            row['pos'] = sdk_positions(rig.mapping, side, rig.state[side]['q']+.1)
        return row
    rig.read = displaced
    result = rig.run()
    assert not result['completed']
    assert 'right: excessive POSITION tracking error' in result['failure']
    assert not result['host_timing']
    rig.assert_released()


@pytest.mark.parametrize('limit,measured,brakes', [(.30, .59, False), (.30, .65, True), (.5, .65, True),
                                                  (1., 1.15, False), (1., 1.25, True)])
def test_measured_overspeed_brakes_relative_to_the_session_limit(monkeypatch, limit, measured, brakes):
    rig = Rig(monkeypatch)
    rig.leader = offset(rig, 3.)
    rig.events = [(.05, 'resume'), (3., 'finish')]
    original = rig.read

    def fast(side):
        row = original(side)
        if 1.5 < rig.now-1. < 1.6 and side == 'right':
            row['vel'] = np.r_[measured, np.zeros(6)]
        return row
    rig.read = fast
    config = rig.config()
    config.settings = ShaperSettings(max_speed_rad_s=limit)
    result = stream(rig.arms, rig.mapping, rig, config, COMMANDS, clock=rig.clock, sleep=rig.sleep)
    assert result['completed'] == (not brakes), result
    if brakes:
        assert 'right: measured speed outside playback envelope' in result['failure']
    rig.assert_released()


def test_cancel_brakes_immediately(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = offset(rig, 3.)
    rig.events = [(.05, 'resume')]
    result = stream(rig.arms, rig.mapping, rig, SimpleNamespace(
        poll=rig.poll, cancelled=lambda: rig.now > 2., pilot=False), COMMANDS, clock=rig.clock, sleep=rig.sleep)
    assert not result['completed'] and 'cancelled by operator' in result['failure']
    assert result['duration_s'] < 1.1
    rig.assert_released()


def test_host_stall_beyond_the_lease_brakes(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = offset(rig, 3.)
    rig.events = [(.05, 'resume')]
    rig.stall = (200, .16)
    result = rig.run()
    assert not result['completed'] and 'expired' in result['failure']
    assert result['host_timing']
    rig.assert_released()


def test_short_host_stall_only_holds_the_last_target(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = offset(rig, 3.)
    rig.events = [(.05, 'resume'), (2., 'finish')]
    rig.stall = (200, .04)
    result = rig.run()
    assert result['completed'], result
    assert result['max_tick_interval_ms'] > 39
    for side in rig.sides:
        assert np.max(abs(np.diff(rig.wire[side], axis=0))) <= ShaperSettings().max_step_rad+2e-6


@pytest.mark.parametrize('max_speed', [.30, .5, 1.])
def test_sdk_resend_of_the_previous_target_does_not_brake(monkeypatch, max_speed):
    # The SDK thread can build a resend just before the control tick publishes
    # the next target. At full speed one tick exceeds the gate's 0.003 rad slack.
    rig = Rig(monkeypatch)
    rig.resend = True
    rig.leader = lambda t: rig.start()+np.radians(3.)+np.r_[0., 0., 0., min(max(t-.6, 0.), .6)*1.2, np.zeros(10)]
    rig.events = [(.05, 'resume'), (4., 'finish')]
    config = rig.config()
    config.settings = ShaperSettings(max_speed_rad_s=max_speed, max_accel_rad_s2=4.)
    result = stream(rig.arms, rig.mapping, rig, config, COMMANDS, clock=rig.clock, sleep=rig.sleep)
    assert result['completed'], result
    assert np.max(abs(np.diff(rig.wire['left'], axis=0))) > max_speed*.01-1e-5
    rig.assert_released()


def resend_gate(step=.004):
    now = [1.]
    gate = PositionGate('left', lambda: now[0])
    gate.decode = lambda raw: raw/1e6
    gate.log = SimpleNamespace(applied=lambda *args, **kwargs: None)
    gate.record_from_index = np.inf
    gate.transition('active')
    old, new = np.zeros(7), np.full(7, step)
    gate.submit(1, old, .003, 1.15, lambda: None)
    first = gate.filter(position_packet(old))
    gate.record_dispatch(first, 1., 1., sequence=gate.sent_sequence)
    now[0] = 1.01
    gate.submit(2, new, .003, 1.16, lambda: None)
    return now, gate, position_packet(old), position_packet(new)


def test_resend_keeps_its_old_id_and_only_the_new_frame_gives_a_receipt():
    _, gate, old, new = resend_gate()
    allowed = gate.filter(old)
    assert position_targets(allowed) is not None and gate.fault is None
    assert gate.sent_sequence == 1
    gate.record_dispatch(allowed, 1.01, 1.011, sequence=gate.sent_sequence)
    assert gate.send_receipt(2.)[0] is None
    allowed = gate.filter(new)
    assert position_targets(allowed) is not None and gate.sent_sequence == 2
    gate.record_dispatch(allowed, 1.012, 1.013, sequence=gate.sent_sequence)
    assert gate.send_receipt(2.)[0] == 2 and gate.fault is None


@pytest.mark.parametrize('case', ['after_new', 'unknown', 'previous_expired', 'two_behind'])
def test_gate_still_brakes_on_any_other_target(case):
    now, gate, old, new = resend_gate()
    packet = old
    if case == 'after_new':
        # Going back to the old target once the new one was sent is not a resend.
        allowed = gate.filter(new)
        gate.record_dispatch(allowed, 1.01, 1.01, sequence=gate.sent_sequence)
    elif case == 'unknown':
        packet = position_packet(np.full(7, -.004))
    elif case == 'previous_expired':
        now[0] = 1.155
    else:
        allowed = gate.filter(new)
        gate.record_dispatch(allowed, 1.01, 1.01, sequence=gate.sent_sequence)
        gate.submit(3, np.full(7, .008), .003, 1.17, lambda: None)
    assert position_targets(gate.filter(packet)) is None
    assert 'wire target differs' in gate.fault


def test_time_limit_ends_the_session(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = offset(rig, 3.)
    rig.events = [(.05, 'resume')]
    result = stream(rig.arms, rig.mapping, rig, SimpleNamespace(poll=rig.poll, pilot=False, max_seconds=1.5),
                    COMMANDS, clock=rig.clock, sleep=rig.sleep)
    assert result['completed'], result
    assert result['transitions'][-1]['reason'] == 'time limit reached'
    assert 1.5 < result['duration_s'] < 2.6
    rig.assert_released()


def test_pilot_moves_only_left_j7_within_its_travel(monkeypatch):
    rig = Rig(monkeypatch, sides=('left',))
    # The other joints are far from the robot and must be ignored.
    rig.leader = lambda t: rig.start()+np.r_[np.full(6, .5), np.radians(4.)*np.sin(2*t), np.zeros(7)]
    rig.events = [(.05, 'resume'), (4., 'finish')]
    config = SimpleNamespace(poll=rig.poll, pilot=True)
    result = stream(rig.arms, rig.mapping, rig, config, COMMANDS, clock=rig.clock, sleep=rig.sleep)
    assert result['completed'], result
    assert result['mode'] == 'pilot' and result['limited_frames'] > 0
    moved = np.array(rig.wire['left'])-rig.start()[PARTS['left']]
    np.testing.assert_allclose(moved[:, :6], 0., atol=1e-12)
    assert .019 < np.max(abs(moved[:, 6])) <= .020+1e-6

    both = Rig(monkeypatch)
    result = stream(both.arms, both.mapping, both, SimpleNamespace(pilot=True), COMMANDS,
                    clock=both.clock, sleep=both.sleep)
    assert 'Pilot is limited to left J7' in result['failure']
    assert both.commands == []


def test_uncalibrated_or_owned_arm_is_never_acquired(monkeypatch):
    rig = Rig(monkeypatch, calibrated=False)
    result = rig.run()
    assert 'calibrated API status' in result['failure']
    owned = Rig(monkeypatch)
    owned.state['right']['owned'] = True
    result = owned.run()
    assert 'no other owner' in result['failure']
    for case in (rig, owned):
        assert case.commands == []
        assert all(state['started'] == 0 for state in case.state.values())


def test_start_near_a_limit_or_in_motion_is_rejected_without_ownership(monkeypatch):
    rig = Rig(monkeypatch)
    rig.state['left']['q'] = rig.state['left']['q']+np.r_[0., 0., 0., 1.99, 0., 0., 0.]
    result = rig.run()
    assert 'left: J4 within 0.02 rad of the limit margin' in result['failure']
    moving = Rig(monkeypatch)
    moving.state['left']['v'] = np.full(7, .1)
    result = moving.run()
    assert 'must be stationary' in result['failure']
    for case in (rig, moving):
        assert case.commands == [] and case.state['left']['started'] == 0


def test_shadow_reports_offsets_and_sends_nothing(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader = lambda t: rig.start()+np.radians(2. if t < 1. else 12.)
    rig.events = [(2., 'finish')]
    result = shadow(rig.arms, rig.mapping, rig, rig.config(), clock=rig.clock, sleep=rig.sleep)
    assert result['completed'] and result['mode'] == 'read_only'
    assert rig.commands == []
    assert all(state['started'] == 0 for state in rig.state.values())
    assert all(arm['gate'].phase == 'readonly' for arm in rig.arms)
    assert 0 < result['aligned_samples'] < result['samples']
    np.testing.assert_allclose(result['max_offset_deg'], 12., atol=1e-6)
    assert rig.reports[0]['reason'] == 'aligned' and rig.reports[-1]['reason'] == 'not aligned'
    assert result['robot']['left']['calibrated']


def test_shadow_reports_leader_and_robot_problems(monkeypatch):
    rig = Rig(monkeypatch)
    rig.leader_age = lambda t: .3
    rig.events = [(.5, 'finish')]
    result = shadow(rig.arms, rig.mapping, rig, rig.config(), clock=rig.clock, sleep=rig.sleep)
    assert result['problems'] == {'stale leader sample': result['samples']}
    failed = Rig(monkeypatch)
    failed.leader_fault = lambda t: 'reader exited'
    result = shadow(failed.arms, failed.mapping, failed, failed.config(), clock=failed.clock, sleep=failed.sleep)
    assert not result['completed'] and 'reader exited' in result['failure']


def test_target_monitor_checks_only_the_selected_arm():
    now = [5.]
    sample = [None]
    monitor = TargetMonitor(SimpleNamespace(latest=lambda: sample[0]), ['right'], clock=lambda: now[0])
    assert monitor.read() == (None, 'no leader sample', False)
    q = np.r_[np.full(7, np.nan), np.zeros(7)]
    sample[0] = TargetSample(5., q)
    target, problem, failed = monitor.read()
    assert problem is None and not failed
    np.testing.assert_array_equal(target, q)
    now[0] = 5.2
    assert monitor.read()[1] == 'stale leader sample'
    assert monitor.age_s == pytest.approx(.2)
    sample[0] = TargetSample(5.19, np.zeros(6))
    assert monitor.read()[1] == 'invalid leader sample'
    assert ALIGN_TOLERANCE_RAD == pytest.approx(np.radians(5.))


def hardware_config(**extra):
    values = dict(arms=('left', 'right'), pilot=False, execute=True, mapping=MAPPING, left_url='ws://unused',
                  right_url='ws://unused', confirm_zero_checked=True, confirm_workspace_clear=True,
                  confirm_estop_ready=True)
    values.update(extra)
    return SimpleNamespace(**values)


def test_hardware_entry_requires_confirmations_and_a_reviewed_mapping(monkeypatch):
    def no_connection(*args, **kwargs):
        pytest.fail('An SDK connection was attempted')
    monkeypatch.setattr(position_stream, '_load_vendor_sdk', lambda: (no_connection, COMMANDS, 0))
    monkeypatch.setattr(position_stream, 'immediate_api_type', no_connection)
    with pytest.raises(RuntimeError, match='On-site motion confirmations'):
        run_stream_hardware(hardware_config(confirm_estop_ready=False), None)
    # The example mapping is not marked as locally verified.
    with pytest.raises(RuntimeError, match='locally verified joint mapping'):
        run_stream_hardware(hardware_config(), None)
    with pytest.raises(RuntimeError, match='Pilot is limited to left J7'):
        run_stream_hardware(hardware_config(pilot=True), None)
