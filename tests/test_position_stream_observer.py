"""Feedback-driven POSITION sources: detached hooks and passive observations.

The existing protobuf-backed fake rig exercises the real lease/wire gates;
these tests never create an SDK connection or open a device.
"""
from collections import deque
import copy
from queue import Queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hexfellow_deploy.robotics.hardware.position_stream import shadow, stream
from hexfellow_deploy.robotics.hardware import position_stream
from hexfellow_deploy.robotics.hardware.next_position import PARTS
from test_position_stream import COMMANDS, Rig, hardware_config, offset, sdk_positions


class ObservingSource:
    def __init__(self, rig):
        self.rig = rig
        self.starts = []
        self.frames = []

    def on_session_start(self, acquired, mapping):
        assert self.rig.commands == []
        assert all(arm['gate'].phase == 'initializing' for arm in self.rig.arms)
        self.starts.append((acquired, mapping))

    def on_feedback(self, frames, *, now, reference, state):
        # Save a detached diagnostic before any test intentionally mutates it.
        self.frames.append(copy.deepcopy(dict(frames=frames, now=now,
                                             reference=reference, state=state)))

    def latest(self):
        return self.rig.latest()


def observer_config(rig, **extra):
    config = rig.config()
    for name, value in extra.items():
        setattr(config, name, value)
    return config


def run_observer(rig, source, **extra):
    return stream(rig.arms, rig.mapping, source, observer_config(rig, **extra), COMMANDS,
                  clock=rig.clock, sleep=rig.sleep)


def test_feedback_hook_gets_mapped_states_and_previous_reference_once_per_tick(monkeypatch):
    rig = Rig(monkeypatch)
    rig.events = [(.05, 'resume'), (.8, 'finish')]
    rig.leader = lambda t: rig.start()+np.radians(2.)
    source = ObservingSource(rig)
    original = source.on_feedback

    def observe(frames, *, now, reference, state):
        for side, frame in frames.items():
            q, v = rig.mapping.arm_state(side, frame['row']['pos'], frame['row']['vel'])
            np.testing.assert_allclose(frame['q'], q)
            np.testing.assert_allclose(frame['qdot'], v)
            assert frame['row']['received'] == now
            previous = rig.wire[side][-1] if rig.wire[side] else rig.start()[PARTS[side]]
            np.testing.assert_allclose(reference[PARTS[side]], previous, atol=2e-6)
        original(frames, now=now, reference=reference, state=state)

    source.on_feedback = observe
    result = run_observer(rig, source)
    assert result['completed'], result
    assert len(source.starts) == 1
    assert len(source.frames) == result['frames']
    assert {'hold', 'align', 'follow'} <= {sample['state'] for sample in source.frames}
    assert all(sample['state'] in {'hold', 'align', 'follow', 'finishing'} for sample in source.frames)
    assert np.all(np.diff([sample['now'] for sample in source.frames]) > 0)
    rig.assert_released()


def test_hook_mutations_cannot_change_feedback_reference_or_session_bounds(monkeypatch):
    rig = Rig(monkeypatch)
    rig.events = [(.05, 'resume'), (.5, 'finish')]
    source = ObservingSource(rig)
    start_hook = source.on_session_start
    feedback_hook = source.on_feedback

    def started(acquired, mapping):
        start_hook(acquired, mapping)
        for value in acquired.values():
            value['q'][:] = 99.
            value['low'][:] = 98.
            value['high'][:] = 100.
            value['row']['pos'][:] = 99.

    def feedback(frames, *, now, reference, state):
        feedback_hook(frames, now=now, reference=reference, state=state)
        reference[:] = 88.
        for frame in frames.values():
            frame['q'][:] = 77.
            frame['qdot'][:] = 66.
            frame['row']['pos'][:] = 55.
            frame['row']['motor_states'][0] = 'bad'

    source.on_session_start, source.on_feedback = started, feedback
    result = run_observer(rig, source)
    assert result['completed'], result
    for side in rig.sides:
        np.testing.assert_allclose(rig.wire[side], np.tile(rig.start()[PARTS[side]], (len(rig.wire[side]), 1)))
    rig.assert_released()


@pytest.mark.parametrize('hook', ['on_session_start', 'on_feedback'])
def test_hook_failure_brakes_and_releases_the_acquired_session(monkeypatch, hook):
    rig = Rig(monkeypatch)
    source = ObservingSource(rig)

    def failed(*args, **kwargs):
        raise RuntimeError('observer failed')

    setattr(source, hook, failed)
    result = run_observer(rig, source)
    assert not result['completed']
    assert 'observer failed' in result['failure']
    assert all(mode == 'BRAKE' for _, mode in rig.commands)
    rig.assert_released()


def test_invalid_feedback_is_never_sent_to_observer(monkeypatch):
    rig = Rig(monkeypatch)
    rig.events = [(1., 'finish')]
    source = ObservingSource(rig)
    original = rig.read

    def unhealthy(side):
        row = original(side)
        if rig.now > 1.1 and side == 'right':
            row['motor_states'] = ['fault']*7
        return row

    rig.read = unhealthy
    result = run_observer(rig, source)
    assert not result['completed'] and 'motor health' in result['failure']
    assert source.frames and all(sample['now'] <= 1.1 for sample in source.frames)
    rig.assert_released()


def test_motion_observer_accepts_moving_owned_robot_without_acquiring_or_writing(monkeypatch):
    rig = Rig(monkeypatch, follow_rate=0.)
    for value in rig.state.values():
        value['v'][:] = .2
        value['owned'] = True  # Another process owns the actual arm.
    source = ObservingSource(rig)
    result = shadow(rig.arms, rig.mapping, source,
                    observer_config(rig, observe_motion=True, shadow_period_s=.01, max_seconds=.05),
                    clock=rig.clock, sleep=rig.sleep)
    assert result['completed'], result
    assert result['problems'] == {}
    assert len(source.frames) == result['samples'] == 5
    assert not source.starts
    for sample in source.frames:
        assert sample['reference'] is None and sample['state'] == 'shadow'
        for frame in sample['frames'].values():
            np.testing.assert_allclose(frame['qdot'], .2)
    assert rig.commands == [] and all(value['started'] == 0 for value in rig.state.values())
    assert all(value['owned'] for value in rig.state.values())
    assert all(arm['gate'].phase == 'readonly' for arm in rig.arms)


def test_default_shadow_keeps_stationary_requirement(monkeypatch):
    rig = Rig(monkeypatch, follow_rate=0.)
    rig.state['left']['v'][:] = .2
    source = ObservingSource(rig)
    result = shadow(rig.arms, rig.mapping, source, observer_config(rig, max_seconds=.1),
                    clock=rig.clock, sleep=rig.sleep)
    assert result['completed']
    assert any('must be stationary' in problem for problem in result['problems'])
    assert source.frames == [] and rig.commands == []


def test_callback_clock_is_sampled_after_reading_the_feedback(monkeypatch):
    rig = Rig(monkeypatch)
    source = ObservingSource(rig)
    original = rig.read

    def received_during_tick(side):
        rig.now += .0001
        return original(side)

    rig.read = received_during_tick
    result = shadow(rig.arms, rig.mapping, source,
                    observer_config(rig, observe_motion=True, shadow_period_s=.01, max_seconds=.03),
                    clock=rig.clock, sleep=rig.sleep)
    assert result['completed'] and source.frames
    assert all(frame['row']['received'] <= sample['now'] for sample in source.frames
               for frame in sample['frames'].values())


@pytest.mark.parametrize('period', [0., -.01, .001, 1.1, np.inf, np.nan])
def test_observer_period_must_be_finite_and_bounded(monkeypatch, period):
    rig = Rig(monkeypatch)
    with pytest.raises(ValueError, match='shadow_period_s'):
        shadow(rig.arms, rig.mapping, rig, observer_config(rig, observe_motion=True, shadow_period_s=period),
               clock=rig.clock, sleep=rig.sleep)
    assert rig.commands == [] and all(value['started'] == 0 for value in rig.state.values())


def test_motion_observer_never_passes_stale_feedback(monkeypatch):
    rig = Rig(monkeypatch)
    source = ObservingSource(rig)
    original = rig.read

    def stale(side):
        row = original(side)
        row['received'] -= .2
        return row

    rig.read = stale
    result = shadow(rig.arms, rig.mapping, source, observer_config(rig, observe_motion=True, max_seconds=.1),
                    clock=rig.clock, sleep=rig.sleep)
    assert any('stale POSITION feedback' in problem for problem in result['problems'])
    assert source.frames == [] and rig.commands == []


def test_passive_observer_callback_failure_finishes_without_braking_other_owner(monkeypatch):
    rig = Rig(monkeypatch)
    source = ObservingSource(rig)

    def failed(*args, **kwargs):
        raise RuntimeError('observer queue full')

    source.on_feedback = failed
    result = shadow(rig.arms, rig.mapping, source, observer_config(rig, observe_motion=True),
                    clock=rig.clock, sleep=rig.sleep)
    assert not result['completed'] and 'observer queue full' in result['failure']
    assert rig.commands == [] and all(value['started'] == 0 for value in rig.state.values())


@pytest.mark.parametrize('execute', [False, True])
def test_mapping_revision_mismatch_fails_before_any_endpoint_is_opened(monkeypatch, execute):
    def no_connection(*args, **kwargs):
        pytest.fail('An SDK connection was attempted')

    monkeypatch.setattr(position_stream, '_load_vendor_sdk', lambda: (no_connection, COMMANDS, 0))
    monkeypatch.setattr(position_stream, 'immediate_api_type', no_connection)
    with pytest.raises(RuntimeError, match='Robot mapping changed since source initialization'):
        position_stream.run_stream_hardware(
            hardware_config(execute=execute, expected_mapping_sha256='different-mapping-revision'), None)


@pytest.mark.parametrize('execute', [False, True])
@pytest.mark.parametrize('provide_hash', [False, True])
def test_matching_or_omitted_mapping_revision_preserves_dispatch(monkeypatch, execute, provide_hash):
    mapping = SimpleNamespace(sha256='reviewed-revision', effective_review={'mapping_checked': True})
    monkeypatch.setattr(position_stream, '_load_vendor_sdk', lambda: (None, COMMANDS, 0))
    monkeypatch.setattr(position_stream.RobotMapping, 'load', lambda _: mapping)
    called = []

    def dispatched(arms, supplied_mapping, source, config, *args):
        called.append((arms, supplied_mapping, config.execute))
        return {'completed': True}

    monkeypatch.setattr(position_stream, 'stream', dispatched)
    monkeypatch.setattr(position_stream, 'shadow', dispatched)
    # Empty mocked endpoint list tests entry-point dispatch without opening sockets.
    config = hardware_config(arms=(), execute=execute)
    if provide_hash:
        config.expected_mapping_sha256 = mapping.sha256
    result = position_stream.run_stream_hardware(config, None)
    assert called == [([], mapping, execute)]
    assert result == {'completed': True, 'mapping_sha256': mapping.sha256}


@pytest.mark.parametrize('execute', [False, True])
@pytest.mark.parametrize('records', [False, True])
@pytest.mark.parametrize('listens', [False, True])
def test_every_telemetry_frame_reaches_a_listening_source(monkeypatch, tmp_path, execute, records, listens):
    mapping = SimpleNamespace(sha256='revision', effective_review={'mapping_checked': True},
                              data=dict(arms={side: dict(sdk_joint_names=[]) for side in PARTS}))

    class Api:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass
    monkeypatch.setattr(position_stream, '_load_vendor_sdk', lambda: (None, COMMANDS, 0))
    monkeypatch.setattr(position_stream.RobotMapping, 'load', lambda _: mapping)
    monkeypatch.setattr(position_stream, 'immediate_api_type', lambda sdk: None)
    monkeypatch.setattr(position_stream, 'gated_api_type', lambda sdk, gate: Api)
    monkeypatch.setattr(position_stream, '_wait_for_x7', lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(position_stream, '_device_identity', lambda device: ([], np.zeros(7), np.zeros(7)))
    monkeypatch.setattr(position_stream, 'install_position_validator', lambda device: None)
    monkeypatch.setattr(position_stream, 'TelemetryTap',
                        lambda side, device: SimpleNamespace(value=f'{side} connected', on_update=None))
    seen, recorded = [], []
    # The panel always starts a both-arm session with a take recorder; it must not take the
    # source's place on the tap (2026-12-10: the force feedback estimator never became ready).
    monkeypatch.setattr(position_stream, 'TakeRecorder', lambda *args, **kwargs: SimpleNamespace(
        push=lambda side, row: recorded.append((side, row)), close=lambda: []))

    def session(arms, *args):
        for arm in arms:
            for frame in ('first', 'second'):
                arm['tap'].value = frame
                if arm['tap'].on_update is not None:
                    arm['tap'].on_update()
        return {'completed': True}
    monkeypatch.setattr(position_stream, 'stream', session)
    monkeypatch.setattr(position_stream, 'shadow', session)
    source = SimpleNamespace(on_frame=lambda side, row: seen.append((side, row))) if listens else SimpleNamespace()
    config = hardware_config(execute=execute, record_dir=tmp_path/'takes' if records else None)
    assert position_stream.run_stream_hardware(config, source)['completed']
    frames = [(side, frame) for side in ('left', 'right') for frame in ('first', 'second')]
    assert seen == (frames if listens else [])
    # Takes are recorded only while commanding the arms.
    assert recorded == (frames if records and execute else [])


def next_source_with_delayed_worker(rig, *, acknowledge=True):
    """Run the real source/stream contract with queued worker generations, no process."""
    from hexfellow_deploy.next.hardware_runtime import PositionStreamSource

    source = PositionStreamSource.__new__(PositionStreamSource)
    source.mapping, source.clock = rig.mapping, rig.clock
    source.mode, source.arm = 'compliance', 'right'
    source.incoming, source.outgoing = Queue(1), Queue(8)
    source.stopped = threading.Event()
    source.last = source.fault = None
    source.state, source.bounds, source.metadata = 'hold', {}, {}
    source.generation, source.changed_at, source.reference = 0, None, None
    source.pending, source.recent = [{side: deque(maxlen=16) for side in PARTS} for _ in range(2)]
    source.started = False
    original_latest = source.latest
    generations, pending = {}, []

    def latest():
        packet = source.incoming.get_nowait()
        generation = packet['generation']
        generations[generation] = generations.get(generation, 0)+1
        waiting = packet['state'] == 'follow' and (not acknowledge or generations[generation] <= 2)
        # A queued old follow result is numerically fresh but belongs to the
        # preceding state. It must never supply a new commanded displacement.
        target = packet['reference']+.25 if waiting else rig.start()+.02
        source.outgoing.put_nowait(dict(kind='sample', data=dict(
            ready=True, time_s=rig.clock(), generation=generation-1 if waiting else generation,
            target=target)))
        result = original_latest()
        if waiting and not result.fault:
            pending.append((packet['reference'].copy(), result.positions.copy()))
        return result

    source.latest = latest
    return source, pending


def test_next_pending_generation_holds_issued_reference_through_hold_and_resume(monkeypatch):
    rig = Rig(monkeypatch)
    rig.events = [(.05, 'resume'), (.75, 'hold'), (1., 'resume'), (1.8, 'finish')]
    source, pending = next_source_with_delayed_worker(rig)
    result = run_observer(rig, source)
    assert result['completed'], result
    assert rig.states(result) == ['align', 'follow', 'hold', 'align', 'follow', 'finishing']
    assert len(pending) == 4  # Two delayed acknowledgements for each activation.
    for issued, returned in pending:
        np.testing.assert_array_equal(returned, issued)
    for side in rig.sides:
        assert np.max(np.asarray(rig.wire[side])-rig.start()[PARTS[side]]) <= .020002
    rig.assert_released()


def test_next_missing_follow_acknowledgement_faults_even_with_fresh_old_generation(monkeypatch):
    rig = Rig(monkeypatch)
    rig.events = [(.05, 'resume'), (1.3, 'finish')]
    source, pending = next_source_with_delayed_worker(rig, acknowledge=False)
    result = run_observer(rig, source)
    assert not result['completed']
    assert 'did not acknowledge the new follow state within 75 ms' in result['failure']
    assert pending
    for side in rig.sides:
        np.testing.assert_allclose(rig.wire[side], np.tile(rig.start()[PARTS[side]],
                                                        (len(rig.wire[side]), 1)))
    rig.assert_released()


def displaced_right_joint(rig, joint, amount):
    """For 20 ms the right arm's feedback shows one joint ``amount`` rad from where it is.

    Longer and the leash would drag the reference, and with it the simulated arm, away.
    """
    original = rig.read

    def read(side):
        row = original(side)
        if 2. < rig.now < 2.02 and side == 'right':
            shift = np.zeros(7)
            shift[joint] = amount
            row['pos'] = sdk_positions(rig.mapping, side, rig.state[side]['q']+shift)
        return row
    rig.read = read


@pytest.mark.parametrize('joint,amount,limits,brakes', [
    (0, .055, None, True),  # the usual 0.050 rad
    (0, .055, (.060, .060, .060, .060, .050, .050, .050), False),
    (3, .055, (.060, .060, .060, .060, .050, .050, .050), False),
    (0, .065, (.060, .060, .060, .060, .050, .050, .050), True),
    (4, .055, (.060, .060, .060, .060, .050, .050, .050), True),  # the wrist keeps 0.050 rad
])
def test_session_may_raise_the_tracking_limit_of_joints_one_to_four(monkeypatch, joint, amount, limits, brakes):
    rig = Rig(monkeypatch)
    rig.leader = offset(rig, 3.)
    rig.events = [(.05, 'resume'), (2.5, 'finish')]
    displaced_right_joint(rig, joint, amount)
    result = rig.run(**({} if limits is None else dict(tracking_error_rad=limits)))
    assert result['completed'] == (not brakes), result
    assert result['tracking_error_limit_rad'] == list(limits or (.050,)*7)
    if brakes:
        assert 'right: excessive POSITION tracking error' in result['failure']
    rig.assert_released()


@pytest.mark.parametrize('limits', [
    (.091, .060, .060, .060, .050, .050, .050), (.060, .060, .076, .060, .050, .050, .050),
    (.060, .060, .060, .060, .051, .050, .050), (.060, .060, .060, .060, .050, .050),
    (.060, .060, .060, float('nan'), .050, .050, .050), (.009, .060, .060, .060, .050, .050, .050)])
def test_tracking_limit_outside_its_ceiling_is_rejected_before_acquisition(monkeypatch, limits):
    rig = Rig(monkeypatch)
    rig.events = [(.05, 'resume')]
    result = rig.run(tracking_error_rad=limits)
    assert not result['completed'] and 'Tracking-error limits need seven values' in result['failure']
    assert rig.commands == [] and all(state['started'] == 0 for state in rig.state.values())
