import json
from types import SimpleNamespace

import numpy as np
import pytest

from hexfellow_deploy.next.events import EpisodeLog, export_episode, read_events
from hexfellow_deploy.next.direct import DirectJointReference
from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.robotics.control.mit_command import MitCommand


def test_background_contact_does_not_reject_free_arm_motion():
    from hexfellow_deploy.next.events import has_robot_contact
    robot = [False, False, True]
    table_apple = SimpleNamespace(dist=-.001, geom1=0, geom2=1)
    table_arm = SimpleNamespace(dist=-.001, geom1=0, geom2=2)
    assert not has_robot_contact([table_apple], robot)
    assert has_robot_contact([table_apple, table_arm], robot)


def mit(position=0., velocity=.2, t=0.):
    return MitCommand(tuple(JOINTS[1:]), np.full(14, position), np.full(14, velocity),
                      np.full(14, 3.), np.full(14, 20.), np.full(14, 2.), t)


def feedback(log, t, cid=None, sides=('left', 'right'), **kw):
    for side in sides:
        log.feedback(arm=side, sample_time=t, receive_time=t, q=np.zeros(7),
                     qdot=np.zeros(7), tau_motor=np.full(7, 7.), command_id=cid, **kw)


def test_exact_application_at_boundary_and_complete_fields(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='simulation')
    log.command(0, mit(), 0., np.full(14, .9))
    log.applied(0, 0.)
    feedback(log, .01, 0)
    feedback(log, .02, 0)  # last state before next command at the same simulation time
    log.command(1, mit(.1, .0, .02), .02)
    log.applied(1, .02)
    feedback(log, .03, 1)
    log.close()
    report = export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    assert report['invalid_rows'] == 0
    with np.load(tmp_path/'out/episode_0000.npz') as data:
        np.testing.assert_array_equal(data['command_id_left'], [0, 0, 1])
        np.testing.assert_array_equal(data['q_cmd'], data['q_ref'])
        np.testing.assert_allclose(data['qdot_ref'][:, 0], [.2, .2, 0.])
        np.testing.assert_allclose(data['tau_motor'], 7.)  # never substitute PD torque
        np.testing.assert_allclose(data['tau_ff'], 3.)
        assert data['application_confirmed_right'].all()
        assert data['valid_mask'].all()


def test_hardware_pairing_uses_feedback_time_not_grid_and_keeps_arms_independent(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    log.command(0, mit(), 0.)
    log.applied(0, 0., confirmed=False)
    log.command(1, mit(.1, 0., .012), .012)
    log.applied(1, .012, arm='left', confirmed=False)
    log.applied(1, .025, arm='right', confirmed=False)
    feedback(log, .01, sides=('left',))
    feedback(log, .011, sides=('right',))
    feedback(log, .02, sides=('left',))
    feedback(log, .02, sides=('right',))
    feedback(log, .03)
    log.close()
    export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    with np.load(tmp_path/'out/episode_0000.npz') as data:
        np.testing.assert_array_equal(data['command_id_left'], [1, 1])
        np.testing.assert_array_equal(data['command_id_right'], [0, 1])
        assert not data['application_confirmed_left'].any()


@pytest.mark.parametrize('invalid', ['gap', 'missing_torque', 'contact', 'saturated'])
def test_invalid_rows_split_histories(tmp_path, invalid):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='simulation')
    log.command(0, mit(), 0.)
    log.applied(0, 0.)
    feedback(log, .01, 0)
    if invalid != 'gap':
        for side in ('left', 'right'):
            log.feedback(arm=side, sample_time=.02, receive_time=.02, q=np.zeros(7),
                qdot=np.zeros(7), tau_motor=None if invalid == 'missing_torque' else np.zeros(7),
                command_id=0, flags={invalid: True} if invalid in ('contact', 'saturated') else {})
    feedback(log, .03, 0)
    log.close()
    result = export_episode(tmp_path/'raw', tmp_path/'out', max_age_s=.005, min_samples=1)
    assert result['invalid_rows'] == 1
    assert len(result['episodes']) == 2


def test_no_command_receipt_is_not_application(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    log.command(0, mit(), 0.)
    feedback(log, .01)
    log.close()
    assert not export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)['episodes']


def test_fault_and_incomplete_recordings_cannot_leak_to_training(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='simulation')
    log.command(0, mit(), 0.)
    log.applied(0, 0.)
    feedback(log, .01, 0)
    log.event('fault', time_s=.02, reason='stop test')
    feedback(log, .02, 0)
    with pytest.raises(ValueError, match='Incomplete'):
        export_episode(tmp_path/'raw', tmp_path/'before_close')
    log.close()
    result = export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    assert result['episodes'][0]['samples'] == 1


@pytest.mark.parametrize('writer_process', [False, True])
def test_raw_evidence_is_exclusive_and_snapshots_are_copied(tmp_path, writer_process):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='simulation', writer_process=writer_process)
    target = np.zeros(14)
    log.command(0, mit(), 0., target)
    target[:] = 9
    log.close()
    assert list(read_events(tmp_path/'raw'))[0]['q_target'] == [0.]*14
    with pytest.raises(FileExistsError):
        EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='simulation')


def test_process_writer_exports_same_events_and_propagates_errors(tmp_path):
    import json
    import os
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='simulation', writer_process=True)
    assert log.worker.pid != os.getpid()
    for i in range(100):
        log.command(i, mit(), i*.01)
        log.applied(i, i*.01)
        feedback(log, i*.01+.001, i)
    log.close()
    assert not log.worker.is_alive()
    result = export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    assert sum(e['samples'] for e in result['episodes']) >= 98
    assert log.counts == {'command': 100, 'applied': 100, 'feedback': 200}
    assert not log.dropped and not log.error

    broken = EpisodeLog(tmp_path/'broken', JOINTS[1:], backend='hardware', writer_process=True)
    broken.event('unsupported', value={1, 2})  # Picklable, but not JSON serializable.
    assert broken._failed.wait(5)
    with pytest.raises(RuntimeError, match='writer process failed'):
        broken.event('command', command_id=2)
    with pytest.raises(RuntimeError):
        broken.close()
    meta = json.loads((tmp_path/'broken/metadata.json').read_text())
    assert meta['writer_error']
    with pytest.raises(ValueError, match='Incomplete/dropped'):
        export_episode(tmp_path/'broken', tmp_path/'bad_out')


def test_process_writer_crash_cannot_silently_accept_more_rows(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware', writer_process=True)
    log.worker.terminate()
    log.worker.join(5)
    with pytest.raises(RuntimeError, match='writer process failed'):
        log.event('command', command_id=0)
    with pytest.raises(RuntimeError):
        log.close()
    assert log.metadata['writer_error']


def test_process_writer_detects_queue_feeder_dropped_rows(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware', writer_process=True)
    # A multiprocessing feeder otherwise prints a pickle error and drops this
    # record without notifying the producer. Never admit that file for training.
    log.event('unsupported', callback=lambda: None)
    with pytest.raises(RuntimeError, match='received 0 of 1 enqueued rows'):
        log.close()
    assert log.metadata['writer_error']


def test_native_partial_sdk_receipts_are_per_arm_and_not_application(tmp_path):
    pytest.importorskip('hex_device')
    import threading
    from hexfellow_deploy.native import NativeDriver
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    gates = {s: SimpleNamespace(lock=threading.RLock(), first_dispatch=None)
             for s in ('left', 'right', 'base')}
    gates['left'].first_dispatch = dict(sequence=5, sdk_send_returned=1.)
    driver = object.__new__(NativeDriver)
    driver.endpoint = SimpleNamespace(direct_gates=gates, check_fixed_lift=lambda state: None)
    driver.state, driver.next_events, driver._next_receipts = None, log, set()
    assert driver.acknowledgement(5) is None
    gates['right'].first_dispatch = dict(sequence=5, sdk_send_returned=1.01)
    gates['base'].first_dispatch = dict(sequence=5, sdk_send_returned=1.02)
    assert driver.acknowledgement(5) is not None
    assert driver.acknowledgement(5) is not None
    log.close()
    rows = list(read_events(tmp_path/'raw'))
    assert [(r['kind'], r['arm'], r['time_s']) for r in rows] == [
        ('sdk_accepted', 'left', 1.), ('sdk_accepted', 'right', 1.01)]


def controller(**kwargs):
    model = SimpleNamespace(lowerPositionLimit=np.full(15, -2.), upperPositionLimit=np.full(15, 2.),
                            velocityLimit=np.ones(15))
    profile = SimpleNamespace(arm_velocity_rad_s=np.ones(14), arm_acceleration_rad_s2=np.ones(14),
                              mit_servo=SimpleNamespace(kp=np.ones(14)*20, kd=np.ones(14)*2))
    return DirectJointReference(model, profile, SimpleNamespace(evaluate=lambda q: np.ones(15)*3),
                                np.zeros(15), **kwargs)


def test_direct_velocity_policy_is_not_position_difference():
    c = controller(velocity_mode='zero')
    z = np.zeros(15)
    c.command(0., z, z, z, z, z)
    q = z.copy(); q[1] = .001
    v = z.copy(); v[1] = .1
    result = c.command(.01, q, v, z, z, z)
    assert result.position[0] == .001
    assert result.velocity[0] == 0
    assert result.torque_ff[0] == 3


@pytest.mark.parametrize('case', ['jump', 'position', 'speed', 'lift', 'clock'])
def test_direct_admission_rejects_bad_references(case):
    c = controller()
    z = np.zeros(15)
    c.command(0., z, z, z, z, z)
    q, v = z.copy(), z.copy()
    if case == 'jump': q[1] = .1
    if case == 'position': q[1] = 3.
    if case == 'speed': v[1] = 2.
    if case == 'lift': q[0] = .1
    with pytest.raises(ValueError):
        c.command(0. if case == 'clock' else .01, q, v, z, z, z)


def test_direct_simulation_never_solves_qp_and_exports_trainable_data(tmp_path, monkeypatch):
    import qpsolvers
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.benchmark.run import parser, run
    from hexfellow_deploy.next.evaluate import read_episode
    def forbidden(*a, **kw):
        raise AssertionError('Direct collection called IK/QP')
    monkeypatch.setattr(qpsolvers, 'solve_qp', forbidden)
    monkeypatch.setattr(UMIPinkIK, 'step', forbidden)
    monkeypatch.setattr(UMIPinkIK, 'initialize_reference', forbidden)
    args = parser().parse_args(['--output', str(tmp_path/'run'), '--solver', 'direct',
                               '--trajectory', 'joint_curve', '--distance', '.01', '--speed', '.03', '--hz', '100'])
    result = run(args)
    assert result['completed'], result['failure']
    export_episode(tmp_path/'run/plant/next_raw', tmp_path/'aligned')
    ep = read_episode(tmp_path/'aligned/episode_0000.npz', list(JOINTS[1:]), .01)
    assert ep['features'].shape[1] == 42
    with np.load(tmp_path/'run/plant/next_data.npz') as data:
        assert np.array_equal(data['q_ref'], data['q_cmd'])
        assert not data['qdot_ref'].any()
        assert data['valid_mask'].all()


def device_frames(log, side, lag, skip=()):
    """Robot frames every 4 ms on its own clock, received after a varying delay."""
    rng = np.random.default_rng(3)
    for k in range(30):
        jitter = 0. if k == 7 else rng.uniform(0., .003)
        if k in skip:
            continue
        elapsed = k*.004
        received = 100.005+elapsed+lag+jitter
        stamp = 5000*10**9+k*4_000_000  # unrelated epoch
        log.feedback(arm=side, sample_time=received, receive_time=received,
                     device_time={'s': stamp//10**9, 'ns': stamp % 10**9},
                     q=np.full(7, 2.*elapsed), qdot=np.full(7, 2.), tau_motor=np.full(7, 1.+elapsed))


def position_commands(log, count=12):
    for cid in range(count):
        t = 100.+cid*.01
        log.event('command', command_id=cid, t_generated=t, t_submit=t,
                  q_target_available=True, q_target=[cid*.1]*14, q_ref=[cid*.1]*14)
        for side in ('left', 'right'):
            log.applied(cid, t+.001, arm=side, confirmed=False, wire_q_ref=[cid*.1]*7)


@pytest.mark.parametrize('declared', [True, False])
def test_hardware_frames_are_interpolated_on_the_robot_clock(tmp_path, declared):
    metadata = {'controller_mode': 'native_position'}
    if declared:
        metadata['feedback_sampling'] = 'device_frames'
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware', metadata=metadata)
    position_commands(log)
    lags = {'left': .001, 'right': .002}
    for side, lag in lags.items():
        device_frames(log, side, lag)
    log.close()
    quality = export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    assert quality['time_basis'] == 'device_monotonic'
    assert quality['invalid_rows'] == 0 and quality['rows'] == 12
    assert quality['frames']['left']['count'] == 30
    np.testing.assert_allclose(quality['frames']['left']['median_interval_ms'], 4.)
    with np.load(tmp_path/'out/episode_0000.npz') as data:
        grid = data['time_s']
        np.testing.assert_allclose(np.diff(grid), .01)
        for side, part in (('left', slice(0, 7)), ('right', slice(7, 14))):
            # Receive jitter and the 4 ms/10 ms beat leave no trace: values follow
            # the robot's own sample times, placed by the smallest receive delay.
            elapsed = grid-100.005-lags[side]
            np.testing.assert_allclose(data['q'][:, part], np.tile(2.*elapsed[:, None], 7), atol=1e-9)
            np.testing.assert_allclose(data['tau_motor'][:, part], np.tile(1.+elapsed[:, None], 7), atol=1e-9)
            np.testing.assert_allclose(data['qdot'][:, part], 2.)
            np.testing.assert_array_equal(data['command_id_'+side], np.arange(12))
            assert np.all(data['command_accept_time_'+side] <= grid)
        np.testing.assert_allclose(data['q_cmd'][:, 0], np.arange(12)*.1)
        assert not data['application_confirmed_left'].any()


@pytest.mark.parametrize('faulted', [True, False])
def test_position_fault_keeps_only_frames_before_the_last_send(tmp_path, faulted):
    metadata = {'controller_mode': 'native_position', 'feedback_sampling': 'device_frames'}
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware', metadata=metadata)
    position_commands(log, 11)  # last send receipt at 100.101
    device_frames(log, 'left', .001)
    device_frames(log, 'right', .002)
    # The gate may already have braked on the wire when the control loop logs the fault.
    log.event('fault' if faulted else 'stop', time_s=100.119, reason='late' if faulted else None)
    log.close()
    quality = export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    assert quality['episodes'] == [dict(path='episode_0000.npz', samples=9 if faulted else 11)]
    with np.load(tmp_path/'out/episode_0000.npz') as data:
        # No kept row reads a frame after the last send, not even through interpolation.
        assert (data['time_s'][-1] < 100.095) == faulted
        np.testing.assert_array_equal(data['command_id_left'], np.arange(len(data['time_s'])))


def test_hardware_frame_gap_splits_and_declared_frames_need_device_stamps(tmp_path):
    metadata = {'controller_mode': 'native_position', 'feedback_sampling': 'device_frames'}
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware', metadata=metadata)
    position_commands(log)
    device_frames(log, 'left', .001, skip=range(10, 19))  # 40 ms without left frames
    device_frames(log, 'right', .002)
    log.close()
    quality = export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    assert len(quality['episodes']) == 2 and quality['invalid_rows'] == 4
    with np.load(tmp_path/'out/episode_0000.npz') as first, np.load(tmp_path/'out/episode_0001.npz') as second:
        assert first['time_s'][-1] < 100.006+9*.004 and second['time_s'][0] > 100.006+19*.004

    log = EpisodeLog(tmp_path/'unstamped', JOINTS[1:], backend='hardware', metadata=metadata)
    position_commands(log)
    feedback(log, 100.01)
    feedback(log, 100.02)
    log.close()
    with pytest.raises(ValueError, match='device timestamps'):
        export_episode(tmp_path/'unstamped', tmp_path/'rejected', min_samples=1)
