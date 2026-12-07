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


def test_variable_feedback_delay_preserves_coherent_samples_and_clock_provenance(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    log.command(0, mit(), 0.)
    log.applied(0, 0., confirmed=False)
    # Command 1 was sent after sample 0 was acquired but before it arrived.
    # A host receipt association must never be advertised as motor application.
    log.command(1, mit(.1, t=.014), .014)
    log.applied(1, .015, confirmed=False)
    arrivals = [.018, .029, .031, .048]
    for i, arrived in enumerate(arrivals):
        for side in ('left', 'right'):
            log.feedback(arm=side, sample_time=arrived, receive_time=arrived,
                device_time={'seconds': 100, 'nanoseconds': i*10_000_000},
                sdk_time={'s': 200, 'ns': i*10_000_000}, frame_sequence=50+i,
                q=np.full(7, i), qdot=np.full(7, i+10), tau_motor=np.full(7, i+20))
    log.close()
    report = export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    with np.load(tmp_path/'out/episode_0000.npz', allow_pickle=False) as data:
        np.testing.assert_allclose(data['time_s'], [.02, .03, .04])
        np.testing.assert_array_equal(data['feedback_source_index_left'], [0, 1, 2])
        np.testing.assert_array_equal(data['feedback_frame_sequence_right'], [50, 51, 52])
        np.testing.assert_array_equal(data['device_monotonic_ns_left'],
                                      [100_000_000_000, 100_010_000_000, 100_020_000_000])
        np.testing.assert_array_equal(data['sdk_timestamp_ns_right'],
                                      [200_000_000_000, 200_010_000_000, 200_020_000_000])
        np.testing.assert_allclose(data['feedback_receive_time_left'], arrivals[:3])
        np.testing.assert_allclose(data['q'][:, 0], [0, 1, 2])
        np.testing.assert_allclose(data['qdot']-data['q'], 10)
        np.testing.assert_allclose(data['tau_motor']-data['q'], 20)
        assert (data['command_id_left'] == 1).all()
        assert (data['command_association_left'] == 'host_receipt_only').all()
        assert not data['application_confirmed_left'].any()
    assert report['timing']['left']['raw_device_clock_grid_rows'] == 3
    assert report['timing']['left']['source_interval_s']['maximum'] == pytest.approx(.017)


def test_old_sdk_timestamp_is_not_relabelled_as_raw_device_clock(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    log.command(0, mit(), 0.)
    log.applied(0, 0., confirmed=False)
    feedback(log, .01, device_time={'s': 12, 'ns': 345})
    log.close()
    metadata_path = tmp_path/'raw/metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata['schema_version'] = 2
    metadata_path.write_text(json.dumps(metadata))
    export_episode(tmp_path/'raw', tmp_path/'out', min_samples=1)
    with np.load(tmp_path/'out/episode_0000.npz', allow_pickle=False) as data:
        assert (data['device_monotonic_ns_left'] == -1).all()
        assert (data['sdk_timestamp_ns_left'] == -1).all()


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


def test_raw_evidence_is_exclusive_and_snapshots_are_copied(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='simulation')
    target = np.zeros(14)
    log.command(0, mit(), 0., target)
    target[:] = 9
    log.close()
    assert list(read_events(tmp_path/'raw'))[0]['q_target'] == [0.]*14
    with pytest.raises(FileExistsError):
        EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='simulation')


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
