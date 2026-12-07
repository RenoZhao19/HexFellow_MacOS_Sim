"""Offline replay must preserve sample timing and joint identity."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('next_preview', Path(__file__).resolve().parents[1]/'scripts/preview_next_trajectories.py')
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


def test_replay_never_selects_future_sample():
    times = np.array([.01, .02, .04])
    assert [preview.sample_index(times, t) for t in [-1, .01, .019, .02, .039, 1]] == [0, 0, 0, 1, 1, 2]


@pytest.mark.parametrize('fault', ['duplicate_time', 'missing_joint', 'nan', 'shape'])
def test_bad_recordings_are_rejected(tmp_path, fault):
    rows = dict(time_s=np.array([.01, .02]), joint_names=np.array([f'j{i}' for i in range(14)]),
                q=np.zeros((2, 14)), q_cmd=np.ones((2, 14)))
    if fault == 'duplicate_time':
        rows['time_s'][1] = .01
    elif fault == 'missing_joint':
        rows['joint_names'][1] = rows['joint_names'][0]
    elif fault == 'nan':
        rows['q_cmd'][0, 0] = np.nan
    else:
        rows['q'] = np.zeros((2, 13))
    path = tmp_path/'bad.npz'
    np.savez(path, **rows)
    with pytest.raises(ValueError):
        preview.load_episode(path)


def test_recorded_reference_is_preserved(tmp_path):
    path = tmp_path/'valid.npz'
    reference = np.arange(28).reshape(2, 14)/100
    np.savez(path, time_s=[.01, .02], joint_names=[f'j{i}' for i in range(14)],
             q=np.zeros((2, 14)), q_cmd=reference)
    rows = preview.load_episode(path)
    np.testing.assert_array_equal(rows['q_cmd'], reference)
    np.testing.assert_array_equal(rows['q'], np.zeros((2, 14)))


def test_direct_plan_uses_planner_and_zero_based_time_not_old_feedback(tmp_path):
    import json
    from hexfellow_deploy.robot.joints import JOINTS
    episode = tmp_path/'episode'
    (episode/'plant').mkdir(parents=True)
    initial = [0.3] + [0.]*14
    target = initial.copy()
    target[1] = 1.
    plan = dict(duration_s=2., segments=[dict(start_s=0., duration_s=1., initial=initial, target=target)])
    (episode/'metadata.json').write_text('{}')
    (episode/'plan.json').write_text(json.dumps(plan))
    recorded = dict(time_s=np.array([100., 101.]), joint_names=np.array(JOINTS[1:]),
                    q=np.full((2, 14), -10.), q_cmd=np.full((2, 14), -20.))
    rows, provenance = preview.planned_rows(episode/'plant/next_data.npz', recorded)
    np.testing.assert_allclose(rows['time_s'][[0, 50, 100, 200]], [0., .5, 1., 2.])
    np.testing.assert_allclose(rows['q'][[0, 50, 100, 200], 0], [0., .5, 1., 1.])
    np.testing.assert_array_equal(rows['q'], rows['q_cmd'])
    np.testing.assert_array_equal(rows['q'][:, 1:], 0.)
    assert provenance['parameters'] == plan


def test_j5_half_turn_preserves_downstream_local_references(tmp_path):
    import json
    from hexfellow_deploy.robot.joints import JOINTS

    episode = tmp_path/'episode'
    (episode/'plant').mkdir(parents=True)
    initial = np.zeros(15)
    initial[0] = .3
    initial[[5, 12]] = [-1.9, 1.9]
    initial[[6, 7, 13, 14]] = [.2, -.1, -.4, .3]
    goal = initial.copy()
    goal[[5, 12]] += [.14, -.14]
    goal[[6, 13]] += [-.1, .1]
    plan = dict(duration_s=1., segments=[dict(start_s=0., duration_s=1., initial=initial.tolist(), target=goal.tolist())])
    (episode/'metadata.json').write_text('{}')
    (episode/'plan.json').write_text(json.dumps(plan))
    path = episode/'plant/next_data.npz'
    source = dict(joint_names=np.array(JOINTS[1:]))
    original, _ = preview.planned_rows(path, source)
    flipped, provenance = preview.planned_rows(path, source, flip_j5=True)
    expected = np.zeros(14)
    expected[[4, 11]] = [np.pi, -np.pi]
    np.testing.assert_allclose(flipped['q_cmd'], original['q_cmd']+expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(flipped['time_s'], original['time_s'])
    assert provenance['j5_offset_rad'] == [np.pi, -np.pi]
    preserved, provenance = preview.planned_rows(path, source, flip_j5=True, preserve_tool_axes=True)
    revised = flipped['q_cmd'].copy()
    revised[:, [5, 6, 12, 13]] *= -1.
    np.testing.assert_array_equal(preserved['q_cmd'], revised)
    np.testing.assert_array_equal(preserved['time_s'], original['time_s'])
    assert provenance['preserve_tool_axes_after_j5']


def test_planning_gallery_is_not_labeled_as_measured(tmp_path):
    preview.write_gallery(tmp_path, [dict(mode='planned')], tmp_path/'manifest.json')
    page = (tmp_path/'index.html').read_text()
    assert 'NEXT 直接关节规划预览' in page
    assert '左侧视角 A，右侧视角 B' in page
    assert '右：同一次仿真记录的关节运动 q' not in page


def make_collection(tmp_path):
    import hashlib
    import json
    (tmp_path/'collection.json').write_text(json.dumps(dict(completed=True, split_seconds={'train':60,'validation':60})))
    for split in ('train', 'validation'):
        root = tmp_path/split
        (root/'episode/plant').mkdir(parents=True)
        spec = root/'spec.json'
        spec.write_text('{"seed": 707}')
        (root/'episode/metadata.json').write_text(json.dumps({'trajectory_spec': {'seed':707}}))
        row = dict(name='episode', accepted=True, data_path='episode/plant/next_data.npz',
                   metadata_path='episode/metadata.json', spec_path='spec.json',
                   spec_sha256=hashlib.sha256(spec.read_bytes()).hexdigest())
        (root/'manifest.json').write_text(json.dumps(dict(completed=True, episodes=[row])))


def test_collection_root_loads_both_splits_with_correct_paths(tmp_path):
    make_collection(tmp_path)
    source, rows = preview.load_collection(tmp_path)
    assert source == tmp_path/'collection.json'
    assert [r['name'] for r in rows] == ['train/episode', 'validation/episode']
    for row, split in zip(rows, ['train','validation']):
        assert Path(row['data_path']) == tmp_path/split/'episode/plant/next_data.npz'
    _, single = preview.load_collection(tmp_path/'train')
    assert len(single) == 1 and single[0]['name'] == 'episode'


@pytest.mark.parametrize('target', ['spec.json', 'episode/metadata.json'])
def test_collection_rejects_changed_or_mismatched_plan(tmp_path, target):
    make_collection(tmp_path)
    (tmp_path/'train'/target).write_text('{}')
    with pytest.raises(ValueError):
        preview.load_collection(tmp_path)


def test_hardware_gallery_admits_alignment_and_recording_separately(tmp_path, monkeypatch):
    module_path = Path(__file__).resolve().parents[1]/'scripts/next_preview_recording.py'
    spec = importlib.util.spec_from_file_location('next_preview_recording', module_path)
    hardware = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hardware)
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping

    initial = np.zeros(14)
    goal = np.r_[np.ones(7)*.20, np.ones(7)*-.40]
    t, q = hardware.approach(initial, goal)
    assert q[1, 0] > 0 and q[1, 7] < 0
    np.testing.assert_allclose(q[:, 0], -q[:, 7]/2, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(q[-1], goal)
    assert np.rad2deg(np.max(abs(np.diff(q, axis=0)/np.diff(t)[:, None]))) <= 5.

    mapping = SimpleNamespace(sha256='reviewed', effective_review={'mapping_checked': True},
                              data={'next_position_mapping_review': {'evidence': 'fixture'}})
    monkeypatch.setattr(RobotMapping, 'load', lambda path: mapping)
    plan = dict(index=0, t=np.array([0., .01]), q=np.zeros((2, 14)), lift=.3,
                plant=tmp_path/'plant.mjb', provenance={})
    entry = dict(index=0, name='train/episode_000', source_manifest=tmp_path/'train'/'manifest.json')
    recorder = hardware.Recorder(SimpleNamespace(recordings=tmp_path, mapping='test'), [entry], None, None)
    residual = np.zeros(14)
    residual[[1, 8]] = np.deg2rad(2.38)
    measurements = iter([(np.ones(14)*.05, .422), (np.ones(14)*.05, .422),
                         (residual, .3), (residual, .3)])
    monkeypatch.setattr(recorder, 'measure', lambda *args: next(measurements))
    monkeypatch.setattr(recorder, 'prepare', lambda index: plan)
    monkeypatch.setattr(recorder, 'move_lift', lambda target, mapping: target)
    monkeypatch.setattr(hardware, 'screen_poses', lambda *args: None)
    motions = []
    monkeypatch.setattr(recorder, 'arms', lambda directory, t, q, metadata, execute=False:
                        motions.append((directory.name, execute, metadata, t, q)))

    recorder.perform('check', 0)
    assert recorder.status()['phase'] == 'ready_to_align'
    assert motions == []
    with pytest.raises(ValueError, match='不允许'):
        recorder.submit('record', 0, True)
    with pytest.raises(ValueError, match='明确确认'):
        recorder.submit('align', 0, False)
    recorder.perform('align', 0)
    assert recorder.status()['phase'] == 'ready_to_record'
    assert motions[0][0:2] == ('check_approach', False)
    assert motions[1][0:2] == ('approach', True)
    assert motions[1][2]['setup_only'] is True
    recorder.perform('record', 0)
    assert recorder.status()['phase'] == 'recorded'
    assert motions[2][0:2] == ('replay', True)
    assert motions[2][2]['lift_measured_m'] == .3
    assert motions[2][2]['speed_scale'] == 1.
    assert 'setup_only' not in motions[2][2]
    prefix = motions[2][2]['record_from_index']
    assert prefix > 2
    np.testing.assert_array_equal(motions[2][4][0], residual)
    np.testing.assert_array_equal(motions[2][4][prefix:], plan['q'])
    np.testing.assert_allclose(motions[2][3][prefix:]-motions[2][2]['episode_start_s'], plan['t'])
