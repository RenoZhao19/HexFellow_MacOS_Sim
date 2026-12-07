"""Exercise export admission, raw timing and per-recording model histories."""
import gzip
import json
import shutil

import numpy as np
import pytest

from hexfellow_deploy.next.checkpoint import STATE_FEATURE_ORDER
from hexfellow_deploy.next.events import EpisodeLog, export_episode
from hexfellow_deploy.next.export import export_recordings
from hexfellow_deploy.next.evaluate import collect_paths
from hexfellow_deploy.next.train_suite import load_split, build_dataset, validate_split_separation
from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.robotics.control.mit_command import MitCommand


def raw_recording(path, *, backend='hardware', offset=0., times=None, metadata=None):
    times = np.arange(70)*.01 if times is None else np.asarray(times)
    log = EpisodeLog(path, JOINTS[1:], backend=backend, metadata=metadata)
    command = MitCommand(tuple(JOINTS[1:]), np.zeros(14), np.zeros(14),
                         np.zeros(14), np.ones(14), np.ones(14), 0.)
    log.command(0, command, 0.)
    log.applied(0, 0., confirmed=backend == 'simulation')
    for i, t in enumerate(times):
        for side, arm_offset in [('left', 0.), ('right', 100.)]:
            q = np.arange(7)+i+offset+arm_offset
            log.feedback(arm=side, sample_time=float(t), receive_time=float(t),
                q=q, qdot=q+10, tau_motor=q+20, frame_sequence=i+1,
                device_time=dict(seconds=10+int(round(t*1e9))//1_000_000_000,
                                 nanoseconds=int(round(t*1e9)) % 1_000_000_000))
    log.close()
    return path


def test_batch_export_loads_independent_episodes_with_coherent_arm_labels(tmp_path):
    sources = [raw_recording(tmp_path/'first'), raw_recording(tmp_path/'second', offset=7.)]
    out = tmp_path/'aligned'
    report = export_recordings(sources, out, split='train', free_motion_reviewed=True)
    assert report['training_admitted'] and report['export_complete']
    assert [row['path'] for row in report['episodes']] == [
        'recording_0000/episode_0000.npz', 'recording_0001/episode_0000.npz']
    episodes, records, names, audit = load_split(out, 'train', feature_order=STATE_FEATURE_ORDER)
    assert audit['accepted_episodes'] == 2
    dataset = build_dataset(episodes, np.zeros(28), np.ones(28), 50, .02)
    assert len(dataset) == 2*(70-50+1)  # Never form a window across session resets.
    for path in collect_paths(out)[0]:
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_allclose(data['qdot']-data['q'], 10.)
            np.testing.assert_allclose(data['tau_motor']-data['q'], 20.)
            np.testing.assert_allclose(data['q'][:, 7:]-data['q'][:, :7], 100.)
            np.testing.assert_array_equal(data['feedback_frame_sequence_left'], np.arange(70)+1)
            assert not data['application_confirmed_left'].any()


def test_single_export_retains_paths_and_hardware_review_gate(tmp_path):
    source = raw_recording(tmp_path/'raw')
    out = tmp_path/'unreviewed'
    result = export_recordings(source, out, split='validation')
    assert result['episodes'][0]['path'] == 'episode_0000.npz'
    assert result['export_complete'] and not result['training_admitted']
    with pytest.raises(ValueError, match='free-motion admission'):
        collect_paths(out)
    approved = export_recordings(source, tmp_path/'reviewed', split='validation', free_motion_reviewed=True)
    assert approved['training_admitted']


def test_simulation_export_has_existing_automatic_admission(tmp_path):
    source = raw_recording(tmp_path/'raw', backend='simulation')
    report = export_recordings([source], tmp_path/'aligned', split='test')
    assert report['training_admitted']
    assert len(collect_paths(tmp_path/'aligned')[0]) == 1


def test_gap_smaller_than_max_age_still_splits_model_histories(tmp_path):
    times = np.r_[np.arange(60)*.01, .618+np.arange(60)*.01]
    source = raw_recording(tmp_path/'raw', times=times)
    report = export_episode(source, tmp_path/'aligned', max_age_s=.1,
                            max_source_gap_s=.025, min_samples=50)
    assert len(report['episodes']) == 2
    assert report['invalid_rows'] == 2
    assert report['timing']['left']['source_gaps'] == 1
    assert report['timing']['left']['gap_grid_rows'] == 2
    first, second = [np.load(tmp_path/'aligned'/row['path']) for row in report['episodes']]
    try:
        assert first['time_s'][-1] == pytest.approx(.59)
        assert second['time_s'][0] == pytest.approx(.62)
        np.testing.assert_allclose(np.diff(second['time_s']), .01)
    finally:
        first.close(); second.close()


@pytest.mark.parametrize('mutation', ['pilot', 'incomplete', 'dropped', 'writer_error', 'capture_error'])
def test_bad_source_prevents_partial_batch_admission(tmp_path, mutation):
    first = raw_recording(tmp_path/'one')
    second = raw_recording(tmp_path/'two', offset=1.)
    meta_path = second/'metadata.json'
    meta = json.loads(meta_path.read_text())
    key, value = {'pilot': ('training_eligible', False), 'incomplete': ('closed', False),
                  'dropped': ('dropped_rows', 1), 'writer_error': ('writer_error', 'disk full'),
                  'capture_error': ('feedback_capture_error', 'clock reset')}[mutation]
    meta[key] = value
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        export_recordings([first, second], tmp_path/'out', split='train', free_motion_reviewed=True)
    assert not (tmp_path/'out').exists()
    with pytest.raises(ValueError):
        export_episode(second, tmp_path/'single')


def test_recompressed_copy_is_detected_as_duplicate(tmp_path):
    source = raw_recording(tmp_path/'raw')
    copy = tmp_path/'copied'; copy.mkdir()
    shutil.copy(source/'metadata.json', copy/'metadata.json')
    with gzip.open(source/'events.jsonl.gz', 'rb') as stream:
        original = stream.read()
    (copy/'events.jsonl.gz').write_bytes(gzip.compress(original, mtime=0))
    with pytest.raises(ValueError, match='Duplicate recording contents'):
        export_recordings([source, copy], tmp_path/'out', split='train')
    with pytest.raises(ValueError, match='distinct'):
        export_recordings([source, source/'..'/'raw'], tmp_path/'out', split='train')


def test_batch_does_not_mix_simulation_and_hardware(tmp_path):
    one = raw_recording(tmp_path/'one')
    two = raw_recording(tmp_path/'two', backend='simulation')
    with pytest.raises(ValueError, match='different backends'):
        export_recordings([one, two], tmp_path/'out', split='train')


def test_batch_with_empty_valid_segment_cannot_be_partially_admitted(tmp_path):
    one = raw_recording(tmp_path/'one')
    two = raw_recording(tmp_path/'two', times=np.arange(20)*.01)
    report = export_recordings([one, two], tmp_path/'out', split='train', free_motion_reviewed=True)
    assert not report['export_complete'] and not report['training_admitted']
    with pytest.raises(ValueError, match='free-motion admission'):
        collect_paths(tmp_path/'out')


def test_manifest_rejects_same_filename_from_unlisted_directory(tmp_path):
    one = raw_recording(tmp_path/'one')
    two = raw_recording(tmp_path/'two', offset=1.)
    out = tmp_path/'out'
    export_recordings([one, two], out, split='train', free_motion_reviewed=True)
    manifest_path = out/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['episodes'][0]['data_path'] = '../unlisted/episode_0000.npz'
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Invalid aligned episode manifest'):
        collect_paths(out)


def test_different_exports_of_same_raw_session_cannot_cross_training_split(tmp_path):
    times = np.r_[np.arange(60)*.01, .618+np.arange(60)*.01]
    source = raw_recording(tmp_path/'raw', times=times)
    train, val = tmp_path/'train', tmp_path/'val'
    export_recordings(source, train, split='train', free_motion_reviewed=True,
                      max_age_s=.1, max_source_gap_s=.025)
    export_recordings(source, val, split='validation', free_motion_reviewed=True,
                      max_age_s=.1, max_source_gap_s=.05)
    train_records = load_split(train, 'train')[1]
    val_records = load_split(val, 'validation')[1]
    assert not {r['sha256'] for r in train_records} & {r['sha256'] for r in val_records}
    with pytest.raises(ValueError, match='share a raw recording'):
        validate_split_separation(train, val, train_records, val_records)


@pytest.mark.parametrize('flag', ['motor_fault', 'missing_torque', 'parking_stop', 'ownership_lost'])
def test_capture_health_flags_cannot_enter_training(tmp_path, flag):
    source = raw_recording(tmp_path/'raw')
    with gzip.open(source/'events.jsonl.gz', 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        if row['kind'] == 'feedback':
            row['flags'][flag] = True
    with gzip.open(source/'events.jsonl.gz', 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row)+'\n')
    report = export_episode(source, tmp_path/'out')
    assert not report['episodes'] and report['invalid_rows'] == report['rows']
