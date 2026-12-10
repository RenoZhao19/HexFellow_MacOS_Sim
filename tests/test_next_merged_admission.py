"""Keep recording-folder training compatible with aligned-suite admission checks."""
import json

import numpy as np
import pytest

from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES, STATE_FEATURE_ORDER
from hexfellow_deploy.next.evaluate import collect_paths
from hexfellow_deploy.next.train_suite import load_split, validate_split_separation


def suite(folder, role='train', *, relative='episode_0000.npz', raw_hash=None, value=0.):
    folder.mkdir(parents=True)
    path = folder / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    q = np.full((60, 14), value)
    np.savez(path, time_s=np.arange(60)*.01, q=q, qdot=q*.1,
             tau_motor=q, joint_names=np.array(HEXFELLOW_JOINT_NAMES))
    quality = dict(metadata=dict(closed=True, dropped_rows=0, writer_error=None),
                   episodes=[dict(path=relative)])
    manifest = dict(kind='next_aligned_suite', completed=True, free_motion_reviewed=True,
                    split_role=role, quality_path='quality.json',
                    episodes=[dict(data_path=relative, accepted=True)])
    if raw_hash is not None:
        manifest['source_recordings'] = [dict(events_sha256=raw_hash)]
    (folder/'quality.json').write_text(json.dumps(quality))
    (folder/'manifest.json').write_text(json.dumps(manifest))
    return folder


def rewrite(path, change):
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize('relative', ['episode_0000.npz', 'session_001/episode_0000.npz'])
def test_flat_and_nested_reviewed_episode_paths_remain_accepted(tmp_path, relative):
    source = suite(tmp_path/'export', relative=relative)
    paths, audit = collect_paths(source)
    assert paths == [(source/relative).resolve()]
    assert audit['accepted_episodes'] == 1


def test_feedback_capture_error_rejects_an_otherwise_complete_export(tmp_path):
    source = suite(tmp_path/'export')
    rewrite(source/'quality.json', lambda q: q['metadata'].update(feedback_capture_error='tap failed'))
    with pytest.raises(ValueError, match='Incomplete aligned recording'):
        collect_paths(source)


@pytest.mark.parametrize('bad_path', ['unreviewed/episode_0000.npz', '../episode_0000.npz'])
def test_same_basename_cannot_substitute_an_unreviewed_or_external_file(tmp_path, bad_path):
    source = suite(tmp_path/'export')
    rewrite(source/'manifest.json', lambda m: m['episodes'][0].update(data_path=bad_path))
    with pytest.raises(ValueError, match='Invalid aligned episode manifest'):
        collect_paths(source)


def test_quality_cannot_admit_a_path_outside_the_suite_root(tmp_path):
    source = suite(tmp_path/'export')
    rewrite(source/'manifest.json', lambda m: m['episodes'][0].update(data_path='../external.npz'))
    rewrite(source/'quality.json', lambda q: q['episodes'][0].update(path='../external.npz'))
    with pytest.raises(ValueError, match='Invalid aligned episode manifest'):
        collect_paths(source)


def test_frank_recording_folder_loads_each_role_and_separates_raw_sources(tmp_path):
    suite(tmp_path/'take_001/training', raw_hash='a'*64, value=1.)
    suite(tmp_path/'take_002/training', raw_hash='b'*64, value=2.)
    validation = suite(tmp_path/'take_003/training', role='validation', raw_hash='c'*64, value=3.)
    train_eps, train_records, _, train_audit = load_split(tmp_path, 'train', feature_order=STATE_FEATURE_ORDER)
    val_eps, val_records, _, val_audit = load_split(tmp_path, 'validation', feature_order=STATE_FEATURE_ORDER)
    assert len(train_eps) == train_audit['accepted_episodes'] == 2
    assert len(val_eps) == val_audit['accepted_episodes'] == 1
    validate_split_separation(tmp_path, tmp_path, train_records, val_records)
    # A different exported NPZ does not make a second export of the same raw take independent.
    rewrite(validation/'manifest.json', lambda m: m.update(source_recordings=[dict(events_sha256='a'*64)]))
    with pytest.raises(ValueError, match='share a raw recording'):
        validate_split_separation(tmp_path, tmp_path, train_records, val_records)


def test_direct_manifests_cannot_share_raw_sessions_even_if_npz_contents_differ(tmp_path):
    train = suite(tmp_path/'train', raw_hash='a'*64, value=1.)
    val = suite(tmp_path/'validation', role='validation', raw_hash='a'*64, value=2.)
    _, train_records, _, _ = load_split(train/'manifest.json', 'train', feature_order=STATE_FEATURE_ORDER)
    _, val_records, _, _ = load_split(val/'manifest.json', 'validation', feature_order=STATE_FEATURE_ORDER)
    with pytest.raises(ValueError, match='share a raw recording'):
        validate_split_separation(train/'manifest.json', val/'manifest.json', train_records, val_records)


def test_older_frank_exports_without_raw_hash_metadata_remain_accepted(tmp_path):
    train = suite(tmp_path/'take_train/training', value=1.)
    val = suite(tmp_path/'take_val/training', role='validation', value=2.)
    _, train_records, _, _ = load_split(train, 'train', feature_order=STATE_FEATURE_ORDER)
    _, val_records, _, _ = load_split(val, 'validation', feature_order=STATE_FEATURE_ORDER)
    validate_split_separation(tmp_path, tmp_path, train_records, val_records)
