"""Export separate raw recordings into one audited training/validation suite."""
import gzip
import hashlib
import json
from pathlib import Path

from .events import export_episode


def _event_digest(path):
    """Identify copied recordings independently of gzip headers or file names."""
    digest = hashlib.sha256()
    with gzip.open(path/'events.jsonl.gz', 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def export_recordings(sources, output, *, split, free_motion_reviewed=False,
                      hz=100., max_age_s=.025, max_skew_s=.01,
                      max_source_gap_s=.025, min_samples=50):
    """Preserve source/session boundaries while assembling a trainable suite.

    Hardware exports remain inspectable but unadmitted until the operator has
    reviewed free motion. Host-arrival alignment does not establish acquisition
    simultaneity, transport-delay correction, or actual command application.
    A successful export never authorizes another hardware motion.
    """
    if split not in ('train', 'validation', 'test'):
        raise ValueError('split must be train, validation, or test')
    if isinstance(sources, (str, Path)):
        sources = [sources]
    sources = [Path(path).resolve() for path in sources]
    output = Path(output)
    if not sources or len(set(sources)) != len(sources):
        raise ValueError('Provide distinct raw recording directories')
    if output.exists():
        raise FileExistsError(output)
    # Validate every input before creating output. An interrupted later export
    # has no completed manifest and therefore cannot be admitted by the trainer.
    identities, seen, contract = [], set(), None
    for source in sources:
        metadata = json.loads((source/'metadata.json').read_text())
        if (not metadata.get('closed') or metadata.get('dropped_rows')
                or metadata.get('writer_error') or metadata.get('feedback_capture_error')):
            raise ValueError(f'Incomplete/dropped recording: {source}')
        if metadata.get('training_eligible') is False:
            raise ValueError(f'Recording not admitted (pilot or incomplete run): {source}')
        identity = (metadata['backend'], metadata.get('controller_mode'),
                    tuple(metadata['joint_names']))
        if contract is not None and identity != contract:
            raise ValueError('Cannot combine different backends, controller modes, or joint orders')
        contract = identity
        sha = _event_digest(source)
        if sha in seen:
            raise ValueError(f'Duplicate recording contents: {source}')
        seen.add(sha)
        identities.append(dict(source=str(source), events_sha256=sha, metadata=metadata))

    reports, episodes = [], []
    for index, (source, identity) in enumerate(zip(sources, identities)):
        relative = Path('.') if len(sources) == 1 else Path(f'recording_{index:04d}')
        report = export_episode(source, output/relative, hz=hz, max_age_s=max_age_s,
            max_skew_s=max_skew_s, max_source_gap_s=max_source_gap_s, min_samples=min_samples)
        reports.append(dict(**identity, quality_path=str(relative/'quality.json'),
                            episodes=len(report['episodes']), rows=report['rows'],
                            invalid_rows=report['invalid_rows'], timing=report['timing']))
        episodes.extend(dict(row, path=str(relative/row['path']), source_index=index,
                             source_events_sha256=identity['events_sha256'])
                        for row in report['episodes'])

    reviewed = contract[0] == 'simulation' or bool(free_motion_reviewed)
    complete = all(report['episodes'] for report in reports)
    admitted = bool(complete and reviewed)
    # Retain the established single-recording quality fields for compatibility.
    quality = report.copy() if len(reports) == 1 else dict(
        schema_version=3, hz=hz, max_age_s=max_age_s, max_skew_s=max_skew_s,
        max_source_gap_s=max_source_gap_s,
        alignment='per-arm causal zero-order hold; hardware SDK receipt is not motor application',
        metadata=dict(backend=contract[0], controller_mode=contract[1],
                      joint_names=list(contract[2]), closed=True,
                      dropped_rows=0, writer_error=None),
        timing_scope='per-source export candidates; hardware intervals are host arrivals, not acquisition jitter')
    quality.update(episodes=episodes, sources=reports,
        rows=sum(item['rows'] for item in reports),
        invalid_rows=sum(item['invalid_rows'] for item in reports),
        export_complete=bool(complete), training_admitted=admitted,
        manifest_path=str((output/'manifest.json').resolve()))
    manifest = dict(kind='next_aligned_suite', schema_version=3, split_role=split,
        completed=admitted, free_motion_reviewed=reviewed, quality_path='quality.json',
        source_recordings=[dict(source=item['source'], events_sha256=item['events_sha256'])
                           for item in identities],
        episodes=[dict(name=f'episode_{i:04d}', data_path=row['path'], accepted=admitted)
                  for i, row in enumerate(episodes)])
    (output/'quality.json').write_text(json.dumps(quality, indent=2)+'\n')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return quality
