"""Export causal 100 Hz NEXT episodes from raw command/feedback events."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from hexfellow_deploy.next.events import export_episode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='next_raw directory')
    p.add_argument('--output', type=Path, required=True, help='New output directory')
    p.add_argument('--split', choices=['train', 'validation', 'test'], required=True)
    p.add_argument('--hz', type=float, default=100.)
    p.add_argument('--max-age-s', type=float, default=.025)
    p.add_argument('--max-skew-s', type=float, default=.01)
    p.add_argument('--min-samples', type=int, default=50)
    p.add_argument('--free-motion-reviewed', action='store_true',
                   help='Operator has reviewed hardware recording as contact-free; required for training admission')
    args = p.parse_args()
    quality = export_episode(args.source, args.output, hz=args.hz, max_age_s=args.max_age_s,
                             max_skew_s=args.max_skew_s, min_samples=args.min_samples)
    admitted = quality['metadata']['backend'] == 'simulation' or args.free_motion_reviewed
    manifest = dict(kind='next_aligned_suite', schema_version=2, split_role=args.split,
        completed=bool(quality['episodes']) and admitted, free_motion_reviewed=admitted,
        quality_path='quality.json', episodes=[dict(name=Path(row['path']).stem,
            data_path=row['path'], accepted=admitted) for row in quality['episodes']])
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(episodes=len(quality['episodes']), training_admitted=manifest['completed'],
                         invalid_rows=quality['invalid_rows'], output=str(args.output))))
    return 0 if quality['episodes'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
