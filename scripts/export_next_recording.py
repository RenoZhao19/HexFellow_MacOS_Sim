"""Export causal 100 Hz NEXT episodes from raw command/feedback events."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from hexfellow_deploy.next.export import export_recordings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, nargs='+', help='One or more separate next_raw directories')
    p.add_argument('--output', type=Path, required=True, help='New output directory')
    p.add_argument('--split', choices=['train', 'validation', 'test'], required=True)
    p.add_argument('--hz', type=float, default=100.)
    p.add_argument('--max-age-s', type=float, default=.025)
    p.add_argument('--max-skew-s', type=float, default=.01)
    p.add_argument('--max-source-gap-s', type=float, default=.025,
                   help='Split histories at longer source-feedback arrival gaps')
    p.add_argument('--min-samples', type=int, default=50)
    p.add_argument('--free-motion-reviewed', action='store_true',
                   help='Operator has reviewed hardware recording as contact-free; required for training admission')
    args = p.parse_args()
    quality = export_recordings(args.source, args.output, split=args.split,
        free_motion_reviewed=args.free_motion_reviewed, hz=args.hz, max_age_s=args.max_age_s,
        max_skew_s=args.max_skew_s, max_source_gap_s=args.max_source_gap_s,
        min_samples=args.min_samples)
    print(json.dumps(dict(episodes=len(quality['episodes']), training_admitted=quality['training_admitted'],
                         invalid_rows=quality['invalid_rows'], output=str(args.output))))
    return 0 if quality['export_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
