#!/usr/bin/env python3
"""The NEXT models in checkpoints/: which ones the hardware estimator runs. Opens no device.

Every trained model is one folder, checkpoints/<name>/best.pt. The panel's model lists
(Compliance, Teleop force feedback) show the folders whose name does not start with "_".
This tool loads each model the way a session does, runs one prediction, and with --mark
puts "_" in front of a folder that fails and takes it off one that passes.

    .venv/bin/python scripts/next_checkpoints.py            # list
    .venv/bin/python scripts/next_checkpoints.py --mark     # list and rename

Run it with --mark after training a model into checkpoints/, or after changing the robot
assets: a gravity checkpoint stops loading when the assets no longer give its torques.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

HIDDEN = "_"


def runs_live(path):
    """Load as a session does and predict once at rest. Returns (ok, summary or None)."""
    from hexfellow_deploy.next.live import LiveTorqueEstimator, checkpoint_summary
    summary = checkpoint_summary(path)
    try:
        estimator = LiveTorqueEstimator(path)
        for row in range(estimator.history):
            out = estimator.append(time_s=row*estimator.sample_interval_s, q=np.zeros(14), qdot=np.zeros(14),
                                   tau_motor=np.zeros(14))
        return bool(summary and out["ready"] and np.isfinite(out["prediction"]).all()), summary
    except Exception:
        return False, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--directory", type=Path, default=ROOT/"checkpoints")
    parser.add_argument("--mark", action="store_true", help='Rename folders so that "_" leads exactly those that do not run')
    args = parser.parse_args(argv)
    paths = sorted(args.directory.glob("*/best.pt"))
    if not paths:
        parser.error(f"No <name>/best.pt in {args.directory}")
    rows, wrong = [], 0
    for path in paths:
        ok, summary = runs_live(path)
        folder = path.parent
        wanted = folder.name.lstrip(HIDDEN) if ok else HIDDEN+folder.name.lstrip(HIDDEN)
        if wanted != folder.name:
            if args.mark:
                if (folder.parent/wanted).exists():
                    parser.error(f"Cannot rename {folder.name}: {wanted} exists")
                folder.rename(folder.parent/wanted)
            else:
                wrong += 1
        name = wanted if args.mark else folder.name
        rows.append((name, summary["inputs"] if ok else "-", summary["data"] if ok else "-",
                     "yes" if ok else "no", "" if wanted == folder.name or args.mark else f"should be {wanted}"))
    width = max(len(row[0]) for row in rows)
    print(f'{"model":{width}}  {"inputs":15} {"trained on":14} runs live')
    for name, inputs, data, live, note in sorted(rows, key=lambda row: (row[3] != "yes", row[0])):
        print(f"{name:{width}}  {inputs:15} {data:14} {live}  {note}".rstrip())
    if wrong:
        print(f"\n{wrong} folder name(s) do not match; run again with --mark.")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
