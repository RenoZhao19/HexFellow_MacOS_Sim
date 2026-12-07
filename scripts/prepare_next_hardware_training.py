#!/usr/bin/env python3
"""Combine already exported hardware replays into their recorded train/val splits.

Run from the repository root. This copies admitted NPZ files byte-for-byte;
it does not interpolate data, change timestamps, or relabel split membership.
The source recordings and raw feedback remain untouched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES, STATE_FEATURE_ORDER
from hexfellow_deploy.next.evaluate import collect_paths, digest, read_episode
from hexfellow_deploy.next.train_suite import load_split, validate_split_separation


def read_json(path):
    return json.loads(path.read_text())


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its recording folder: {relative}")
    return path


def inspect(source):
    recordings, seen_raw, seen_npz = [], set(), set()
    for manifest_path in sorted(source.rglob("manifest.json")):
        manifest = read_json(manifest_path)
        if manifest.get("kind") != "next_aligned_suite":
            continue
        root = manifest_path.parent
        role = manifest.get("split_role")
        if role not in ("train", "validation"):
            raise ValueError(f"Missing/unsupported split role: {manifest_path}")
        quality_path = inside(root, manifest["quality_path"])
        quality = read_json(quality_path)
        meta = quality["metadata"]
        if (meta.get("backend") != "hardware"
                or not meta.get("training_eligible") or meta.get("commissioning_pilot")
                or meta.get("failure") or meta.get("feedback_capture_error")
                or meta.get("recorded_until_fault") or manifest.get("recorded_until_fault")):
            raise ValueError(f"Not a completed training-eligible hardware replay: {root}")
        result_path = root.parent / "result.json"
        result = read_json(result_path)
        if not result.get("completed") or result.get("failure") or result.get("stop_errors"):
            raise ValueError(f"Replay did not complete successfully: {result_path}")
        units = meta.get("units", {})
        if any(units.get(key) != value for key, value in
               (("q", "rad"), ("qdot", "rad/s"), ("tau", "Nm"))):
            raise ValueError(f"Expected rad, rad/s, Nm units: {root}")
        preview = meta.get("plan", {}).get("preview", "")
        if preview and preview.split("/")[0] != role:
            raise ValueError(f"Preview and export disagree about split: {root}")
        raw_path = root.parent / "next_raw" / "events.jsonl.gz"
        raw_hash = digest(raw_path)
        if raw_hash in seen_raw:
            raise ValueError(f"Duplicate raw recording: {raw_path}")
        seen_raw.add(raw_hash)
        paths, _ = collect_paths(root)  # checks reviewed admission and recorder completion
        episodes = []
        for path in paths:
            sha = digest(path)
            if sha in seen_npz:
                raise ValueError(f"Duplicate episode, including across splits: {path}")
            seen_npz.add(sha)
            ep = read_episode(path, HEXFELLOW_JOINT_NAMES, 0.01, STATE_FEATURE_ORDER)
            n = len(ep["time_s"])
            if n < 50:
                raise ValueError(f"Fewer than 50 history samples: {path}")
            episodes.append(dict(path=path, sha256=sha, samples=n,
                                 duration_s=float(ep["time_s"][-1]-ep["time_s"][0]),
                                 moving_windows=int(np.count_nonzero(
                                     np.max(np.abs(ep["qdot"][49:]), axis=1) > 0.02))))
        recordings.append(dict(root=root, role=role, manifest=manifest,
                               quality=quality, result_path=result_path,
                               events_sha256=raw_hash, episodes=episodes))
    if {r["role"] for r in recordings} != {"train", "validation"}:
        raise ValueError("Expected reviewed hardware exports with both train and validation roles.")
    mappings = {r["quality"]["metadata"].get("mapping_sha256") for r in recordings}
    if len(mappings) != 1 or None in mappings:
        raise ValueError("Hardware joint mappings are missing or differ across recordings.")
    return recordings


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    if not source.is_dir():
        raise ValueError(f"Source folder does not exist: {source}")
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Use a new output folder outside the source recordings.")
    recordings = inspect(source)  # finish admission checks before creating output
    output.mkdir(parents=True)
    report = dict(history_samples=50, sample_interval_s=0.01,
                  moving_threshold_rad_s=0.02, inputs=["q", "qdot"], splits={})
    for role in ("train", "validation"):
        folder = output / role
        folder.mkdir()
        rows, quality_rows, sources = [], [], []
        for index, record in enumerate(r for r in recordings if r["role"] == role):
            evidence = folder / "recordings" / f"recording_{index:03d}"
            evidence.mkdir(parents=True)
            for old, name in ((record["root"] / "manifest.json", "manifest.json"),
                              (inside(record["root"], record["manifest"]["quality_path"]), "quality.json"),
                              (record["result_path"], "result.json")):
                shutil.copyfile(old, evidence / name)
            sources.append(dict(source_manifest=str((record["root"] / "manifest.json").relative_to(source)),
                                events_sha256=record["events_sha256"],
                                quality_path=str((evidence / "quality.json").relative_to(folder))))
            for ep in record["episodes"]:
                name = f"episode_{len(rows):04d}"
                target = folder / f"{name}.npz"
                shutil.copyfile(ep["path"], target)
                if digest(target) != ep["sha256"]:
                    raise ValueError(f"Copy verification failed: {target}")
                rows.append(dict(name=name, data_path=target.name, accepted=True,
                                 sha256=ep["sha256"], samples=ep["samples"],
                                 duration_s=ep["duration_s"], moving_windows=ep["moving_windows"]))
                quality_rows.append(dict(path=target.name, samples=ep["samples"]))
        # These aggregate flags are derived from checked source metadata above.
        quality = dict(schema_version=2, hz=100.0, episodes=quality_rows,
                       metadata=dict(backend="hardware", closed=True, dropped_rows=0,
                                     writer_error=None, feedback_capture_error=None),
                       source_recordings=sources,
                       alignment="Unchanged copies of the admitted source exports; see source quality reports.")
        manifest = dict(kind="next_aligned_suite", schema_version=2, split_role=role,
                        completed=True, free_motion_reviewed=True, quality_path="quality.json",
                        source_recordings=sources, episodes=rows)
        for name, value in (("quality.json", quality), ("manifest.json", manifest)):
            (folder / name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
        report["splits"][role] = dict(recordings=len(sources), episodes=len(rows),
                                    samples=sum(r["samples"] for r in rows),
                                    windows=sum(r["samples"]-49 for r in rows),
                                    duration_s=sum(r["duration_s"] for r in rows),
                                    moving_windows=sum(r["moving_windows"] for r in rows))
    train = load_split(output / "train", "train", feature_order=STATE_FEATURE_ORDER)
    val = load_split(output / "validation", "validation", feature_order=STATE_FEATURE_ORDER)
    validate_split_separation(output / "train", output / "validation", train[1], val[1])
    (output / "preparation_summary.json").write_text(json.dumps(report, indent=2)+"\n")
    for role, row in report["splits"].items():
        print(f"{role}: {row['episodes']} episodes, {row['duration_s']:.2f} seconds, "
              f"{row['windows']} windows; moving {100*row['moving_windows']/row['windows']:.1f}%")
    print("Prepared:", output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
