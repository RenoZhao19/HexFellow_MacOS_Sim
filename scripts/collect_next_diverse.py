"""Collect approximately ten minutes of varied NEXT free motion in MuJoCo.

Place beside scripts/collect_next_test.py and run from the repository root.
Targets 480 seconds of training and 120 seconds of validation, using different
random streams and whole episodes. Final episodes can overshoot these budgets;
the actual durations and ratio are recorded. The existing test set is untouched.
Uses the existing benchmark, controller, gains, limits and 100 Hz recorder.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

from collect_next_test import inspect_episode, write_json


ROOT = Path(__file__).resolve().parents[1]
POSTURES = ("nominal", "heldout", "extended", "extended_offset")
SPEED_BANDS = {"slow": (0.025, 0.05), "medium": (0.07, 0.12),
               "faster": (0.14, 0.22)}
EXCURSIONS = {"small": np.array([.16, .09, .09, .12, .09, .08, .08]),
              "large": np.array([.65, .38, .35, .45, .32, .30, .28])}
CELLS = tuple((speed, size) for speed in SPEED_BANDS for size in EXCURSIONS)
MIRROR = np.array([-1., 1., -1., 1., -1., 1., -1.])
MARGIN = .04  # Radians for arm joints; stricter than benchmark's .012 margin.


def load_robot_geometry():
    """Read this checkout's initial states and arm limits, not copied constants."""
    from hexfellow_deploy.benchmark.run import initial_state
    from hexfellow_deploy.robot.joints import JOINTS
    from hexfellow_deploy.robot.upstream import PROJECT_ROOT

    path = PROJECT_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
    joints = {element.attrib["name"]: element for element in ET.parse(path).getroot().findall("joint")}
    names = list(JOINTS[1:])
    lower, upper = [], []
    for name in names:
        limit = joints[name].find("limit")
        lower.append(float(limit.attrib["lower"]))
        upper.append(float(limit.attrib["upper"]))
    starts = {name: np.asarray(initial_state(name), dtype=float)[1:] for name in POSTURES}
    lower, upper = np.asarray(lower), np.asarray(upper)
    if len(names) != 14 or len(set(names)) != 14:
        raise ValueError("Expected the existing fourteen-arm-joint order.")
    if any(q.shape != (14,) or not np.isfinite(q).all() for q in starts.values()):
        raise ValueError("Unsupported benchmark initial-state format.")
    if any(np.any(q < lower + MARGIN) or np.any(q > upper - MARGIN) for q in starts.values()):
        raise ValueError("A starting posture is too close to a joint limit.")
    if np.allclose(starts["extended"], starts["nominal"]):
        raise ValueError("This benchmark does not support extended postures; update benchmark/run.py first.")
    return names, lower, upper, starts


def displacement_bounds(q0, lower, upper, arms):
    """Intersect moving arms' allowable displacement in right-arm coordinates."""
    lows, highs = [], []
    for arm in arms:
        part = slice(0, 7) if arm == "left" else slice(7, 14)
        signs = MIRROR if arm == "left" else np.ones(7)
        a = signs * (lower[part] + MARGIN - q0[part])
        b = signs * (upper[part] - MARGIN - q0[part])
        lows.append(np.minimum(a, b))
        highs.append(np.maximum(a, b))
    return np.max(lows, axis=0), np.min(highs, axis=0)


def make_spec(rng, index, cell, visit, geometry, role):
    """C2 out-and-back paths with bounded harmonic variation, not noisy targets."""
    _, lower, upper, starts = geometry
    speed_name, size = cell
    # Across visits to each cell, cycle all poses and independent arm choices.
    cell_index = CELLS.index(cell)
    posture = POSTURES[(visit + cell_index) % len(POSTURES)]
    arms = (["left", "right"], ["left"], ["right"])[(visit + cell_index) % 3]
    lo, hi = displacement_bounds(starts[posture], lower, upper, arms)
    cap = EXCURSIONS[size]
    delta = rng.choice([-1., 1.], 7) * rng.uniform(.55, 1., 7) * cap
    # Some paths emphasize one proximal joint; others move all seven together.
    if visit % 3 == 1:
        dominant = int(rng.integers(0, 4))
        delta[np.arange(7) != dominant] *= .25
    delta = np.clip(delta, lo * .9, hi * .9)
    slack = np.minimum(np.minimum(0., delta) - lo, hi - np.maximum(0., delta))
    wave_budget = np.minimum(np.maximum(slack, 0.) * .8, .02 if size == "small" else .055)
    waves = rng.uniform(-1., 1., (3, 7)) * wave_budget * np.array([[.6], [.3], [.1]])
    # For every h in [0,1], |sum(w_k sin(k*pi*h))| <= sum(|w_k|).
    radius = np.abs(waves).sum(axis=0)
    if np.any(np.minimum(0., delta) - radius < lo - 1e-12) or np.any(
            np.maximum(0., delta) + radius > hi + 1e-12):
        raise ValueError("Generated path exceeds its conservative joint envelope.")
    speed = float(rng.uniform(*SPEED_BANDS[speed_name]))
    spec = dict(name=f"next_diverse_{role}_{index:03d}", type="joint", posture=posture,
                arms=arms, delta=delta.tolist(), waves=waves.tolist(),
                purpose=f"NEXT {role}: {speed_name} requested speed / {size} excursion")
    return spec, speed


def select_cell(seconds, attempts, rng):
    """Balance accepted simulation TIME; repeated slow paths must not dominate."""
    minimum = min(seconds.values())
    choices = [cell for cell in CELLS if seconds[cell] <= minimum + 1e-9]
    # Failed candidates earn no coverage; alternate attempts on tied empty cells.
    fewest = min(attempts[cell] for cell in choices)
    choices = [cell for cell in choices if attempts[cell] == fewest]
    return choices[int(rng.integers(len(choices)))]


def collect_split(output, role, target_s, seed, geometry, max_episodes):
    output.mkdir(parents=True, exist_ok=False)
    (output / "specs").mkdir()
    rng = np.random.default_rng(seed)
    seconds = {cell: 0. for cell in CELLS}
    attempts = {cell: 0 for cell in CELLS}
    manifest = dict(schema_version=1, kind="next_free_motion_test_suite", seed=seed,
                    split_role=role, requested_duration_s=target_s, accepted_duration_s=0.,
                    duration_definition="Sum of last-minus-first timestamps; whole episodes",
                    generator="balanced_speed_excursion_v1", completed=False, episodes=[],
                    speed_bands_m_s=SPEED_BANDS, posture_choices=list(POSTURES),
                    scope="Fixed-base MuJoCo, unchanged controller; no hardware")
    write_json(output / "manifest.json", manifest)
    for index in range(max_episodes):
        cell = select_cell(seconds, attempts, rng)
        spec, speed = make_spec(rng, index, cell, attempts[cell], geometry, role)
        attempts[cell] += 1
        name = f"episode_{index:03d}"
        directory = output / name
        spec_path = output / "specs" / f"{name}.json"
        write_json(spec_path, spec)
        command = [sys.executable, "-m", "hexfellow_deploy.benchmark.run", "--plant", "mit", "--solver", "direct",
                   "--trajectory-spec", str(spec_path), "--speed", str(speed), "--hz", "100",
                   "--derivatives", "--output", str(directory)]
        row = dict(name=name, accepted=False, data_path=f"{name}/plant/next_data.npz",
                   metadata_path=f"{name}/metadata.json", summary_path=f"{name}/summary.json",
                   spec_path=f"specs/{name}.json", speed_m_s=speed, speed_band=cell[0],
                   excursion_band=cell[1], posture=spec["posture"], arms=spec["arms"],
                   command=command, rejection_reasons=[])
        manifest["episodes"].append(row)
        write_json(output / "manifest.json", manifest)
        print(f"{role}/{name}: {cell[0]} {speed:.3f} m/s, {cell[1]}, "
              f"{spec['posture']}, {','.join(spec['arms'])}", flush=True)
        try:
            with (output / f"{name}.log").open("w") as log:
                process = subprocess.run(command, cwd=ROOT,
                    env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
                    stdout=log, stderr=subprocess.STDOUT, check=False)
            details, reasons = inspect_episode(directory, process.returncode)
            if (directory / "summary.json").exists():
                summary = json.loads((directory / "summary.json").read_text())
                checks = summary.get("constraint_checks") or {}
                for key in ("reference_acceleration_ratio", "reference_jerk_ratio"):
                    value = checks.get(key, float("nan"))
                    if not np.isfinite(value) or value > 1.0001:
                        reasons.append(f"controller constraint audit failed: {key}")
                if checks.get("planner_failures") != 0:
                    reasons.append("target planner failed or its audit is missing")
                measured_speed = (summary.get("metrics") or {}).get("achieved_speed_m_s")
                if measured_speed:
                    row["achieved_tcp_speed_peak_m_s"] = measured_speed.get("max")
            if not reasons:
                with np.load(directory / "plant/next_data.npz", allow_pickle=False) as data:
                    if data["joint_names"].astype(str).tolist() != geometry[0]:
                        reasons.append("recorded joint names differ from this checkout's geometry")
            row.update(details, returncode=process.returncode, rejection_reasons=reasons,
                       accepted=not reasons)
        except (KeyboardInterrupt, Exception) as error:
            row["rejection_reasons"] = [f"{type(error).__name__}: {error}"]
            write_json(output / "manifest.json", manifest)
            raise
        if row["accepted"]:
            seconds[cell] += row["duration_s"]
            manifest["accepted_duration_s"] += row["duration_s"]
        manifest["seconds_by_motion_category"] = {"/".join(k): v for k, v in seconds.items()}
        # Both splits must contain every requested speed/excursion category.
        manifest["completed"] = (manifest["accepted_duration_s"] >= target_s
                                 and all(value > 0 for value in seconds.values()))
        write_json(output / "manifest.json", manifest)
        status = "accepted" if row["accepted"] else "REJECTED: " + "; ".join(row["rejection_reasons"])
        print(f"  {status}; {manifest['accepted_duration_s']:.2f}/{target_s:g} seconds", flush=True)
        if manifest["completed"]:
            return manifest
        if not (directory / "summary.json").exists():
            raise RuntimeError(f"Benchmark failed before its audit. Inspect {output / (name + '.log')}")
        if attempts[cell] >= 8 and seconds[cell] == 0:
            raise RuntimeError(f"No accepted {cell} motion after eight attempts. Inspect its logs; "
                               "do not train on this incomplete suite or remove audit checks.")
    raise RuntimeError(f"Attempt limit reached; {role} collection remains incomplete: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=float, default=600., help="Total target time; whole-episode overshoot allowed")
    parser.add_argument("--train-fraction", type=float, default=.8)
    parser.add_argument("--seed", type=int, default=303, help="Master seed; derives distinct training/validation seeds")
    parser.add_argument("--max-episodes", type=int, default=160, help="Attempt cap per split")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--compare-train", type=Path, help="Optional PREVIOUS training suite for measured coverage comparison")
    parser.add_argument("--plan-only", action="store_true", help="Save 24 bounded candidate paths without simulating or making a dataset")
    args = parser.parse_args()
    if not np.isfinite(args.duration_s) or args.duration_s <= 0:
        parser.error("duration-s must be finite and positive")
    if not np.isfinite(args.train_fraction) or not 0 < args.train_fraction < 1:
        parser.error("train-fraction must be between zero and one")
    if args.seed < 0 or args.max_episodes < len(CELLS):
        parser.error("seed must be nonnegative; max-episodes must be at least six")
    output = args.output.resolve()
    if output.exists():
        parser.error("Output exists; choose a new folder to preserve the previous run")
    if args.compare_train is not None:
        compare = args.compare_train.resolve()
        info = json.loads((compare / "manifest.json").read_text())
        if info.get("split_role") != "train" or not info.get("completed"):
            parser.error("compare-train must be a completed training suite, not validation or test")
    geometry = load_robot_geometry()
    output.mkdir(parents=True, exist_ok=False)
    if args.plan_only:
        rng = np.random.default_rng(args.seed)
        plan = [dict(zip(("spec", "speed_m_s"), make_spec(rng, i, cell, visit, geometry, "plan")))
                for i, (visit, cell) in enumerate((v, c) for v in range(4) for c in CELLS)]
        write_json(output / "plan.json", dict(simulated=False, candidates=plan))
        print("Candidate paths only; no training data collected:", output / "plan.json")
        return
    # Different integer seeds are required by the existing trainer's leakage guard.
    train_seed, val_seed = [int(x) for x in np.random.SeedSequence(args.seed).generate_state(2)]
    if train_seed == val_seed:
        val_seed = (val_seed + 1) % 2**32
    config = dict(completed=False, generator="balanced_speed_excursion_v1", master_seed=args.seed,
                  requested_duration_s=args.duration_s, requested_train_fraction=args.train_fraction,
                  train_seed=train_seed, validation_seed=val_seed, joint_names=geometry[0],
                  note="Whole independent episodes; actual durations may exceed 80/20 time budgets")
    write_json(output / "collection.json", config)
    splits = {"train": output / "train", "validation": output / "validation"}
    train = collect_split(splits["train"], "train", args.duration_s * args.train_fraction,
                          train_seed, geometry, args.max_episodes)
    val = collect_split(splits["validation"], "validation", args.duration_s * (1 - args.train_fraction),
                        val_seed, geometry, args.max_episodes)
    total = train["accepted_duration_s"] + val["accepted_duration_s"]
    config.update(completed=True, actual_duration_s=total,
                  actual_train_fraction=train["accepted_duration_s"] / total,
                  train_duration_s=train["accepted_duration_s"], validation_duration_s=val["accepted_duration_s"])
    write_json(output / "collection.json", config)
    write_coverage(output, splits, args.compare_train)
    print(f"Ready: {train['accepted_duration_s']:.2f}s training + {val['accepted_duration_s']:.2f}s validation "
          f"= {total:.2f}s; actual time split {100*config['actual_train_fraction']:.1f}/"
          f"{100*(1-config['actual_train_fraction']):.1f}")
    print("Coverage report:", output / "coverage.png")


def write_coverage(output: Path, split_dirs: dict[str, Path], compare_train: Path | None = None):
    """Report achieved coverage without consulting test data or prediction errors.

    Drop each episode's first 49 samples to match a 50-sample model history.
    Quantiles describe pooled recorded rows, not equal-weighted episodes.
    """
    if set(split_dirs) != {"train", "validation"}:
        raise ValueError("Coverage requires exactly train and validation splits.")
    sources = dict(split_dirs)
    if compare_train is not None:
        sources["previous_training"] = compare_train
    names = None
    reports = {}
    for label, source in sources.items():
        source = Path(source)
        manifest_path = source / "manifest.json" if source.is_dir() else source
        manifest = json.loads(manifest_path.read_text())
        expected_role = "validation" if label == "validation" else "train"
        if (manifest.get("kind") != "next_free_motion_test_suite"
                or not manifest.get("completed")
                or manifest.get("split_role") != expected_role):
            raise ValueError(f"Expected a completed {expected_role} suite: {manifest_path}")
        rows = [r for r in manifest["episodes"] if r.get("accepted") is True]
        if not rows:
            raise ValueError(f"No accepted episodes: {manifest_path}")
        q_parts, v_parts, torque_parts, acceleration_parts = [], [], [], []
        durations = []
        seen_paths = set()
        for row in rows:
            path = (manifest_path.parent / row["data_path"]).resolve()
            if path in seen_paths:
                raise ValueError(f"Duplicate episode in coverage: {path}")
            seen_paths.add(path)
            with np.load(path, allow_pickle=False) as data:
                episode_names = data["joint_names"].astype(str).tolist()
                if len(episode_names) != 14 or len(set(episode_names)) != 14:
                    raise ValueError(f"Expected 14 distinct joints: {path}")
                if names is None:
                    names = episode_names
                elif names != episode_names:
                    raise ValueError(f"Joint names/order differ: {path}")
                time_s = np.asarray(data["time_s"], dtype=float)
                q, v, torque = [np.asarray(data[k], dtype=float)
                                for k in ("q", "qdot", "tau_motor")]
            if time_s.ndim != 1 or len(time_s) < 50:
                raise ValueError(f"Episode shorter than model history: {path}")
            if any(a.shape != (len(time_s), 14) for a in (q, v, torque)):
                raise ValueError(f"Invalid joint-array shape: {path}")
            if not all(np.isfinite(a).all() for a in (time_s, q, v, torque)):
                raise ValueError(f"Nonfinite recording: {path}")
            if not np.allclose(np.diff(time_s), .01, atol=1e-6, rtol=0):
                raise ValueError(f"Recording must have continuous 100-Hz samples: {path}")
            # Differentiate separately: no acceleration spike across a reset.
            acceleration = np.gradient(v, time_s, axis=0)
            q_parts.append(q[49:])
            v_parts.append(v[49:])
            torque_parts.append(torque[49:])
            acceleration_parts.append(acceleration[49:])
            durations.append(float(time_s[-1] - time_s[0]))
        q, v, torque, acceleration = [np.concatenate(parts) for parts in
                                      (q_parts, v_parts, torque_parts, acceleration_parts)]
        quantiles = np.percentile(torque, [0, 1, 50, 99, 100], axis=0)
        reports[label] = dict(
            source=str(manifest_path.resolve()), episodes=len(rows), scored_rows=len(q),
            recorded_duration_s=float(sum(durations)),
            moving_fraction=float(np.mean(np.any(np.abs(v) > .02, axis=1))),
            torque_min_nm=quantiles[0].tolist(), torque_p01_nm=quantiles[1].tolist(),
            torque_p50_nm=quantiles[2].tolist(), torque_p99_nm=quantiles[3].tolist(),
            torque_max_nm=quantiles[4].tolist(), q_min_rad=q.min(axis=0).tolist(),
            q_max_rad=q.max(axis=0).tolist(),
            abs_velocity_p99_rad_s=np.percentile(np.abs(v), 99, axis=0).tolist(),
            abs_acceleration_p99_rad_s2=np.percentile(np.abs(acceleration), 99, axis=0).tolist())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(joint_names=names, history_samples=50, sample_interval_s=.01,
                  moving_threshold_rad_s=.02,
                  definition="Accepted episodes; each first 49 rows excluded. Quantiles pool scored rows. "
                  "Acceleration is a per-episode numerical derivative of recorded velocity. "
                  "Coverage is descriptive and does not establish estimator accuracy.",
                  splits=reports)
    (output / "coverage.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    metrics = [k for k, value in reports["train"].items() if isinstance(value, list)]
    with (output / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "joint", *metrics])
        writer.writeheader()
        for label, values in reports.items():
            for i, name in enumerate(names):
                writer.writerow(dict(split=label, joint=name,
                                     **{key: values[key][i] for key in metrics}))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"L{i}" for i in range(1, 8)] + [f"R{i}" for i in range(1, 8)]
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
    colors = {"train": "tab:blue", "validation": "tab:green", "previous_training": "tab:orange"}
    offsets = np.linspace(-.22, .22, len(reports))
    for offset, (label, values) in zip(offsets, reports.items()):
        x = np.arange(14) + offset
        color = colors[label]
        axes[0].vlines(x, values["torque_min_nm"], values["torque_max_nm"], color=color, alpha=.35, lw=1.5)
        axes[0].vlines(x, values["torque_p01_nm"], values["torque_p99_nm"], color=color, lw=5,
                      label=label.replace("_", " "))
        axes[0].scatter(x, values["torque_p50_nm"], color=color, s=15, zorder=3)
        axes[1].bar(x, values["abs_velocity_p99_rad_s"], width=.18, color=color,
                    label=label.replace("_", " "))
    axes[0].set(ylabel="Recorded motor torque (N·m)",
                title="Actual coverage: thick = 1st–99th percentile; thin = min–max; dot = median")
    axes[1].set(ylabel="99th percentile |joint velocity| (rad/s)", xlabel="Recorded joint order")
    for ax in axes:
        ax.set_xticks(np.arange(14), labels)
        ax.grid(axis="y", alpha=.2)
        ax.legend()
    figure.savefig(output / "coverage.png", dpi=160)
    plt.close(figure)
    return report


if __name__ == "__main__":
    main()
