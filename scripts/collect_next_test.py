"""Collect seeded, smooth NEXT test episodes through the existing MuJoCo benchmark.

Run from the repository root:
    python scripts/collect_next_test.py --duration-s 120 --seed 42

Duration is accepted recorded simulation time across separate episodes, not wall
time or one continuous trajectory. Each episode remains a separate NPZ: never
make an LSTM window across an episode reset. This script never opens hardware.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def make_spec(rng, index):
    """Randomize a smooth path, not independent noisy commands at every tick."""
    excursion = np.array([0.30, 0.16, 0.16, 0.20, 0.14, 0.14, 0.12])
    delta = rng.choice([-1.0, 1.0], size=7) * rng.uniform(0.35, 1.0, 7) * excursion
    waves = rng.uniform(-1.0, 1.0, (2, 7)) * np.array([[0.025], [0.0125]])
    # Include independent arm motion, not only the mirrored dual-arm training path.
    arms = [["left", "right"], ["left"], ["right"], ["left", "right"]][index % 4]
    return {
        "name": f"next_test_{index:03d}",
        "type": "joint",
        "posture": "heldout" if index % 4 == 3 else "nominal",
        "arms": arms,
        "delta": delta.tolist(),
        "waves": waves.tolist(),
        "purpose": "Unseen free-motion NEXT evaluation; not training data.",
    }


def inspect_episode(directory, returncode):
    """Reject invalid free-motion evidence without looking at estimator errors."""
    reasons = []
    result = {"duration_s": 0.0, "samples": 0}
    summary_path = directory / "summary.json"
    if returncode:
        reasons.append(f"benchmark exited with code {returncode}")
    if not summary_path.exists():
        return result, reasons + ["missing benchmark summary"]

    summary = json.loads(summary_path.read_text())
    if not summary.get("completed") or summary.get("failure"):
        reasons.append(f"benchmark failure: {summary.get('failure')}")
    contacts = summary.get("contacts")
    if contacts is None:
        reasons.append("missing physics contact/effort audit")
    else:
        if contacts.get("contact_steps") != 0:
            reasons.append("modeled contact occurred or its audit is missing")
        if contacts.get("saturated_steps") != 0:
            reasons.append("actuator torque saturation occurred or its audit is missing")

    checks = summary.get("constraint_checks")
    if checks is None:
        reasons.append("missing joint constraint checks")
    else:
        for key in ("reference_position_margin_rad", "measured_position_margin_rad"):
            if key not in checks or not np.isfinite(checks[key]) or checks[key] < -1e-6:
                reasons.append(f"joint position limit violation: {key}")
        for key in ("reference_velocity_ratio", "measured_velocity_ratio"):
            if key not in checks or not np.isfinite(checks[key]) or checks[key] > 1.0001:
                reasons.append(f"joint velocity limit violation: {key}")

    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        result.update({key: metadata[key] for key in ("motion_start_s", "motion_end_s")})
    else:
        reasons.append("missing motion timing metadata")

    path = directory / "plant" / "next_data.npz"
    if not path.exists():
        return result, reasons + ["missing NEXT recording; check recorder integration"]
    with np.load(path, allow_pickle=False) as data:
        times = data["time_s"]
        names = data["joint_names"]
        arrays = [data[key] for key in ("q", "qdot", "q_cmd", "tau_motor")]
        if times.ndim != 1 or len(times) < 50 or not np.isfinite(times).all():
            reasons.append("invalid or too-short timestamps")
        elif not np.allclose(np.diff(times), 0.01, atol=1e-6, rtol=0):
            reasons.append("recording is not continuously sampled at 100 Hz")
        else:
            result.update(duration_s=float(times[-1] - times[0]), samples=len(times))
        if names.shape != (14,) or any(array.shape != (len(times), 14) for array in arrays):
            reasons.append("expected 14 synchronized arm joints")
        if not all(np.isfinite(array).all() for array in arrays):
            reasons.append("recording contains nonfinite values")
    return result, reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=float, default=120.0,
                        help="Minimum accepted recorded simulation seconds, summed over episodes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--purpose", choices=("train", "validation", "test"), default="test",
                        help="Record the intended split; use a different seed for each split")
    parser.add_argument("--speed-scale", type=float, default=1.0,
                        help="Multiplier for requested TCP speeds (default range 0.04–0.12 m/s)")
    parser.add_argument("--max-episodes", type=int, default=40,
                        help="Attempt limit; failed/rejected episodes remain in the manifest")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.duration_s) or args.duration_s <= 0:
        parser.error("duration-s must be finite and positive")
    if not np.isfinite(args.speed_scale) or not 0 < args.speed_scale <= 2:
        parser.error("speed-scale must be in (0, 2]")
    if args.max_episodes < 1 or args.seed < 0:
        parser.error("max-episodes must be positive and seed must be nonnegative")

    output = (args.output or ROOT / "runs" / datetime.now().strftime(
        "next_test_%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "specs").mkdir()
    rng = np.random.default_rng(args.seed)
    manifest = {
        "schema_version": 1,
        "kind": "next_free_motion_test_suite",
        "seed": args.seed,
        "split_role": args.purpose,
        "requested_duration_s": args.duration_s,
        "accepted_duration_s": 0.0,
        "duration_definition": "Sum of last-minus-first recorded timestamps for accepted episodes",
        "speed_scale": args.speed_scale,
        "completed": False,
        "episodes": [],
        "scope": "Fixed-base MuJoCo; modeled contacts only; no hardware or estimator qualification",
    }
    write_json(output / "manifest.json", manifest)

    for index in range(args.max_episodes):
        name = f"episode_{index:03d}"
        spec = make_spec(rng, index)
        spec["purpose"] = f"NEXT {args.purpose} free-motion dataset"
        # Cycle slow, medium and faster requested motion; randomize within each band.
        low, high = [(0.04, 0.06), (0.07, 0.09), (0.10, 0.12)][index % 3]
        speed = float(rng.uniform(low, high) * args.speed_scale)
        spec_path = output / "specs" / f"{name}.json"
        write_json(spec_path, spec)
        directory = output / name
        command = [sys.executable, "-m", "hexfellow_deploy.benchmark.run",
                   "--plant", "mit", "--solver", "direct", "--trajectory-spec", str(spec_path),
                   "--speed", str(speed), "--hz", "100", "--derivatives",
                   "--output", str(directory)]
        row = {
            "name": name,
            "accepted": False,
            "data_path": f"{name}/plant/next_data.npz",
            "metadata_path": f"{name}/metadata.json",
            "summary_path": f"{name}/summary.json",
            "spec_path": f"specs/{name}.json",
            "speed_m_s": speed,
            "arms": spec["arms"],
            "posture": spec["posture"],
            "command": command,
            "rejection_reasons": [],
        }
        manifest["episodes"].append(row)
        write_json(output / "manifest.json", manifest)
        print(f"{name}: {spec['arms']}, {spec['posture']}, requested {speed:.3f} m/s", flush=True)
        try:
            with (output / f"{name}.log").open("w") as log:
                process = subprocess.run(
                    command, cwd=ROOT,
                    env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
                    stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            row["returncode"] = process.returncode
            details, reasons = inspect_episode(directory, process.returncode)
            row.update(details, rejection_reasons=reasons, accepted=not reasons)
        except (KeyboardInterrupt, Exception) as error:
            row["rejection_reasons"] = [f"{type(error).__name__}: {error}"]
            write_json(output / "manifest.json", manifest)
            raise

        if row["accepted"]:
            manifest["accepted_duration_s"] += row["duration_s"]
        manifest["completed"] = manifest["accepted_duration_s"] >= args.duration_s
        write_json(output / "manifest.json", manifest)
        status = "ACCEPTED" if row["accepted"] else "REJECTED: " + "; ".join(row["rejection_reasons"])
        print(f"  {status}; accepted time {manifest['accepted_duration_s']:.2f}/{args.duration_s:g} s",
              flush=True)
        if manifest["completed"]:
            print("Test suite:", output)
            print("Manifest:", output / "manifest.json")
            return
        if not (directory / "summary.json").exists():
            raise RuntimeError(f"Benchmark failed before producing a summary. Inspect {output / (name + '.log')}")

    raise RuntimeError(
        f"Collected only {manifest['accepted_duration_s']:.2f} accepted seconds. "
        f"Inspect rejected episodes in {output / 'manifest.json'} before adjusting motion parameters."
    )


if __name__ == "__main__":
    main()
