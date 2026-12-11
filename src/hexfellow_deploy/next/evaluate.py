"""Evaluate a trained NEXT checkpoint with fixed weights on separate recordings.

Run from the repository root with python -m hexfellow_deploy.next.evaluate.
Nothing here trains weights, fits normalization, or controls a robot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .checkpoint import ERROR_FEATURE_ORDER, LEGACY_FEATURE_ORDER, load_estimator, make_features


# Retained for callers of the legacy trainer; new callers pass their feature order.
FEATURE_ORDER = LEGACY_FEATURE_ORDER
ROOT = Path(__file__).resolve().parents[3]


def read_episode(path, names, dt, feature_order=FEATURE_ORDER):
    """Read aligned rows; fail on gaps instead of making windows across them."""
    with np.load(path, allow_pickle=False) as data:
        if 'valid_mask' in data and (data['valid_mask'].shape != data['time_s'].shape or not data['valid_mask'].all()):
            raise ValueError('Invalid recording rows; export split valid episodes before training')
        if 'q_ref' in data and not np.array_equal(data['q_ref'], data['q_cmd']):
            raise ValueError('q_cmd must equal the recorded MIT q_ref')
        if data["joint_names"].astype(str).tolist() != names:
            raise ValueError(f"Joint names/order differ: {path}")
        t = np.asarray(data["time_s"], dtype=np.float64)
        q, v, torque = [np.asarray(data[k], dtype=np.float32)
                        for k in ("q", "qdot", "tau_motor")]
        needs_command = feature_order in (LEGACY_FEATURE_ORDER, ERROR_FEATURE_ORDER)
        if needs_command and "q_cmd" not in data:
            raise ValueError(f"Tracking-error features require recorded q_cmd: {path}")
        cmd = np.asarray(data["q_cmd"], dtype=np.float32) if needs_command else None
    if t.ndim != 1 or len(t) < 2:
        raise ValueError(f"Not enough timestamps: {path}")
    if any(a.shape != (len(t), len(names)) for a in (q, v, torque)):
        raise ValueError(f"Invalid joint-array shape: {path}")
    if not all(np.isfinite(a).all() for a in (t, q, v, torque)):
        raise ValueError(f"Nonfinite values: {path}")
    if not np.allclose(np.diff(t), dt, atol=1e-6, rtol=0):
        raise ValueError(f"Sample interval differs from checkpoint or has gaps: {path}")
    return dict(time_s=t, q=q, qdot=v, features=make_features(q, v, cmd, feature_order),
                torque=torque)


def check_audit(summary_path):
    summary = json.loads(summary_path.read_text())
    contacts = summary.get("contacts") or {}
    if (not summary.get("completed") or summary.get("failure")
            or contacts.get("contact_steps") != 0 or contacts.get("saturated_steps") != 0):
        raise ValueError(f"Run is not completed, contact-free and unsaturated: {summary_path}")
    checks = summary.get("constraint_checks", {})
    for key in ("reference_position_margin_rad", "measured_position_margin_rad"):
        if not np.isfinite(checks.get(key, np.nan)) or checks[key] < -1e-6:
            raise ValueError(f"Joint limit check failed ({key}): {summary_path}")
    for key in ("reference_velocity_ratio", "measured_velocity_ratio"):
        if not np.isfinite(checks.get(key, np.nan)) or checks[key] > 1.0001:
            raise ValueError(f"Velocity limit check failed ({key}): {summary_path}")


def collect_paths(source):
    """Use complete accepted episodes and preserve boundaries between them."""
    if source.is_dir():
        manifest_path = source / "manifest.json"
    elif source.suffix == ".json":
        manifest_path = source
    else:
        check_audit(source.parent.parent / "summary.json")
        return [source.resolve()], {"accepted_episodes": 1, "rejected_episodes": []}
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('kind') == 'next_aligned_suite':
        if not manifest.get('completed') or not manifest.get('free_motion_reviewed'):
            raise ValueError('Aligned suite has not passed free-motion admission')
        quality = json.loads((manifest_path.parent/manifest['quality_path']).read_text())
        meta = quality['metadata']
        if (not meta.get('closed') or meta.get('dropped_rows')
                or meta.get('writer_error') or meta.get('feedback_capture_error')):
            raise ValueError('Incomplete aligned recording')
        root = manifest_path.parent.resolve()
        accepted = {(root/row['path']).resolve() for row in quality['episodes']}
        paths = [(manifest_path.parent/row['data_path']).resolve() for row in manifest['episodes'] if row['accepted']]
        if (not paths or len(set(paths)) != len(paths)
                or any(p not in accepted or not p.is_relative_to(root) for p in paths)):
            raise ValueError('Invalid aligned episode manifest')
        return paths, dict(accepted_episodes=len(paths), rejected_episodes=[])
    if manifest.get("kind") != "next_free_motion_test_suite" or not manifest.get("completed"):
        raise ValueError("Expected a completed NEXT test-suite manifest.")
    paths, rejected = [], []
    for row in manifest["episodes"]:
        if not row["accepted"]:
            rejected.append({"name": row["name"], "reasons": row["rejection_reasons"]})
            continue
        check_audit(manifest_path.parent / row["summary_path"])
        paths.append((manifest_path.parent / row["data_path"]).resolve())
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("No accepted episodes or duplicate episode paths in manifest.")
    return paths, {"accepted_episodes": len(paths), "rejected_episodes": rejected}


def source_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def dataset_records(checkpoint):
    """Validate suite dataset identities, including sources that have moved."""
    splits = checkpoint.get("dataset_splits")
    if not isinstance(splits, dict):
        raise ValueError("Suite checkpoint lacks dataset_splits.")
    records, paths, hashes = [], set(), set()
    for split in ("train", "validation"):
        rows = splits.get(split)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Checkpoint requires a nonempty {split} episode list.")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Invalid {split} episode metadata.")
            path, sha = row.get("path"), row.get("sha256")
            if not isinstance(path, str) or not path or not Path(path).is_absolute():
                raise ValueError("Saved episode paths must be absolute.")
            if not isinstance(sha, str) or re.fullmatch(r"[0-9a-fA-F]{64}", sha) is None:
                raise ValueError("Saved episode identities require a 64-digit SHA-256 digest.")
            path, sha = Path(path).resolve(), sha.lower()
            if path in paths or sha in hashes:
                raise ValueError("Duplicate recording identity in training/validation metadata.")
            paths.add(path)
            hashes.add(sha)
            records.append({"path": path, "sha256": sha, "split": split})
    return records


def resolve_training(checkpoint, override, names, dt, history, validation_override=None):
    """Use a saved suite baseline, or reconstruct our legacy trainer's baseline."""
    schema = checkpoint.get("schema_version", 1)
    if schema in (2, 3, 4, 5, 6):
        if override is not None or validation_override is not None:
            raise ValueError("Suite checkpoints already store their baseline and dataset "
                             "identities; omit --train-data and --validation-data.")
        records = dataset_records(checkpoint)
        raw_baseline = checkpoint.get("baseline_torque_nm")
        if not isinstance(raw_baseline, torch.Tensor) or raw_baseline.is_complex():
            raise ValueError("Checkpoint baseline_torque_nm must be a real tensor.")
        baseline = raw_baseline.detach().cpu().to(torch.float64).numpy()
        if baseline.shape != (len(names),) or not np.isfinite(baseline).all():
            raise ValueError("Saved baseline must contain one finite torque per joint.")
        description = checkpoint.get("baseline_source")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Checkpoint lacks a baseline_source description.")
        excluded = [row["path"] for row in records if row["path"].is_file()]
        info = {"source": "Saved checkpoint baseline", "split": description,
                "training_episodes": len(checkpoint["dataset_splits"]["train"]),
                "validation_episodes": len(checkpoint["dataset_splits"]["validation"])}
        return baseline, excluded, info
    if schema != 1:
        raise ValueError(f"Unsupported checkpoint schema_version: {schema}")
    original = checkpoint.get("training_source")
    val_source = checkpoint.get("validation_source", "")
    if not original:
        raise ValueError("Checkpoint lacks training_source; cannot verify held-out evaluation.")
    training_path = (override or source_path(original)).resolve()
    if not training_path.is_file():
        raise ValueError("Original training data not found; supply --train-data /path/to/next_data.npz")
    training = read_episode(training_path, names, dt)
    excluded = [training_path]
    prefix = "Last 20% of "
    if val_source.startswith(prefix):
        if validation_override is not None:
            raise ValueError("--validation-data applies only to a separate validation recording.")
        if val_source[len(prefix):] != original:
            raise ValueError("Ambiguous checkpoint split metadata.")
        end = int(0.8 * len(training["torque"]))
        split = "first 80% of original recording, targets after history warm-up"
    elif val_source:
        end = len(training["torque"])
        val_path = (validation_override or source_path(val_source)).resolve()
        if not val_path.is_file():
            raise ValueError("Original validation data not found; supply --validation-data "
                             "/path/to/next_data.npz to verify held-out evaluation.")
        if val_path == training_path:
            raise ValueError("Separate training and validation sources must differ.")
        excluded.append(val_path)
        split = "entire training recording, targets after history warm-up"
    else:
        raise ValueError("Checkpoint lacks validation split metadata.")
    if end < history:
        raise ValueError("Training partition is shorter than history.")
    baseline = training["torque"][history-1:end].astype(np.float64).mean(axis=0)
    return baseline, excluded, {"source": str(training_path), "split": split}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def predict_episode(model, episode, mean, scale, history, batch_size):
    """Window ending at row k predicts torque[k], with no time shift."""
    x = (torch.from_numpy(episode["features"]) - mean) / scale
    count = len(x) - history + 1
    if count < 1:
        raise ValueError("Test episode is shorter than checkpoint history.")
    pieces = []
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            windows = torch.stack([x[i:i+history]
                                   for i in range(start, min(start+batch_size, count))])
            pieces.append(model(windows).cpu().numpy())
    prediction = np.concatenate(pieces)
    if not np.isfinite(prediction).all():
        raise ValueError("Model produced nonfinite predictions.")
    return prediction


def score(actual, predicted, baseline):
    error = predicted.astype(np.float64) - actual
    baseline_error = baseline[None, :] - actual
    return {
        "windows": len(actual),
        "pooled_rmse_nm": float(np.sqrt(np.mean(error**2))),
        "pooled_baseline_rmse_nm": float(np.sqrt(np.mean(baseline_error**2))),
        "rmse_nm": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "mae_nm": np.mean(np.abs(error), axis=0).tolist(),
        "max_abs_error_nm": np.max(np.abs(error), axis=0).tolist(),
        "baseline_rmse_nm": np.sqrt(np.mean(baseline_error**2, axis=0)).tolist(),
        "torque_std_nm": np.std(actual, axis=0).tolist(),
    }


def plot_results(output, names, episodes, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    for side, indices in (("left", range(7)), ("right", range(7, 14))):
        fig, axes = plt.subplots(7, 1, figsize=(13, 13), sharex=True, layout="constrained")
        offset = 0.0
        for episode_index, ep in enumerate(episodes):
            times = ep["time_s"] - ep["time_s"][0] + offset
            for ax, joint in zip(axes, indices):
                ax.plot(times, ep["actual"][:, joint], color="#142d4e", lw=1.3,
                        label="Recorded actuator torque" if episode_index == 0 else None)
                ax.plot(times, ep["predicted"][:, joint], color="#e97132", lw=1.1,
                        linestyle="--", label="Trained model (fixed weights)" if episode_index == 0 else None)
                ax.set_ylabel(f"J{joint % 7 + 1}\nN·m")
                ax.grid(alpha=0.18)
                if episode_index:
                    ax.axvline(offset - 0.5, color="0.7", lw=0.7, linestyle=":")
            offset = times[-1] + 1.0
        axes[0].legend(loc="upper right", ncols=2)
        axes[-1].set_xlabel("Test episodes in sequence (s); 1-second gaps separate episodes")
        fig.suptitle(f"{side.capitalize()} arm — free-motion motor torque\n"
                     "Separate simulated episodes; no fitting or time alignment on test data")
        fig.savefig(output / f"torque_{side}.png")
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), layout="constrained")
    for ax, key, title in zip(axes, ("all", "moving"), ("All scored samples", "During movement")):
        item = metrics[key]
        if item is None:
            ax.text(0.5, 0.5, "No samples above the movement threshold", ha="center")
            continue
        x = np.arange(len(names))
        ax.bar(x - 0.2, item["rmse_nm"], width=0.4, color="#e97132", label="Trained model (fixed weights)")
        ax.bar(x + 0.2, item["baseline_rmse_nm"], width=0.4, color="#8ea3b7",
               label="Mean training torque")
        short_names = [f"{side}{joint}" for side in ("L", "R") for joint in range(1, 8)]
        ax.set_xticks(x, short_names)
        ax.set_ylabel("RMSE (N·m)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.18)
        ax.legend()
    fig.suptitle("Per-joint prediction error on held-out free motion\n"
                 "L1–L7: left arm; R1–R7: right arm (recorded joint order)")
    fig.savefig(output / "rmse_by_joint.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Suite folder, manifest.json, or one NPZ")
    parser.add_argument("--train-data", type=Path, help="Original training NPZ if its saved path moved")
    parser.add_argument("--validation-data", type=Path,
                        help="Original separate validation NPZ if its saved path moved")
    parser.add_argument("--plant", type=Path,
                        help="MuJoCo model of this robot, for a checkpoint that predicts torque minus gravity")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--moving-threshold", type=float, default=0.02, help="Any-joint speed threshold in rad/s")
    args = parser.parse_args()
    if args.batch_size < 1 or not np.isfinite(args.moving_threshold) or args.moving_threshold < 0:
        parser.error("Batch size must be positive and movement threshold finite and nonnegative.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    print("Checkpoint:", args.checkpoint.resolve())
    gravity = None
    if isinstance(checkpoint, dict) and checkpoint.get("schema_version") == 6:
        if args.plant is None:
            parser.error("This checkpoint predicts motor torque minus gravity: give --plant.")
        from .gravity import PlantGravity
        gravity = PlantGravity(args.plant, checkpoint.get("joint_names") or [])
    model, mean, scale, feature_order = load_estimator(checkpoint, gravity)
    names, history = checkpoint["joint_names"], int(checkpoint["history"])
    dt = float(checkpoint["sample_interval_s"])
    paths, collection = collect_paths(args.data)
    baseline, excluded, baseline_info = resolve_training(
        checkpoint, args.train_data, names, dt, history, args.validation_data)
    excluded_hashes = {digest(path) for path in excluded}
    if checkpoint.get("schema_version", 1) in (2, 3, 4, 5, 6):
        # File hashes still identify used episodes after moving or deleting sources.
        excluded_hashes.update(row["sha256"] for row in dataset_records(checkpoint))
    episodes = []
    for path in paths:
        if path in excluded or digest(path) in excluded_hashes:
            raise ValueError(f"Test data reuses a training/validation recording: {path}")
        ep = read_episode(path, names, dt, feature_order)
        predicted = predict_episode(model, ep, mean, scale, history, args.batch_size)
        actual = ep["torque"][history-1:]
        moving = np.max(np.abs(ep["qdot"][history-1:]), axis=1) > args.moving_threshold
        episodes.append(dict(path=str(path), time_s=ep["time_s"][history-1:], actual=actual,
                             predicted=predicted, moving=moving, q=ep["q"][history-1:],
                             qdot=ep["qdot"][history-1:]))
    actual = np.concatenate([ep["actual"] for ep in episodes])
    predicted = np.concatenate([ep["predicted"] for ep in episodes])
    moving = np.concatenate([ep["moving"] for ep in episodes])
    q = np.concatenate([ep["q"] for ep in episodes])
    v = np.concatenate([ep["qdot"] for ep in episodes])
    metrics = dict(all=score(actual, predicted, baseline),
                   moving=score(actual[moving], predicted[moving], baseline) if moving.any() else None,
                   joint_names=names, moving_threshold_rad_s=args.moving_threshold,
                   moving_fraction=float(moving.mean()), checkpoint=str(args.checkpoint.resolve()),
                   checkpoint_sha256=digest(args.checkpoint), checkpoint_epoch=checkpoint.get("epoch"),
                   model_architecture=checkpoint.get("model_architecture", "shared_lstm"),
                   feature_order=feature_order,
                   baseline=baseline_info, collection=collection,
                   q_min_rad=q.min(axis=0).tolist(), q_max_rad=q.max(axis=0).tolist(),
                   peak_abs_velocity_rad_s=np.abs(v).max(axis=0).tolist(),
                   episodes=[dict(path=ep["path"], windows=len(ep["actual"]),
                                  metrics=score(ep["actual"], ep["predicted"], baseline)) for ep in episodes])
    output = args.output or ROOT / "runs" / datetime.now().strftime("next_evaluation_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    with (output / "per_joint_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["joint", "rmse_nm", "moving_rmse_nm", "baseline_rmse_nm", "mae_nm", "max_abs_error_nm"])
        for j, name in enumerate(names):
            writer.writerow([name, metrics["all"]["rmse_nm"][j],
                             metrics["moving"]["rmse_nm"][j] if metrics["moving"] else "",
                             metrics["all"]["baseline_rmse_nm"][j], metrics["all"]["mae_nm"][j],
                             metrics["all"]["max_abs_error_nm"][j]])
    np.savez_compressed(output / "predictions.npz", joint_names=np.array(names), actual=actual,
                        predicted=predicted, moving=moving,
                        episode_id=np.concatenate([np.full(len(ep["actual"]), i) for i, ep in enumerate(episodes)]),
                        time_s=np.concatenate([ep["time_s"] for ep in episodes]))
    plot_results(output, names, episodes, metrics)
    print(f"Accepted episodes: {len(paths)}; rejected by collection: {len(collection['rejected_episodes'])}")
    for key in ("all", "moving"):
        item = metrics[key]
        if item:
            print(f"{key.capitalize():6s} RMSE: {item['pooled_rmse_nm']:.4f} Nm | "
                  f"mean-training-torque baseline: {item['pooled_baseline_rmse_nm']:.4f} Nm")
    print(f"Movement samples: {100*moving.mean():.1f}%")
    print("Plots and metrics:", output.resolve())


if __name__ == "__main__":
    main()
