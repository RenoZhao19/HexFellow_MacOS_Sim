"""Train independent seven-joint NEXT estimators on separate free-motion episodes.

Uses train-only input normalization. Validation chooses the checkpoint; test
recordings are never loaded here. Both arm models are stored in one best.pt.
Use --architecture shared to reproduce the legacy tracking-error baseline.
Use --architecture independent-error to add q-q_cmd to each separate arm model
(the input of FACTR 2, eq. 3, up to the sign its checkpoint contract fixes).
Use --architecture independent-direction to add the sign of each joint's most
recent measured motion instead: it says on which side of its friction band a
resting joint was left, without reading the command.
Use --architecture independent-direction-gravity --plant PLANT.mjb for the same
inputs with the networks predicting motor torque minus the robot model's gravity
torque (gravity.py). Errors, the baseline and the loss weights stay those of motor
torque. On the hardware recordings of 2026-12-08 this lowered the validation error
from 0.35 to 0.29 Nm, most of it on multi-joint motion.

The loss weights each joint's squared error by 1/variance of its training
torque, which is the MSE of standardized targets: without it J1-J4 (about 1 Nm)
leave J5-J7 (about 0.05 Nm) a negligible share. The same measure picks the
checkpoint. Predictions and stored errors stay in Nm. --loss-weighting none
restores the unweighted loss and the Nm selection of earlier checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .checkpoint import (DIRECTION_FEATURE_ORDER, ERROR_FEATURE_ORDER, GRAVITY_DIRECTION_ARCHITECTURE,
                         HEXFELLOW_JOINT_NAMES, INDEPENDENT_ARCHITECTURE, INDEPENDENT_DIRECTION_ARCHITECTURE,
                         INDEPENDENT_ERROR_ARCHITECTURE, LEGACY_FEATURE_ORDER,
                         MOTION_DIRECTION_THRESHOLD_RAD_S, STATE_FEATURE_ORDER)
from .evaluate import collect_paths, dataset_records, digest, read_episode
from .gravity import NETWORK_OUTPUT, PlantGravity, gravity_contract
from .model import IndependentArmTorqueEstimator, TorqueEstimator


class WindowDataset(Dataset):
    def __init__(self, episode, mean, scale, history=50, moving_threshold=0.02):
        self.history = history
        if len(episode["features"]) < history:
            raise ValueError("Every episode must contain at least one complete history.")
        self.features = torch.from_numpy(
            ((episode["features"] - mean) / scale).astype(np.float32))
        # With a gravity model the network's label is what that model leaves over.
        self.targets = torch.from_numpy((episode["torque"] - episode.get("gravity", 0.)).astype(np.float32))
        self.moving = torch.from_numpy(
            np.max(np.abs(episode["qdot"]), axis=1) > moving_threshold)

    def __len__(self):
        return len(self.features) - self.history + 1

    def __getitem__(self, index):
        end = index + self.history
        return self.features[index:end], self.targets[end-1], self.moving[end-1]


def build_dataset(episodes, mean, scale, history, moving_threshold):
    # Concatenate DATASETS, not raw rows: no window crosses an episode reset.
    return ConcatDataset([WindowDataset(ep, mean, scale, history, moving_threshold)
                          for ep in episodes])


def fit_statistics(episodes, history):
    """Call only on training episodes. The torque baseline and scale use final-row labels."""
    rows = np.concatenate([ep["features"] for ep in episodes]).astype(np.float64)
    mean = rows.mean(axis=0).astype(np.float32)
    scale = rows.std(axis=0).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    labels = np.concatenate([ep["torque"][history-1:] for ep in episodes]).astype(np.float64)
    baseline = labels.mean(axis=0)
    target_scale = labels.std(axis=0)
    target_scale[target_scale < 1e-6] = 1.0
    return mean, scale, baseline, target_scale


def manifest_info(source):
    path = source / "manifest.json" if source.is_dir() else source
    if not path.exists():
        return {}
    return json.loads(path.read_text()) if path.suffix == ".json" else {}


def expand_source(source, role):
    """A folder without its own manifest stands for the exported recordings of this role below it."""
    if not source.is_dir() or (source / "manifest.json").exists():
        return [source]
    found = [path.parent for path in sorted(source.rglob("training/manifest.json"))
             if manifest_info(path).get("split_role") == role]
    if not found:
        raise ValueError(f"No exported {role} recordings in {source}")
    return found


def load_split(source, role, names=None, history=50, dt=0.01,
               feature_order=LEGACY_FEATURE_ORDER, only=None):
    """`only` keeps the episodes with these file hashes: a reused split ignores recordings added since,
    and copies of its own recordings made since (the hash is the recording's identity)."""
    paths, audit = [], dict(accepted_episodes=0, rejected_episodes=[])
    for part in expand_source(source, role):
        info = manifest_info(part)
        if info.get("split_role", role) != role:
            raise ValueError(f"The {role} source is marked {info['split_role']!r}.")
        part_paths, part_audit = collect_paths(part)
        paths += part_paths
        for key in audit:
            audit[key] += part_audit[key]
    if names is None:
        with np.load(paths[0], allow_pickle=False) as data:
            names = data["joint_names"].astype(str).tolist()
    if len(names) != 14 or len(set(names)) != 14:
        raise ValueError("Expected 14 distinct arm joints.")
    episodes, records, hashes = [], [], set()
    for path in paths:
        sha = digest(path)
        if only is not None and sha not in only:
            continue
        if sha in hashes:
            if only is not None:
                continue
            raise ValueError(f"Duplicate episode contents within {role}: {path}")
        hashes.add(sha)
        ep = read_episode(path, names, dt, feature_order)
        if len(ep["features"]) < history:
            raise ValueError(f"Episode too short: {path}")
        episodes.append(ep)
        records.append({"path": str(path.resolve()), "sha256": sha})
    if only is not None:
        audit["accepted_episodes"] = len(episodes)
    return episodes, records, names, audit


def validate_split_separation(train_source, val_source, train_records, val_records):
    train_info, val_info = manifest_info(train_source), manifest_info(val_source)
    # Re-exporting one raw session with different alignment settings can produce
    # different NPZ hashes. Inspect each exported take when a parent folder is used.
    raw_train = {row['events_sha256'] for part in expand_source(train_source, 'train')
                 for row in manifest_info(part).get('source_recordings', [])
                 if row.get('events_sha256')}
    raw_val = {row['events_sha256'] for part in expand_source(val_source, 'validation')
               for row in manifest_info(part).get('source_recordings', [])
               if row.get('events_sha256')}
    if raw_train & raw_val:
        raise ValueError('Training and validation share a raw recording, possibly exported differently.')
    if (train_info.get("seed") is not None
            and train_info.get("seed") == val_info.get("seed")):
        raise ValueError("Use different collection seeds for training and validation; "
                         "different durations with the same seed replay the same paths.")
    paths = {r["path"] for r in train_records}
    hashes = {r["sha256"] for r in train_records}
    if any(r["path"] in paths or r["sha256"] in hashes for r in val_records):
        raise ValueError("Training and validation share an episode or a copied recording.")


def resolve_sources(args, parser):
    """Reuse data identities, never model weights or optimizer state."""
    if args.reuse_split_checkpoint is None:
        if args.train is None or args.val is None:
            parser.error("Supply both --train and --val, or --reuse-split-checkpoint.")
        return None
    if args.train is not None or args.val is not None:
        parser.error("Use --reuse-split-checkpoint alone, or explicit --train/--val paths.")
    saved = torch.load(args.reuse_split_checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema_version") not in (2, 3, 4, 5, 6):
        parser.error("Reusing a split requires a suite checkpoint (schema 2 to 6).")
    records = dataset_records(saved)
    for key, destination in (("training_source", "train"), ("validation_source", "val")):
        value = saved.get(key)
        if not isinstance(value, str) or not value:
            parser.error(f"Checkpoint has no {key}; use explicit --train and --val paths.")
        path = Path(value).expanduser()
        if not path.exists():
            parser.error(f"Saved data source is missing: {path}. Use explicit --train and --val paths.")
        setattr(args, destination, path)
    return records


def check_reused_identities(saved_records, train_records, val_records):
    if saved_records is None:
        return
    for role, loaded in (("train", train_records), ("validation", val_records)):
        expected = {row["sha256"] for row in saved_records if row["split"] == role}
        if expected != {row["sha256"] for row in loaded}:
            raise ValueError(f"Some saved {role} episodes are missing or changed; choose explicit "
                             "sources for a new split.")


def train_epoch(model, loader, optimizer, weight):
    """`weight` multiplies each joint's squared error in the loss; the returned RMSE is in Nm."""
    model.train()
    device = weight.device
    total_sse, total_values = 0.0, 0
    for inputs, targets, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        squared = (model(inputs.to(device)) - targets.to(device)).square()
        loss = (squared * weight).mean()
        if not torch.isfinite(loss):
            raise ValueError("Training loss became nonfinite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total_sse += squared.detach().sum().item()
        total_values += targets.numel()
    return (total_sse / total_values) ** 0.5


def validate(model, loader, baseline, target_scale):
    """`normalized_rmse` is the RMSE with each joint in units of `target_scale`."""
    model.eval()
    sse, moving_sse, baseline_sse = (torch.zeros(14, dtype=torch.float64) for _ in range(3))
    count = moving_count = 0
    device = next(model.parameters()).device
    with torch.inference_mode():
        for inputs, targets, moving in loader:
            prediction = model(inputs.to(device)).cpu()  # float64 sums; MPS has no float64
            if not torch.isfinite(prediction).all():
                raise ValueError("Validation prediction became nonfinite.")
            squared = (prediction.double() - targets.double()).square()
            sse += squared.sum(dim=0)
            baseline_sse += (torch.as_tensor(baseline) - targets.double()).square().sum(dim=0)
            moving_sse += squared[moving].sum(dim=0)
            count += len(targets)
            moving_count += int(moving.sum())
    return dict(rmse_nm=float(torch.sqrt(sse.sum() / (count * 14))),
                normalized_rmse=float(torch.sqrt(
                    (sse / count / torch.as_tensor(target_scale).square()).mean())),
                moving_rmse_nm=float(torch.sqrt(moving_sse.sum() / (moving_count * 14)))
                    if moving_count else None,
                baseline_rmse_nm=float(torch.sqrt(baseline_sse.sum() / (count * 14))),
                per_joint_rmse_nm=torch.sqrt(sse/count).tolist(),
                windows=count, moving_windows=moving_count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, help="Training suite folder or manifest, or a folder of recordings")
    p.add_argument("--val", type=Path, help="The same for validation; a folder of recordings can serve both")
    p.add_argument("--reuse-split-checkpoint", type=Path,
                   help="Reuse an existing suite checkpoint's exact data split; train fresh weights")
    p.add_argument("--architecture",
                   choices=("independent", "independent-error", "independent-direction",
                            "independent-direction-gravity", "shared"),
                   default="independent",
                   help="Separate q/qdot arm models (default), separate q/qdot/(q-q_cmd) arm models, "
                        "separate q/qdot/(last motion direction) arm models, the same predicting motor "
                        "torque minus the model's gravity (needs --plant), or the legacy shared baseline")
    p.add_argument("--plant", type=Path,
                   help="MuJoCo model of this robot (plant.mjb or .xml) for independent-direction-gravity")
    p.add_argument("--output", type=Path, required=True, help="New folder for best.pt and learning curves; checkpoints/<name> puts it in the panel's model list")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-delta", type=float, default=0.,
                   help="A validation MSE (in the selection measure) must fall by more than this to count "
                        "as an improvement; FACTR 2 uses 1e-5 with --patience 20")
    p.add_argument("--device", default="cpu", help="cpu (default), mps or cuda; checkpoints are stored on CPU")
    p.add_argument("--loss-weighting", choices=("variance", "none"), default="variance",
                   help="Weight each joint's squared error by 1/variance of its training torque (default), "
                        "or not at all")
    p.add_argument("--threads", type=int, default=4, help="CPU threads; CPU training keeps Mac setup simple")
    p.add_argument("--seed", type=int, default=0, help="Model initialization/shuffle seed, not collection seed")
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.patience, args.threads) < 1 or args.seed < 0:
        p.error("Epochs, batch size, patience and threads must be positive; seed must be nonnegative.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        p.error("Learning rate must be finite and positive.")
    if not np.isfinite(args.min_delta) or args.min_delta < 0:
        p.error("The minimum improvement must be finite and nonnegative.")
    device = torch.device(args.device)
    with_gravity = args.architecture == "independent-direction-gravity"
    if with_gravity != (args.plant is not None):
        p.error("--plant goes with --architecture independent-direction-gravity, and only with it.")
    if args.output.exists():
        p.error("Output exists; use a new folder to retain previous checkpoints.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    history, dt, threshold = 50, 0.01, 0.02
    saved_records = resolve_sources(args, p)
    independent = args.architecture != "shared"
    schema, architecture, feature_order = {
        "shared": (2, "shared_lstm", LEGACY_FEATURE_ORDER),
        "independent": (3, INDEPENDENT_ARCHITECTURE, STATE_FEATURE_ORDER),
        "independent-error": (4, INDEPENDENT_ERROR_ARCHITECTURE, ERROR_FEATURE_ORDER),
        "independent-direction": (5, INDEPENDENT_DIRECTION_ARCHITECTURE, DIRECTION_FEATURE_ORDER),
        "independent-direction-gravity": (6, GRAVITY_DIRECTION_ARCHITECTURE, DIRECTION_FEATURE_ORDER),
    }[args.architecture]
    saved = {role: None if saved_records is None else
             {row["sha256"] for row in saved_records if row["split"] == role}
             for role in ("train", "validation")}
    train_episodes, train_records, names, train_audit = load_split(
        args.train, "train", history=history, dt=dt, feature_order=feature_order, only=saved["train"])
    if independent and names != HEXFELLOW_JOINT_NAMES:
        raise ValueError("Independent models require the recorded left joints1-7, then right joints1-7.")
    val_episodes, val_records, _, val_audit = load_split(
        args.val, "validation", names, history, dt, feature_order, only=saved["validation"])
    validate_split_separation(args.train, args.val, train_records, val_records)
    check_reused_identities(saved_records, train_records, val_records)
    mean, scale, baseline, target_scale = fit_statistics(train_episodes, history)
    gravity = PlantGravity(args.plant, names) if with_gravity else None
    if with_gravity:
        for ep in train_episodes + val_episodes:
            ep["gravity"] = gravity(ep["q"]).astype(np.float32)
    # The mean-torque baseline is scored against motor torque, whatever the networks predict.
    val_torque = np.concatenate([ep["torque"][history-1:] for ep in val_episodes]).astype(np.float64)
    baseline_rmse = float(np.sqrt(np.mean((baseline - val_torque)**2)))

    def evaluate():
        return {**validate(model, val_loader, baseline, loss_scale), "baseline_rmse_nm": baseline_rmse}
    weighted = args.loss_weighting == "variance"
    loss_scale = target_scale if weighted else np.ones(14)
    weight = torch.as_tensor(loss_scale ** -2, dtype=torch.float32, device=device)
    selection = "normalized_rmse" if weighted else "rmse_nm"
    training = build_dataset(train_episodes, mean, scale, history, threshold)
    validation = build_dataset(val_episodes, mean, scale, history, threshold)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=0)
    # Fresh weights: no previous checkpoint weights or test results enter training.
    model = (IndependentArmTorqueEstimator(features_per_joint=len(feature_order))
             if independent else TorqueEstimator(n_joints=14)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-6)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = args.output / "best.pt"
    print(f"Training: {len(train_episodes)} episodes, {len(training)} windows, {len(train_loader)} batches/epoch")
    print(f"Validation: {len(val_episodes)} episodes, {len(validation)} windows")
    print(f"Architecture: {architecture}; inputs: {', '.join(feature_order)}")
    if independent:
        print(f"Two independent LSTMs: each sees {7*len(feature_order)} inputs "
              f"from its own arm only ({', '.join(feature_order)}).")
    if with_gravity:
        print(f"The networks predict motor torque minus the gravity torque of {gravity.path}; "
              "errors below are those of motor torque.")
    print(f"Training on {device}; each epoch uses every training window.")
    if weighted:
        print("Loss and checkpoint selection weight each joint by 1/variance of its training torque; "
              "torque std (Nm): " + " ".join(f"{value:.3f}" for value in target_scale), flush=True)

    initial = evaluate()
    print(f"Initial validation RMSE: {initial['rmse_nm']:.4f} Nm; "
          f"mean-torque baseline: {initial['baseline_rmse_nm']:.4f} Nm", flush=True)
    best, best_rmse, best_epoch, stale, progress = float("inf"), float("inf"), 0, 0, float("inf")
    records = []
    with (args.output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_rmse_nm", "val_rmse_nm",
                                                  "val_moving_rmse_nm", "val_normalized_rmse", "seconds"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            train_rmse = train_epoch(model, train_loader, optimizer, weight)
            val = evaluate()
            row = dict(epoch=epoch, train_rmse_nm=train_rmse, val_rmse_nm=val["rmse_nm"],
                       val_moving_rmse_nm=val["moving_rmse_nm"],
                       val_normalized_rmse=val["normalized_rmse"], seconds=time.perf_counter()-started)
            records.append(row)
            writer.writerow(row)
            stream.flush()
            improved = val[selection] < best
            # Any improvement is saved; only one larger than --min-delta restarts the patience count.
            if val[selection]**2 < progress - args.min_delta:
                progress, stale = val[selection]**2, 0
            else:
                stale += 1
            if improved:
                best, best_epoch, best_rmse = val[selection], epoch, val["rmse_nm"]
                torch.save(dict(
                    schema_version=schema, model_architecture=architecture,
                    model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, n_joints=14,
                    joint_names=names, input_mean=torch.from_numpy(mean), input_scale=torch.from_numpy(scale),
                    history=history, sample_interval_s=dt, feature_order=feature_order,
                    target="tau_motor", target_units="Nm", epoch=epoch, val_mse=best_rmse**2,
                    **({"motion_direction_threshold_rad_s": MOTION_DIRECTION_THRESHOLD_RAD_S}
                       if schema in (5, 6) else {}),
                    **({"network_output": NETWORK_OUTPUT, "gravity_model": gravity_contract(gravity)}
                       if with_gravity else {}),
                    loss_weighting=args.loss_weighting, selection_metric=selection,
                    target_scale_nm=torch.from_numpy(target_scale),
                    baseline_torque_nm=torch.from_numpy(baseline),
                    baseline_source="Mean of training targets, excluding each episode's history warm-up",
                    dataset_splits={"train": train_records, "validation": val_records},
                    training_source=str(args.train.resolve()), validation_source=str(args.val.resolve()),
                    validation_metrics=val, moving_threshold_rad_s=threshold,
                    hyperparameters={"batch_size": args.batch_size, "learning_rate": args.learning_rate,
                                     "seed": args.seed, "weight_decay": 1e-6, "patience": args.patience,
                                     "min_delta": args.min_delta, "max_epochs": args.epochs,
                                     "device": args.device},
                ), checkpoint_path)
            moving_text = "n/a" if val["moving_rmse_nm"] is None else f"{val['moving_rmse_nm']:.4f}"
            print(f"Epoch {epoch:03d} | train {train_rmse:.4f} | val {val['rmse_nm']:.4f} | "
                  f"moving val {moving_text} Nm | normalized val {val['normalized_rmse']:.4f} | "
                  f"{row['seconds']:.1f}s" + (" *best" if improved else ""),
                  flush=True)
            if epoch >= 10 and stale >= args.patience:
                print("Early stopping: validation has not improved.")
                break

    summary = dict(best_epoch=best_epoch, best_val_rmse_nm=best_rmse, epochs_completed=len(records),
                   loss_weighting=args.loss_weighting, selection_metric=selection,
                   best_val_normalized_rmse=records[best_epoch-1]["val_normalized_rmse"],
                   target_scale_nm=target_scale.tolist(),
                   model_architecture=architecture, feature_order=feature_order,
                   training_episodes=len(train_episodes), validation_episodes=len(val_episodes),
                   training_windows=len(training), validation_windows=len(validation),
                   train_audit=train_audit, validation_audit=val_audit,
                   initial_validation=initial, checkpoint=str(checkpoint_path.resolve()))
    (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for field, label in (("train_rmse_nm", "Training (dropout on)"), ("val_rmse_nm", "Validation"),
                         ("val_moving_rmse_nm", "Validation during movement")):
        ax.plot([r["epoch"] for r in records],
                [np.nan if r[field] is None else r[field] for r in records], label=label)
    ax.axvline(best_epoch, color="0.6", linestyle=":", label="Saved checkpoint")
    ax.set(xlabel="Epoch", ylabel="RMSE (N·m)", title="NEXT training on separate simulated episodes")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(args.output / "learning_curve.png", dpi=180)
    plt.close(fig)
    print(f"Best validation RMSE: {best_rmse:.4f} Nm (epoch {best_epoch}, selected by {selection})")
    print("Saved:", checkpoint_path.resolve())


if __name__ == "__main__":
    main()
