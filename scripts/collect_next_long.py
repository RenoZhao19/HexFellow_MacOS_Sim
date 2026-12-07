"""Collect ten continuous 60-second MuJoCo sessions; eight train, two validation.

Put this single file in HexFellow_MacOS_Sim/scripts/, then run from the repo root:
    python scripts/collect_next_long.py --output runs/next_sessions_local_v3

Slow/medium/faster phases, small/large excursions, left/right/both arms.
Uses your existing simulation, controller, and recorder. Does not train a model
or edit any other source files. Runs headlessly; writes NPZ recordings, manifests,
and coverage reports. --plan-only prepares the trajectories without simulating.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np



def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)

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

def quintic(u):
    """Unit displacement and its first two derivatives in normalized time."""
    if u <= 0:
        return 0., 0., 0.
    if u >= 1:
        return 1., 0., 0.
    return (10*u**3-15*u**4+6*u**5,
            30*u**2-60*u**3+30*u**4, 60*u-180*u**2+120*u**3)

class SessionTrajectory:
    """Interpolate a frozen ``next_continuous_session`` specification on the control grid."""

    def __init__(self, model, initial_q, spec):
        import pinocchio as pin
        self.pin = pin
        if spec.get("type") != "next_continuous_session":
            raise ValueError("SessionTrajectory requires type next_continuous_session")
        if model.nq != 15 or model.nv != 15:
            raise ValueError("Session trajectories require the fixed-base 15-coordinate model")
        self.model, self.data = model, model.createData()
        self.q0 = np.asarray(initial_q, dtype=float).copy()
        self.waypoints = np.asarray(spec["joint_waypoints"], dtype=float).copy()
        durations = np.asarray(spec["segment_durations_s"], dtype=float)
        if (self.q0.shape != (15,) or not np.isfinite(self.q0).all()
                or self.waypoints.ndim != 2 or self.waypoints.shape[1:] != (15,)
                or len(self.waypoints) < 2 or not np.isfinite(self.waypoints).all()):
            raise ValueError("Finite joint waypoints must have shape (N, 15), N >= 2")
        if durations.shape != (len(self.waypoints) - 1,) or not np.isfinite(durations).all() or np.any(durations <= 0):
            raise ValueError("Each waypoint segment requires a finite positive duration")
        self.sample_interval_s = float(spec.get("sample_interval_s", .01))
        if not np.isfinite(self.sample_interval_s) or self.sample_interval_s <= 0:
            raise ValueError("sample_interval_s must be finite and positive")
        self.settle_s = float(spec.get("settle_s", 1.))
        self.final_hold_s = float(spec.get("final_hold_s", 1.5))
        holds = np.array([self.settle_s, self.final_hold_s])
        if not np.isfinite(holds).all() or np.any(holds < 0):
            raise ValueError("Initial and final hold durations must be finite and nonnegative")
        times = np.r_[holds, durations]
        ticks = np.rint(times / self.sample_interval_s)
        if not np.allclose(times, ticks * self.sample_interval_s, atol=1e-10, rtol=0):
            raise ValueError("All durations must be integer multiples of sample_interval_s")
        if not np.allclose(self.waypoints[0], self.q0, atol=1e-12, rtol=0):
            raise ValueError("The first waypoint must equal the benchmark initial state")
        self.waypoints[0] = self.q0
        if not np.allclose(self.waypoints[:, 0], self.q0[0], atol=1e-12, rtol=0):
            raise ValueError("The lift must remain fixed throughout a session")
        self.waypoints[:, 0] = self.q0[0]
        arm_margin = np.minimum(self.waypoints[:, 1:] - model.lowerPositionLimit[1:],
                                model.upperPositionLimit[1:] - self.waypoints[:, 1:])
        if np.min(arm_margin) < .04 - 1e-12:
            raise ValueError("Session waypoints require at least 0.04 rad arm joint-limit margin")
        if not model.lowerPositionLimit[0] <= self.q0[0] <= model.upperPositionLimit[0]:
            raise ValueError("Initial lift position violates its joint limit")
        # Quintic position interpolation is a convex combination of each pair of
        # endpoints, so endpoint margins bound every point of every segment.
        self.geometry_margin_rad = float(np.min(arm_margin))
        self.segment_durations_s = ticks[2:] * self.sample_interval_s
        self.segment_starts_s = (ticks[0] + np.r_[0., np.cumsum(ticks[2:-1])]) * self.sample_interval_s
        self.segment_ends_s = (ticks[0] + np.cumsum(ticks[2:])) * self.sample_interval_s
        self.motion_end_s = float(self.segment_ends_s[-1])
        self.duration_s = float(np.sum(ticks) * self.sample_interval_s)
        self.travel_s = self.motion_end_s - self.settle_s
        self.kind = str(spec.get("name", "next_continuous_session"))
        self.dual = True
        self.moving_arms = ["left", "right"]
        self.frame_ids = {side: model.getFrameId(side + "_tcp") for side in self.moving_arms}
        if any(frame >= model.nframes for frame in self.frame_ids.values()):
            raise ValueError("Session model requires left_tcp and right_tcp frames")
        pin.framesForwardKinematics(model, self.data, self.q0)
        self.initial = {side: self.data.oMf[frame].copy() for side, frame in self.frame_ids.items()}

    def joint_state(self, time_s):
        """Return analytic q, qdot, qddot at absolute session simulation time."""
        time_s = float(time_s)
        if not np.isfinite(time_s):
            raise ValueError("Sample time must be finite")
        if time_s <= self.settle_s:
            return self.waypoints[0].copy(), np.zeros(15), np.zeros(15)
        if time_s >= self.motion_end_s:
            return self.waypoints[-1].copy(), np.zeros(15), np.zeros(15)
        index = int(np.searchsorted(self.segment_ends_s, time_s, side="right"))
        duration = self.segment_durations_s[index]
        u = (time_s - self.segment_starts_s[index]) / duration
        h, dh, ddh = quintic(u)
        delta = self.waypoints[index + 1] - self.waypoints[index]
        return (self.waypoints[index] + delta * h,
                delta * dh / duration, delta * ddh / duration**2)

    def joint_sample(self, time_s):
        return self.joint_state(time_s)

    def sample(self, time_s):
        pin = self.pin
        q, velocity, acceleration = self.joint_state(time_s)
        pin.computeJointJacobiansTimeVariation(self.model, self.data, q, velocity)
        pin.updateFramePlacements(self.model, self.data)
        poses, twists, derivatives = {}, {}, {}
        for side, frame in self.frame_ids.items():
            poses[side] = self.data.oMf[frame].copy()
            jac = pin.getFrameJacobian(self.model, self.data, frame, pin.LOCAL)
            jac_dot = pin.getFrameJacobianTimeVariation(self.model, self.data, frame, pin.LOCAL)
            twists[side] = jac @ velocity
            derivatives[side] = jac @ acceleration + jac_dot @ velocity
        return poses, twists, derivatives

    def motion_mask(self, times):
        times = np.asarray(times)
        return (times >= self.settle_s) & (times <= self.motion_end_s)


DT = .01
HISTORY = 50
MOVING_THRESHOLD = .02


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _metrics(q, velocity, torque, command):
    if not len(q):
        raise ValueError("A requested reporting interval contains no samples.")
    percentile = np.percentile(torque, [0, 1, 50, 99, 100], axis=0)
    return dict(
        rows=len(q), q_min_rad=q.min(axis=0).tolist(), q_max_rad=q.max(axis=0).tolist(),
        torque_min_nm=percentile[0].tolist(), torque_p01_nm=percentile[1].tolist(),
        torque_p50_nm=percentile[2].tolist(), torque_p99_nm=percentile[3].tolist(),
        torque_max_nm=percentile[4].tolist(),
        velocity_abs_p99_rad_s=np.percentile(np.abs(velocity), 99, axis=0).tolist(),
        velocity_rms_rad_s=np.sqrt(np.mean(velocity**2, axis=0)).tolist(),
        tracking_error_abs_p99_rad=np.percentile(np.abs(command-q), 99, axis=0).tolist(),
        moving_fraction=float(np.mean(np.any(np.abs(velocity) > MOVING_THRESHOLD, axis=1))),
        arm_moving_fraction={side: float(np.mean(np.any(
            np.abs(velocity[:, part]) > MOVING_THRESHOLD, axis=1)))
            for side, part in (("left", slice(0, 7)), ("right", slice(7, 14)))}
    )


def _combine(parts):
    return [np.concatenate([part[i] for part in parts]) for i in range(4)]


def report(root):
    """Write JSON, per-joint CSV and PNG; return the JSON-ready report.

    Overall metrics exclude each episode's 49 history warm-up rows. Phase metrics
    use recorded simulation timestamps, rounded to the 100-Hz clock to avoid
    floating-point boundary ambiguity. All quantities are measured recordings;
    requested joint waypoints are used only for phase names and scheduled times.
    """
    root = Path(root).resolve()
    joint_names = None
    splits, episode_reports, phase_reports = {}, [], []
    split_arrays = {}
    tempo_rows = defaultdict(list)
    warnings = []
    for role in ("train", "validation"):
        directory = root / role
        manifest = json.loads((directory / "manifest.json").read_text())
        if (manifest.get("kind") != "next_free_motion_test_suite"
                or manifest.get("split_role") != role or not manifest.get("completed")):
            raise ValueError(f"Expected a completed {role} session manifest: {directory}")
        accepted = [row for row in manifest["episodes"] if row.get("accepted") is True]
        if not accepted:
            raise ValueError(f"No accepted {role} sessions.")
        parts, durations, identities = [], [], set()
        planned = defaultdict(float)
        phase_counts = defaultdict(int)
        for row in accepted:
            path = (directory / row["data_path"]).resolve()
            if path in identities:
                raise ValueError(f"Duplicate session recording: {path}")
            identities.add(path)
            summary = json.loads((directory / row["summary_path"]).read_text())
            contact = summary.get("contacts") or {}
            if (not summary.get("completed") or summary.get("failure")
                    or contact.get("contact_steps") != 0 or contact.get("saturated_steps") != 0):
                raise ValueError(f"An accepted session failed its physics audit: {path}")
            spec = json.loads((directory / row["spec_path"]).read_text())
            with np.load(path, allow_pickle=False) as data:
                names = data["joint_names"].astype(str).tolist()
                t = np.asarray(data["time_s"], dtype=float)
                arrays = [np.asarray(data[k], dtype=float)
                          for k in ("q", "qdot", "tau_motor", "q_cmd")]
            if len(names) != 14 or len(set(names)) != 14:
                raise ValueError(f"Expected fourteen distinct arm joints: {path}")
            if joint_names is None:
                joint_names = names
            elif names != joint_names:
                raise ValueError(f"Joint order differs between recordings: {path}")
            if t.ndim != 1 or len(t) < HISTORY or any(a.shape != (len(t), 14) for a in arrays):
                raise ValueError(f"Invalid recording dimensions: {path}")
            if not all(np.isfinite(a).all() for a in [t, *arrays]):
                raise ValueError(f"Nonfinite recording: {path}")
            if not np.allclose(np.diff(t), DT, rtol=0, atol=1e-6):
                raise ValueError(f"Recording has gaps or is not at 100 Hz: {path}")
            duration = float(t[-1] - t[0])
            scored = [a[HISTORY-1:] for a in arrays]
            parts.append(scored)
            durations.append(duration)
            episode_reports.append(dict(split=role, episode=row["name"],
                recorded_duration_s=duration, model_windows=len(scored[0]),
                initial_posture=spec.get("posture"), metrics=_metrics(*scored)))

            phase_durations = np.asarray(spec["segment_durations_s"], dtype=float)
            phases = spec["phases"]
            if len(phases) != len(phase_durations) or not len(phases):
                raise ValueError(f"Phase metadata and durations disagree: {path}")
            if not np.isfinite(phase_durations).all() or np.any(phase_durations <= 0):
                raise ValueError(f"Phase durations must be finite and positive: {path}")
            start = float(spec.get("settle_s", 1.))
            ticks = np.rint(t / DT).astype(np.int64)
            for i, (phase, seconds) in enumerate(zip(phases, phase_durations)):
                end = start + float(seconds)
                mask = (ticks >= round(start / DT)) & (ticks < round(end / DT))
                selected = [a[mask] for a in arrays]
                metrics = _metrics(*selected)
                tempo = phase["tempo"]
                arms = phase["arms"]
                if tempo not in ("slow", "medium", "faster") or not arms or any(
                        arm not in ("left", "right") for arm in arms):
                    raise ValueError(f"Invalid phase labels: {path}")
                if not np.isclose(phase["duration_s"], seconds, rtol=0, atol=1e-8):
                    raise ValueError(f"Phase duration label disagrees with trajectory: {path}")
                key = f"{tempo}/{'both' if len(arms) == 2 else arms[0]}/{phase['excursion']}"
                planned[key] += float(seconds)
                phase_counts[key] += 1
                phase_reports.append(dict(split=role, episode=row["name"], phase=i,
                    tempo=tempo, arms=arms, excursion=phase["excursion"], start_s=start,
                    end_s=end, requested_duration_s=float(seconds), metrics=metrics))
                # Compare tempo using only arms requested to move in that phase.
                for arm in arms:
                    part = slice(0, 7) if arm == "left" else slice(7, 14)
                    tempo_rows[(role, tempo, arm)].append(selected[1][:, part])
                start = end
        combined = _combine(parts)
        split_arrays[role] = combined
        splits[role] = dict(episodes=len(accepted),
            rejected_episodes=sum(not row.get("accepted", False) for row in manifest["episodes"]),
            recorded_duration_s=float(sum(durations)), episode_durations_s=durations,
            model_windows=len(combined[0]), planned_seconds_by_category=dict(planned),
            phase_counts_by_category=dict(phase_counts), metrics=_metrics(*combined))

    train_q, _, train_torque, _ = split_arrays["train"]
    val_q, _, val_torque, _ = split_arrays["validation"]
    categories = set(splits["train"]["planned_seconds_by_category"]) | set(
        splits["validation"]["planned_seconds_by_category"])
    planned_totals = {role: sum(value["planned_seconds_by_category"].values())
                      for role, value in splits.items()}
    for category in sorted(categories):
        fractions = {role: splits[role]["planned_seconds_by_category"].get(category, 0.)
                     / planned_totals[role] for role in splits}
        if not np.isclose(fractions["train"], fractions["validation"], atol=1e-8, rtol=0):
            warnings.append(f"Scheduled {category} time differs between splits: "
                            f"{100*fractions['train']:.2f}% training versus "
                            f"{100*fractions['validation']:.2f}% validation.")
    q_outside = ((val_q < train_q.min(axis=0) - .02)
                 | (val_q > train_q.max(axis=0) + .02)).mean(axis=0)
    torque_outside = ((val_torque < train_torque.min(axis=0) - .01)
                      | (val_torque > train_torque.max(axis=0) + .01)).mean(axis=0)
    for i, name in enumerate(joint_names):
        if q_outside[i] > 0:
            warnings.append(f"{name}: {100*q_outside[i]:.2f}% of validation position rows "
                            "are outside the training range by more than 0.02 rad.")
        if torque_outside[i] > 0:
            warnings.append(f"{name}: {100*torque_outside[i]:.2f}% of validation torque rows "
                            "are outside the training range by more than 0.01 N m.")
    tempo_reports = []
    for (role, tempo, arm), parts in sorted(tempo_rows.items()):
        velocity = np.concatenate(parts)
        tempo_reports.append(dict(split=role, tempo=tempo, arm=arm, rows=len(velocity),
            joint_velocity_rms_rad_s=float(np.sqrt(np.mean(velocity**2))),
            joint_velocity_abs_p99_rad_s=float(np.percentile(np.abs(velocity), 99))))
    by_tempo = {(r["split"], r["tempo"], r["arm"]): r for r in tempo_reports}
    for role in splits:
        for arm in ("left", "right"):
            slow = by_tempo.get((role, "slow", arm))
            faster = by_tempo.get((role, "faster", arm))
            if slow is None or faster is None:
                warnings.append(f"{role}/{arm}: missing slow or faster phase coverage.")
            elif faster["joint_velocity_rms_rad_s"] <= slow["joint_velocity_rms_rad_s"]:
                warnings.append(f"{role}/{arm}: measured faster-phase joint-speed RMS "
                                "does not exceed slow-phase RMS.")
    total_s = sum(v["recorded_duration_s"] for v in splits.values())
    result = dict(schema_version=1, joint_names=joint_names, sample_interval_s=DT,
        history_samples=HISTORY, moving_threshold_rad_s=MOVING_THRESHOLD,
        recorded_duration_s=total_s,
        training_time_fraction=splits["train"]["recorded_duration_s"] / total_s,
        definition="Recorded joint state and actuator torque; no estimator or test data used. "
        "Overall metrics exclude each episode's first 49 history rows. Phase metrics use "
        "absolute simulation timestamps on the 100-Hz grid. Tempo is a duration setting; "
        "achieved speeds depend on displacement and controller constraints.",
        limitation="Marginal coverage does not guarantee coverage of joint combinations or model accuracy. "
        "Warnings do not remove or replace validation recordings.",
        splits=splits, episodes=episode_reports, phases=phase_reports,
        achieved_speed_by_tempo=tempo_reports,
        validation_position_outside_train_fraction=q_outside.tolist(),
        validation_torque_outside_train_fraction=torque_outside.tolist(), warnings=warnings)
    _write_json(root / "session_coverage.json", result)
    metric_keys = [key for key, value in splits["train"]["metrics"].items() if isinstance(value, list)]
    with (root / "session_coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "scope", "episode", "phase", "joint", *metric_keys])
        writer.writeheader()
        sources = ([dict(split=role, scope="split", episode="", phase="", metrics=v["metrics"])
                    for role, v in splits.items()]
                   + [dict(scope="episode", phase="", **v) for v in episode_reports]
                   + [dict(scope="phase", **v) for v in phase_reports])
        for item in sources:
            for i, name in enumerate(joint_names):
                writer.writerow(dict(split=item["split"], scope=item["scope"],
                    episode=item["episode"], phase=item["phase"], joint=name,
                    **{key: item["metrics"][key][i] for key in metric_keys}))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
    for role, offset, color in (("train", -.12, "tab:blue"), ("validation", .12, "tab:orange")):
        value = splits[role]["metrics"]
        x = np.arange(14) + offset
        axes[0].vlines(x, value["torque_min_nm"], value["torque_max_nm"], color=color, lw=1.5, alpha=.4)
        axes[0].vlines(x, value["torque_p01_nm"], value["torque_p99_nm"], color=color, lw=5, label=role)
        axes[0].scatter(x, value["torque_p50_nm"], color=color, s=15)
        for arm, style in (("left", "-o"), ("right", "--s")):
            axes[1].plot(range(3), [by_tempo[(role, tempo, arm)]["joint_velocity_rms_rad_s"]
                for tempo in ("slow", "medium", "faster")], style, color=color, label=f"{role}: {arm}")
    axes[0].set_xticks(range(14), [f"{side}{i}" for side in ("L", "R") for i in range(1, 8)])
    axes[0].set(ylabel="Recorded actuator torque (N m)",
        title="Achieved torque coverage: thin min–max, thick 1st–99th percentile, dot median")
    axes[1].set_xticks(range(3), ["slow (9 s)", "medium (6 s)", "faster (4 s)"])
    axes[1].set(ylabel="Measured joint-speed RMS (rad/s)",
        title="Requested moving arms only; actual recorded motion")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.legend()
    figure.savefig(root / "session_coverage.png", dpi=160)
    plt.close(figure)
    return result



ROOT = Path(__file__).resolve().parents[1]
TEMPOS = {"slow": 9., "medium": 6., "faster": 4.}
ARM_GROUPS = (["left"], ["right"], ["left", "right"])
MIRROR = np.array([-1., 1., -1., 1., -1., 1., -1.])
RADIUS = np.array([.52, .26, .30, .38, .22, .14, .20])


def geometry():
    from hexfellow_deploy.benchmark.run import initial_state
    from hexfellow_deploy.robot.joints import JOINTS
    source = ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
    nodes = {j.attrib["name"]: j for j in ET.parse(source).getroot().findall("joint")}
    lower = np.array([float(nodes[n].find("limit").attrib["lower"]) for n in JOINTS])
    upper = np.array([float(nodes[n].find("limit").attrib["upper"]) for n in JOINTS])
    starts = {p: initial_state(p) for p in ("nominal", "heldout")}
    return list(JOINTS), lower, upper, starts


def make_spec(seed, session_index, geo):
    names, lower, upper, starts = geo
    rng = np.random.default_rng(seed)
    posture = "nominal" if session_index % 2 == 0 else "heldout"
    q = starts[posture].copy()
    center = .5 * (starts["nominal"] + starts["heldout"])
    lo = np.maximum(lower + .055, center - np.r_[0., RADIUS, RADIUS])
    hi = np.minimum(upper - .055, center + np.r_[0., RADIUS, RADIUS])
    lo[0] = hi[0] = center[0]
    phases = []
    for i, (tempo, duration) in enumerate(TEMPOS.items()):
        for j, arms in enumerate(ARM_GROUPS):
            # The two session types have complementary amplitude assignments;
            # eight train / two val sessions repeat exactly the same mixture.
            size = "small" if (i * 3 + j + session_index) % 2 else "large"
            phases.append(dict(tempo=tempo, duration_s=duration, arms=list(arms), excursion=size))
    rng.shuffle(phases)
    waypoints = [q.tolist()]
    for phase_index, phase in enumerate(phases):
        target = q.copy()
        for arm in phase["arms"]:
            part = slice(1, 8) if arm == "left" else slice(8, 15)
            # Different samples for the arms prevent a mirrored-motion shortcut.
            if phase["excursion"] == "small":
                step = rng.choice([-1., 1.], 7) * rng.uniform(.10, .30, 7) * RADIUS
                candidate = q[part] + step
            else:
                # Cross toward the opposite half of the operating box. This
                # deliberately visits both directions instead of clustering at home.
                direction = np.where(q[part] >= center[part], -1., 1.)
                candidate = center[part] + direction * rng.uniform(.65, 1., 7) * RADIUS
            target[part] = np.clip(candidate, lo[part], hi[part])
        if not np.any(np.abs(target - q) > 1e-4):
            raise ValueError("A planned phase contains no motion")
        phase["start_s"] = 1. + sum(p["duration_s"] for p in phases[:phase_index])
        phase["end_s"] = phase["start_s"] + phase["duration_s"]
        waypoints.append(target.tolist())
        q = target
    return dict(name=f"next_session_{session_index:02d}", type="next_continuous_session",
                posture=posture, arms=["left", "right"], sample_interval_s=.01,
                settle_s=1., final_hold_s=2., joint_names=names,
                joint_waypoints=waypoints, segment_durations_s=[p["duration_s"] for p in phases],
                phases=phases, waypoint_seed=seed, duration_s=60.,
                operating_region=dict(lower=lo.tolist(), upper=hi.tolist(),
                                      description="Nominal/heldout region; excludes extended posture family"),
                purpose="Free-motion motor torque learning; continuous physics between all waypoints")


def make_plan(output, seed, geo):
    if output.exists():
        raise FileExistsError("Output exists: use --resume for this frozen plan or choose a new directory")
    output.mkdir(parents=True)
    seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(12)]
    plan = dict(schema_version=1, generator="next_sessions_single_file_v1", master_seed=seed,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                duration_s=600., split_seconds=dict(train=480., validation=120.),
                session_seconds=60., completed=False,
                note="Validation paths are frozen before any simulation; failed paths are not rerolled.")
    write_json(output / "collection.json", plan)
    for role, indices, role_seed in (("train", range(8), seeds[10]), ("validation", range(8, 10), seeds[11])):
        directory = output / role
        (directory / "specs").mkdir(parents=True)
        episodes = []
        for index in indices:
            name = f"episode_{index:03d}"
            spec = make_spec(seeds[index], index, geo)
            spec_path = directory / "specs" / f"{name}.json"
            write_json(spec_path, spec)
            episodes.append(dict(name=name, accepted=False, status="planned", duration_s=0.,
                data_path=f"{name}/plant/next_data.npz", summary_path=f"{name}/summary.json",
                metadata_path=f"{name}/metadata.json", spec_path=f"specs/{name}.json",
                spec_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                posture=spec["posture"], arms=spec["arms"], waypoint_seed=seeds[index], rejection_reasons=[]))
        write_json(directory / "manifest.json", dict(schema_version=1, kind="next_free_motion_test_suite",
            generator="next_sessions_single_file_v1", seed=role_seed, split_role=role, completed=False,
            requested_duration_s=60. * len(episodes), accepted_duration_s=0., episodes=episodes))
    return plan


def validate_plan(output, seed, geo, manifests):
    """A partial or edited manifest must never silently become a smaller dataset."""
    seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(12)]
    for role, indices, role_seed in (("train", list(range(8)), seeds[10]),
                                    ("validation", list(range(8, 10)), seeds[11])):
        m = manifests[role]
        expected_names = [f"episode_{i:03d}" for i in indices]
        if (m.get("kind") != "next_free_motion_test_suite" or m.get("split_role") != role
                or m.get("seed") != role_seed or m.get("requested_duration_s") != len(indices) * 60.
                or [r.get("name") for r in m.get("episodes", [])] != expected_names):
            raise ValueError(f"Frozen {role} manifest does not contain the original session plan")
        for index, row in zip(indices, m["episodes"]):
            expected = make_spec(seeds[index], index, geo)
            name = row["name"]
            for key, suffix in (("data_path", "plant/next_data.npz"), ("summary_path", "summary.json"),
                                ("metadata_path", "metadata.json")):
                if row.get(key) != f"{name}/{suffix}":
                    raise ValueError(f"Frozen episode path changed: {role}/{name}/{key}")
            if row.get("spec_path") != f"specs/{name}.json":
                raise ValueError("Frozen specification path changed")
            path = output / role / row["spec_path"]
            if json.loads(path.read_text()) != expected or hashlib.sha256(path.read_bytes()).hexdigest() != row["spec_sha256"]:
                raise ValueError(f"Frozen specification changed: {path}")


def run_episode(directory, row, joint_names):
    spec_path = directory / row["spec_path"]
    if hashlib.sha256(spec_path.read_bytes()).hexdigest() != row["spec_sha256"]:
        raise ValueError(f"Frozen specification changed: {spec_path}")
    episode = directory / row["name"]
    # Reuse finished evidence after interruption, never overwrite a recording.
    if not (episode / "summary.json").exists():
        if episode.exists():
            raise RuntimeError(f"Partial episode at {episode}; inspect it before retrying. No files overwritten.")
        command = [sys.executable, str(Path(__file__).resolve()), "--_episode",
                   str(spec_path), str(episode)]
        print(f"Simulating {directory.name}/{row['name']} (60 s)", flush=True)
        with (directory / f"{row['name']}.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"), check=False)
        returncode = result.returncode
    else:
        returncode = 0 if json.loads((episode / "summary.json").read_text()).get("completed") else 1
    for key, suffix in (("data_sha256", "plant/next_data.npz"), ("summary_sha256", "summary.json")):
        if row.get(key) and (not (episode / suffix).is_file() or
                hashlib.sha256((episode / suffix).read_bytes()).hexdigest() != row[key]):
            raise ValueError(f"Previously recorded evidence changed: {episode / suffix}")
    details, reasons = inspect_episode(episode, returncode)
    if (episode / "metadata.json").exists():
        metadata = json.loads((episode / "metadata.json").read_text())
        if (metadata.get("trajectory_spec") != json.loads(spec_path.read_text())
                or not np.isclose(metadata.get("dt_s", 0.), .01)
                or metadata.get("arguments", {}).get("plant") != "mit"
                or metadata.get("arguments", {}).get("solver") != "direct"):
            reasons.append("Recorded metadata does not match the frozen 100 Hz MuJoCo specification")
    if abs(details.get("duration_s", 0.) - 60.) > 1e-6:
        reasons.append("Recording does not contain exactly 60 seconds")
    if (episode / "summary.json").exists():
        summary = json.loads((episode / "summary.json").read_text())
        checks = summary.get("constraint_checks") or {}
        for key in ("reference_acceleration_ratio", "reference_jerk_ratio"):
            if not np.isfinite(checks.get(key, np.nan)) or checks[key] > 1.0001:
                reasons.append(f"Failed controller constraint: {key}")
        if checks.get("planner_failures") != 0:
            reasons.append("Target planner audit failed")
    if not reasons:
        with np.load(episode / "plant/next_data.npz", allow_pickle=False) as data:
            if data["joint_names"].astype(str).tolist() != joint_names:
                reasons.append("Joint order mismatch")
    if not reasons:
        details.update(data_sha256=hashlib.sha256((episode / "plant/next_data.npz").read_bytes()).hexdigest(),
                       summary_sha256=hashlib.sha256((episode / "summary.json").read_bytes()).hexdigest())
    return dict(details, accepted=not reasons, status="accepted" if not reasons else "rejected",
                returncode=returncode, rejection_reasons=reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New recording folder; default: timestamped folder under runs/")
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue the same frozen plan without overwriting episodes")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    output = (args.output or ROOT / "runs" / datetime.now().strftime("next_sessions_%Y%m%d_%H%M%S_%f")).resolve()
    print("Recording directory:", output, flush=True)
    geo = geometry()
    if args.resume:
        plan = json.loads((output / "collection.json").read_text())
        if (plan.get("generator") != "next_sessions_single_file_v1" or plan["master_seed"] != args.seed
                or plan.get("script_sha256") != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
            parser.error("Resume must use this collector and the original seed")
    else:
        plan = make_plan(output, args.seed, geo)
    if args.plan_only:
        print("Frozen 10-session plan:", output)
        return
    manifests = {r: json.loads((output / r / "manifest.json").read_text()) for r in ("train", "validation")}
    validate_plan(output, args.seed, geo, manifests)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_episode, output / role, row, geo[0][1:]): (role, row)
                   for role, m in manifests.items() for row in m["episodes"]}
        for future in as_completed(futures):
            role, row = futures[future]
            try:
                row.update(future.result())
            except Exception as error:
                row.update(accepted=False, status="error", rejection_reasons=[f"{type(error).__name__}: {error}"])
            m = manifests[role]
            m["accepted_duration_s"] = sum(r["duration_s"] for r in m["episodes"] if r["accepted"])
            m["completed"] = all(r["accepted"] for r in m["episodes"])
            write_json(output / role / "manifest.json", m)
            print(f"{role}/{row['name']}: {row['status']} " + "; ".join(row["rejection_reasons"]), flush=True)
    plan["completed"] = all(m["completed"] for m in manifests.values())
    write_json(output / "collection.json", plan)
    if not plan["completed"]:
        raise RuntimeError(f"Dataset incomplete. Inspect rejection evidence in {output}; no validation reroll performed.")
    report(output)
    print("Completed 600 recorded seconds: 8 training sessions / 2 validation sessions.", flush=True)




def run_simulation(spec_path, output):
    """Use an isolated process-local target factory; repository files stay intact."""
    # This import preserves the runtime's qpsolvers-before-Pinocchio ordering.
    from hexfellow_deploy.benchmark import run as benchmark
    from hexfellow_deploy.benchmark import diverse

    spec_path, output = Path(spec_path).resolve(), Path(output).resolve()
    spec = json.loads(spec_path.read_text())
    if spec.get("type") != "next_continuous_session":
        raise ValueError("This worker requires a next_continuous_session specification")
    if not np.isclose(spec.get("sample_interval_s", 0.), .01, atol=1e-12, rtol=0):
        raise ValueError("This collector requires 100 Hz trajectories")
    original_factory = diverse.DiverseTrajectory
    original_argv = sys.argv

    def trajectory_factory(model, initial_q, trajectory_spec, speed):
        if trajectory_spec.get("type") == "next_continuous_session":
            return SessionTrajectory(model, initial_q, trajectory_spec)
        return original_factory(model, initial_q, trajectory_spec, speed)

    try:
        diverse.DiverseTrajectory = trajectory_factory
        sys.argv = ["next-session-simulation", "--plant", "mit", "--solver", "direct", "--hz", "100",
                    "--derivatives", "--trajectory-spec", str(spec_path), "--output", str(output)]
        benchmark.main()
    finally:
        diverse.DiverseTrajectory = original_factory
        sys.argv = original_argv


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_episode":
        if len(sys.argv) != 4:
            raise SystemExit("Internal worker requires a specification and output directory")
        run_simulation(sys.argv[2], sys.argv[3])
    else:
        main()
