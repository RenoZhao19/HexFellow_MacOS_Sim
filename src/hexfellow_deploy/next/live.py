"""Causal, measured-only NEXT inference for the hardware demo pipeline.

This module opens no hardware. Incoming values must already use model joint
order/axes: left joints 1--7, then right joints 1--7; rad, rad/s and joint Nm.
The sampler preserves host-receive timing. It never interpolates toward a frame
that arrived after the output grid, or replaces missing measured effort.
"""
from __future__ import annotations

from collections import deque
import hashlib
from io import BytesIO
import math
from pathlib import Path
import re
import time

import numpy as np
import torch

from .checkpoint import (DIRECTION_FEATURE_ORDER, GRAVITY_DIRECTION_ARCHITECTURE, HEXFELLOW_JOINT_NAMES,
                         INDEPENDENT_ARCHITECTURE, INDEPENDENT_DIRECTION_ARCHITECTURE,
                         MOTION_DIRECTION_THRESHOLD_RAD_S, STATE_FEATURE_ORDER, last_motion_direction,
                         load_estimator, make_features)
from .gravity import NETWORK_OUTPUT, robot_gravity


DT = .01
GRID_TOLERANCE_S = 1e-6
# Checkpoints the hardware path takes: schema -> (architecture, inputs). All read measured
# q and qdot only; none reads the command (schema 4), which would predict contact away.
LIVE_SCHEMAS = {3: (INDEPENDENT_ARCHITECTURE, STATE_FEATURE_ORDER),
                5: (INDEPENDENT_DIRECTION_ARCHITECTURE, DIRECTION_FEATURE_ORDER),
                6: (GRAVITY_DIRECTION_ARCHITECTURE, DIRECTION_FEATURE_ORDER)}
# A joint's last motion direction outlives the window: it says on which side of its friction
# band the joint was left, however long ago. It is kept over a break in the 100 Hz grid no
# longer than the model's own window; after a longer one the joint may have moved unseen, and
# the direction returns to 0, the value the training data has for "not seen moving yet".
DIRECTION_KEPT_OVER_GAP_S = .5
# What a model list calls each schema's inputs.
INPUT_NAMES = {3: "qv", 5: "qv_dir", 6: "qv_dir_gravity"}
# A teleop take is exported as <stamp>_take_<n>/training/...; scripted recordings are replays.
TELEOP_RECORDING = re.compile(r"_take_\d+(/|$)")


def live_schema(checkpoint):
    """The schema of a checkpoint dictionary the hardware path takes; ValueError for any other."""
    if not isinstance(checkpoint, dict):
        raise ValueError("NEXT checkpoint must be a dictionary")
    schema = checkpoint.get("schema_version")
    if (isinstance(schema, bool) or schema not in LIVE_SCHEMAS
            or (checkpoint.get("model_architecture"), checkpoint.get("feature_order")) != LIVE_SCHEMAS[schema]
            or checkpoint.get("joint_names") != HEXFELLOW_JOINT_NAMES):
        raise ValueError("Hardware NEXT requires schema 3 independent_arms_lstm with [q, qdot], or "
                         "schema 5 independent_arms_direction_lstm or schema 6 "
                         "independent_arms_direction_gravity_lstm with [q, qdot, last_motion_direction], "
                         "and exact left-then-right model joint names")
    interval = checkpoint.get("sample_interval_s")
    if (isinstance(interval, bool) or not isinstance(interval, (int, float))
            or not math.isfinite(interval) or not math.isclose(interval, DT, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Hardware NEXT requires a 100 Hz checkpoint")
    return schema


def training_data(checkpoint):
    """'script', 'teleop' or 'script+teleop': the kinds of recordings a checkpoint was trained on."""
    rows = (checkpoint.get("dataset_splits") or {}).get("train") or []
    kinds = {"teleop" if TELEOP_RECORDING.search(str(row.get("path", ""))) else "script"
             for row in rows if isinstance(row, dict)}
    return "+".join(sorted(kinds)) or "unknown"


def checkpoint_summary(path):
    """What a model list shows for a file the hardware estimator takes, or None for any other file.

    Reads the file's own record only (inputs, training recordings); it does not load the
    weights or a gravity model. scripts/next_checkpoints.py and a session's start do.
    """
    try:
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        schema = live_schema(checkpoint)
    except Exception:
        return None
    return dict(inputs=INPUT_NAMES[schema], data=training_data(checkpoint), schema_version=schema,
                epoch=checkpoint.get("epoch"))


def _timestamp(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a finite nonnegative timestamp")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite nonnegative timestamp") from error
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{label} must be a finite nonnegative timestamp")
    return result


def _vector(value, size, label, dtype=np.float64):
    try:
        result = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain {size} finite values") from error
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite values")
    return result.copy()


class LiveTorqueEstimator:
    """Frozen independent-arm model with an explicit 100 Hz history.

    Takes a schema-3 checkpoint (inputs q, qdot), a schema-5 one (q, qdot and each
    joint's last motion direction) or a schema-6 one (the same inputs; the networks
    predict motor torque minus the robot model's gravity torque, which is added back
    here, so ``prediction`` is motor torque for every schema). ``append`` predicts
    the torque at the newest complete window's last sample.

    A schema-6 checkpoint needs the gravity model it was trained with. By default
    that is the robot built from this checkout's assets (gravity.robot_gravity);
    ``gravity`` replaces it. Either must reproduce the torques stored in the
    checkpoint, or loading fails.
    Residual sign is measured motor torque minus predicted free-motion torque;
    the corresponding torque *on the robot* has the opposite sign. No persistent
    LSTM state is carried across overlapping windows, matching offline training.

    A skipped grid clears the window and starts a new warm-up. A duplicate or
    regressed timestamp is rejected. Invalid input/output also clears history.
    Model replacement happens between sessions through a different checkpoint.

    The last motion direction is the one state carried from row to row, as
    checkpoint.last_motion_direction carries it through a recording: it starts at 0
    and follows every accepted row, also while the window is warming up. A skipped
    grid of at most DIRECTION_KEPT_OVER_GAP_S leaves it as it was; a longer one, a
    rejected sample and ``reset`` return it to 0.
    """

    def __init__(self, checkpoint_path, threads=1, gravity=None):
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 32:
            raise ValueError("Inference CPU threads must be an integer in [1, 32]")
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        payload = self.checkpoint_path.read_bytes()
        self.checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
        checkpoint = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        schema = live_schema(checkpoint)
        interval = checkpoint["sample_interval_s"]
        torch.set_num_threads(threads)
        if schema == 6 and gravity is None:
            gravity = robot_gravity(HEXFELLOW_JOINT_NAMES)
        if schema != 6 and gravity is not None:
            raise ValueError("Only a schema 6 checkpoint takes a gravity model")
        # For schema 6 this also checks the gravity model against the checkpoint's stored torques.
        self.model, self.mean, self.scale, self.feature_order = load_estimator(checkpoint, gravity)
        self.history_required = checkpoint["history"]
        self.history = self.history_required
        self.sample_interval_s = float(interval)
        self.joint_names = list(checkpoint["joint_names"])
        self.schema_version = schema
        self.model_architecture = LIVE_SCHEMAS[schema][0]
        self.uses_direction = self.feature_order == DIRECTION_FEATURE_ORDER
        self.checkpoint_epoch = checkpoint.get("epoch")
        self.provenance = dict(
            checkpoint=str(self.checkpoint_path), checkpoint_sha256=self.checkpoint_sha256,
            schema_version=self.schema_version, model_architecture=self.model_architecture,
            architecture=self.model_architecture,
            feature_order=list(self.feature_order), joint_names=list(self.joint_names),
            history=self.history_required, sample_interval_s=self.sample_interval_s,
            target="tau_motor", target_units="Nm", checkpoint_epoch=self.checkpoint_epoch,
            residual_sign="measured_motor_minus_predicted_free",
            inputs=INPUT_NAMES[schema], training_data=training_data(checkpoint),
        )
        if self.uses_direction:
            self.provenance.update(motion_direction_threshold_rad_s=MOTION_DIRECTION_THRESHOLD_RAD_S,
                                   motion_direction_kept_over_gap_s=DIRECTION_KEPT_OVER_GAP_S)
        if schema == 6:
            self.provenance.update(network_output=NETWORK_OUTPUT,
                                   gravity_model=dict(kind=checkpoint["gravity_model"]["kind"],
                                                      source=str(getattr(gravity, "path", "")),
                                                      trained_with=str(checkpoint["gravity_model"].get("source", "")),
                                                      matches_checkpoint_probes=True))
        self.metadata = dict(self.provenance)
        self.rows = deque(maxlen=self.history_required)
        self.last_time_s = None
        self.direction = np.zeros(14, dtype=np.float32)

    @property
    def history_fill(self):
        return len(self.rows)

    def reset(self):
        self.rows.clear()
        self.last_time_s = None
        self.direction = np.zeros(14, dtype=np.float32)

    def append(self, *, time_s, q, qdot, tau_motor):
        try:
            stamp = _timestamp(time_s, "Inference time")
            position = _vector(q, 14, "Joint positions", dtype=np.float32)
            velocity = _vector(qdot, 14, "Joint velocities", dtype=np.float32)
            measured = _vector(tau_motor, 14, "Measured motor torque")
            gap_reset = False
            if self.last_time_s is not None:
                elapsed = stamp-self.last_time_s
                if elapsed <= 0:
                    raise ValueError("Inference timestamps must increase strictly")
                if not math.isclose(elapsed, self.sample_interval_s, rel_tol=0, abs_tol=GRID_TOLERANCE_S):
                    kept = self.direction if elapsed <= DIRECTION_KEPT_OVER_GAP_S+GRID_TOLERANCE_S else None
                    self.reset()
                    if kept is not None:
                        self.direction = kept
                    gap_reset = True
            # q_cmd and measured effort are deliberately absent from model inputs.
            direction = None
            if self.uses_direction:
                direction = self.direction = last_motion_direction(velocity[None], start=self.direction)[0]
            self.rows.append(make_features(position, velocity, None, self.feature_order, direction))
            self.last_time_s = stamp
            result = dict(ready=False, prediction=None, residual=None, time_s=stamp,
                          sample_time_s=stamp, history_fill=self.history_fill,
                          inference_ms=0., gap_reset=gap_reset,
                          motion_direction=None if direction is None else direction.copy())
            if self.history_fill < self.history_required:
                return result
            started = time.perf_counter()
            window = (torch.from_numpy(np.stack(self.rows))-self.mean)/self.scale
            with torch.inference_mode():
                prediction = self.model(window.unsqueeze(0))[0].cpu().numpy().copy()
            prediction = _vector(prediction, 14, "Predicted free-motion torque")
            result.update(ready=True, prediction=prediction, residual=measured-prediction,
                          inference_ms=1000*(time.perf_counter()-started))
            return result
        except Exception:
            self.reset()
            raise


class CausalArmSampler:
    """Sample independently received arm frames onto a host-clock 100 Hz grid.

    ``push(side, received, q, qdot, tau_motor)`` takes one new detached frame.
    Duplicate timestamps return False without changing freshness; regression or
    malformed/missing measurements are errors. ``sample(now)`` returns at most
    one oldest pending completed grid, using zero-order-held frames received at
    or before it. Repeated calls at the same ``now`` drain at most the bounded
    backlog, preserving 100 Hz histories when the host control loop jitters.
    Excess backlog skips to the newest grid instead of fabricating old frames.

    The consumer must retain ``feedback_times``/``feedback_ages`` in its evidence
    and feed only valid results to LiveTorqueEstimator. Skipped grids trigger that
    estimator's warm-up reset. This causal host-receive policy differs from the
    existing offline device-clock interpolation exporter and is reported explicitly.
    """

    def __init__(self, dt=DT, max_age_s=.025, max_skew_s=.01, capacity=256,
                 max_lag_s=.03):
        if (isinstance(dt, bool) or not isinstance(dt, (int, float))
                or not math.isclose(dt, DT, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Causal NEXT sampling requires a 100 Hz grid")
        if (not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and v >= 0 for v in (max_age_s, max_skew_s, max_lag_s))
                or max_lag_s < DT
                or isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 2):
            raise ValueError("Invalid sample age, skew, or buffer capacity")
        self.dt = float(dt)
        self.max_age_s, self.max_skew_s = float(max_age_s), float(max_skew_s)
        self.max_lag_s = float(max_lag_s)
        self.frames = {side: deque(maxlen=capacity) for side in ("left", "right")}
        self.last_grid = None
        self.last_now = None

    def reset(self):
        for rows in self.frames.values():
            rows.clear()
        self.last_grid = self.last_now = None

    def push(self, side, received, q, qdot, tau_motor):
        if side not in self.frames:
            raise ValueError("Arm must be left or right")
        stamp = _timestamp(received, "Feedback receive time")
        position = _vector(q, 7, f"{side} positions")
        velocity = _vector(qdot, 7, f"{side} velocities")
        effort = _vector(tau_motor, 7, f"{side} measured motor torque")
        rows = self.frames[side]
        if rows:
            if stamp == rows[-1][0]:
                return False
            if stamp < rows[-1][0]:
                self.reset()
                raise ValueError(f"{side} feedback receive time regressed")
        rows.append((stamp, position, velocity, effort))
        return True

    def sample(self, now):
        now = _timestamp(now, "Sampling time")
        if self.last_now is not None and now < self.last_now:
            self.reset()
            raise ValueError("Sampling time regressed")
        self.last_now = now
        latest_tick = math.floor(now/self.dt)
        latest_grid = latest_tick*self.dt
        # Multiplication can round one ulp above now; never accept a future grid.
        if latest_grid > now:
            latest_tick -= 1
        tick = latest_tick if self.last_grid is None else self.last_grid+1
        if tick > latest_tick:
            return None
        skipped = 0
        if now-tick*self.dt > self.max_lag_s+1e-12:
            skipped = latest_tick-tick
            tick = latest_tick
        grid = tick*self.dt
        # Invalid grids also advance: future frames cannot repair their history.
        self.last_grid = tick
        selected = {}
        for side, rows in self.frames.items():
            row = next((row for row in reversed(rows) if row[0] <= grid), None)
            if row is None or grid-row[0] > self.max_age_s+1e-12:
                return None
            selected[side] = row
        if abs(selected["left"][0]-selected["right"][0]) > self.max_skew_s+1e-12:
            return None
        return dict(time_s=grid,
                    q=np.concatenate([selected[side][1] for side in ("left", "right")]),
                    qdot=np.concatenate([selected[side][2] for side in ("left", "right")]),
                    tau_motor=np.concatenate([selected[side][3] for side in ("left", "right")]),
                    feedback_times={side: row[0] for side, row in selected.items()},
                    feedback_ages={side: grid-row[0] for side, row in selected.items()},
                    backlog_skipped_grids=skipped, sample_lag_s=now-grid,
                    sampling_policy="causal_host_receive_zero_order_hold")
