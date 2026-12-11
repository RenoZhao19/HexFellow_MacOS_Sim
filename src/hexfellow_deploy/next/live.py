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
import time

import numpy as np
import torch

from .checkpoint import (HEXFELLOW_JOINT_NAMES, INDEPENDENT_ARCHITECTURE,
                         STATE_FEATURE_ORDER, load_estimator, make_features)


DT = .01
GRID_TOLERANCE_S = 1e-6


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
    """Frozen independent-arm q/qdot model with an explicit 100 Hz history.

    ``append`` predicts the torque at the newest complete window's last sample.
    Residual sign is measured motor torque minus predicted free-motion torque;
    the corresponding torque *on the robot* has the opposite sign. No persistent
    LSTM state is carried across overlapping windows, matching offline training.

    A skipped grid clears the window and starts a new warm-up. A duplicate or
    regressed timestamp is rejected. Invalid input/output also clears history.
    Model replacement happens between sessions through a different checkpoint.
    """

    def __init__(self, checkpoint_path, threads=1):
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 32:
            raise ValueError("Inference CPU threads must be an integer in [1, 32]")
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        payload = self.checkpoint_path.read_bytes()
        self.checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
        checkpoint = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("NEXT checkpoint must be a dictionary")
        if (checkpoint.get("schema_version") != 3
                or checkpoint.get("model_architecture") != INDEPENDENT_ARCHITECTURE
                or checkpoint.get("feature_order") != STATE_FEATURE_ORDER
                or checkpoint.get("joint_names") != HEXFELLOW_JOINT_NAMES):
            raise ValueError("Hardware NEXT requires schema 3 independent_arms_lstm, "
                             "[q, qdot], and exact left-then-right model joint names")
        interval = checkpoint.get("sample_interval_s")
        if (isinstance(interval, bool) or not isinstance(interval, (int, float))
                or not math.isfinite(interval) or not math.isclose(interval, DT, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Hardware NEXT requires a 100 Hz checkpoint")
        torch.set_num_threads(threads)
        self.model, self.mean, self.scale, self.feature_order = load_estimator(checkpoint)
        self.history_required = checkpoint["history"]
        self.history = self.history_required
        self.sample_interval_s = float(interval)
        self.joint_names = list(checkpoint["joint_names"])
        self.schema_version = 3
        self.model_architecture = INDEPENDENT_ARCHITECTURE
        self.checkpoint_epoch = checkpoint.get("epoch")
        self.provenance = dict(
            checkpoint=str(self.checkpoint_path), checkpoint_sha256=self.checkpoint_sha256,
            schema_version=self.schema_version, model_architecture=self.model_architecture,
            architecture=self.model_architecture,
            feature_order=list(self.feature_order), joint_names=list(self.joint_names),
            history=self.history_required, sample_interval_s=self.sample_interval_s,
            target="tau_motor", target_units="Nm", checkpoint_epoch=self.checkpoint_epoch,
            residual_sign="measured_motor_minus_predicted_free",
        )
        self.metadata = dict(self.provenance)
        self.rows = deque(maxlen=self.history_required)
        self.last_time_s = None

    @property
    def history_fill(self):
        return len(self.rows)

    def reset(self):
        self.rows.clear()
        self.last_time_s = None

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
                    self.reset()
                    gap_reset = True
            # q_cmd and measured effort are deliberately absent from model inputs.
            self.rows.append(make_features(position, velocity, None, self.feature_order))
            self.last_time_s = stamp
            result = dict(ready=False, prediction=None, residual=None, time_s=stamp,
                          sample_time_s=stamp, history_fill=self.history_fill,
                          inference_ms=0., gap_reset=gap_reset)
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
