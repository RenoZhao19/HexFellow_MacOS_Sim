"""Shared feature/checkpoint contract for training, evaluation and live inference.

Schema 1/2: legacy shared LSTM with [q, qdot, q_cmd-q].
Schema 3: independent arm LSTMs with [q, qdot].
Schema 4: independent arm LSTMs with [q, qdot, q-q_cmd].
Schema 5: independent arm LSTMs with [q, qdot, last motion direction].
Schema 6: the inputs of schema 5; the networks predict motor torque minus the
gravity torque of the robot model (see gravity.py). load_estimator needs that
gravity model and returns an estimator of motor torque.
The hardware estimator (live.py) takes schema 3, 5 or 6: it carries the direction
itself and builds the gravity model from this checkout's assets. The simulated
push demo takes schema 2 or 3.
Motor torque, contact truth and external force are never predictor inputs.
"""
from __future__ import annotations

import numpy as np
import torch

from .gravity import NETWORK_OUTPUT, check_gravity
from .model import IndependentArmTorqueEstimator, TorqueEstimator


LEGACY_FEATURE_ORDER = ["q", "qdot", "q_cmd_minus_q"]
STATE_FEATURE_ORDER = ["q", "qdot"]
ERROR_FEATURE_ORDER = ["q", "qdot", "q_minus_q_cmd"]
INDEPENDENT_ARCHITECTURE = "independent_arms_lstm"
DIRECTION_FEATURE_ORDER = ["q", "qdot", "last_motion_direction"]
INDEPENDENT_ERROR_ARCHITECTURE = "independent_arms_error_lstm"
INDEPENDENT_DIRECTION_ARCHITECTURE = "independent_arms_direction_lstm"
GRAVITY_DIRECTION_ARCHITECTURE = "independent_arms_direction_gravity_lstm"
# A joint counts as moving above this measured speed. At rest the reported speed stays
# below 0.0003 rad/s on the hardware recordings, a tenth of this.
MOTION_DIRECTION_THRESHOLD_RAD_S = .003
SUITE_SCHEMAS = {3: (INDEPENDENT_ARCHITECTURE, STATE_FEATURE_ORDER),
                 4: (INDEPENDENT_ERROR_ARCHITECTURE, ERROR_FEATURE_ORDER),
                 5: (INDEPENDENT_DIRECTION_ARCHITECTURE, DIRECTION_FEATURE_ORDER),
                 6: (GRAVITY_DIRECTION_ARCHITECTURE, DIRECTION_FEATURE_ORDER)}
HEXFELLOW_JOINT_NAMES = [
    f"maver_x4_asm_7_urdf_{body}_joint_{joint}"
    for body in ("SLDASM", "SLDASM2") for joint in range(1, 8)
]


def last_motion_direction(qdot, start=None, threshold=MOTION_DIRECTION_THRESHOLD_RAD_S):
    """Sign of each joint's most recent measured motion: -1, 0 (has not moved yet) or +1.

    Causal, from measured velocity only: a row depends on the rows before it, back to the start of
    the recording, so pass a whole recording or carry the last row on as `start`. It tells a model
    on which side of a joint's friction band the joint was left, which q and qdot at rest do not.
    """
    velocity = np.asarray(qdot, dtype=np.float32)
    if velocity.ndim != 2 or not np.isfinite(velocity).all():
        raise ValueError("Motion direction requires finite rows of joint velocities.")
    current = (np.zeros(velocity.shape[1], dtype=np.float32) if start is None
               else np.array(start, dtype=np.float32))
    if current.shape != velocity.shape[1:] or not np.isin(current, (-1, 0, 1)).all():
        raise ValueError("The starting direction must be -1, 0 or 1 for each joint.")
    direction = np.empty_like(velocity)
    for row, speed in enumerate(velocity):
        moving = np.abs(speed) > threshold
        current[moving] = np.sign(speed[moving])
        direction[row] = current
    return direction


def make_features(q, qdot, q_cmd, feature_order, direction=None):
    """Build one row or aligned rows without adding any unavailable inputs.

    For the direction inputs, rows without `direction` are taken as one recording from its start;
    a single row needs the direction its caller has carried.
    """
    if feature_order not in (LEGACY_FEATURE_ORDER, STATE_FEATURE_ORDER, ERROR_FEATURE_ORDER,
                             DIRECTION_FEATURE_ORDER):
        raise ValueError(f"Unsupported NEXT feature order: {feature_order!r}")
    position = np.asarray(q, dtype=np.float32)
    velocity = np.asarray(qdot, dtype=np.float32)
    if (position.ndim not in (1, 2) or position.shape[-1] != 14
            or velocity.shape != position.shape
            or not np.isfinite(position).all() or not np.isfinite(velocity).all()):
        raise ValueError("NEXT features require aligned finite fourteen-joint positions and velocities.")
    if feature_order == STATE_FEATURE_ORDER:
        # Intentionally do not read q_cmd: changing a target cannot change these features.
        return np.concatenate((position, velocity), axis=-1)
    if feature_order == DIRECTION_FEATURE_ORDER:
        # Like the state inputs, these never read q_cmd.
        if direction is None:
            if position.ndim != 2:
                raise ValueError("A single row of direction features needs the carried direction.")
            direction = last_motion_direction(velocity)
        direction = np.asarray(direction, dtype=np.float32)
        if direction.shape != position.shape or not np.isin(direction, (-1, 0, 1)).all():
            raise ValueError("Motion directions must be -1, 0 or 1 and aligned with the positions.")
        return np.concatenate((position, velocity, direction), axis=-1)
    command = np.asarray(q_cmd, dtype=np.float32)
    if command.shape != position.shape or not np.isfinite(command).all():
        raise ValueError("Tracking-error NEXT features require finite aligned position commands.")
    error = position-command if feature_order == ERROR_FEATURE_ORDER else command-position
    return np.concatenate((position, velocity, error), axis=-1)


class GravityResidualEstimator(torch.nn.Module):
    """Motor torque = network(window) + gravity(q in the window's last row).

    Takes the normalized windows every other estimator takes, so a consumer that has passed
    load_estimator a gravity model uses the result unchanged.
    """

    def __init__(self, network, gravity, mean, scale):
        super().__init__()
        self.network, self.gravity = network, gravity
        self.register_buffer("q_mean", mean[:14].to(torch.float64).clone())
        self.register_buffer("q_scale", scale[:14].to(torch.float64).clone())

    def forward(self, history):
        residual = self.network(history)
        q = history[:, -1, :14].detach().cpu().to(torch.float64)*self.q_scale + self.q_mean
        gravity = torch.from_numpy(np.asarray(self.gravity(q.numpy()), dtype=np.float64))
        return residual + gravity.to(dtype=residual.dtype, device=residual.device)


def load_estimator(checkpoint, gravity=None):
    """Return an evaluated model, mean, scale, feature order from a checked dict.

    Consumers load with torch.load(..., weights_only=True, map_location='cpu').
    Dataset identity checks remain in the offline evaluator/trainer; the live
    consumer additionally verifies the model's joint names against the robot.
    A schema-6 checkpoint needs `gravity`, the callable its labels were made with
    (gravity.PlantGravity of the same robot model); without it the load fails, so
    a consumer that knows nothing of gravity cannot mistake the residual for torque.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError("NEXT checkpoint must be a dictionary.")
    schema = checkpoint.get("schema_version", 1)
    if isinstance(schema, bool) or not isinstance(schema, int) or schema not in (1, 2, 3, 4, 5, 6):
        raise ValueError(f"Unsupported NEXT checkpoint schema_version: {schema!r}")
    names = checkpoint.get("joint_names")
    if (checkpoint.get("n_joints") != 14 or not isinstance(names, list)
            or len(names) != 14 or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != 14 or checkpoint.get("target") != "tau_motor"
            or checkpoint.get("target_units") != "Nm"):
        raise ValueError("Expected fourteen distinct named joints and tau_motor targets in Nm.")
    history = checkpoint.get("history")
    if isinstance(history, bool) or not isinstance(history, int) or not 1 <= history <= 1000:
        raise ValueError("Checkpoint history must be an integer in [1, 1000].")
    dt = checkpoint.get("sample_interval_s")
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Checkpoint sample interval must be finite and positive.")
    feature_order = checkpoint.get("feature_order")
    if schema in SUITE_SCHEMAS:
        expected_architecture, expected_features = SUITE_SCHEMAS[schema]
        if (schema in (5, 6) and checkpoint.get("motion_direction_threshold_rad_s")
                != MOTION_DIRECTION_THRESHOLD_RAD_S):
            raise ValueError(f"Schema {schema} requires the motion direction threshold of this code.")
        if schema == 6:
            if checkpoint.get("network_output") != NETWORK_OUTPUT:
                raise ValueError(f"Schema 6 requires network_output {NETWORK_OUTPUT!r}.")
            check_gravity(checkpoint.get("gravity_model"), gravity)
        if (checkpoint.get("model_architecture") != expected_architecture
                or feature_order != expected_features or names != HEXFELLOW_JOINT_NAMES):
            raise ValueError(f"Schema {schema} requires {expected_architecture}, "
                             f"{expected_features}, and exact left/right joint order.")
        model = IndependentArmTorqueEstimator(features_per_joint=len(expected_features))
        width = 14 * len(expected_features)
    else:
        if (feature_order != LEGACY_FEATURE_ORDER
                or checkpoint.get("model_architecture", "shared_lstm") != "shared_lstm"):
            raise ValueError("Legacy checkpoints require shared_lstm and [q, qdot, q_cmd_minus_q].")
        model, width = TorqueEstimator(n_joints=14), 42
    stats = []
    for key in ("input_mean", "input_scale"):
        raw = checkpoint.get(key)
        if not isinstance(raw, torch.Tensor) or raw.is_complex():
            raise ValueError(f"Checkpoint {key} must be a real tensor.")
        value = raw.detach().cpu().to(torch.float32).clone()
        if value.shape != (width,) or not torch.isfinite(value).all():
            raise ValueError(f"Checkpoint {key} must contain {width} finite values.")
        stats.append(value)
    mean, scale = stats
    if not (scale > 0).all():
        raise ValueError("Checkpoint input scales must be positive.")
    state = checkpoint.get("model_state_dict")
    if (not isinstance(state, dict) or not state
            or any(not isinstance(value, torch.Tensor) or value.is_complex()
                   or not torch.isfinite(value).all() for value in state.values())):
        raise ValueError("Checkpoint model state must contain finite real tensors.")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError("Checkpoint weights do not match its declared architecture.") from error
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Checkpoint weights overflow the model's floating-point representation.")
    if schema == 6:
        model = GravityResidualEstimator(model, gravity, mean, scale)
    model.eval()
    return model, mean, scale, list(feature_order)
