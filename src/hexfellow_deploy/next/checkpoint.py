"""Shared feature/checkpoint contract for training, evaluation and live inference.

Schema 1/2: legacy shared LSTM with [q, qdot, q_cmd-q].
Schema 3: independent arm LSTMs with [q, qdot].
Schema 4: independent arm LSTMs with [q, qdot, q-q_cmd].
Motor torque, contact truth and external force are never predictor inputs.
"""
from __future__ import annotations

import numpy as np
import torch

from .model import IndependentArmTorqueEstimator, TorqueEstimator


LEGACY_FEATURE_ORDER = ["q", "qdot", "q_cmd_minus_q"]
STATE_FEATURE_ORDER = ["q", "qdot"]
ERROR_FEATURE_ORDER = ["q", "qdot", "q_minus_q_cmd"]
INDEPENDENT_ARCHITECTURE = "independent_arms_lstm"
INDEPENDENT_ERROR_ARCHITECTURE = "independent_arms_error_lstm"
HEXFELLOW_JOINT_NAMES = [
    f"maver_x4_asm_7_urdf_{body}_joint_{joint}"
    for body in ("SLDASM", "SLDASM2") for joint in range(1, 8)
]


def make_features(q, qdot, q_cmd, feature_order):
    """Build one row or aligned rows without adding any unavailable inputs."""
    if feature_order not in (LEGACY_FEATURE_ORDER, STATE_FEATURE_ORDER, ERROR_FEATURE_ORDER):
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
    command = np.asarray(q_cmd, dtype=np.float32)
    if command.shape != position.shape or not np.isfinite(command).all():
        raise ValueError("Tracking-error NEXT features require finite aligned position commands.")
    error = position-command if feature_order == ERROR_FEATURE_ORDER else command-position
    return np.concatenate((position, velocity, error), axis=-1)


def load_estimator(checkpoint):
    """Return an evaluated model, mean, scale, feature order from a checked dict.

    Consumers load with torch.load(..., weights_only=True, map_location='cpu').
    Dataset identity checks remain in the offline evaluator/trainer; the live
    consumer additionally verifies the model's joint names against the robot.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError("NEXT checkpoint must be a dictionary.")
    schema = checkpoint.get("schema_version", 1)
    if isinstance(schema, bool) or not isinstance(schema, int) or schema not in (1, 2, 3, 4):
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
    if schema in (3, 4):
        expected_architecture = (INDEPENDENT_ARCHITECTURE if schema == 3
                                 else INDEPENDENT_ERROR_ARCHITECTURE)
        expected_features = STATE_FEATURE_ORDER if schema == 3 else ERROR_FEATURE_ORDER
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
    model.eval()
    return model, mean, scale, list(feature_order)
