"""Use one physical POSITION session's passive NEXT monitor for a push at the pinch.

The owner feeds both arms' signed encoder/effort frames to the existing monitor.
The monitor owns checkpoint validation, causal 100 Hz sampling and stationary bias.
Use a dedicated robot Kinematics instance here. Its fixed-base, prismatic lift
translates the entire arm and does not change the arm Jacobian or tool orientation.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic

import numpy as np


@dataclass(frozen=True)
class ForceLimits:
    """Commissioned bounds for observable translation and a push applied at the pinch."""

    min_singular_m: float
    max_unexplained_torque_nm: float
    max_force_n: float

    def __post_init__(self):
        for value in (self.min_singular_m, self.max_unexplained_torque_nm, self.max_force_n):
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError("NEXT force limits must be finite and positive")


def _finite_array(values, shape, name):
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid NEXT {name}, expected finite values of shape {shape}")
    return array


@dataclass(frozen=True)
class ForceReading:
    sample_s: float
    force_base_n: tuple[float, float, float]
    min_singular_m: float
    unexplained_torque_nm: float

    def check(self, limits):
        if self.min_singular_m < limits.min_singular_m:
            raise RuntimeError("TCP force is poorly observable at the current arm pose")
        if self.unexplained_torque_nm > limits.max_unexplained_torque_nm:
            raise RuntimeError(f"Contact torque is inconsistent with a push at the pinch ({self.unexplained_torque_nm:.3f} Nm)")
        magnitude = np.linalg.norm(self.force_base_n)
        if magnitude > limits.max_force_n:
            raise RuntimeError(f"NEXT force exceeds the commissioned range ({magnitude:.3f} N)")


def _pinch_force(jacobian, offset_base, tau_external, stamp):
    """Solve tau_external = J_pinch.T @ F_base for one force through the pinch."""
    jacobian = _finite_array(jacobian, (6, 7), "base-aligned TCP Jacobian")
    # The deployment's LOCAL_WORLD_ALIGNED rows are linear then angular.
    # v_pinch = v_nominal_tcp + omega x offset_to_pinch, all in base axes.
    pinch_linear = jacobian[:3] + np.cross(jacobian[3:].T, offset_base).T
    transpose = pinch_linear.T
    force, _, rank, singular = np.linalg.lstsq(transpose, tau_external, rcond=None)
    if rank < 3:
        raise RuntimeError("TCP force is poorly observable at the current arm pose")
    unexplained = float(np.linalg.norm(tau_external - transpose @ force))
    if not np.isfinite(force).all() or not np.isfinite(unexplained):
        raise RuntimeError("Non-finite equivalent force at the pinch")
    return ForceReading(stamp, tuple(map(float, force)), float(singular[-1]), unexplained)


class NextPushForce:
    """Make the PickController force callback from a same-host NEXT monitor snapshot.

    Commission the estimate against known pushes on the installed custom tool. Multiple
    contacts, wrist moments and payload/model error can produce ambiguous joint torques.
    The bounds reject poorly conditioned force solves and excessive unmodelled torque.
    """

    def __init__(self, read_snapshot, kinematics, side, tcp_offset_m, limits, *, clock=monotonic):
        from hexfellow_deploy.robot.joints import LEFT, RIGHT

        if side not in ("left", "right") or (limits is not None and not isinstance(limits, ForceLimits)):
            raise ValueError("Invalid arm or NEXT force limits")
        self.read_snapshot = read_snapshot
        self.kinematics = kinematics
        self.side = side
        self.joint_names = (*LEFT, *RIGHT)
        self.arm_slice = slice(0, 7) if side == "left" else slice(7, 14)
        self.offset = _finite_array(tcp_offset_m, (3,), "pinch offset").copy()
        self.limits = limits
        self.clock = clock
        self.last_stamp = None

    def measure(self):
        """Read-only diagnostic, including the raw force fit before site limits."""
        state = self.read_snapshot()
        if not state or state.get("mode") != "monitor" or state.get("ready") is not True:
            reason = (state or {}).get("reason") or "waiting for model history and stationary bias"
            raise RuntimeError(f"NEXT push estimate unavailable: {reason}")
        # Use the selected arm sample's reception timestamp for downstream age checks.
        # Re-reading a snapshot never renews its age.
        stamp = float(state["feedback_times"][self.side])
        grid = float(state["time_s"])
        now = self.clock()
        if not (0. <= grid - stamp <= .025 + 1e-9 and 0. <= now - grid <= .075
                and 0. <= now - stamp < .1):
            raise RuntimeError("Stale or future NEXT push estimate")
        if self.last_stamp is not None and stamp < self.last_stamp:
            raise RuntimeError("NEXT source clock regressed")
        positions = _finite_array(state["q"], (14,), "model joint angles")
        residual = _finite_array(state[self.side]["residual"], (7,), "motor-minus-free residual")
        bias = _finite_array(state["bias_nm"], (14,), "frozen stationary bias")
        # Residual is the motor reaction to a push. The push on the robot has opposite sign.
        external = bias[self.arm_slice] - residual
        self.kinematics.update(dict(zip(self.joint_names, positions)))
        rotation = _finite_array(self.kinematics.pose(self.side).rotation, (3, 3), "TCP rotation")
        reading = _pinch_force(self.kinematics.jacobian(self.side), rotation @ self.offset, external, stamp)
        self.last_stamp = stamp
        return reading

    def __call__(self):
        if self.limits is None:
            raise RuntimeError("Physical pickup requires commissioned NEXT force limits")
        reading = self.measure()
        reading.check(self.limits)
        return reading.sample_s, reading.force_base_n


@contextmanager
def next_monitor(checkpoint, mapping, output, *, side):
    """Start the deployed NEXT worker; the caller supplies real frames from its one SDK owner."""
    from hexfellow_deploy.next.hardware_runtime import PositionStreamSource

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    if (output / "diagnostic_samples.jsonl").exists():
        raise FileExistsError("NEXT diagnostic trace exists; choose a fresh run directory")
    source = PositionStreamSource(checkpoint, mapping, output, mode="monitor", arm=side)
    try:
        source.start()
        yield source
    finally:
        source.close()
