"""Deterministic arm and bottle stand-ins for exercising the pickup controller."""

from __future__ import annotations

from math import dist, isfinite
from time import monotonic

from .controller import Feedback, valid_point
from .perception import Observation

XYZ = tuple[float, float, float]
DEFAULT_BOTTLE: XYZ = (0.34, 0.04, 0.12)


class SimArm:
    """Rate-limited Cartesian motion with a gravity-compensated yield mode."""

    def __init__(
        self,
        position: XYZ = (0.25, 0.0, 0.28),
        bottle_position: XYZ = DEFAULT_BOTTLE,
    ) -> None:
        self.position = position
        self.bottle_position = bottle_position
        self.time_s = 0.0
        self._goal = position
        self._push_n = 0.0
        self._yielding = False
        self._grasped = False

    def read(self) -> Feedback:
        return Feedback(self.position, self._push_n, self._grasped)

    def check_point(self, position: XYZ) -> XYZ:
        if not valid_point(position):
            raise ValueError("Invalid simulated TCP position")
        return position

    def move(self, position: XYZ) -> None:
        self._goal = position
        self._yielding = False

    def yield_arm(self) -> None:
        self._yielding = True

    def stop(self) -> None:
        self.move(self.position)

    def open_gripper(self) -> None:
        self._grasped = False

    def close_gripper(self) -> None:
        self._grasped = dist(self.position, self.bottle_position) <= 0.008

    def advance(self, dt: float, push_n: float = 0.0) -> None:
        """Advance by dt seconds. Positive push magnitude acts along base +Y."""
        if not isfinite(dt) or dt < 0 or not isfinite(push_n) or push_n < 0:
            raise ValueError("Simulation time step and push must be finite and nonnegative")
        self.time_s += dt
        self._push_n = push_n
        if self._yielding:
            x, y, z = self.position
            lateral_speed = min(0.15, 0.009 * push_n)
            self.position = (x, y + lateral_speed * dt, z)
        else:
            remaining = dist(self.position, self._goal)
            travel = 0.16 * dt
            if remaining <= travel:
                self.position = self._goal
            else:
                k = travel / remaining
                x, y, z = self.position
                gx, gy, gz = self._goal
                self.position = (x + k * (gx - x), y + k * (gy - y), z + k * (gz - z))
        if self._grasped:
            self.bottle_position = self.position


class SimCamera:
    """A stationary overhead camera observing one bottle in the simulated scene."""

    def __init__(self, arm: SimArm | None = None) -> None:
        self.arm = arm
        self.visible = True

    def observe(
        self,
        label: str,
        reference: XYZ | None = None,
        max_distance_m: float = 0.035,
    ) -> Observation | None:
        position = self.arm.bottle_position if self.arm is not None else DEFAULT_BOTTLE
        if not self.visible or label != "bottle":
            return None
        if reference is not None and dist(reference, position) > max_distance_m:
            return None
        depth_m = 0.72 - position[2]
        if depth_m <= 0:
            return None
        captured_at = self.arm.time_s if self.arm is not None else monotonic()
        return Observation(label, position, depth_m, 1.0, captured_at)
