"""Maver X4 panel adapter for hexfellow-deploy-106's leased ManualTCPControl.

Use inside an already commissioned operator runtime, as its sole request publisher.
The control owner performs paired X7 IK, holds the lift, keeps the base stopped,
and enforces its normal limits. A separate site driver owns the custom hand.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, hypot, isfinite
from time import monotonic, sleep
from typing import Callable, Protocol

from .controller import Feedback, Point


class CustomGripper(Protocol):
    def open(self) -> None: ...
    def close(self) -> None: ...
    def grasp_feedback(self) -> tuple[float, bool]:
        """Return the local monotonic sample time and measured object-held signal."""
        ...


def _point(values):
    p = tuple(float(v) for v in values)
    if len(p) != 3 or not all(map(isfinite, p)):
        raise ValueError("Expected three finite coordinates")
    return p


@dataclass(frozen=True)
class PinchWorkspace:
    side: str
    tcp_offset_m: Point  # nominal model TCP to custom pinch center, in TCP axes
    workspace_min_m: Point
    workspace_max_m: Point

    def __post_init__(self):
        if self.side not in ("left", "right"):
            raise ValueError("Select the left or right X7 arm")
        for name in ("tcp_offset_m", "workspace_min_m", "workspace_max_m"):
            object.__setattr__(self, name, _point(getattr(self, name)))
        if any(lo >= hi for lo, hi in zip(self.workspace_min_m, self.workspace_max_m)):
            raise ValueError("Workspace minimum must be below maximum on each axis")

    def check_point(self, position):
        p = _point(position)
        if not all(lo <= v <= hi for lo, v, hi in zip(self.workspace_min_m, p, self.workspace_max_m)):
            raise ValueError(f"Custom pinch point outside configured workspace: {p}")
        return p


@dataclass(frozen=True)
class MaverSettings(PinchWorkspace):
    admittance_m_per_ns: float  # Cartesian velocity per newton, m/(N s)
    max_yield_speed_m_s: float
    max_yield_travel_m: float

    def __post_init__(self):
        super().__post_init__()
        for value in (self.admittance_m_per_ns, self.max_yield_speed_m_s, self.max_yield_travel_m):
            if not isfinite(value) or value <= 0:
                raise ValueError("Admittance and yield limits must be finite and positive")


def _rotate(xyzw, point):
    """Rotate a displacement from the model TCP axes into the robot base axes."""
    x, y, z, w = xyzw
    norm = hypot(*xyzw)
    if not isfinite(norm) or abs(norm - 1) > 1e-5:
        raise ValueError("Invalid FK orientation")
    a, b, c = point
    u, v, t = 2*(y*c - z*b), 2*(z*a - x*c), 2*(x*b - y*a)
    return a + w*u + y*t - z*v, b + w*v + z*u - x*t, c + w*t + x*v - y*u


class PinchControl:
    """Cartesian workspace, jaw requests and bounded yielding shared by arm transports."""

    def __init__(self, settings, gripper):
        self.settings = settings
        self.gripper = gripper
        self._yield_origin = None

    def check_point(self, position):
        return self.settings.check_point(position)

    def move(self, position: Point):
        self._yield_origin = None
        self._target(position)

    def yield_arm(self):
        # A bounded first-order force-to-velocity law. Start at measured TCP so the
        # paused plan cannot pull the arm forward when the push is confirmed.
        now = monotonic()
        if self._yield_origin is None:
            self._yield_origin = self._yield_goal = self._tcp
            self._yield_time = now
        dt = now - self._yield_time
        self._yield_time = now
        if not 0 <= dt < 0.2:
            raise RuntimeError("Yield command renewal is late")
        cfg = self.settings
        gain = min(cfg.admittance_m_per_ns, cfg.max_yield_speed_m_s/max(hypot(*self._force), 1e-12))
        goal = tuple(p + gain * f * dt for p, f in zip(self._yield_goal, self._force))
        travel = dist(goal, self._yield_origin)
        if travel > cfg.max_yield_travel_m:
            raise RuntimeError("Push reached configured compliance travel limit")
        self._yield_goal = goal
        self._target(goal)

    def open_gripper(self):
        self.gripper.open()

    def close_gripper(self):
        self.gripper.close()


class MaverX4Arm(PinchControl):
    """One selected X7 arm, at its initial wrist orientation for the entire pick.

    topics is the deployment's topic registry, and kinematics is a
    hexfellow_deploy.robot.kinematics.Kinematics made from the same assembly/URDF
    as the control owner. read_force returns (monotonic acquisition time, (Fx,Fy,Fz))
    for a calibrated, tared external force in base axes, positive along the push.
    During yield a bounded Cartesian admittance moves the leased target in the
    force direction. No changes to the underlying joint gains are required.
    """

    def __init__(self, topics, kinematics, gripper: CustomGripper,
                 read_force: Callable[[], tuple[float, Point]], settings: MaverSettings):
        self.topics, self.kinematics = topics, kinematics
        super().__init__(settings, gripper)
        self.read_force = read_force
        self._sequence = 0
        self._session = None
        self._goals = None
        self._tcp = self._force = None

    @staticmethod
    def _fresh(stamp, label, limit=0.1):
        if not 0 <= monotonic() - stamp < limit:
            raise RuntimeError(f"Stale or invalid {label} timestamp")

    def _status(self):
        status = self.topics["status"].get(timeout=0.005)
        if not status:
            raise RuntimeError("Missing deployment control status")
        self._fresh(status["published_s"], "control status", 0.25)
        active_phases = ("running", "waiting_for_feedback", "waiting_for_acceptance",
                         "waiting_for_publication")
        if status.get("phase") not in active_phases or status.get("fault") or status.get("final_hold"):
            raise RuntimeError("Deployment control owner unavailable or holding after fault")
        if "manual_tcp" not in status:
            raise RuntimeError("Panel requires the deployment's ManualTCPControl owner")
        return status

    def _publish(self, operation, action=None):
        self._sequence += 1
        now = monotonic()
        request = dict(id=self._sequence, operation=operation, created_s=now)
        if action is not None:
            request.update(action=action, session=self._session, expires_s=now + 0.2)
        if not self.topics["request"].put(request, timeout=0.005):
            raise RuntimeError(f"Could not publish {operation}")
        return self._sequence

    def _await_ack(self, sequence):
        deadline = monotonic() + 0.25
        while monotonic() < deadline:
            status = self._status()
            if status.get("request_id") == sequence:
                if status.get("request_error"):
                    raise RuntimeError(status["request_error"])
                return status["manual_tcp"]
            sleep(0.005)
        raise TimeoutError("Control owner did not acknowledge the request")

    def enable(self):
        """Call from the panel's Start action with exclusive request ownership."""
        status = self._status()
        if self._session is not None or status["manual_tcp"].get("enabled"):
            raise RuntimeError("A manual TCP session is already active")
        self._sequence = max(self._sequence, status.get("request_id") or 0)
        self._measure()
        if self._grasped:
            raise RuntimeError("Custom gripper reports that it is already holding an object")
        self._goals = {side: dict(position_m=list(pose["position_m"]),
                                  quaternion_xyzw=list(pose["quaternion_xyzw"]), gripper_open=0)
                       for side, pose in self._poses.items()}
        self._session = self._publish("interactive_enable")
        try:
            manual = self._await_ack(self._session)
            if not manual.get("enabled") or manual.get("session") != self._session:
                raise RuntimeError("Manual TCP session was not granted")
        except Exception:
            self.stop()
            raise

    def _measure(self):
        row = self.topics["feedback"].get(timeout=0.005)
        if not row:
            raise RuntimeError("Missing measured joint feedback")
        packet = row["measured"]
        self._sampled_at = packet["timestamp_s"]
        self._fresh(self._sampled_at, "encoder")
        self.kinematics.update(packet["joint_positions"])
        self._poses = self.kinematics.packet()["tcp_poses"]
        pose = self._poses[self.settings.side]
        delta = _rotate(pose["quaternion_xyzw"], self.settings.tcp_offset_m)
        self._tcp = self.check_point(tuple(p+d for p,d in zip(pose["position_m"], delta)))
        stamp, force = self.read_force()
        self._fresh(stamp, "force")
        self._force = _point(force)
        stamp, self._grasped = self.gripper.grasp_feedback()
        self._fresh(stamp, "grasp")
        if type(self._grasped) is not bool:
            raise ValueError("Custom gripper must report measured object-held as a boolean")
        return Feedback(self._tcp, hypot(*self._force), self._grasped)

    def read(self) -> Feedback:
        manual = self._status()["manual_tcp"]
        if self._session is None or manual.get("session") != self._session or not manual.get("enabled"):
            raise RuntimeError("Manual input lease/session expired or revoked")
        return self._measure()

    def _target(self, position: Point):
        if self._session is None:
            raise RuntimeError("A panel start/enable is required")
        p = self.check_point(position)
        self._fresh(self._sampled_at, "encoder")
        goal = self._goals[self.settings.side]
        delta = _rotate(goal["quaternion_xyzw"], self.settings.tcp_offset_m)
        goal["position_m"] = [v - d for v, d in zip(p, delta)]
        self._publish("interactive_target", {side: dict(pose) for side, pose in self._goals.items()})

    def stop(self):
        """Request constrained arm HOLD and stop any pending jaw travel."""
        if self._session is not None:
            try:
                try:
                    sequence = self._publish("hold")
                finally:
                    stop_hand = getattr(self.gripper, "stop_motion", None)
                    if stop_hand:
                        stop_hand()
                manual = self._await_ack(sequence)
                if manual.get("enabled"):
                    raise RuntimeError("Manual control remained enabled after HOLD")
            finally:
                self._session = self._yield_origin = None
