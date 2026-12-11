"""Single-tick pickup controller. Positions are tool-center coordinates in base-frame metres."""

from dataclasses import dataclass
from enum import Enum
from math import dist, isfinite, radians
from typing import Protocol

from .perception import Observation

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Feedback:
    position: Point
    push_n: float
    grasped: bool
    orientation_ready: bool | None = None


class Arm(Protocol):
    def read(self) -> Feedback: ...
    def check_point(self, position: Point) -> Point: ...
    def move(self, position: Point) -> None: ...
    def yield_arm(self) -> None: ...
    def open_gripper(self) -> None: ...
    def close_gripper(self) -> None: ...
    def stop(self) -> None: ...


class State(str, Enum):
    ACQUIRE = "acquire"
    FOLLOW = "follow"
    YIELD = "yield"
    REJOIN = "rejoin"
    VERIFY = "verify"
    GRASP = "grasp"
    LIFT = "lift"
    DONE = "done"
    FAULT = "fault"
    STOPPED = "stopped"


def valid_point(point: Point) -> bool:
    return len(point) == 3 and all(isfinite(value) for value in point)


def offset(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


@dataclass(frozen=True)
class Config:
    label: str = "bottle"
    # Offsets are translations in the robot base frame.
    grasp_offset: Point = (0.0, 0.0, 0.0)
    pregrasp_offset: Point = (0.0, 0.0, 0.08)
    lift_height_m: float = 0.08
    speed_m_s: float = 0.06
    push_on_n: float = 6.0
    push_off_n: float = 3.0
    push_confirm_s: float = 0.08
    release_confirm_s: float = 0.25
    position_tol_m: float = 0.002
    target_tol_m: float = 0.035
    min_confidence: float = 0.6
    max_frame_age_s: float = 1.0
    vision_timeout_s: float = 8.0
    grasp_timeout_s: float = 3.0
    settle_dwell_s: float = 0.10
    settle_timeout_s: float = 3.0
    max_tick_gap_s: float = 0.25
    enable_compliance: bool = True
    approach_pitch_deg: float = 0.0  # Signed change from the initial wrist about base Y.

    def __post_init__(self):
        if type(self.enable_compliance) is not bool:
            raise ValueError("enable_compliance must be true or false")
        if type(self.approach_pitch_deg) not in (float, int) or not -90 <= self.approach_pitch_deg <= 90:
            raise ValueError("approach_pitch_deg must be a finite number between −90 and 90")
        positive = (self.lift_height_m, self.speed_m_s, self.push_confirm_s,
                    self.release_confirm_s, self.position_tol_m, self.target_tol_m,
                    self.max_frame_age_s, self.vision_timeout_s, self.grasp_timeout_s,
                    self.settle_dwell_s, self.settle_timeout_s, self.max_tick_gap_s)
        if not all(isfinite(x) and x > 0 for x in positive):
            raise ValueError("Distances, durations, and speed must be positive and finite")
        if not (0 <= self.push_off_n < self.push_on_n < float("inf")):
            raise ValueError("Push thresholds must satisfy 0 <= release < confirm")
        if not self.label or not 0 < self.min_confidence <= 1:
            raise ValueError("Set a target label and a confidence in (0, 1]")
        if not all(valid_point(p) for p in (self.grasp_offset, self.pregrasp_offset)):
            raise ValueError("Offsets require three finite coordinates")
        if self.settle_dwell_s >= self.settle_timeout_s:
            raise ValueError("Endpoint dwell must fit inside the settling timeout")

    def approach_points(self, target: Point) -> tuple[Point, Point, Point]:
        grasp = offset(target, self.grasp_offset)
        return offset(grasp, self.pregrasp_offset), grasp, offset(grasp, (0., 0., self.lift_height_m))

    def approach_segment(self, start: Point, pregrasp: Point):
        segment = Segment.between(start, pregrasp, self.speed_m_s)
        # The native POSITION Cartesian profile limits angular reference speed to 0.15 rad/s.
        # Position and pitch use the same quintic phase; its peak derivative is 1.875.
        angular_duration = 1.875 * abs(radians(self.approach_pitch_deg)) / 0.15
        segment.duration = max(segment.duration, angular_duration)
        return segment

    def accepts_observation(self, obs: Observation | None, now: float) -> bool:
        return (obs is not None and obs.label == self.label
                and self.min_confidence <= obs.confidence <= 1
                and valid_point(obs.position) and isfinite(obs.depth_m) and obs.depth_m > 0
                and 0 <= now - obs.captured_at <= self.max_frame_age_s)


@dataclass
class Segment:
    start: Point
    end: Point
    duration: float
    elapsed: float = 0.0
    waiting: float = 0.0
    in_tolerance_s: float | None = None

    @classmethod
    def between(cls, start: Point, end: Point, speed: float):
        # The maximum derivative of the quintic blend is 1.875 at u=0.5.
        return cls(start, end, 1.875 * dist(start, end) / speed)

    @property
    def fraction(self) -> float:
        if self.elapsed >= self.duration:
            return 1.0
        u = self.elapsed / self.duration
        return u ** 3 * (10 + u * (-15 + 6 * u))

    def advance(self, dt: float) -> Point:
        self.elapsed = min(self.elapsed + dt, self.duration)
        if self.elapsed >= self.duration:
            return self.end
        blend = self.fraction
        return tuple(a + blend * (b - a) for a, b in zip(self.start, self.end))


class PickController:
    """Call step with monotonic seconds. A panel can inspect state, reference, target, and error."""

    terminal_states = (State.DONE, State.FAULT, State.STOPPED)

    def __init__(self, arm: Arm, config: Config = Config(), *, expected_target_m: Point | None = None):
        self.arm = arm
        self.config = config
        self.state = State.ACQUIRE
        self.error = ""
        self.target: Point | None = None
        self.expected_target_m = None if expected_target_m is None else tuple(expected_target_m)
        if self.expected_target_m is not None and not valid_point(self.expected_target_m):
            raise ValueError("Expected target requires three finite base-frame coordinates")
        self.reference: Point | None = None
        self._plan: list[Segment] = []
        self._approach: Segment | None = None
        self._recovery: Segment | None = None
        self._lift: Segment | None = None
        self._last_tick: float | None = None
        self._command: Point | None = None
        self._entered_at = 0.0
        self._contact_since: float | None = None
        self._clear_since: float | None = None

    @property
    def approach_fraction(self):
        # Only FOLLOW advances this segment. YIELD and REJOIN preserve its saved angle.
        return self._approach.fraction if self._approach is not None else 0.0

    def _enter(self, state: State, now: float):
        self.state = state
        self._entered_at = now
        self._contact_since = self._clear_since = None

    def _halt(self, state: State, reason: str):
        self.state, self.error = state, reason
        try:
            self.arm.stop()
        except Exception as exc:
            self.state = State.FAULT
            self.error = f"{reason}. Arm hold failed: {exc}"
        return self.state

    def stop(self):
        """Cancel motion, hold the measured pose and retain the gripper state."""
        return self._halt(State.STOPPED, "Stopped by operator")

    def fault(self, reason: str):
        """Latch an external sensor/runner fault and request a hold."""
        return self._halt(State.FAULT, reason)

    def step(self, now: float, observation: Observation | None = None) -> State:
        if self.state in self.terminal_states:
            return self.state
        try:
            if not isfinite(now):
                raise ValueError("Invalid control clock")
            if self._last_tick is None:
                self._entered_at = now
                dt = 0.0
            else:
                dt = now - self._last_tick
                if not 0 <= dt <= self.config.max_tick_gap_s:
                    raise RuntimeError("Control tick late or out of order")
            self._last_tick = now
            measured = self.arm.read()
            if (not valid_point(measured.position) or not isfinite(measured.push_n)
                    or measured.push_n < 0 or type(measured.grasped) is not bool):
                raise ValueError("Invalid arm feedback")
            if measured.orientation_ready is not None and type(measured.orientation_ready) is not bool:
                raise ValueError("Invalid wrist orientation feedback")
            if self.config.approach_pitch_deg and measured.orientation_ready is None:
                raise RuntimeError("A pitched grasp requires measured wrist orientation feedback")
            self._tick(now, dt, measured, observation)
        except Exception as exc:
            self.fault(str(exc))
        return self.state

    def _move_segment(self, seg: Segment, dt: float, fb: Feedback, planned: bool) -> bool:
        point = seg.advance(dt)
        self._move(point)
        if planned:
            self.reference = point
        if seg.elapsed < seg.duration:
            return False
        seg.waiting += dt
        if (dist(fb.position, seg.end) <= self.config.position_tol_m and
                fb.orientation_ready is not False):
            seg.in_tolerance_s = 0.0 if seg.in_tolerance_s is None else seg.in_tolerance_s + dt
            if seg.in_tolerance_s >= self.config.settle_dwell_s:
                return True
        else:
            seg.in_tolerance_s = None
        if seg.waiting > self.config.settle_timeout_s:
            if fb.orientation_ready is False:
                raise RuntimeError("Wrist orientation did not reach the commanded endpoint")
            raise RuntimeError("TCP did not reach commanded endpoint")
        return False

    def _move(self, point: Point):
        self.arm.move(point)
        self._command = point

    def _tick(self, now: float, dt: float, fb: Feedback, obs: Observation | None):
        cfg = self.config
        age = now - self._entered_at

        if self.state is State.ACQUIRE:
            if self.reference is None:
                self.reference = fb.position
            self._move(self.reference)
            if age > cfg.vision_timeout_s:
                raise RuntimeError(f"Timed out acquiring {cfg.label}")
            if fb.push_n > cfg.push_off_n or not cfg.accepts_observation(obs, now):
                return
            if self.expected_target_m is not None and (
                    obs.captured_at < self._entered_at or
                    dist(obs.position, self.expected_target_m) > cfg.target_tol_m):
                return
            if fb.grasped:
                raise RuntimeError("Gripper already holds an object at the start of pickup")
            self.target = obs.position if self.expected_target_m is None else self.expected_target_m
            pregrasp, grasp, lift = cfg.approach_points(self.target)
            for point in (pregrasp, grasp, lift):
                self.arm.check_point(point)
            self.reference = fb.position
            self._approach = cfg.approach_segment(fb.position, pregrasp)
            self._plan = [self._approach,
                          Segment.between(pregrasp, grasp, cfg.speed_m_s)]
            self.arm.open_gripper()
            self._move(fb.position)
            self._enter(State.FOLLOW, now)
            return

        if self.state in (State.FOLLOW, State.REJOIN):
            if fb.push_n >= cfg.push_on_n:
                if self._contact_since is None:
                    self._contact_since = now
                if now - self._contact_since >= cfg.push_confirm_s:
                    if not cfg.enable_compliance:
                        self._halt(State.STOPPED, "Confirmed push with compliance off")
                        return
                    # Leave the approach segment clock and its last setpoint untouched.
                    self.arm.yield_arm()
                    self._enter(State.YIELD, now)
                else:
                    self._move(self._command)
                return
            self._contact_since = None

        if self.state is State.YIELD:
            self.arm.yield_arm()
            if fb.push_n > cfg.push_off_n:
                self._clear_since = None
                return
            if self._clear_since is None:
                self._clear_since = now
            if now - self._clear_since >= cfg.release_confirm_s:
                self._recovery = Segment.between(fb.position, self.reference, cfg.speed_m_s)
                # Begin position control at the measured release pose.
                self._move(fb.position)
                self._enter(State.REJOIN, now)
            return

        if self.state is State.REJOIN:
            if self._move_segment(self._recovery, dt, fb, planned=False):
                self._enter(State.FOLLOW, now)
            return

        if self.state is State.FOLLOW:
            if self._move_segment(self._plan[0], dt, fb, planned=True):
                self._plan.pop(0)
                if not self._plan:
                    self._enter(State.VERIFY, now)
            return

        if fb.push_n >= cfg.push_on_n:
            raise RuntimeError("Contact during grasp verification, closure, or lift")
        if self.state in (State.VERIFY, State.GRASP):
            self._move(self.reference)
            if dist(fb.position, self.reference) > cfg.position_tol_m:
                raise RuntimeError("TCP moved away from the grasp point")
            if fb.orientation_ready is False:
                raise RuntimeError("Wrist orientation moved away from the planned grasp")
        if self.state is State.VERIFY:
            if age > cfg.vision_timeout_s:
                raise RuntimeError(f"Could not re-verify {cfg.label} at the grasp point")
            if (cfg.accepts_observation(obs, now) and obs.captured_at >= self._entered_at
                    and dist(obs.position, self.target) <= cfg.target_tol_m):
                if fb.grasped:
                    raise RuntimeError("Grasp signal asserted before gripper closure")
                self.arm.close_gripper()
                self._enter(State.GRASP, now)
        elif self.state is State.GRASP:
            if age > cfg.grasp_timeout_s:
                raise RuntimeError("Gripper did not confirm an object")
            if fb.grasped:
                end = offset(self.reference, (0.0, 0.0, cfg.lift_height_m))
                self._lift = Segment.between(self.reference, end, cfg.speed_m_s)
                self._enter(State.LIFT, now)
        elif self.state is State.LIFT:
            if not fb.grasped:
                raise RuntimeError("Gripper lost the object during lift")
            if self._move_segment(self._lift, dt, fb, planned=True):
                self.arm.stop()
                self._enter(State.DONE, now)
