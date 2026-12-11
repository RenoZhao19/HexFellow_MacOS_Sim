"""Clamped finger targets in, servo goal writes out (plan section 5.5, track mode).

Track mode only. Each cycle an internal setpoint moves toward the target at most `rate * dt` per finger, where the
rate is the smallest of 30 deg/s, the speed cap and R5. A step that closes the jaw below +3 deg moves each finger
at most 150 steps/s (13.2 deg/s, R4), and the servo's speed register is capped at 150 steps/s for it. A goal is
written only when it differs from the last one written by >= 1 step, so a still target causes no writes (a re-sent
goal restarts the servo's ramp). `dt` is capped at two loop periods, so a stalled process can't make the setpoint
jump. Ahead mode is not built (open question 13).

`finger_sps` (the setpoint's actual rate per finger, steps/s) is the commanded speed the safety rules use (R9, R13,
R14); `last_rate_dps` (the faster finger, deg/s) feeds R16.
"""
import collections
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import safety
from .angles import jaw, servo_steps
from .facts import FULL_SPEED, track_acc


# The servo brakes at the acceleration of its newest goal write. A move's last, small setpoint step used to be sent with
# that step's own low speed and acceleration (10), while the servo was still at 30 deg/s: 003R ran 1.5 deg past 35 deg
# (2026-11-30). So a write keeps the speed of the last RECENT_S and the move's full acceleration.
RECENT_S = 0.3


@dataclass
class GoalWrite:
    sid: int
    goal: int
    speed: int
    acc: int


class GoalPlanner:
    def __init__(self, limits: Dict[int, Tuple[int, int]], speed_cap_pct: float, loop_period_s: float = 0.02):
        self.limits = limits
        self.speed_cap_pct = speed_cap_pct
        self.max_dt = 2.0 * loop_period_s
        self.set_L: Optional[float] = None     # setpoint, finger degrees (by encoder or by servo)
        self.set_R: Optional[float] = None
        self.last_goal: Dict[int, Optional[int]] = {1: None, 2: None}
        self.last_speed: Dict[int, int] = {1: 0, 2: 0}
        self.finger_sps: Dict[int, float] = {1: 0.0, 2: 0.0}
        self.last_rate_dps = 0.0
        self.rate_limited = False
        self.recent = {1: collections.deque(), 2: collections.deque()}   # (time, setpoint rate) over RECENT_S

    def cap_sps(self) -> float:
        return min(self.speed_cap_pct / 100.0 * FULL_SPEED, safety.MAX_SPS)

    def rate_dps(self) -> float:
        return min(safety.TRACK_RATE_DPS, safety.sps_to_dps(self.cap_sps()))

    def start(self, L: float, R: float, goals: Dict[int, int]) -> None:
        """Begin from the measured finger angles and the goals actually written to the servos (goal = present)."""
        self.set_L, self.set_R = L, R
        self.last_goal = dict(goals)

    def _step(self, target, step):
        dL, dR = target[0] - self.set_L, target[1] - self.set_R
        scale = 1.0
        for d in (dL, dR):
            if abs(d) > step:
                scale = min(scale, step / abs(d))
        return self.set_L + dL * scale, self.set_R + dR * scale, scale < 1.0

    def plan(self, now_s: float, dt: float, target: Optional[Tuple[float, float]],
             corr: Dict[int, float]) -> List[GoalWrite]:
        """One cycle. `target` is (L, R) finger degrees after clamping, or None to hold the setpoint. `corr` is the
        (servo - encoder) correction per servo (0 when servo-driven). Returns at most one write per servo."""
        if self.set_L is None:
            return []
        dt = min(max(dt, 1e-3), self.max_dt)
        closing_slow = False
        self.finger_sps = {1: 0.0, 2: 0.0}
        if target is not None:
            nL, nR, limited = self._step(target, self.rate_dps() * dt)
            op_old, _ = jaw(self.set_L, self.set_R)
            op_new, _ = jaw(nL, nR)
            if op_new < safety.APPROACH_AT_DEG and op_new < op_old:   # R4: below +3 deg each finger <= 150 steps/s
                closing_slow = True
                nL, nR, limited = self._step(target, min(self.rate_dps(), safety.sps_to_dps(safety.APPROACH_SPS)) * dt)
            self.rate_limited = limited
            self.finger_sps = {1: safety.dps_to_sps(abs(nL - self.set_L) / dt),
                               2: safety.dps_to_sps(abs(nR - self.set_R) / dt)}
            self.set_L, self.set_R = nL, nR
        self.last_rate_dps = safety.sps_to_dps(max(self.finger_sps.values()))
        writes = []
        cap = self.cap_sps()
        move_acc = track_acc(min(cap, 2.0 * safety.dps_to_sps(self.rate_dps())))   # constant for the whole move
        for sid, finger in ((1, self.set_L), (2, self.set_R)):
            goal = servo_steps(sid, finger + corr.get(sid, 0.0))
            lo, hi = self.limits[sid]
            goal = max(lo, min(hi, goal))
            if self.last_goal.get(sid) is not None and abs(goal - self.last_goal[sid]) < 1:
                continue
            rec = self.recent[sid]
            rec.append((now_s, self.finger_sps[sid]))
            while rec and now_s - rec[0][0] > RECENT_S:
                rec.popleft()
            top = max(x[1] for x in rec)
            # The register caps how fast the servo follows the setpoint: 2x this finger's setpoint rate for headroom,
            # at least min(50, cap), never over the cap or R5, never over 150 steps/s on a slow close (R4).
            spd = min(max(min(50.0, cap), 2.0 * top), cap)
            if closing_slow:
                spd = min(spd, float(safety.APPROACH_SPS))
            spd = int(max(1, min(round(spd), safety.MAX_SPS)))
            writes.append(GoalWrite(sid, goal, spd, max(track_acc(spd), move_acc)))
        return writes

    def written(self, w: GoalWrite) -> None:
        self.last_goal[w.sid] = w.goal
        self.last_speed[w.sid] = w.speed

    def setpoint(self) -> Optional[Tuple[float, float]]:
        return None if self.set_L is None else (self.set_L, self.set_R)
