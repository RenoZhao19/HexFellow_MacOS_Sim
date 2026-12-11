"""Every safety rule (plan section 3.2, R1-R21) as constants and pure functions. Config may tighten a limit, never
loosen one (`config.DriverConfig.validate`).

Departures from the plan, by the handoff (which prevails, owner's rule 2026-11-28):
- FAULT_ACTION is "release": every fault turns torque off on both grippers (plan: freeze).
- R3 by encoder is +-34 deg on both grippers; the live encoder end stop (R17) is +-36.5 deg (derived, not tested),
  because 003L's left finger reads up to +35.94 deg by encoder at the servo's +35 deg limit.
"""
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .angles import fingers, jaw
from .facts import FULL_SPEED, STEP_DEG, GripperFacts

FAULT_ACTION = "release"               # not config; see the module docstring

CLOSED_STOP_DEG = -3.0                 # R1
CLOSE_TARGET_DEG = -3.0                # R2
SERVO_CLAMP_DEG = 35.0                 # R3, by servo
APPROACH_AT_DEG = 3.0                  # R4: full speed down to +3 deg jaw ...
APPROACH_SPS = 150                     # ... then 150 steps/s (13.2 deg/s)
MAX_SPS = 4000                         # R5: 100 % = 352 deg/s per finger (Hunter, 2026-11-28; was 70 %). Track mode
                                       # stays at TRACK_RATE_DPS; only operator fast moves go above it
DONE_SPS, DONE_STEPS, DONE_READS, DONE_AFTER_S = 5, 8, 3, 0.3      # R6
MOVING_SPS = 30                        # R8: a servo counts as moving at >= 30 steps/s
HOLD_LOAD_PCT = 15.0                   # R8, R21
TEMP_MAX_C, VOLT_MIN_V = 60, 10.5      # R10, two in a row
CROSS_DEG, CROSS_S, CROSS_ENC_AGE_S = 3.0, 0.020, 0.1               # R13
STUCK_STEPS, STUCK_S, STUCK_AFTER_S = 40, 0.3, 0.7                  # R14
SLIP_DEG = 4.0                         # R15
TRACK_DEG, TRACK_S, TRACK_FOR_S = 3.0, 0.15, 0.3                    # R16
END_STOP_DEG, END_JAW_DEG = 36.5, -3.3                              # R17 (handoff values)
STALE_S = 0.15                         # R18
TORQUE_OFF_WRITES, TORQUE_OFF_ROUNDS = 3, 3                         # R19
MISSED_REPLIES = 3                     # R12
TRACK_RATE_DPS = 30.0                  # track mode follows at most 30 deg/s (plan 5.5)


def sps_to_dps(sps: float) -> float:
    return sps * STEP_DEG


def dps_to_sps(dps: float) -> float:
    return dps / STEP_DEG


@dataclass
class Clamped:
    L: float
    R: float
    flags: Tuple[str, ...]


CONTACT_FLOOR_MARGIN_DEG = 0.3         # streamed targets stop this far above where the fingers meet at that shear


def closed_floor(shear: float, facts: GripperFacts) -> float:
    """The lowest jaw a streamed target may ask for at this board shear: where the fingers meet (facts.contact_by_shear,
    measured), plus CONTACT_FLOOR_MARGIN_DEG, and never below R1's closed stop. Without a table, R1's -3.0.
    Example: closed_floor(30.0, facts 003L) -> -1.75 (contact -2.05 at 30 deg shear)."""
    if not facts.contact_by_shear:
        return CLOSED_STOP_DEG
    sh, jaw_at = zip(*facts.contact_by_shear)
    s = max(min(shear, sh[-1]), sh[0])                 # past the measured range: the end value
    return max(CLOSED_STOP_DEG, float(np.interp(s, sh, jaw_at)) + CONTACT_FLOOR_MARGIN_DEG)


def clamp_grip(opening: float, shear: float, facts: GripperFacts, position_source: str) -> Clamped:
    """R1, R3 (plan 5.4), in board terms. Returns finger targets and which quantities were clamped. A non-finite
    opening or shear raises ValueError: clamping NaN would read as fully open."""
    if not (math.isfinite(opening) and math.isfinite(shear)):
        raise ValueError(f"non-finite grip target (opening {opening}, shear {shear})")
    flags = []
    if opening < CLOSED_STOP_DEG:
        opening, flags = CLOSED_STOP_DEG, flags + ["opening"]
    lim = facts.encoder_clamp_deg if position_source == "encoder" else SERVO_CLAMP_DEG
    opening = min(opening, lim)
    # A finger past +-lim is brought back by trimming the shear, so the jaw keeps its commanded opening. Clamping each
    # finger alone turned a fast shear at 8.8 deg opening into a 2.5 deg jaw, and the fingers met (2026-11-29).
    room = lim - abs(opening)
    if abs(shear) > room:
        shear, flags = max(-room, min(room, shear)), flags + ["finger"]
    L, R = fingers(opening, shear)
    cl = lambda x: max(-lim, min(lim, x))
    L, R = cl(L), cl(R)
    op, _ = jaw(L, R)
    assert op >= CLOSED_STOP_DEG - 1e-9, f"clamp produced a jaw opening of {op:.3f}"
    return Clamped(L, R, tuple(flags))


def limit_rate_sps(sps: float, cap_pct: float) -> int:
    """R5: never over 100 %, nor over the config's speed cap (no floor above the cap)."""
    return int(max(1, min(sps, MAX_SPS, cap_pct / 100.0 * FULL_SPEED)))


def load_limit_pct(moving: bool, cmd_sps: float) -> float:
    """R8 / R9: 15 % stopped or holding; moving, 0.7 % per 1 % of the command's own speed + 10 % (no floor)."""
    if not moving:
        return HOLD_LOAD_PCT
    return 0.7 * (cmd_sps / FULL_SPEED * 100.0) + 10.0


PERSIST_S = 0.25                       # R10: a bad reading must persist this long (Hunter, 2026-11-28)


class Persistent:
    """R10: fault only when every reading has been over the limit (>= 60 C or < 10.5 V) for at least PERSIST_S.
    All four servos send one-off 60-150 C readings; on hardware one spanned two 20 ms reads (30, 86, 150, 30 C),
    which the handoff's 'two in a row' rule turned into a release. Real overheating or a sagging supply lasts
    seconds, so 0.25 s costs nothing."""

    def __init__(self, persist_s: float = PERSIST_S):
        self.persist_s = persist_s
        self.hot_since = self.low_since = None

    def feed(self, temp: int, volt: float, now: float) -> Optional[str]:
        hot, low = temp >= TEMP_MAX_C, volt < VOLT_MIN_V
        self.hot_since = (self.hot_since if self.hot_since is not None else now) if hot else None
        self.low_since = (self.low_since if self.low_since is not None else now) if low else None
        if hot and now - self.hot_since >= self.persist_s:
            return f"temperature {temp} C for {now - self.hot_since:.2f} s (limit {TEMP_MAX_C}, R10)"
        if low and now - self.low_since >= self.persist_s:
            return f"voltage {volt:.1f} V for {now - self.low_since:.2f} s (limit {VOLT_MIN_V}, R10)"
        return None


def check_servo(st, expect_torque: Optional[int], expect_goal: Optional[int], cmd_sps: float,
                two: "Persistent", hold_load_pct: float = HOLD_LOAD_PCT, now: float = None,
                grip_load_pct: float = None) -> Optional[str]:
    """R8-R11 and the foreign-write check (plan 5.7). `st` is a sts.ServoState. `grip_load_pct`: in grip mode while
    the pads press on an object (grip.py), the load limit is at least this, moving or not."""
    if st.status:
        return f"status bits {st.status:#04x} (R11)"
    if expect_torque is not None and st.torque != expect_torque:
        return f"torque enable reads {st.torque}, expected {expect_torque} (servo reset or a foreign write)"
    if expect_goal is not None and st.torque and st.goal != expect_goal:
        return f"goal reads {st.goal}, expected {expect_goal} (servo reset or a foreign write)"
    moving = abs(st.speed) >= MOVING_SPS
    lim = min(load_limit_pct(moving, cmd_sps), hold_load_pct) if not moving else load_limit_pct(True, cmd_sps)
    if grip_load_pct is not None:
        lim = max(lim, grip_load_pct)
    if st.load_pct > lim:
        return (f"load {st.load_pct:.1f} % over {lim:.1f} % ({'moving' if moving else 'stopped'}"
                f"{', gripping' if grip_load_pct is not None else ''}, R8/R9)")
    import time as _t
    return two.feed(st.temp, st.volt, _t.monotonic() if now is None else now)


def check_cross(servo_deg: float, enc_deg: Optional[float], enc_age_s: float, cmd_sps: float) -> Optional[str]:
    """R13 (servo-driven only): servo and encoder more than 3 deg + 20 ms of commanded travel apart."""
    if enc_deg is None or enc_age_s > CROSS_ENC_AGE_S:
        return None
    tol = CROSS_DEG + CROSS_S * sps_to_dps(cmd_sps)
    d = servo_deg - enc_deg
    return f"servo and encoder {d:+.2f} deg apart (limit {tol:.2f}, R13)" if abs(d) > tol else None


def stuck_tolerance(cmd_sps: float) -> float:
    """R14: 40 steps + 0.3 s of commanded travel."""
    return STUCK_STEPS + STUCK_S * cmd_sps


def check_stuck(behind_steps: float, cmd_sps: float, behind_for_s: float) -> Optional[str]:
    """R14, in track mode: the servo is more than 40 steps + 0.3 s of commanded travel behind the goal written
    (the setpoint), continuously for more than 0.7 s. `cmd_sps` is the setpoint's own rate, not the register cap."""
    tol = stuck_tolerance(cmd_sps)
    if behind_steps > tol and behind_for_s > STUCK_AFTER_S:
        return f"{behind_steps:.0f} steps behind its goal for {behind_for_s:.2f} s (limit {tol:.0f} steps, R14)"
    return None


def check_slip(corr: float, corr_start: float) -> Optional[str]:
    """R15: (servo - encoder) changed more than 4 deg from its value at start."""
    d = corr - corr_start
    return f"servo - encoder changed {d:+.2f} deg since start (limit {SLIP_DEG}, R15)" if abs(d) > SLIP_DEG else None


class Tracking:
    """R16: encoder more than 3 deg + 0.15 s of motion off target for more than 0.3 s."""

    def __init__(self):
        self.since = None

    def feed(self, now_s: float, err_deg: float, rate_dps: float) -> Optional[str]:
        tol = TRACK_DEG + TRACK_S * abs(rate_dps)
        if abs(err_deg) <= tol:
            self.since = None
            return None
        if self.since is None:
            self.since = now_s
        if now_s - self.since > TRACK_FOR_S:
            return f"encoder {err_deg:+.2f} deg off target for over {TRACK_FOR_S} s (limit {tol:.2f}, R16)"
        return None


def check_end_stops(L: Optional[float], R: Optional[float]) -> Optional[str]:
    """R17, live, by encoder."""
    for name, x in (("L", L), ("R", R)):
        if x is not None and abs(x) > END_STOP_DEG:
            return f"finger {name} at {x:+.2f} deg by encoder, past +-{END_STOP_DEG} (R17)"
    if L is not None and R is not None and (L + R) / 2 < END_JAW_DEG:
        return f"jaw at {(L + R) / 2:+.2f} deg by encoder, below {END_JAW_DEG} (R17)"
    return None


def check_stale(age_s: float, limit_s: float = STALE_S) -> Optional[str]:
    """R18: no valid encoder sample for 0.15 s (also lost time sync)."""
    return f"no valid encoder sample for {age_s:.3f} s (limit {limit_s}, R18)" if age_s > limit_s else None


class CloseDone:
    """R6: both servos below 5 steps/s and within 8 steps of the goal, 3 reads in a row, after 0.3 s."""

    def __init__(self, started_s: float):
        self.started, self.count = started_s, 0

    def feed(self, now_s: float, states, goals) -> bool:
        ok = all(abs(st.speed) < DONE_SPS and abs(st.pos - goals[sid]) <= DONE_STEPS for sid, st in states.items())
        self.count = self.count + 1 if ok else 0
        return now_s - self.started >= DONE_AFTER_S and self.count >= DONE_READS
