"""Grip mode (opt-in, `DriverConfig.grip`): holding an object between the fingertips, limited by the load cells.

Without it, a finger that a cap or a bottle blocks trips the holding-load stop (R8, 15 %) or the stall rule (R14)
within half a second, so nothing can be grasped. In grip mode, while the pads press on something:

- contact: the mean of the two tip forces (each a 3-sample median, newest sample at most 50 ms old) is at least
  CONTACT_ON_N with each tip at least TIP_ON_N, and the jaw is GRIP_ABOVE_FLOOR_DEG above where the fingers meet at
  that shear (pads squeezing each other are not a grip: the tips read force then too). It ends below CONTACT_OFF_N
  or a tip under TIP_OFF_N. Both tips: an object loads both (real grip: the weaker at least half the stronger in 90 %
  of samples), a hand holding a finger loads one (11.6 N on one, 0 on the other, 2026-11-29), and that must stay
  a stuck finger, not an object.
- squeeze: the goal closes past the policy's opening by the sim's squeeze table (`sim/env.py squeeze_offset`: 7 deg
  below 8 deg, 3 deg at 10-14.5, 0 at 17), ramped in over RAMP_S, so the real jaws press about as the sim's did.
  The goal never goes below the contact floor, so an object that slips out leaves the fingers just apart.
- force limit: force grows about linearly with how far the goal sits inside the object (depth = measured jaw - goal
  jaw), at a stiffness that depends on the object. So above `grip_force_max_n` the depth is capped at
  depth * limit / force in one step, with no stiffness to tune, and the cap grows back at DEPTH_RECOVER_DPS once
  under the limit. The capped goal may open wider than the policy's opening (a policy opening already under a stiff
  object's width squeezes by itself), but never past the measured jaw, the object's surface. A fixed-gain limiter either faulted on a stiff sim object
  or oscillated (2026-11-29). The recordings' mean tip force in contact is 2.7 N (p99 6.3 N, 419 open_bottles
  sessions); the default limit is 8 N.
- rules while in contact, in place of R8 / R9 / R14: servo load up to `grip_hold_load_pct` (an excess may last
  driver.GRIP_CONFIRM_S); a tip force over `grip_force_fault_n` for FAULT_S with the jaw clear of the fingers'
  contact is a fault; contact longer than `grip_max_s` (recordings: longest 51 s) is a
  fault. Every fault releases both grippers, which drops the object: grip only where a drop is safe.

Without a calibrated, fresh force there is never contact, so the driver behaves exactly as without grip mode.
"""
import math
from typing import Callable, Optional, Tuple

import numpy as np

CONTACT_ON_N = 0.5
CONTACT_OFF_N = 0.3
TIP_ON_N, TIP_OFF_N = 0.3, 0.1        # each tip, for contact
GRIP_ABOVE_FLOOR_DEG = 1.5
RAMP_S = 0.2
DEPTH_RECOVER_DPS = 1.0              # the depth cap grows back this fast once under the limit
DEPTH_MAX_DEG = 10.0                 # past this the cap is off
OVER_BAND = 1.05                     # the cap is set only above this share of the limit (no chatter on noise)
FAULT_S = 0.2                        # a tip force over grip_force_fault_n this long is a fault

_SQUEEZE_X = np.array([0.0, 8.0, 10.0, 14.5, 17.0])     # henry_policy/sim/env.py, the table squeeze
_SQUEEZE_Y = np.array([7.0, 7.0, 3.0, 3.0, 0.0])


def squeeze_offset(opening_deg: float) -> float:
    """The sim's table squeeze (degrees) for a commanded opening. Example: squeeze_offset(12.0) -> 3.0."""
    return float(np.interp(opening_deg, _SQUEEZE_X, _SQUEEZE_Y))


class Grip:
    """One gripper's grip state. `force` returns the two tip forces (f0, f1) in N (3-sample medians) or None when
    there is no calibrated force newer than 50 ms. Call `update` once per driver cycle."""

    def __init__(self, cfg, force: Callable[[], Optional[float]] = None):
        self.cfg, self.force = cfg, force
        self.contact = False
        self.since = None                  # when this contact began
        self.share = 0.0
        self.depth_cap = math.inf          # how far the goal may sit inside the object, degrees
        self.over_since = None
        self.last_t = None
        self.f = None
        self.offset = 0.0                  # taken off the policy's opening at the last update, degrees
        self.peak_n = 0.0
        self.contacts = 0

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.grip) and self.force is not None

    def update(self, now: float, jaw_meas: Optional[float], floor: float, target_op: float,
               goal_op: Optional[float] = None) -> Tuple[float, Optional[str]]:
        """(offset in degrees to take off the target opening, negative to open past it; fault reason or None).

        `goal_op` is the goal opening of the last cycle (the depth's reference). Example: contact at 6 N with a 10 deg
        target -> (3.0, None) once ramped in; 16 N with the goal 2 deg inside the object -> the goal moves to 1 deg
        inside it; over 12 N for 0.2 s -> (.., 'tip force ... over 12.0 N ...')."""
        dt = 0.0 if self.last_t is None else max(0.0, now - self.last_t)
        self.last_t = now
        tips = self.force() if self.enabled else None
        if tips is None or not all(math.isfinite(x) for x in tips):
            self.f = None
            self._end()
            return 0.0, None
        f, low = (tips[0] + tips[1]) / 2, min(tips)
        self.f = f
        self.peak_n = max(self.peak_n, f)
        clear = jaw_meas is not None and jaw_meas >= floor + GRIP_ABOVE_FLOOR_DEG
        if f > self.cfg.grip_force_fault_n and clear:   # pads pressed on each other are R1 / R8's (startup's check)
            self.over_since = now if self.over_since is None else self.over_since
            if now - self.over_since >= FAULT_S:
                return self.offset, (f"tip force {f:.1f} N over {self.cfg.grip_force_fault_n:.1f} N for "
                                     f"{now - self.over_since:.2f} s (grip mode)")
        else:
            self.over_since = None
        if not self.contact and f >= CONTACT_ON_N and low >= TIP_ON_N and clear:
            self.contact, self.since, self.contacts = True, now, self.contacts + 1
        elif self.contact and (f < CONTACT_OFF_N or low < TIP_OFF_N or not clear):
            self.contact, self.since = False, None
        if self.contact and now - self.since > self.cfg.grip_max_s:
            return self.offset, f"in contact for {now - self.since:.0f} s (limit {self.cfg.grip_max_s:.0f} s, grip mode)"
        step = dt / RAMP_S
        self.share = min(1.0, self.share + step) if self.contact else max(0.0, self.share - step)
        self._limit(f, jaw_meas, goal_op, dt)
        goal = target_op - squeeze_offset(target_op) * self.share
        if math.isfinite(self.depth_cap) and jaw_meas is not None:
            goal = max(goal, jaw_meas - self.depth_cap)
        self.offset = target_op - goal
        return self.offset, None

    def _limit(self, f: float, jaw_meas: Optional[float], goal_op: Optional[float], dt: float) -> None:
        """Set or relax the depth cap. Example: 16 N at depth 2 deg, limit 8 N -> depth_cap 1.0."""
        lim = self.cfg.grip_force_max_n
        if self.contact and jaw_meas is not None and goal_op is not None and f > lim * OVER_BAND:
            depth = max(jaw_meas - goal_op, 0.05)
            self.depth_cap = min(self.depth_cap, depth * lim / f)
        elif f < lim and math.isfinite(self.depth_cap):
            self.depth_cap += DEPTH_RECOVER_DPS * dt
            if self.depth_cap > DEPTH_MAX_DEG:
                self.depth_cap = math.inf

    def _end(self) -> None:
        """No force reading: no contact, no squeeze."""
        self.contact, self.since, self.offset, self.share, self.over_since = False, None, 0.0, 0.0, None
        self.depth_cap = math.inf

    def status(self) -> dict:
        return {"on": bool(self.cfg.grip), "force_ok": self.f is not None, "contact": self.contact,
                "force_n": None if self.f is None else round(self.f, 2), "squeeze_deg": round(self.offset, 2),
                "depth_cap_deg": None if not math.isfinite(self.depth_cap) else round(self.depth_cap, 2),
                "peak_n": round(self.peak_n, 2), "contacts": self.contacts}
