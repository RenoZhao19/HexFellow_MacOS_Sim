"""The policy's jaw input (plan sections 3.7 and 5.8), per gripper in board terms. Grip only: forces come from the
load-cell add-on (`loadcells.py`), which is not part of the servo driver.

- grip: the median opening and the median shear over samples in the last 100 ms of mapped master time (`window_ns`
  of `observation`: one policy step, so 50 ms for a 20 Hz policy, docs/data.md § Action rate)
- fresh: the newest VALID sample (both encoders) is <= 50 ms old on mapped master time, and both encoders were
  valid in at least half the window

Samples with an invalid encoder are left out of the median. A master time that jumps back, or ahead by more than
0.5 s, clears the window. Missing samples are never invented.
"""
import collections
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

WINDOW_NS = 100_000_000
# `align: image` (docs/data.md § Image-time alignment): the grip at a given time, between the two samples around it.
ALIGN_GAP_NS = 25_000_000          # two samples further apart than this are a gap (3 samples at 120 Hz)
ALIGN_HOLD_NS = 12_500_000         # a time at most this far after the newest sample takes that sample, unchanged
FRESH_NS = 50_000_000
JUMP_NS = 500_000_000


@dataclass
class Sample:
    t_ns: int                      # mapped master time on the host monotonic clock
    seq: int
    L: Optional[float]             # finger angles, degrees, None if that encoder was invalid
    R: Optional[float]


@dataclass
class Observation:
    grip: np.ndarray               # [2] opening, shear (board terms)
    fresh: bool
    age_s: float
    n: int
    why: str = ""


class SensorWindow:
    def __init__(self):
        self.lock = threading.Lock()
        self.ring = collections.deque(maxlen=60)           # 0.5 s at 120 Hz
        self.last_t = None
        self.last_seq = None
        self.seq_gaps = 0
        self.clears = 0

    def push(self, s: Sample) -> None:
        with self.lock:
            if self.last_t is not None and (s.t_ns < self.last_t or s.t_ns - self.last_t > JUMP_NS):
                self.ring.clear()
                self.clears += 1
            if self.last_seq is not None and s.seq != (self.last_seq + 1) & 0xFFFFFFFF:
                self.seq_gaps += 1
            self.last_t, self.last_seq = s.t_ns, s.seq
            self.ring.append(s)

    def observation(self, now_ns: int, window_ns: int = None) -> Observation:
        window_ns = WINDOW_NS if window_ns is None else int(window_ns)
        with self.lock:
            win = [s for s in self.ring if now_ns - window_ns < s.t_ns <= now_ns]
            newest = self.ring[-1] if self.ring else None
        valid = [s for s in win if s.L is not None and s.R is not None]
        grip = np.full(2, np.nan, np.float32)
        if valid:
            grip = np.array([np.median([(s.L + s.R) / 2 for s in valid]),
                             np.median([(s.L - s.R) / 2 for s in valid])], np.float32)
        with self.lock:
            newest_valid = next((s for s in reversed(self.ring) if s.L is not None and s.R is not None), None)
        age = (now_ns - newest_valid.t_ns) / 1e9 if newest_valid else float("inf")
        why = ""
        if newest_valid is None or age * 1e9 > FRESH_NS:
            why = f"newest valid sample {age * 1000:.0f} ms old"
        elif not win or len(valid) * 2 < len(win):
            why = "encoders invalid in over half the window"
        return Observation(grip, fresh=not why, age_s=age, n=len(win), why=why)

    def observation_at(self, t_ns: int, now_ns: int) -> Observation:
        """The grip at mapped master time `t_ns`, for `align: image`: linear between the valid samples before and
        after it, with no median. Not fresh when the two are over ALIGN_GAP_NS apart, when `t_ns` is before the
        ring, or more than ALIGN_HOLD_NS after the newest valid sample. Nothing is extrapolated."""
        from henry_policy.data.align import interp
        with self.lock:
            valid = [s for s in self.ring if s.L is not None and s.R is not None]
        if not valid:
            return Observation(np.full(2, np.nan, np.float32), False, float("inf"), 0, "no valid encoder sample")
        ts = np.array([s.t_ns for s in valid], np.int64)
        x = np.array([[(s.L + s.R) / 2, (s.L - s.R) / 2] for s in valid])
        grip, ok = interp(ts, x, np.array([t_ns], np.int64), ALIGN_GAP_NS, ALIGN_HOLD_NS)
        why = "" if ok[0] else (f"no encoder samples around the image time: it is {(ts[-1] - t_ns) / 1e6:.0f} ms "
                                f"before the newest and {(t_ns - ts[0]) / 1e6:.0f} ms after the oldest")
        return Observation(grip[0].astype(np.float32), fresh=bool(ok[0]), age_s=(now_ns - t_ns) / 1e9, n=len(valid), why=why)
