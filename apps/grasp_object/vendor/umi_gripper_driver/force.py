"""Load cells (plan section 3.9). The logic is the Quest app's ForceCalibration.kt, by way of the handoff's reviewed
`umi_force.py`.

- Force per tip: N = (raw - zero) / span, rounded half up to 0.001 N; None with no zero, no span or a nulled record.
- Zero by hand: 1 s still (each encoder within 0.6 deg), >= 20 samples, noise <= 15, |drift| <= 10 counts, not within
  50 counts of a rail, no gap over 100 ms. A failed zero keeps the old one.
- Automatic zero: never a first zero; jaws >= 8 deg open from the last close; gives up if they close 1 deg from their
  widest with the squeeze up 20 counts; 0.5 s capture restarted on motion; 10 s timeout; >= 10 samples; at most
  1 N / 65 counts per zero and 2 N / 130 counts from the last zero by hand.
- Zeros stay local (`ZeroStore`). This module has no upload code.
- The amplifier self-test (`NULL`) is not ported yet. It is an operator step (plan phase 7).
"""
import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

from .angles import delta

ADC_MAX = 4095
TIPS = ("left", "right")


def round_mn(x: float) -> float:
    return math.floor(x * 1000 + 0.5) / 1000.0     # Math.round(x * 1000) / 1000.0, half up


@dataclass
class LoadStats:
    mean: float
    noise: float
    drift: float

    @staticmethod
    def of(values: List[float]) -> "LoadStats":
        n = len(values)
        mean = sum(values) / n
        half = n // 2
        noise = (sum((v - mean) ** 2 for v in values) / n) ** 0.5
        drift = (sum(values[half:]) / (n - half)) - (sum(values[:half]) / half if half else 0.0)
        return LoadStats(mean, noise, drift)

    def json(self):
        return {"mean": self.mean, "noise": self.noise, "drift": self.drift}


@dataclass
class Zero:
    uid: str
    left: LoadStats
    right: LoadStats
    revision: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    auto: bool = False
    anchor: Optional[dict] = None              # the last zero by hand: {"revision", "left", "right"}

    def mean(self, i: int) -> float:
        return self.left.mean if i == 0 else self.right.mean

    def anchor_for_next(self) -> dict:
        return self.anchor or {"revision": self.revision, "left": self.left.mean, "right": self.right.mean}

    def json(self):
        j = {"version": 1, "uid": self.uid, "revision": self.revision, "createdMs": self.created_ms,
             "units": "adc_counts", "left": self.left.json(), "right": self.right.json()}
        if self.auto:
            j["auto"] = True
        if self.anchor:
            j["anchor"] = self.anchor
        return j

    @staticmethod
    def from_json(j) -> "Zero":
        if j.get("version") != 1:
            raise ValueError(f"unknown zero version {j.get('version')}")
        st = lambda o: LoadStats(float(o["mean"]), float(o["noise"]), float(o["drift"]))
        return Zero(j["uid"], st(j["left"]), st(j["right"]), j["revision"], int(j["createdMs"]),
                    bool(j.get("auto")), j.get("anchor"))


@dataclass
class Span:
    uid: str
    left: float                                # counts per newton, signed so a squeeze reads positive
    right: float

    def newtons(self, i: int, counts: float) -> float:
        return counts / (self.left if i == 0 else self.right)


def newtons(loads, nulled: bool, zero: Optional[Zero], span: Optional[Span]):
    """(f0, f1): tip L then tip R. None where there is no zero, no span, or the record is nulled."""
    if zero is None or span is None or nulled or zero.uid != span.uid:
        return None, None
    return tuple(round_mn(span.newtons(i, loads[i] - zero.mean(i))) for i in (0, 1))


@dataclass
class ForceSample:
    t_ns: int                                  # mapped master time on the host clock
    enc_l: Optional[float]                     # raw encoder degrees 0-360
    enc_r: Optional[float]
    load_l: int
    load_r: int
    nulled: bool
    seq: int


class ZeroCapture:
    """One board's zero by hand and automatic zero. Feed every sample with `observe`."""
    ZERO_NS = 1_000_000_000
    GAP_NS = 100_000_000
    TIMEOUT_NS = 5_000_000_000
    MIN_SAMPLES = 20
    RAIL = 50
    NOISE = 15.0
    DRIFT = 10.0
    MOVE_DEG = 0.6
    AUTO_OPEN_DEG = 8.0
    AUTO_CLOSE_DEG = 1.0
    AUTO_CLOSE_SQUEEZE = 20.0
    AUTO_NS = 500_000_000
    AUTO_TIMEOUT_NS = 10_000_000_000
    AUTO_MAX_N, AUTO_MAX_COUNTS = 1.0, 65.0
    AUTO_TOTAL_N, AUTO_TOTAL_COUNTS = 2.0, 130.0

    def __init__(self, uid: str, zero: Optional[Zero], span: Optional[Span], on_zero=None):
        self.uid, self.zero, self.span = uid, zero, span
        self.on_zero = on_zero or (lambda z: None)
        self.lock = threading.Lock()
        self.mode = None                       # None, "hand" or "auto"
        self.window: List[ForceSample] = []
        self.start = 0
        self.message = ""
        self.auto = None

    # -------------------------------------------------------------- requests
    def zero_by_hand(self, now_ns: int) -> None:
        with self.lock:
            self.mode, self.window, self.start, self.auto = "hand", [], now_ns, None
            self.message = "Zeroing: keep the tips untouched and the gripper still for 1 s."

    def auto_zero(self, now_ns: int, closed_opening: float) -> bool:
        """Start an automatic zero. `closed_opening` is the jaw opening (deg) where the jaws last closed."""
        with self.lock:
            if self.zero is None:
                self.message = "Not zeroed automatically: no zero yet. Zero it by hand first."
                return False
            if self.mode:
                self.message = "Not zeroed automatically: a capture is already running."
                return False
            self.mode, self.window, self.start = "auto", [], now_ns
            self.auto = {"closed": closed_opening, "widest": -math.inf, "sq_widest": 0.0, "sq": []}
            self.message = "Zeroing automatically: waiting for the jaws to open and hold still."
            return True

    def cancel(self) -> None:
        with self.lock:
            self.mode, self.window, self.auto = None, [], None
            self.message = "Zero cancelled."

    # -------------------------------------------------------------- samples
    def observe(self, s: ForceSample, opening: Optional[float]) -> None:
        with self.lock:
            if not self.mode:
                return
            timeout = self.AUTO_TIMEOUT_NS if self.mode == "auto" else self.TIMEOUT_NS
            if s.t_ns - self.start > timeout:
                self._fail("Not zeroed: the capture timed out.")
                return
            if self.window and s.t_ns - self.window[-1].t_ns > self.GAP_NS:
                if self.mode == "auto":
                    self.window = []
                else:
                    self._fail("Not zeroed: the load-cell data paused during the capture.")
                    return
            if s.nulled:
                return
            if self.mode == "auto":
                if opening is None:
                    return
                a = self.auto
                rel = opening - a["closed"]
                a["sq"] = (a["sq"] + [float(s.load_l - s.load_r)])[-3:]
                m = sorted(a["sq"])[len(a["sq"]) // 2]
                if rel > a["widest"]:
                    a["widest"], a["sq_widest"] = rel, m
                if a["widest"] - rel >= self.AUTO_CLOSE_DEG and m - a["sq_widest"] >= self.AUTO_CLOSE_SQUEEZE:
                    self._fail("Not zeroed automatically: the jaws closed again. The last zero stays.")
                    return
                if rel < self.AUTO_OPEN_DEG:
                    self.window = []
                    return
            self.window.append(s)
            if self._moved():
                if self.mode == "auto":
                    self.window = [s]
                    return
                self._fail("Not zeroed: the gripper moved during the capture.")
                return
            need_ns = self.AUTO_NS if self.mode == "auto" else self.ZERO_NS
            need_n = self.MIN_SAMPLES // 2 if self.mode == "auto" else self.MIN_SAMPLES
            if s.t_ns - self.window[0].t_ns < need_ns or len(self.window) < need_n:
                return
            self._finish([LoadStats.of([float(x.load_l) for x in self.window]),
                          LoadStats.of([float(x.load_r) for x in self.window])])

    def _moved(self) -> bool:
        def spread(v):
            if len(v) < 2:
                return 0.0
            d = [delta(x, v[0]) for x in v]
            return max(d) - min(d)
        return spread([x.enc_l for x in self.window if x.enc_l is not None]) > self.MOVE_DEG or \
            spread([x.enc_r for x in self.window if x.enc_r is not None]) > self.MOVE_DEG

    def _fail(self, msg: str) -> None:
        self.mode, self.window, self.auto, self.message = None, [], None, msg

    def _finish(self, stats: List[LoadStats]) -> None:
        problems = []
        for i, st in enumerate(stats):
            if st.mean < self.RAIL or st.mean > ADC_MAX - self.RAIL:
                problems.append(f"{TIPS[i]} tip reads {st.mean:.1f}, at an ADC rail")
            elif st.noise > self.NOISE:
                problems.append(f"{TIPS[i]} tip is noisy ({st.noise:.1f} counts, limit {self.NOISE:.0f})")
            elif abs(st.drift) > self.DRIFT:
                problems.append(f"{TIPS[i]} tip drifted {st.drift:.1f} counts (limit {self.DRIFT:.0f})")
        auto = self.mode == "auto"
        if problems:
            if auto and not any("rail" in p for p in problems):
                self.window = []
                return
            self._fail("Not zeroed: " + "; ".join(problems) + ". The old zero stays.")
            return
        old = self.zero
        if auto:
            anchor = old.anchor_for_next()
            def far(i, frm, max_n, max_c):
                counts = stats[i].mean - frm
                n = self.span.newtons(i, counts) if self.span else None
                if abs(counts) > max_c or (n is not None and abs(n) > max_n):
                    return f"{TIPS[i]} tip {n:+.2f} N" if n is not None else f"{TIPS[i]} tip {counts:+.0f} counts"
                return None
            jumps = [x for x in (far(i, old.mean(i), self.AUTO_MAX_N, self.AUTO_MAX_COUNTS) for i in (0, 1)) if x]
            drifted = [x for x in (far(i, anchor["left" if i == 0 else "right"], self.AUTO_TOTAL_N,
                                       self.AUTO_TOTAL_COUNTS) for i in (0, 1)) if x]
            if jumps or drifted:
                self._fail("Not zeroed automatically: " + (f"it would move the zero ({', '.join(jumps)})" if jumps else
                           f"it would be {', '.join(drifted)} from the last zero by hand") + ". Zero it by hand.")
                return
        z = Zero(self.uid, stats[0], stats[1], auto=auto, anchor=old.anchor_for_next() if auto else None)
        try:
            self.on_zero(z)
        except Exception as e:                 # a zero that can't be saved is not used
            self._fail(f"Not zeroed: could not save it ({e}).")
            return
        self.zero = z
        self.mode, self.window, self.auto = None, [], None
        self.message = (f"Zeroed{' automatically' if auto else ''}: tip L {stats[0].mean:.1f} (noise {stats[0].noise:.1f}), "
                        f"tip R {stats[1].mean:.1f} (noise {stats[1].noise:.1f}).")


class ThresholdFilter:
    """For a force threshold, never for logging: a 3-sample median, then the value must hold for `persist` samples."""

    def __init__(self, persist: int = 3):
        self.persist = persist
        self.recent = []
        self.over = 0

    def feed(self, value: float, threshold: float) -> bool:
        self.recent = (self.recent + [value])[-3:]
        m = sorted(self.recent)[len(self.recent) // 2]
        self.over = self.over + 1 if m > threshold else 0
        return self.over >= self.persist


class ZeroStore:
    """Zeros on this computer only: <state_dir>/zeros/<uid>.json. An older zero is renamed aside, never overwritten.
    There is no upload: a robot zero in the calibration bucket would make the headsets adopt it."""

    def __init__(self, state_dir: str):
        self.dir = os.path.join(state_dir, "zeros")

    def load(self, uid: str) -> Optional[Zero]:
        p = os.path.join(self.dir, f"{uid}.json")
        if not os.path.exists(p):
            return None
        z = Zero.from_json(json.load(open(p)))
        if z.uid != uid:
            raise ValueError(f"{p} holds board {z.uid}'s zero")
        return z

    def save(self, z: Zero) -> None:
        os.makedirs(self.dir, exist_ok=True)
        p = os.path.join(self.dir, f"{z.uid}.json")
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(z.json(), f, separators=(",", ":"))
        if os.path.exists(p):
            os.replace(p, os.path.join(self.dir, f"{z.uid}.{int(time.time())}.json"))
        os.replace(tmp, p)


def load_spans(path: str, uid: str) -> Optional[Span]:
    """From configs/gripper_spans.json: {uid: {"left": counts/N, "right": counts/N, ...}}."""
    if not os.path.exists(path):
        return None
    j = json.load(open(path)).get(uid)
    if not j or not j.get("left") or not j.get("right"):
        return None
    return Span(uid, float(j["left"]), float(j["right"]))
