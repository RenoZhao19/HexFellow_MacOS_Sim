"""Load cells, as an add-on to the servo driver (not part of it).

The servo driver owns each gripper's one USB reader (one reader per port is a hardware rule: two readers split the
bytes and steal servo replies), and hands every sensor record to its listeners. `LoadCells` is such a listener. It
owns everything about force: the span, the zero (by hand and automatic, `force.py`), force in newtons, the 100 ms mean
and the last 12 samples the policy reads, and the Quest-format MCAP sensor log.

Nothing in the servo driver depends on this module: no safety rule uses force, a missing zero never blocks or faults
servo control, and the driver runs with no LoadCells attached. The bridge (`umi_bridge.py`) puts the two together and
refuses to START a policy run without a zero, because the policy needs real forces.
"""
import collections
import threading
import time
from typing import Optional

import numpy as np

from . import force
from .angles import finger_l, finger_r
from .facts import GRIPPERS

WINDOW_NS = 100_000_000
FRESH_NS = 50_000_000                  # the newest force sample may be at most this old
GAP_NS = 100_000_000                   # a gap or a clock jump this long clears the history
HIST = 12
TOUCH_N = 0.5                          # a mean tip force this high is a touch (grip.CONTACT_ON_N)
AUTO_AFTER_NS = 2_000_000_000          # automatic zero: this long after the last touch (handoff "Zero often")
AUTO_RETRY_NS = 10_000_000_000         # and at most this often


class LoadCells:
    def __init__(self, uid: str, state_dir: str, spans_path: str = None, mcap=None, side: str = None):
        self.uid = uid
        self.name = GRIPPERS[uid].name if uid in GRIPPERS else uid[:8]
        span = force.load_spans(spans_path, uid) if spans_path else None
        if span is None and uid in GRIPPERS:
            span = force.Span(uid, *GRIPPERS[uid].spans)
        self.span = span
        self.store = force.ZeroStore(state_dir)
        self.problem = None
        try:
            zero = self.store.load(uid)
        except Exception as e:                      # a foreign or broken zero is refused, not used
            zero, self.problem = None, f"saved zero refused: {e}"
        self.zero = force.ZeroCapture(uid, zero, span, on_zero=self.store.save)
        self.lock = threading.Lock()
        self.ring = collections.deque(maxlen=60)    # (t_ns, f0, f1, nulled), 0.5 s at 120 Hz
        self.hist = collections.deque(maxlen=HIST)
        self.last_force = None                     # (t_ns, f0, f1)
        self.last_t = None
        self.zero_rev = zero.revision if zero else None
        self.force_version = 1                     # bumped when the zero changes, as the Quest's forceVersion
        self.mcap, self.side = mcap, side
        self.auto = False                          # automatic zero on (the bridge turns it on for robot runs)
        self.touch_ns = None                       # the last touch, and the jaw opening then (where the jaws closed)
        self.closed = None
        self.auto_tried_ns = None
        self.auto_running = False
        self.auto_log = []                         # (t_ns, message) of each automatic zero's result

    def attach(self, gripper) -> "LoadCells":
        gripper.add_listener(self.on_record)
        return self

    # -------------------------------------------------------------- the driver's sensor stream (its reader thread)
    def on_record(self, r, recv_ns: int, mapped_ns: int) -> None:
        z = self.zero.zero
        f = force.newtons((r.load_l, r.load_r), r.nulled, z, self.span)
        with self.lock:
            rev = z.revision if z else None
            if rev != self.zero_rev:                # a new zero: a new force version, and no mixing with old forces
                self.zero_rev = rev
                self.force_version += 1
                self.ring.clear()
                self.hist.clear()
            # a gap since the last FORCE sample (a nulled stretch counts) or a clock jump clears the history
            if self.last_t is not None and (mapped_ns < self.last_t or
                                            (f[0] is not None and mapped_ns - self.last_t > GAP_NS)):
                self.ring.clear()
                self.hist.clear()
            if f[0] is not None or self.last_t is None or mapped_ns < self.last_t:
                self.last_t = mapped_ns
            if f[0] is not None:
                self.ring.append((mapped_ns, f[0], f[1]))
                self.hist.append((f[0], f[1]))
                self.last_force = (mapped_ns, f[0], f[1])
        el, er = r.enc_l, r.enc_r
        opening = None if el is None or er is None else (finger_l(el) + finger_r(er)) / 2
        self.zero.observe(force.ForceSample(mapped_ns, el, er, r.load_l, r.load_r, r.nulled, r.seq), opening)
        if self.auto and opening is not None:
            self._auto_zero(mapped_ns, opening, f)
        if self.mcap and self.side:
            from .record import sensors_message
            self.mcap.sensors(self.side, sensors_message(self.uid, r, f if f[0] is not None else None,
                                                         self.force_version if f[0] is not None else None), mapped_ns)

    # -------------------------------------------------------------- reads
    @property
    def calibrated(self) -> bool:
        return self.zero.zero is not None and self.span is not None

    def forces(self, now_ns: int = None, window_ns: int = None):
        """(force [2] f0 f1: the mean over the last 100 ms of mapped master time, or over `window_ns` (one policy step); force_hist [2, 12], oldest first;
        why: '' when there is a current force, else the reason). A force older than 50 ms (all nulled, or no data) is
        reported with a reason, never served as current. For about 100 ms after a gap, a clock jump or a re-zero the
        history is front-padded with zeros (fewer than 12 real samples); no policy reads force_hist yet."""
        now_ns = now_ns or time.monotonic_ns()
        window_ns = WINDOW_NS if window_ns is None else int(window_ns)
        with self.lock:
            win = [(a, b) for t, a, b in self.ring if now_ns - window_ns < t <= now_ns]
            hist = list(self.hist)
            last = self.last_force
        if not self.calibrated:
            return np.zeros(2, np.float32), np.zeros((2, HIST), np.float32), "no load-cell zero or no span"
        if last is None:
            return np.zeros(2, np.float32), np.zeros((2, HIST), np.float32), "no force reading yet"
        if now_ns - last[0] > FRESH_NS or not win:
            return (np.array(last[1:], np.float32), np.zeros((2, HIST), np.float32),
                    f"newest force {(now_ns - last[0]) / 1e6:.0f} ms old (nulled or no data)")
        f = np.array(np.mean(win, axis=0), np.float32)
        fh = np.zeros((2, HIST), np.float32)
        if hist:
            a = np.array(hist, np.float32).T
            fh[:, HIST - a.shape[1]:] = a
        return f, fh, ""

    def forces_at(self, t_ns: int):
        """The same three values as `forces`, at mapped master time `t_ns`, for `align: image` (docs/data.md § Image-time
        alignment): the force is linear between the samples before and after `t_ns`, with no mean, and force_hist is
        the last 12 samples at or before it. A gap over 25 ms around `t_ns`, or a `t_ns` more than 12.5 ms after the
        newest sample, gives a reason. Nothing is extrapolated."""
        from henry_policy.data.align import interp
        from .policy_io import ALIGN_GAP_NS, ALIGN_HOLD_NS
        with self.lock:
            ring = list(self.ring)
        if not self.calibrated:
            return np.zeros(2, np.float32), np.zeros((2, HIST), np.float32), "no load-cell zero or no span"
        if not ring:
            return np.zeros(2, np.float32), np.zeros((2, HIST), np.float32), "no force reading yet"
        ts = np.array([r[0] for r in ring], np.int64)
        x = np.array([r[1:3] for r in ring], np.float64)
        f, ok = interp(ts, x, np.array([t_ns], np.int64), ALIGN_GAP_NS, ALIGN_HOLD_NS)
        fh = np.zeros((2, HIST), np.float32)
        a = x[ts <= t_ns][-HIST:].T
        fh[:, HIST - a.shape[1]:] = a
        why = "" if ok[0] else (f"no force samples around the image time: it is {(ts[-1] - t_ns) / 1e6:.0f} ms before "
                                f"the newest and {(t_ns - ts[0]) / 1e6:.0f} ms after the oldest")
        return f[0].astype(np.float32), fh, why

    def _auto_zero(self, now_ns: int, opening: float, f) -> None:
        """The handoff's "zero often": after something touched the tips, once the jaws are open and still again
        (force.ZeroCapture.auto_zero: 8 deg wider than where they closed, 0.5 s still, a step of at most 1 N)."""
        m = self.grip_force(now_ns) if f[0] is not None else None   # median of 3: one-sample spikes are no touch
        if m is not None and max(m) >= TOUCH_N:
            self.touch_ns = now_ns
            self.closed = opening if self.closed is None else min(self.closed, opening)
        if self.auto_running and not self.zero.mode:
            self.auto_running = False
            self.auto_log.append((now_ns, self.zero.message))
            print(f"gripper {self.name}: {self.zero.message}", flush=True)
            if self.zero.message.startswith("Zeroed"):
                self.closed = None
        if self.auto_running or self.zero.mode or self.closed is None or self.zero.zero is None:
            return
        if now_ns - self.touch_ns < AUTO_AFTER_NS or opening < self.closed + force.ZeroCapture.AUTO_OPEN_DEG:
            return
        if self.auto_tried_ns is not None and now_ns - self.auto_tried_ns < AUTO_RETRY_NS:
            return
        self.auto_tried_ns = now_ns
        self.auto_running = self.zero.auto_zero(now_ns, self.closed)

    def grip_force(self, now_ns: int = None):
        """(f0, f1) for grip mode, each the median of the tip's last 3 samples (N), or None if there is no calibrated
        force or the newest is over 50 ms old. Example: tip L samples 1.0, 1.1, 5.0 and tip R 1.2, 1.3, 5.0 ->
        (1.1, 1.3)."""
        now_ns = now_ns or time.monotonic_ns()
        if not self.calibrated:
            return None
        with self.lock:
            last = list(self.ring)[-3:]
        if not last or now_ns - last[-1][0] > FRESH_NS:
            return None
        return float(np.median([a for _, a, _ in last])), float(np.median([b for _, _, b in last]))

    def zero_by_hand(self) -> None:
        self.zero.zero_by_hand(time.monotonic_ns())

    def status(self) -> dict:
        f, _, why = self.forces()
        return {"name": self.name, "has_zero": self.zero.zero is not None, "zero": self.zero.message,
                "force": None if why else [round(float(x), 3) for x in f], "why": why, "problem": self.problem,
                "force_version": self.force_version, "auto_zero": self.auto,
                "auto_zeros": [m for _, m in self.auto_log[-3:]]}
