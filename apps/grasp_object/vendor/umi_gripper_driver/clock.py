"""Master time on the host's monotonic clock (plan section 5.8). A port of the Quest's ClockMap.kt and
GripperClock.kt at 119ce0d. One per board."""
import collections
import threading

from .frames import UNKNOWN_TICKS


def ticks_to_ns(ticks: int) -> int:
    """170 MHz ticks to ns in integer arithmetic (GripperClock.masterNs)."""
    return ticks // 17 * 100 + ticks % 17 * 100 // 17


def _round(x: float) -> int:
    import math
    return math.floor(x + 0.5)                     # Math.round(double)


class ClockMap:
    """A device clock on the host clock from when its readings arrive (late by a varying amount, never early).

    Each BUCKET_NS of device time keeps its quickest reading. A line through up to BUCKETS finished buckets fits the
    rate difference, then is lowered onto the points. Until MIN_BUCKETS have finished it is the quickest reading so
    far with no slope. Device time going backwards, or the map landing over RESET_NS from a delivery, starts it over.
    Each mapped time is never after its delivery and never before the previous one.
    """
    BUCKET_NS = 1_000_000_000
    BUCKETS = 30
    MIN_BUCKETS = 3
    RESET_NS = 500_000_000

    def __init__(self):
        self.lock = threading.Lock()
        self.quickest = collections.deque()
        self.last_device = None
        self.last_nanos = None
        self.origin = 0
        self.offset = 0.0
        self.slope = 0.0
        self.resets = 0

    def at(self, device: int, received: int) -> int:
        with self.lock:
            if (self.last_device is not None and device < self.last_device) or \
                    (self.quickest and abs(self._map(device) - received) > ClockMap.RESET_NS):
                self._reset()
            self.last_device = device
            d = received - device
            bucket = device // ClockMap.BUCKET_NS
            last = self.quickest[-1] if self.quickest else None
            if last is None or last[0] // ClockMap.BUCKET_NS != bucket:
                if len(self.quickest) > ClockMap.BUCKETS:
                    self.quickest.popleft()
                self.quickest.append((device, d))
                self._fit()
            elif d < last[1]:
                self.quickest[-1] = (device, d)
                if len(self.quickest) <= ClockMap.MIN_BUCKETS:
                    self._fit()
            t = min(self._map(device), received)
            if self.last_nanos is not None:
                t = max(t, self.last_nanos + 1)
            self.last_nanos = t
            return t

    def _map(self, device: int) -> int:
        return device + _round(self.offset + self.slope * (device - self.origin))

    def _fit(self):
        self.origin = self.quickest[0][0]
        done = list(self.quickest)[:-1]
        if len(done) < ClockMap.MIN_BUCKETS:
            self.offset = float(min(x[1] for x in self.quickest))
            self.slope = 0.0
            return
        n = float(len(done))
        mx = sum(float(x[0] - self.origin) for x in done) / n
        my = sum(float(x[1]) for x in done) / n
        sxx = sum((x[0] - self.origin - mx) ** 2 for x in done)
        self.slope = sum((x[0] - self.origin - mx) * (x[1] - my) for x in done) / sxx
        self.offset = my - self.slope * mx
        self.offset += min(x[1] - (self.offset + self.slope * (x[0] - self.origin)) for x in done)

    def _reset(self):
        self.quickest.clear()
        self.last_nanos = None
        self.offset = 0.0
        self.slope = 0.0
        self.resets += 1


class GripperClock:
    """Master ticks to host monotonic ns. Unknown master time maps to when the record came."""

    def __init__(self):
        self.map = ClockMap()

    def at(self, ticks: int, received_ns: int) -> int:
        if ticks == UNKNOWN_TICKS:
            return received_ns
        return self.map.at(ticks_to_ns(ticks), received_ns)
