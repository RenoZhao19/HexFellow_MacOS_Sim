"""Speed and acceleration of the 14 followed joints against the session limits.

The limits bound the reference. The measured joint can exceed them, and only the
measured speed has a limit that brakes. Measured acceleration is not reported by
the arm: it is the derivative of the measured speed after a 50 ms low-pass.
"""
import math
import threading

import numpy as np

NEAR = .8
TAU_S = .05
GAP_S = .2


def level(ratio):
    return None if not np.isfinite(ratio) else 'over' if ratio >= 1. else 'near' if ratio >= NEAR else 'ok'


def numbers(values):
    return [round(float(value), 4) if np.isfinite(value) else None for value in values]


def larger(kept, new):
    """Element-wise value of larger magnitude; NaN only where both are NaN."""
    return np.where(np.isnan(kept) | (abs(new) > abs(kept)), new, kept)


class JointMotion:
    """``update`` runs in the control loop; ``take`` drains the peaks since the last call."""

    def __init__(self):
        self.lock = threading.Lock()
        self.limits = None
        self.time_s = None
        self.smooth = None
        self.session = dict(speed=np.full(14, np.nan), accel=np.full(14, np.nan))
        self._reset()

    def _reset(self):
        self.speed, self.accel, self.reference_speed, self.reference_accel, self.speed_ratio, \
            self.accel_ratio, self.brake_ratio = np.full((7, 14), np.nan)

    def update(self, time_s, speed, reference_speed, limits):
        rows = np.array((speed, reference_speed), dtype=float)
        previous, self.time_s = self.time_s, time_s
        dt = None if previous is None else time_s-previous
        if dt is None or not 0 < dt <= GAP_S:
            self.smooth, accel = rows, np.full_like(rows, np.nan)
        else:
            step = (1.-math.exp(-dt/TAU_S))*(rows-self.smooth)
            accel = step/dt
            self.smooth = self.smooth+step
        # Slowing down may use the stop limit; speeding up may not.
        bound = np.where(accel*self.smooth < 0, max(limits['accel'], limits['stop_accel']), limits['accel'])
        speed_ratio = np.fmax(*abs(rows))/limits['speed']
        accel_ratio = np.fmax(*(abs(accel)/bound))
        with self.lock:
            self.limits = limits
            self.speed = larger(self.speed, rows[0])
            self.reference_speed = larger(self.reference_speed, rows[1])
            self.accel = larger(self.accel, accel[0])
            self.reference_accel = larger(self.reference_accel, accel[1])
            self.speed_ratio = np.fmax(self.speed_ratio, speed_ratio)
            self.accel_ratio = np.fmax(self.accel_ratio, accel_ratio)
            self.brake_ratio = np.fmax(self.brake_ratio, abs(rows[0])/limits['brake_speed'])
            self.session['speed'] = np.fmax(self.session['speed'], abs(rows[0]))
            self.session['accel'] = np.fmax(self.session['accel'], abs(accel[0]))

    def take(self):
        with self.lock:
            if self.limits is None:
                return None
            result = dict(
                limits=self.limits, speed=numbers(self.speed), accel=numbers(self.accel),
                reference_speed=numbers(self.reference_speed), reference_accel=numbers(self.reference_accel),
                speed_level=[level(x) for x in self.speed_ratio], accel_level=[level(x) for x in self.accel_ratio],
                brake_near=[bool(x >= .9) for x in self.brake_ratio],
                peak_speed=numbers(self.session['speed']), peak_accel=numbers(self.session['accel']))
            self._reset()
        return result
