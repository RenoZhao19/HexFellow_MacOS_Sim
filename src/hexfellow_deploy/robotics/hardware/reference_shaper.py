"""Rate-limited joint references for streaming native POSITION control.

Pure numpy; opens no device. One shaper per arm turns an arbitrary live joint
target into a reference the arm can follow within the streaming limits.
"""

from dataclasses import dataclass

import numpy as np

# One tick moves the reference by at most this much time at full speed, so
# ordinary ticks (10.25 ms measured) reach it. At 1 rad/s that is 0.012 rad. The
# pinned SDK validator moves J1-J4 by at most 0.015 rad per 250 Hz send and slews
# a larger step itself; the wire gate then sees a target it did not authorize
# and brakes.
MAX_STEP_TIME_S = .012
MIN_STEP_CAP_RAD = .0045
# A session whose arm a hand may move can raise the step cap this far: 0.6 rad/s
# at 100 Hz, the measured speed at which the stream brakes anyway. Below the cap
# a leashed reference keeps up with the joint; above it the reference falls
# behind however large the tracking limit is.
MAX_STEP_CAP_RAD = .006
# A late tick advances the reference by at most this much time.
MAX_STEP_DT_S = .02


@dataclass(frozen=True)
class ShaperSettings:
    # The recorded POSITION replays reached 0.043 rad tracking error at
    # 0.34 rad/s, against a 0.050 rad fault limit. Start below that speed.
    max_speed_rad_s: float = .30
    max_accel_rad_s2: float = .5
    # Least deceleration for HOLD and for ending a session; max_accel if that is higher.
    stop_accel_rad_s2: float = 2.
    # The reference never leads or trails the measured joint by more than this.
    leash_rad: float = .040
    # Least value of the step cap, rad per tick.
    step_cap_rad: float = MIN_STEP_CAP_RAD

    @property
    def max_step_rad(self):
        return max(self.step_cap_rad, self.max_speed_rad_s*MAX_STEP_TIME_S)

    def validate(self):
        checks = (('max_speed_rad_s', .01, 1.), ('max_accel_rad_s2', .05, 4.),
                  ('stop_accel_rad_s2', .5, 5.), ('leash_rad', .010, .045),
                  ('step_cap_rad', MIN_STEP_CAP_RAD, MAX_STEP_CAP_RAD))
        for name, low, high in checks:
            value = getattr(self, name)
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} must be within [{low:g}, {high:g}], not {value!r}')


class ReferenceShaper:
    """Seven-joint reference that starts at rest on the measured posture."""

    def __init__(self, start, low, high, settings=ShaperSettings(), follow=None):
        settings.validate()
        self.settings = settings
        self.q = np.array(start, dtype=float)
        self.low, self.high = np.array(low, dtype=float), np.array(high, dtype=float)
        self.follow = np.ones(7, dtype=bool) if follow is None else np.array(follow, dtype=bool)
        if not (self.q.shape == self.low.shape == self.high.shape == self.follow.shape == (7,)):
            raise ValueError('The shaper needs seven joints')
        if not np.isfinite(self.q).all() or np.any(self.q < self.low) or np.any(self.q > self.high):
            raise ValueError('The starting posture is outside the reference bounds')
        self.v = np.zeros(7)
        self.limited = np.zeros(7, dtype=bool)
        self.leashed = np.zeros(7, dtype=bool)

    @property
    def stopped(self):
        return not self.v.any()

    def step(self, target, measured, dt):
        """Advance one control tick; ``target=None`` decelerates to a stop.

        Returns the new reference. ``limited`` marks joints whose target lay
        outside the bounds, ``leashed`` joints held back by the measured arm.
        """
        settings = self.settings
        measured = np.asarray(measured, dtype=float)
        if measured.shape != (7,) or not np.isfinite(measured).all() or not np.isfinite(dt) or dt <= 0:
            raise ValueError('The shaper needs seven finite measured joints and a positive time step')
        dt = min(dt, MAX_STEP_DT_S)
        wanted = np.zeros(7)
        gain = np.full(7, max(settings.stop_accel_rad_s2, settings.max_accel_rad_s2)*dt)
        self.limited[:] = False
        if target is not None:
            target = np.asarray(target, dtype=float)
            if target.shape != (7,) or not np.isfinite(target).all():
                raise ValueError('The shaper needs seven finite target joints')
            goal = np.clip(target, self.low, self.high)
            self.limited = (goal != target) & self.follow
            error = np.where(self.follow, goal-self.q, 0.)
            # Fastest speed that, after this step, can still stop on the goal.
            accel = settings.max_accel_rad_s2
            speed = accel*(np.sqrt(dt*dt+2*abs(error)/accel)-dt)
            wanted = np.sign(error)*np.minimum(speed, settings.max_speed_rad_s)
            # Speed builds at the motion limit and may drop at the stop limit, which
            # is never below what the stopping distance above assumes.
            gain = np.where(abs(wanted) > abs(self.v), accel*dt, gain)
        velocity = np.clip(wanted, self.v-gain, self.v+gain)
        free = self.q+velocity*dt
        q = np.clip(free, measured-settings.leash_rad, measured+settings.leash_rad)
        self.leashed = q != free
        # Bounds outrank the leash; the step cap outranks both and keeps q inside the bounds.
        q = np.clip(q, self.low, self.high)
        q = np.clip(q, self.q-settings.max_step_rad, self.q+settings.max_step_rad)
        self.v = (q-self.q)/dt
        self.q = q
        return q.copy()
