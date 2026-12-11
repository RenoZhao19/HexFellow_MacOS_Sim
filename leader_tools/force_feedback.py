"""Leader force feedback: feel on the leader the outside torque NEXT estimates on the robot.

While both arms follow the leader, the NEXT estimator (the Compliance page's
monitor, hexfellow_deploy.next.hardware_runtime) runs on the measured robot joints.
Its torque on the robot from outside,

    external = -(measured motor torque - predicted free-motion torque - startup bias),

is shaped joint by joint into a torque on the leader, in the same model joint
coordinates and the same direction: if a table pushes the robot's elbow up, the
leader's elbow is pushed up too, so the operator feels the table.

    band   = deadband + speed_deadband * |robot joint speed|
    shaped = sign(external) * max(|external| - band, 0)      (low-passed, 8 Hz)
    leader = clip(gain * shaped, -max_nm, +max_nm)

The deadband hides the estimate's own error, which grows with joint speed (the
same rule as the Compliance page's joint admittance). The gain is leader Nm per
robot Nm; the leader is a 65 % copy whose servos give about 1 Nm (J1-J2) and
0.35 Nm (J3-J7), so useful gains are about 0.05-0.2.

Feedback acts only while following and fades in over half a second each time
following starts. Following itself waits until the estimator is ready (history
plus 2 s with both arms still, at the start of the session).

The estimator only observes, so it is always told the session is observing
('shadow'), whatever the session's state. Told 'follow', it stops for good at the
first gap in the 100 Hz robot feedback, as the compliance demo needs; here a gap
only costs 0.5 s without feedback while the history refills, with the startup
bias kept. A real estimator fault turns the feedback off and teleoperation
continues without it.

``subtract_bias=False`` passes the raw residual on instead of subtracting the
bias taken at the start (on two replayed recordings the difference was small).
"""
from dataclasses import asdict, dataclass, field
import math
import time

import numpy as np

SIDES = ('left', 'right')
PARTS = {'left': slice(0, 7), 'right': slice(7, 14)}
ESTIMATE_TTL_S = .075
READY_TIMEOUT_S = 30.
OFF_RAMP_S = .1
GAIN_LIMIT = .5


def _seven(values, name, low, high):
    values = tuple(float(v) for v in values)
    if len(values) != 7 or not all(math.isfinite(v) and low <= v <= high for v in values):
        raise ValueError(f'{name} needs seven values within [{low:g}, {high:g}]')
    return values


@dataclass(frozen=True)
class FeedbackSettings:
    gain: float = .1
    deadband_nm: tuple = (3., 3., 2., 2., .3, .3, .3)
    speed_deadband: tuple = (5., 5., 5., 5., 1.5, 1.5, 1.5)
    max_nm: tuple = (.6, .6, .25, .25, .15, .15, .15)
    filter_hz: float = 8.
    ramp_s: float = .5
    enabled: bool = True
    subtract_bias: bool = True

    def __post_init__(self):
        if not (math.isfinite(self.gain) and 0 <= self.gain <= GAIN_LIMIT):
            raise ValueError(f'The feedback gain must be within [0, {GAIN_LIMIT:g}]')
        for name, high in (('deadband_nm', 50.), ('speed_deadband', 100.), ('max_nm', 1.)):
            object.__setattr__(self, name, _seven(getattr(self, name), name, 0., high))
        if not (math.isfinite(self.filter_hz) and 0 < self.filter_hz <= 50):
            raise ValueError('filter_hz must be within (0, 50]')
        if not (math.isfinite(self.ramp_s) and 0 < self.ramp_s <= 5):
            raise ValueError('ramp_s must be within (0, 5]')
        if not isinstance(self.subtract_bias, bool) or not isinstance(self.enabled, bool):
            raise ValueError('enabled and subtract_bias must be true or false')


class FeedbackLaw:
    """Outside torque on the robot (14 model joints) -> torque on the leader, per joint."""

    def __init__(self, settings):
        self.settings = settings
        self.band = np.tile(settings.deadband_nm, 2)
        self.speed_band = np.tile(settings.speed_deadband, 2)
        self.cap = np.tile(settings.max_nm, 2)
        self.reset()

    def reset(self):
        self.filtered = np.zeros(14)
        self.level = 0.

    def step(self, external, qdot, active, gain, dt):
        dt = min(max(float(dt), 0.), .1)
        external = np.asarray(external, dtype=float)
        qdot = np.asarray(qdot, dtype=float)
        if external.shape != (14,) or qdot.shape != (14,) or not (np.isfinite(external).all() and np.isfinite(qdot).all()):
            self.reset()
            return dict(torque=np.zeros(14), band=self.band.copy(), shaped=np.zeros(14))
        band = self.band+self.speed_band*np.abs(qdot)
        shaped = np.sign(external)*np.maximum(np.abs(external)-band, 0.)
        self.filtered += -math.expm1(-2*math.pi*self.settings.filter_hz*dt)*(shaped-self.filtered)
        if active:
            self.level = min(1., self.level+dt/self.settings.ramp_s)
        else:
            self.level = max(0., self.level-dt/OFF_RAMP_S)
        torque = np.clip(self.level*gain*self.filtered, -self.cap, self.cap)
        return dict(torque=torque, band=band, shaped=shaped)


@dataclass
class Controls:
    """What the operator can change during a session; read by the control loop each tick."""
    enabled: bool = True
    gain: float = .1
    changed: list = field(default_factory=list)

    def set(self, enabled=None, gain=None):
        if gain is not None:
            gain = float(gain)
            if not (math.isfinite(gain) and 0 <= gain <= GAIN_LIMIT):
                raise ValueError(f'The feedback gain must be within [0, {GAIN_LIMIT:g}]')
            self.gain = gain
        if enabled is not None:
            self.enabled = bool(enabled)


class FeedbackSource:
    """The leader's targets for the POSITION session, plus torque back to the leader.

    ``leader`` is a LeaderSource started with feedback; ``estimator`` a
    PositionStreamSource in monitor mode. The session's hooks go to the estimator;
    ``latest()`` returns the leader sample and sends the leader its next torque.
    Everything here runs in the control loop, so it only copies and does arithmetic.
    """

    def __init__(self, leader, estimator, settings, controls=None, clock=time.monotonic):
        self.leader, self.estimator, self.settings, self.clock = leader, estimator, settings, clock
        self.controls = controls or Controls(enabled=settings.enabled, gain=settings.gain)
        self.law = FeedbackLaw(settings)
        self.state, self.started_at, self.last_tick = 'hold', None, None
        self.ready_once, self.off_reason = False, None
        self.gaps, self.refilling = 0, False
        self.view = dict(phase='starting', reason='Loading the model', enabled=self.controls.enabled,
                         gain=self.controls.gain, max_nm=list(settings.max_nm))

    @property
    def fault(self):
        return self.leader.fault

    def start(self):
        # The model loads first: it takes seconds, and the leader servos should not
        # sit in current mode meanwhile.
        self.estimator.start()
        self.leader.start()
        self.started_at = self.clock()
        return self

    def on_session_start(self, acquired, mapping):
        self.estimator.on_session_start(acquired, mapping)

    def on_frame(self, side, row):
        self.estimator.on_frame(side, row)

    def on_feedback(self, frames, *, now, reference, state):
        self.state = state
        # The estimator observes; see the module docstring for why it never hears 'follow'.
        self.estimator.on_feedback(frames, now=now, reference=reference, state='shadow')

    def latest(self):
        sample = self.leader.latest()
        now = self.clock()
        estimate = self.estimator.snapshot()
        ready = self._external(estimate, now)
        if not self.ready_once:
            if ready is not None:
                self.ready_once = True
            else:
                waited = now-(self.started_at if self.started_at is not None else now)
                if estimate.get('phase') == 'fault' or waited > READY_TIMEOUT_S:
                    why = estimate.get('reason') if estimate.get('phase') == 'fault' else (
                        f'not ready after {READY_TIMEOUT_S:g} s; keep both arms still at the start')
                    self.leader.command_torque(np.zeros(14), now)
                    return self.leader.sample_type(now, np.zeros(14), f'Force feedback estimator: {why}')
        elif ready is None and self.off_reason is None and estimate.get('phase') == 'fault':
            self.off_reason = estimate.get('reason') or 'estimator fault'
        self._send(estimate, ready, now)
        # Following waits for the estimator: it never starts without feedback.
        return sample if self.ready_once or (sample is not None and sample.fault) else None

    def _external(self, estimate, now):
        if not estimate.get('ready') or estimate.get('bias_nm') is None or estimate.get('phase') in ('fault', 'stale'):
            return None
        if not 0 <= now-estimate['time_s'] <= ESTIMATE_TTL_S:
            return None
        residual = np.concatenate([np.asarray(estimate[side]['residual'], dtype=float) for side in SIDES])
        if not self.settings.subtract_bias:
            return -residual
        return -(residual-np.asarray(estimate['bias_nm'], dtype=float))

    def _send(self, estimate, external, now):
        dt = 0. if self.last_tick is None else now-self.last_tick
        self.last_tick = now
        controls = self.controls
        live = external is not None and self.off_reason is None
        active = live and controls.enabled and self.state == 'follow'
        qdot = estimate.get('qdot') if live else None
        out = self.law.step(external if live else np.zeros(14), np.zeros(14) if qdot is None else qdot,
                            active, controls.gain, dt)
        self.leader.command_torque(out['torque'], now)
        # After a gap the estimator refills its history; the startup bias is kept.
        refilling = (self.ready_once and external is None and estimate.get('bias_nm') is not None
                     and estimate.get('phase') == 'warming')
        self.gaps += refilling and not self.refilling
        self.refilling = refilling
        if self.off_reason:
            phase, reason = 'off', f'Feedback stopped: {self.off_reason}. Teleop continues without it'
        elif refilling:
            phase, reason = 'refilling', (f'Gap in the robot feedback: the estimator refills its 0.5 s history '
                                          f'({self.gaps} gap{"s" if self.gaps > 1 else ""} so far)')
        elif not self.ready_once:
            phase, reason = 'warming', 'Keep both arms still and untouched: the estimator needs about 3 s'
        elif not live:
            phase, reason = 'waiting', estimate.get('reason') or 'Waiting for a fresh estimate'
        elif not controls.enabled:
            phase, reason = 'paused', 'Feedback switched off'
        elif self.state != 'follow':
            phase, reason = 'ready', 'Feedback acts while following'
        else:
            phase, reason = 'active', None
        self.view = dict(phase=phase, reason=reason, enabled=controls.enabled, gain=controls.gain,
                         max_nm=list(self.settings.max_nm), level=self.law.level, gaps=self.gaps,
                         subtract_bias=self.settings.subtract_bias,
                         external_nm=None if external is None else external,
                         band_nm=out['band'], leader_nm=out['torque'])

    def close(self):
        try:
            # The reader also sends zero once this goes stale, and on closing.
            self.leader.command_torque(np.zeros(14), self.clock())
            self.leader.close()
        finally:
            self.estimator.close()

    def metadata(self):
        return dict(settings=asdict(self.settings), estimator=getattr(self.estimator, 'metadata', {}))
