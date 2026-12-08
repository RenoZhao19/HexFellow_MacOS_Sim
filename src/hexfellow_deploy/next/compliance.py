"""Measured-state admittance for one seven-joint arm.

This module changes references, not motor torques. The existing constrained IK
and MIT servo must still admit and track those references. It has no simulator,
contact-force, controller-gain, or hardware dependencies.

The input is external torque *on the robot*. Under NEXT's existing reaction
convention this is ``-(tau_motor - tau_predicted_free)``, optionally corrected
by an explicitly measured stationary bias outside this class.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math

import numpy as np


@dataclass(frozen=True)
class ComplianceConfig:
    """Virtual dynamics and reference bounds; SI units throughout.

    Position mass/stiffness are kg and N/m; rotation mass/stiffness are kg m²
    and Nm/rad. ``null_mass`` and ``null_damping`` act on joint coordinates.
    Bounds limit this reference generator, not physical contact forces.
    """

    dt: float = .01
    mass_position: float = 1.5
    stiffness_position: float = 100.
    mass_rotation: float = .12
    stiffness_rotation: float = 8.
    damping_ratio: float = 1.
    max_translation: float = .10
    max_rotation: float = .25
    max_linear_speed: float = .20
    max_angular_speed: float = .60
    max_force: float = 15.
    max_moment: float = 2.
    null_mass: float = .25
    null_damping: float = 1.2
    max_null_speed: float = .25
    max_null_excursion: float = .60
    filter_hz: float = 6.
    force_deadband: float = .30
    moment_deadband: float = .03
    null_deadband: float = .08
    angular_length_scale: float = .25
    wrench_regularization: float = .015
    rank_rtol: float = 1e-6

    def __post_init__(self):
        nonnegative = {"force_deadband", "moment_deadband", "null_deadband",
                       "wrench_regularization"}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
                raise ValueError(f"{field.name} must be a finite scalar")
            if not math.isfinite(float(value)) or value < 0 or (value == 0 and field.name not in nonnegative):
                raise ValueError(f"{field.name} must be finite and {'nonnegative' if field.name in nonnegative else 'positive'}")
        if self.dt > .05 or not 0 < self.rank_rtol < 1:
            raise ValueError("Use a timestep <= 0.05 s and rank_rtol in (0, 1)")
        if self.force_deadband >= self.max_force or self.moment_deadband >= self.max_moment:
            raise ValueError("Wrench deadbands must be smaller than the corresponding bounds")
        derived = (math.sqrt(self.mass_position) * math.sqrt(self.stiffness_position),
                   math.sqrt(self.mass_rotation) * math.sqrt(self.stiffness_rotation))
        if any(not math.isfinite(2 * self.damping_ratio * x) for x in derived):
            raise ValueError("Virtual dynamics coefficients overflow")


def _array(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return array.copy()


def _clip_norm(vector, bound):
    magnitude = float(np.linalg.norm(vector))
    if magnitude > bound:
        return vector * (bound / magnitude), True
    return vector.copy(), False


def _deadband(vector, width):
    """Continuous radial deadband; preserves direction outside the quiet zone."""
    magnitude = float(np.linalg.norm(vector))
    return vector * max(0., 1. - width / magnitude) if magnitude > 0 else vector.copy()


class TorqueFeedbackGate:
    """Reject small estimated disturbances using per-arm Schmitt hysteresis.

    Only the norm used for the decision is low-pass filtered. When open, the
    returned torque is the unscaled input; when closed it is zero. Inputs are
    estimated joint torques on the robot after any frozen stationary bias
    subtraction. No known force, contact flag, or simulation schedule is read.

    The defaults are experiment settings, not a calibrated contact detector.
    They suppress sensitivity to weak contacts as well as estimator errors.
    An already-open gate stays open between release and activation thresholds;
    therefore a persistent estimator bias above the release threshold can keep
    it open even when that bias alone would not activate a closed gate.
    """

    def __init__(self, dt=.01, activation_nm=.55, release_nm=.35, filter_hz=6.):
        values = dict(dt=dt, activation_nm=activation_nm,
                      release_nm=release_nm, filter_hz=filter_hz)
        for name, value in values.items():
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.number))
                    or not math.isfinite(float(value)) or value <= 0):
                raise ValueError(f"{name} must be a finite positive scalar")
        if dt > .05 or activation_nm <= release_nm:
            raise ValueError("Use dt <= 0.05 s and activation_nm > release_nm > 0")
        self.dt = float(dt)
        self.activation_nm = float(activation_nm)
        self.release_nm = float(release_nm)
        self.filter_hz = float(filter_hz)
        self._alpha = -math.expm1(-2 * math.pi * self.filter_hz * self.dt)
        self.reset()

    def reset(self):
        self.active = False
        self.filtered_norm_nm = 0.

    def step(self, torque):
        torque = _array(torque, (7,), "torque")
        norm = float(np.linalg.norm(torque))
        if not math.isfinite(norm):
            raise ValueError("Torque norm overflow")
        self.filtered_norm_nm += self._alpha * (norm - self.filtered_norm_nm)
        if self.active:
            if self.filtered_norm_nm <= self.release_nm:
                self.active = False
        elif self.filtered_norm_nm >= self.activation_nm:
            self.active = True
        return dict(torque=torque.copy() if self.active else np.zeros(7),
                    active=self.active, filtered_norm_nm=float(self.filtered_norm_nm))


class ArmAdmittance:
    """Cartesian spring/damper plus a damped, non-restoring nullspace channel.

    ``jacobian`` is 6 x 7, expressed in a fixed robot-base orientation, ordered
    linear then angular. Every update uses only this arm's measurements.

    The torque row-space component is represented by an *equivalent TCP wrench*.
    It is an actual TCP-wrench estimate only when the contact assumptions allow
    it; elbow/multiple contacts do not have uniquely identifiable locations.
    The remaining nullspace torque changes the preferred arm posture, with no
    spring pulling it back to the startup posture. The downstream IK projects
    that posture preference while continuing to enforce the Cartesian task.

    The Cartesian state follows M delta_ddot + D delta_dot + K delta = wrench.
    Positive D is computed as 2*zeta*sqrt(M*K). Backward Euler is used so changing
    positive virtual parameters does not destabilize this integrator alone.
    This is not a stability guarantee for the complete delayed robot loop.
    """

    def __init__(self, config, q_initial, q_lower, q_upper):
        if not isinstance(config, ComplianceConfig):
            raise TypeError("config must be a ComplianceConfig")
        self.config = config
        self.initial = _array(q_initial, (7,), "q_initial")
        lower = _array(q_lower, (7,), "q_lower")
        upper = _array(q_upper, (7,), "q_upper")
        if np.any(lower >= upper) or np.any(self.initial < lower) or np.any(self.initial > upper):
            raise ValueError("Initial posture must lie within ordered joint limits")
        self.lower = np.maximum(lower, self.initial - config.max_null_excursion)
        self.upper = np.minimum(upper, self.initial + config.max_null_excursion)
        self.posture = self.initial.copy()
        self.mass = np.r_[np.full(3, config.mass_position), np.full(3, config.mass_rotation)]
        self.stiffness = np.r_[np.full(3, config.stiffness_position), np.full(3, config.stiffness_rotation)]
        self.damping = 2 * config.damping_ratio * np.sqrt(self.mass) * np.sqrt(self.stiffness)
        self._scale = np.r_[np.ones(3), np.full(3, config.angular_length_scale)]
        self.reset_motion()

    def reset_motion(self, retain_posture=True):
        """Clear virtual motion/filter history; call only at a controlled reset.

        The runner must hold or brake the real reference before resetting a
        displaced admittance; this method itself does not command a robot stop.
        """
        if not isinstance(retain_posture, bool):
            raise ValueError("retain_posture must be boolean")
        if not retain_posture:
            self.posture = self.initial.copy()
        self.offset = np.zeros(6)
        self.velocity = np.zeros(6)
        self.null_velocity = np.zeros(7)
        self._filtered_wrench = np.zeros(6)
        self._filtered_null_torque = np.zeros(7)

    def step(self, torque_on_robot, jacobian):
        """Advance one fixed sample; outputs are copies, safe for logging.

        Scaling angular Jacobian rows by length L gives J_s = diag(I,L I) J.
        Solve J_s.T g ~= torque by damped SVD, then F = diag(I,L I).T g.
        Thus translation and rotation enter the solve in comparable length units
        without mixing N and Nm. ``wrench_regularization`` has the scaled
        Jacobian's length units. Nullspace uses the exact retained SVD row space,
        not the damped inverse, so regularization does not create task leakage.
        """
        config = self.config
        torque = _array(torque_on_robot, (7,), "torque_on_robot")
        jacobian = _array(jacobian, (6, 7), "jacobian")
        scaled = self._scale[:, None] * jacobian
        if not np.isfinite(scaled).all():
            raise ValueError("Scaled Jacobian overflow")
        u, singular, vt = np.linalg.svd(scaled, full_matrices=True)
        threshold = config.rank_rtol * singular[0] if singular[0] > 0 else 0.
        rank = int(np.count_nonzero(singular > threshold))
        gains = np.zeros_like(singular)
        # Discard numerically unobservable task directions even when damping=0.
        active = singular > threshold
        gains[active] = singular[active] / (singular[active] ** 2 + config.wrench_regularization ** 2)
        raw_wrench = self._scale * (u @ (gains * (vt[:6] @ torque)))
        null_basis = vt[rank:].T
        projector = null_basis @ null_basis.T
        raw_null_torque = projector @ torque
        if not np.isfinite(raw_wrench).all() or not np.isfinite(raw_null_torque).all():
            raise ValueError("Torque projection overflow")

        bounded_force, force_limited = _clip_norm(raw_wrench[:3], config.max_force)
        bounded_moment, moment_limited = _clip_norm(raw_wrench[3:], config.max_moment)
        alpha = -math.expm1(-2 * math.pi * config.filter_hz * config.dt)
        self._filtered_wrench += alpha * (np.r_[bounded_force, bounded_moment] - self._filtered_wrench)
        self._filtered_null_torque += alpha * (raw_null_torque - self._filtered_null_torque)
        wrench = np.r_[_deadband(self._filtered_wrench[:3], config.force_deadband),
                       _deadband(self._filtered_wrench[3:], config.moment_deadband)]
        null_torque = _deadband(projector @ self._filtered_null_torque, config.null_deadband)

        dt = config.dt
        self.velocity = ((self.velocity + dt * (wrench - self.stiffness * self.offset) / self.mass)
                         / (1 + dt * self.damping / self.mass + dt * dt * self.stiffness / self.mass))
        limited = force_limited or moment_limited
        for region, speed, displacement in ((slice(0, 3), config.max_linear_speed, config.max_translation),
                                            (slice(3, 6), config.max_angular_speed, config.max_rotation)):
            self.velocity[region], clipped = _clip_norm(self.velocity[region], speed)
            limited |= clipped
            candidate = self.offset[region] + dt * self.velocity[region]
            self.offset[region], clipped = _clip_norm(candidate, displacement)
            limited |= clipped
            if clipped:
                outward = self.offset[region] / displacement
                self.velocity[region] -= max(0., float(self.velocity[region] @ outward)) * outward

        decay = math.exp(-config.null_damping * dt / config.null_mass)
        null_velocity = decay * (projector @ self.null_velocity) + (1 - decay) * null_torque / config.null_damping
        self.null_velocity, clipped = _clip_norm(null_velocity, config.max_null_speed)
        limited |= clipped
        candidate = self.posture + dt * self.null_velocity
        bounded = np.clip(candidate, self.lower, self.upper)
        hit = candidate != bounded
        if np.any(hit):
            limited = True
            # Stop the whole null direction when any of its joints reaches a
            # bound: componentwise clipping a null velocity would leave ker(J).
            fractions = np.ones(7)
            moving = np.abs(self.null_velocity) > 1e-15
            fractions[moving] = (bounded[moving] - self.posture[moving]) / (dt * self.null_velocity[moving])
            self.posture += dt * float(np.clip(np.min(fractions), 0., 1.)) * self.null_velocity
            self.posture = np.clip(self.posture, self.lower, self.upper)
            self.null_velocity[:] = 0.
        else:
            self.posture = bounded
        if not all(np.isfinite(value).all() for value in (self.offset, self.velocity, self.posture, self.null_velocity)):
            raise ValueError("Admittance state overflow")
        return dict(offset=self.offset.copy(), velocity=self.velocity.copy(),
                    posture=self.posture.copy(), null_velocity=self.null_velocity.copy(),
                    wrench=wrench.copy(), null_torque=null_torque.copy(),
                    raw_wrench=raw_wrench.copy(), raw_null_torque=raw_null_torque.copy(),
                    limited=bool(limited), rank=rank, smallest_singular_value=float(singular[-1]))
