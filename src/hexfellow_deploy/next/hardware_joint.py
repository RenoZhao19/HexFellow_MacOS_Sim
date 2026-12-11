"""Joint-space admittance references for the native POSITION pipeline.

Every joint of a yielding arm has its own virtual spring, damper and mass about
the posture measured at arming:

    m * offset_ddot + d * offset_dot + k * offset = torque beyond the deadband

The input is the estimated external torque on the robot, joint by joint, and the
output is a joint position reference. There is no kinematics, no solver and no
model of the servo, so a hand that moves the arm cannot make this step fail.
Speed, acceleration, the leash to the measured arm, the position bounds, braking
and release stay with the POSITION session that sends the reference.

Only encoder q/qdot and the estimated torque enter. This is not torque control
and not collision protection; the standalone hardware remains uncommissioned.
"""
from __future__ import annotations

import math

import numpy as np

from hexfellow_deploy.robot.joints import SIDES


_ARM14 = {"left": slice(0, 7), "right": slice(7, 14)}
ARMS = (*SIDES, "both")
# Joints 1 to 7 of an arm. A firm push in the sessions of 2026-12-08 put 13-19 Nm
# on joints 1 and 2, 8-11 Nm on joints 3 and 4 and about 1 Nm on joint 5; with
# these springs that is about a third of a radian beyond the deadband.
STIFFNESS_NM_RAD = (30., 30., 20., 20., 3., 3., 3.)
# The estimate of an untouched arm at rest reached 3.8 / 2.4 / 1.3 / 1.3 Nm on
# joints 1 to 4 and 0.17 Nm on the wrist in those sessions (static friction leaves
# a different holding torque after every motion), and more for moments while the
# arm returned. Travel is proportional beyond the deadband, so an estimate just
# above it moves the joint a little instead of switching feedback on.
DEADBAND_NM = (3., 3., 1.5, 1.5, .3, .3, .3)
# The deadband widens with the joint's measured speed. While an untouched arm
# returned in those sessions the estimate followed its speed: up to +11 Nm per
# rad/s on joints 1 to 3 with a hardware-trained model (along the motion) and
# -8 with the simulation-trained one (against it), about 1 on the wrist. An error
# along the motion drives the joint further; in a closed-loop simulation +10 Nm
# per rad/s kept the arm swinging between its travel limits. An error smaller
# than this slope is removed whatever its sign. It also adds to the damping felt.
SPEED_DEADBAND_NM_S_RAD = (15., 15., 15., 10., 1.5, 1.5, 1.5)
MAX_EXCURSION_RAD = .6
# Three leader sessions followed the arms at 0.30 rad/s and one each at 0.45 and
# 0.5 rad/s (docs/LEADER_HARDWARE_TELEOP.md). The session's own limit is a ninth higher.
MAX_REFERENCE_SPEED_RAD_S = .40
# The reference never leaves the measured joint by more than this. What is sent
# stays within the transport's 0.04 rad leash anyway; this keeps the virtual
# spring where the arm is when a hand is stronger than the servo, so the return
# after the release starts from the arm and not from the goal.
LEAD_RAD = .08
BOUND_MARGIN_RAD = .01
MAX_SAMPLE_GAP_S = .05
# A held reference further than this from the measured arm is not taken as the
# goal. It is the POSITION session's own tracking limit.
GOAL_GAP_RAD = .05
# The damper is this many times stronger on a joint whose estimate is a whole
# deadband beyond its deadband, and unchanged on an untouched joint. A hand that
# holds the arm in place is a spring, not a constant torque: as the reference
# yields the torque falls, the reference comes back, and with the loop's delay
# (filter, session acceleration limit, servo) the arm shook at 1.2 to 1.5 Hz, the
# reference by 0.04 to 0.06 rad at its speed limit (2026-12-09, held pushes of 3 to
# 8 s). In a closed-loop simulation that reproduced it, a factor of 2 removed it
# and 3 still did with 60 ms more delay; 4 is used. The return of a released arm
# keeps the weaker damper.
CONTACT_DAMPING = 4.
# That damper is taken from the default springs when softer ones are chosen. A
# spring's own damper falls with it, and with 5 Nm/rad on joints 1 to 4 a held push
# again had the arm yield and come back at the 0.3 rad/s speed limit, 0.05 to 0.1 rad
# every 0.5 to 0.8 s (2026-12-11, runs/next_hw_reach_home_04 and the panel session of
# 07:03). The simulation above reproduces it, 0.06 to 0.09 rad for hands of 20 to
# 600 Nm/rad, and is steady with the default springs' damper for hands up to 200.
# For a stiffer hand the torque dips below the deadband for a moment and the weak
# damper of a released joint throws the arm back; the contact damper therefore
# stays for this long after the torque has left the deadband. 0.1 s was enough in
# the simulation. A released arm starts its return that much later.
CONTACT_MEMORY_S = .15


def _vector(value, size, name, *, positive=False):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all() or (positive and np.any(result <= 0)):
        raise ValueError(f"{name} must contain {size} finite{' positive' if positive else ''} values")
    return result.copy()


def _scalar(value, name, low, high):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError(f"{name} must be within [{low:g}, {high:g}]")
    return float(value)


class JointAdmittance:
    """Yield the selected arm (or both) joint by joint about the armed posture.

    ``torque_on_robot14`` has the physical on-robot sign: the NEGATIVE of
    motor-minus-free-torque, after the runner's frozen bias. ``enabled=False``
    zeroes the disturbance and lets the springs return; it is not a stop.
    ``goal`` may be replaced between steps: a planned reach moves it along its path.
    A nonfinite input or a sample gap above 50 ms latches this instance.
    """

    def __init__(self, selected_arm="right", *, stiffness=STIFFNESS_NM_RAD, deadband=DEADBAND_NM,
                 speed_deadband=SPEED_DEADBAND_NM_S_RAD, max_excursion=.35, reference_speed=.30,
                 natural_frequency=8., damping_ratio=1., filter_hz=6., contact_damping=CONTACT_DAMPING):
        if selected_arm not in ARMS:
            raise ValueError("selected_arm must be left, right or both")
        self.selected_arm = selected_arm
        self.stiffness = _vector(stiffness, 7, "stiffness", positive=True)
        self.deadband = _vector(deadband, 7, "deadband")
        self.speed_deadband = _vector(speed_deadband, 7, "speed_deadband")
        if np.any(self.deadband < 0) or np.any(self.speed_deadband < 0):
            raise ValueError("deadband and speed_deadband must be nonnegative")
        self.max_excursion = _scalar(max_excursion, "max_excursion", .02, MAX_EXCURSION_RAD)
        self.reference_speed = _scalar(reference_speed, "reference_speed", .05, MAX_REFERENCE_SPEED_RAD_S)
        frequency = _scalar(natural_frequency, "natural_frequency", 1., 20.)
        ratio = _scalar(damping_ratio, "damping_ratio", .5, 3.)
        self.filter_hz = _scalar(filter_hz, "filter_hz", 1., 30.)
        self.contact_damping = _scalar(contact_damping, "contact_damping", 1., 30.)
        self.active = np.zeros(14, dtype=bool)
        for side in SIDES:
            self.active[_ARM14[side]] = selected_arm in (side, "both")
        self._k = np.tile(self.stiffness, 2)
        self._m = self._k / frequency**2
        self._d = 2 * ratio * self._k / frequency
        self._contact_d = self.contact_damping * 2 * ratio * np.maximum(
            self._k, np.tile(STIFFNESS_NM_RAD, 2)) / frequency
        self._band = np.tile(self.deadband, 2)
        self._speed_band = np.tile(self.speed_deadband, 2)
        self._low = self._high = None
        self.metadata = dict(
            implementation="hexfellow_deploy.next.hardware_joint.JointAdmittance",
            selected_arm=selected_arm, stiffness_nm_rad=self.stiffness.tolist(),
            deadband_nm=self.deadband.tolist(), speed_deadband_nm_s_rad=self.speed_deadband.tolist(),
            max_excursion_rad=self.max_excursion,
            max_joint_reference_speed_rad_s=self.reference_speed,
            natural_frequency_rad_s=frequency, damping_ratio=ratio, filter_hz=self.filter_hz,
            contact_damping=self.contact_damping,
            lead_rad=LEAD_RAD, actuation="SDK POSITION; no MIT torque/feedforward dispatched",
            qualification="uncommissioned",
            limitations=["No kinematics: no hand-space stiffness, no collision check",
                         "Speed, acceleration, leash, bounds and braking are the POSITION session's"])
        self._started = False
        self._fault = None
        self.last_failure = None

    def set_bounds(self, low14, high14):
        """Reviewed position bounds, model coordinates; the reference stays inside them."""
        low, high = _vector(low14, 14, "low14"), _vector(high14, 14, "high14")
        if np.any(low + 2 * BOUND_MARGIN_RAD >= high):
            raise ValueError("Position bounds leave no room for a reference")
        self._low, self._high = low + BOUND_MARGIN_RAD, high - BOUND_MARGIN_RAD

    def start(self, q14, qdot14, time_s, *, reacquire=False, reference14=None):
        """Take the goal; never command a home pose.

        The goal is ``reference14``, the POSITION reference the arm is being held
        at, when given, and the measured posture otherwise. A POSITION servo rests
        short of its reference by the gravity torque over its stiffness: 0.009 to
        0.018 rad on joints 1 and 2 on 2026-12-09. With the measured posture as the
        goal the arm settled that far from it after every push.
        """
        if not isinstance(reacquire, bool):
            raise ValueError("reacquire must be boolean")
        if (self._started and not reacquire) or self._fault is not None:
            raise RuntimeError("Explicit stationary reacquisition or a new fault-free controller is required")
        q14, qdot14 = _vector(q14, 14, "q14"), _vector(qdot14, 14, "qdot14")
        if not math.isfinite(time_s):
            raise ValueError("time_s must be finite")
        if np.any(np.abs(qdot14) > .01):
            raise ValueError("Reference capture requires stationary arm feedback")
        if self._started and time_s <= self._last_time:
            raise ValueError("Reacquisition requires a newer real arm sample epoch")
        goal = q14 if reference14 is None else _vector(reference14, 14, "reference14")
        if np.any(np.abs(goal - q14) > GOAL_GAP_RAD):
            raise ValueError(f"The held reference is more than {GOAL_GAP_RAD:.2f} rad from the measured arm")
        self.goal = goal.copy()
        self.offset, self.velocity, self._filtered = np.zeros(14), np.zeros(14), np.zeros(14)
        self._speed, self._contact = np.zeros(14), np.zeros(14)
        self._last_time = float(time_s)
        self._started = True
        return self.goal.copy()

    def step(self, q14, qdot14, torque_on_robot14, time_s, enabled=True, *, control_time_s=None):
        """Return ``(q_target14, status)``; what is sent is still shaped by the session."""
        if not self._started:
            raise RuntimeError("Call start() with stationary measured feedback first")
        if self._fault is not None:
            raise RuntimeError(f"Joint admittance fault is latched: {self._fault}")
        try:
            return self._step(q14, qdot14, torque_on_robot14, time_s, enabled)
        except Exception as error:
            self._fault = str(error)
            raise

    def _step(self, q14, qdot14, torque, time_s, enabled):
        q14, torque = _vector(q14, 14, "q14"), _vector(torque, 14, "torque_on_robot14")
        qdot14 = _vector(qdot14, 14, "qdot14")
        if not isinstance(enabled, (bool, np.bool_)):
            raise ValueError("enabled must be boolean")
        dt = time_s - self._last_time
        if not math.isfinite(dt) or not 0 < dt <= MAX_SAMPLE_GAP_S:
            raise ValueError("Joint admittance needs increasing samples at most 50 ms apart")
        blend = -math.expm1(-2 * math.pi * self.filter_hz * dt)
        self._filtered += blend * (torque - self._filtered)
        self._speed += blend * (np.abs(qdot14) - self._speed)  # the same delay as the torque it qualifies
        band = self._band + self._speed_band * self._speed
        beyond = np.sign(self._filtered) * np.maximum(np.abs(self._filtered) - band, 0.)
        drive = np.where(self.active, beyond, 0.) if enabled else np.zeros(14)
        contact = np.minimum(np.abs(drive) / np.maximum(self._band, 1e-9), 1.)
        contact = self._contact = np.maximum(contact, self._contact * math.exp(-dt / CONTACT_MEMORY_S))
        damping = self._d + (self._contact_d - self._d) * contact
        # Backward Euler: stable for any positive spring, damper and mass.
        velocity = ((self._m * self.velocity + dt * (drive - self._k * self.offset))
                    / (self._m + dt * damping + dt * dt * self._k))
        velocity = np.clip(velocity, -self.reference_speed, self.reference_speed)
        wanted = self.offset + dt * velocity
        measured = q14 - self.goal
        offset = np.clip(wanted, measured - LEAD_RAD, measured + LEAD_RAD)
        # The travel limit outranks the lead: the reference stays in its envelope
        # wherever a hand has put the arm.
        offset = np.clip(offset, -self.max_excursion, self.max_excursion)
        if self._low is not None:
            # Clip the offset itself: adding and subtracting the goal would change an
            # unclipped value in its last bit and mark every joint as limited.
            offset = np.clip(offset, np.minimum(self._low - self.goal, 0.), np.maximum(self._high - self.goal, 0.))
        offset = np.where(self.active, offset, 0.)
        limited = offset != wanted
        # A limited joint keeps no speed to carry it back into the limit.
        self.velocity = np.where(limited, 0., velocity)
        self.offset = offset
        self._last_time = float(time_s)
        target = self.goal + offset
        status = dict(enabled=bool(enabled), selected_arm=self.selected_arm, time_s=float(time_s),
                      torque_convention="external torque on robot", left={}, right={})
        for side, arm in _ARM14.items():
            status[side] = dict(
                offset=offset[arm].tolist(), offset_velocity=self.velocity[arm].tolist(),
                filtered_torque_nm=self._filtered[arm].tolist(), deadband_nm=band[arm].tolist(),
                torque_beyond_deadband_nm=drive[arm].tolist(),
                gate_active=bool(np.any(drive[arm] != 0)), limited=bool(np.any(limited[arm] & self.active[arm])),
                joint_error_rad=float(np.max(np.abs(measured[arm]))),
                filtered_torque_norm_nm=float(np.linalg.norm(self._filtered[arm])),
                raw_torque_norm_nm=float(np.linalg.norm(torque[arm])), tcp_error_m=None)
        return target, status
