"""Fixed-goal Cartesian admittance references for the native POSITION pipeline.

Only encoder q/qdot and estimated external joint torque enter this adapter.
The mobile base and lift must be physically stationary; ``lift_position`` is
an explicitly supplied rig coordinate, NOT fabricated fresh sensor feedback.
The runner owns two-arm freshness, arming, command shaping and stopping.

This reuses the simulation demo's virtual dynamics and the deployment-owned
PinkIKCore. It sends no torque command and does not identify or commission the
hardware POSITION servo. The GP80 profile currently has no qualified collision
geometry: nominal joint/effort feasibility is not collision protection.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import yaml

from hexfellow_deploy.control.lift_limits import FIXED_LIFT_MAX_M
from hexfellow_deploy.robot.joints import JOINTS, LEFT, RIGHT, LIFT, SIDES
from hexfellow_deploy.robot.upstream import PROJECT_ROOT, load_umi
from .compliance import ArmAdmittance, ComplianceConfig, TorqueFeedbackGate


_ARM14 = {"left": slice(0, 7), "right": slice(7, 14)}
_ARM15 = {"left": slice(1, 8), "right": slice(8, 15)}
_SOURCE_PROFILE = (PROJECT_ROOT / "robot_resources/config/control/motion_profiles"
                   / "x7-gp80-highspeed-fixed-base-v1.yaml")


def _vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (14,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain 14 finite values, left arm then right arm")
    return result.copy()


def _scalar(value, name, *, positive=False):
    if (isinstance(value, (bool, np.bool_)) or not np.isscalar(value)
            or not isinstance(value, (int, float, np.number))
            or not np.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def _per_arm(value, name):
    values = value if isinstance(value, dict) else {side: value for side in SIDES}
    if set(values) != set(SIDES):
        raise ValueError(f"{name} requires left and right values")
    return {side: _scalar(values[side], f"{name}.{side}", positive=True) for side in SIDES}


def _write_profile(directory):
    """Bind the existing owned solver to a reproducible, narrower reference profile."""
    document = yaml.safe_load(_SOURCE_PROFILE.read_text())
    document["profile_id"] = "x7-next-position-reference-v1"
    document["control_dt_s"] = .01
    # Never move toward the profile's nominal human pose at startup.
    document["posture_policy"] = None
    document["stationary_redundancy_hold"] = False
    document["controller_tuning"].update(
        arm_manipulability_cost=1e-6, frame_gain=.04,
        target_tracking_bandwidth_s_inv=3., target_feedforward_gain=0.,
        target_velocity_feedback_gain=0., low_acceleration_cost=20.,
        settled_low_acceleration_cost=20., settled_arm_damping_cost=20.)
    document["arm_limits"]["velocity_rad_s"] = [.15] * 14
    document["arm_limits"]["acceleration_rad_s2"] = [.5] * 14
    document["arm_limits"]["jerk_rad_s3"] = [5.] * 14
    document["target_limits"].update(
        linear_velocity_m_s=.05, angular_velocity_rad_s=.15,
        linear_acceleration_m_s2=.25, angular_acceleration_rad_s2=.6,
        linear_jerk_m_s3=2., angular_jerk_rad_s3=5.)
    document["qualification"] = {"hardware": "uncommissioned", "simulation": "candidate"}
    document["provenance"]["next_position_reference"] = (
        "Conservative fixed-rig POSITION references only. The retained nominal MIT "
        "effort checks do not characterize the actual SDK POSITION inner loop. "
        "No qualified GP80 collision geometry; no collision protection.")
    path = Path(directory) / "next_hardware_profile.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = yaml.safe_dump(document, sort_keys=False)
    if path.exists() and path.read_text() != content:
        raise FileExistsError(f"Refusing to replace a different reference profile: {path}")
    path.write_text(content)
    return path


class FixedGoalAdmittance:
    """Yield one selected arm about its measured startup TCP, then restore it.

    ``torque_on_robot14`` has the physical on-robot sign. With the project's
    reaction convention it is the NEGATIVE of motor-minus-free-torque, after
    any frozen bias correction performed by the runner. Do not pass the
    positive reaction residual unchanged.

    Calls require a contiguous 100 Hz causal sample grid. A gap or core fault
    latches this instance unusable; the runner must stop and explicitly create
    a new instance after reacquiring stationary feedback. ``enabled=False``
    gates the disturbance to zero and lets the virtual spring return; it is
    NOT an emergency stop or an arming mechanism.
    """

    def __init__(self, lift_position, selected_arm="right", *, profile_directory=None,
                 gate_on=1.0, gate_off=.6, stiffness=100., max_translation=.02):
        self.lift_position = _scalar(lift_position, "lift_position")
        if self.lift_position > FIXED_LIFT_MAX_M:
            raise ValueError(f"Fixed lift position must be within [0, {FIXED_LIFT_MAX_M}] m")
        if selected_arm not in SIDES:
            raise ValueError("selected_arm must be left or right")
        self.selected_arm = selected_arm
        self.inactive_arm = "left" if selected_arm == "right" else "right"
        stiffness = _scalar(stiffness, "stiffness", positive=True)
        max_translation = _scalar(max_translation, "max_translation", positive=True)
        if max_translation > .02:
            raise ValueError("Initial hardware reference envelope is limited to 0.02 m")
        self.settings = ComplianceConfig(
            stiffness_position=stiffness, damping_ratio=1.2,
            max_translation=max_translation, max_rotation=.05,
            max_linear_speed=.05, max_angular_speed=.15,
            max_force=8., max_moment=.5)
        thresholds_on = _per_arm(gate_on, "gate_on")
        thresholds_off = _per_arm(gate_off, "gate_off")
        self.gates = {side: TorqueFeedbackGate(
            dt=self.settings.dt, activation_nm=thresholds_on[side],
            release_nm=thresholds_off[side]) for side in SIDES}
        self._temporary_profile = None
        if profile_directory is None:
            self._temporary_profile = tempfile.TemporaryDirectory(prefix="next_hardware_")
            profile_directory = self._temporary_profile.name
        self.profile_path = _write_profile(profile_directory)
        load_umi()
        # Preserve the owned runtime's shared-library import ordering.
        import qpsolvers  # noqa: F401
        import pinocchio as pin
        import _hexfellow_collision_kernel as native
        from hexfellow_deploy.robotics.control.ik_core import PinkIKCore
        from hexfellow_deploy.robotics.control.motion_profile import (
            controller_config_for_profile, load_motion_profile)

        if Path(native.__file__).resolve().parent != PROJECT_ROOT / "src":
            raise RuntimeError("Native kernel must come from this repository installation")
        self.pin = pin
        profile = load_motion_profile(self.profile_path)
        config = replace(controller_config_for_profile(profile), lift_position_margin=0.)
        locked = (LIFT, *(LEFT if self.inactive_arm == "left" else RIGHT))
        self.core = PinkIKCore(
            config=config, base_mode="fixed", locked_joint_names=locked,
            runtime_position_bounds={LIFT: (0., FIXED_LIFT_MAX_M)},
            measured_pose_tracking=False)
        if tuple(self.core.model.names[1:]) != JOINTS or self.core.model.nq != 15:
            raise RuntimeError("Owned model joint order does not match the arm telemetry contract")
        self._fk_data = self.core.model.createData()
        self._frame_ids = {side: self.core.model.getFrameId(side + "_tcp") for side in SIDES}
        self.metadata = dict(
            implementation="hexfellow_deploy.robotics.control.ik_core.PinkIKCore",
            motion_profile_path=str(self.profile_path), motion_profile_sha256=profile.sha256,
            source_profile_sha256=hashlib.sha256(_SOURCE_PROFILE.read_bytes()).hexdigest(),
            selected_arm=selected_arm, fixed_lift_position_m=self.lift_position,
            fixed_rig_assumption="Physically stationary base and lift; lift coordinate supplied by operator",
            feedback_contract="Real two-arm epochs supplied by runner; no base or lift freshness fabricated",
            actuation="SDK POSITION; no MIT torque/feedforward dispatched",
            qualification="uncommissioned", self_collision_enabled=config.self_collision_enabled,
            compatibility_limitations=[
                "Nominal MIT feasibility guards are not an identified SDK POSITION servo model",
                "GP80 profile has no qualified collision geometry or collision protection",
                "Equivalent TCP wrench is not an identified force at an arbitrary contact location"],
            locked_joints=list(locked), dt_s=self.settings.dt,
            max_translation_m=max_translation, max_rotation_rad=self.settings.max_rotation,
            max_linear_speed_m_s=self.settings.max_linear_speed,
            max_joint_reference_speed_rad_s=.15,
        )
        self._started = False
        self._fault = None
        self.last_result = None

    def _q15(self, q14):
        return np.r_[self.lift_position, q14]

    def _poses(self, q15):
        self.pin.framesForwardKinematics(self.core.model, self._fk_data, q15)
        return {side: self._fk_data.oMf[frame].copy() for side, frame in self._frame_ids.items()}

    def start(self, q14, qdot14, time_s, *, reacquire=False):
        """Capture stationary measured goals; never command a home pose.

        ``reacquire=True`` is an explicit runner action after its command
        stream has held and fresh feedback is stationary. It reuses the
        expensive model/solver, but cannot clear this adapter's fault latch.
        """
        if not isinstance(reacquire, bool):
            raise ValueError("reacquire must be boolean")
        if (self._started and not reacquire) or self._fault is not None:
            raise RuntimeError("Explicit stationary reacquisition or a new fault-free adapter is required")
        q14, qdot14 = _vector(q14, "q14"), _vector(qdot14, "qdot14")
        time_s = _scalar(time_s, "time_s")
        if np.any(np.abs(qdot14) > .01):
            raise ValueError("Reference capture requires stationary arm feedback")
        if self._started and time_s <= self._last_time:
            raise ValueError("Reacquisition requires a newer real arm sample epoch")
        q15 = self._q15(q14)
        self.initial_q14 = q14.copy()
        self._initial_q15 = q15.copy()
        self.goals = self._poses(q15)
        from hexfellow_deploy.robotics.control.posture import NullPose
        self.core.set_nominal_pose(NullPose(
            self.lift_position, tuple(q14[:7]), tuple(q14[7:]),
            metadata={"source": "measured startup posture"}))
        self.core.reset(q15, self.goals, measured_velocity=np.r_[0., qdot14],
                        state_timestamp=time_s, stationary_reference=True)
        self.core.arm_posture_task.set_target(q15)
        self.controllers = {side: ArmAdmittance(
            self.settings, q14[_ARM14[side]],
            self.core.model.lowerPositionLimit[_ARM15[side]],
            self.core.model.upperPositionLimit[_ARM15[side]]) for side in SIDES}
        for gate in self.gates.values():
            gate.reset()
        self._last_time = time_s
        self._started = True
        return self.initial_q14.copy()

    def step(self, q14, qdot14, torque_on_robot14, time_s, enabled=True, *, control_time_s=None):
        """Return ``(q_target14, status)``; transport/shaping remain the runner's job."""
        if not self._started:
            raise RuntimeError("Call start() with stationary measured feedback first")
        if self._fault is not None:
            raise RuntimeError(f"Reference adapter fault is latched: {self._fault}")
        try:
            return self._step(q14, qdot14, torque_on_robot14, time_s, enabled, control_time_s)
        except Exception as error:
            self._fault = str(error)
            raise

    def _step(self, q14, qdot14, torque_on_robot14, time_s, enabled, control_time_s):
        q14, qdot14 = _vector(q14, "q14"), _vector(qdot14, "qdot14")
        torque = _vector(torque_on_robot14, "torque_on_robot14")
        time_s = _scalar(time_s, "time_s")
        control_time = time_s if control_time_s is None else _scalar(control_time_s, "control_time_s")
        if not isinstance(enabled, (bool, np.bool_)):
            raise ValueError("enabled must be boolean")
        if not np.isclose(time_s - self._last_time, self.settings.dt, rtol=0., atol=1e-5):
            raise ValueError("Admittance requires contiguous 100 Hz samples; reacquire after a timing gap")
        if control_time < time_s or control_time - time_s > self.core.config.maximum_feedback_age_s:
            raise ValueError("Arm sample epoch is future or stale for the control clock")
        q15, v15 = self._q15(q14), np.r_[0., qdot14]
        measured_poses = self._poses(q15)
        targets = {side: goal.copy() for side, goal in self.goals.items()}
        status = dict(enabled=bool(enabled), selected_arm=self.selected_arm,
                      time_s=time_s, control_time_s=control_time,
                      torque_convention="external torque on robot", left={}, right={})
        for side in SIDES:
            jacobian = self.pin.computeFrameJacobian(
                self.core.model, self._fk_data, q15, self._frame_ids[side],
                self.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, _ARM15[side]]
            # Only task-rowspace torque may move the reference in this fixed-goal demo.
            # An elbow/nullspace push does not change the retained startup posture.
            scaled = jacobian.copy()
            scaled[3:] *= self.settings.angular_length_scale
            _, singular, vt = np.linalg.svd(scaled, full_matrices=True)
            rank = int(np.count_nonzero(singular > self.settings.rank_rtol * singular[0])) if singular[0] > 0 else 0
            null = vt[rank:].T
            raw = torque[_ARM14[side]]
            projected = raw - null @ (null.T @ raw)
            active_side = bool(enabled) and side == self.selected_arm
            if not active_side:
                self.gates[side].reset()
            gated = self.gates[side].step(projected if active_side else np.zeros(7))
            observation = self.controllers[side].step(gated["torque"], jacobian)
            targets[side].translation += observation["offset"][:3]
            targets[side].rotation = self.pin.exp3(observation["offset"][3:]) @ targets[side].rotation
            status[side] = dict(
                tcp_error_m=float(np.linalg.norm(measured_poses[side].translation - self.goals[side].translation)),
                tcp_orientation_error_rad=float(np.linalg.norm(self.pin.log3(
                    self.goals[side].rotation.T @ measured_poses[side].rotation))),
                offset=observation["offset"].tolist(),
                offset_velocity=observation["velocity"].tolist(),
                equivalent_tcp_wrench=observation["wrench"].tolist(),
                gate_active=bool(gated["active"]), filtered_torque_norm_nm=gated["filtered_norm_nm"],
                raw_torque_norm_nm=float(np.linalg.norm(raw)),
                discarded_null_torque_norm_nm=float(np.linalg.norm(raw - projected)),
                jacobian_rank=rank, limited=bool(observation["limited"]),
            )
        self.core.arm_posture_task.set_target(self._initial_q15)
        result = self.core.step(q15, targets, measured_velocity=v15,
                                state_timestamp=time_s, control_timestamp=control_time,
                                feedback_received=None, feedback_policy="strict")
        self.last_result = result
        if not result.executable or result.diagnostics.fault is not None:
            raise RuntimeError(f"Owned IK rejected reference: {result.diagnostics.fault or result.diagnostics.status}")
        output = result.positions[1:].copy()
        inactive = _ARM14[self.inactive_arm]
        # Locks preserve command history, not incoming encoder noise or drift.
        if not np.allclose(output[inactive], self.initial_q14[inactive], atol=1e-9, rtol=0.):
            raise RuntimeError("Locked inactive arm reference changed")
        output[inactive] = self.initial_q14[inactive]
        if not np.isclose(result.positions[0], self.lift_position, atol=1e-9, rtol=0.):
            raise RuntimeError("Locked lift reference changed")
        self._last_time = time_s
        status.update(ik_status=result.diagnostics.status, stop_reason=result.diagnostics.stop_reason,
                      target_limited=bool(result.diagnostics.target_limited))
        return output, status
