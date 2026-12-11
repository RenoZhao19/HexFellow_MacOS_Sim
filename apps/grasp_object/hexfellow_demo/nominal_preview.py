"""Offline, fixed-lift reach preview from a raw left-camera observation and an encoder snapshot."""
from dataclasses import asdict
from math import ceil
from tempfile import TemporaryDirectory

import numpy as np

from .controller import Config, Segment
from .umi_tool import resolve_arm_tool
from .approach_orientation import WRIST_TOL_DEG, angular_error_deg, pitch_delta, set_pinch_goal


URDF = "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"


def _vector(values, n, name):
    a = np.asarray(values, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"{name} needs {n} finite values")
    return a


def urdf_camera_pose(urdf, optical_frame, lift_m):
    """Nominal base←optical transform using the source URDF's actual joint origins."""
    import qpsolvers  # Load native solver libraries before Pinocchio.
    import pinocchio as pin
    from hexfellow_deploy.robot.joints import LIFT

    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    q = pin.neutral(model)
    q[model.joints[model.getJointId(LIFT)].idx_q] = lift_m
    pin.framesForwardKinematics(model, data, q)
    return data.oMf[model.getFrameId(optical_frame)].homogeneous.copy()


def _reach_bound(urdf, fk, side, tip_in_tool, goals, approach_pitch_deg):
    """Triangle-inequality upper bounds on shoulder→TCP and shoulder→wrist length."""
    from xml.etree import ElementTree
    from hexfellow_deploy.robot.joints import ARM_JOINTS

    joints = ARM_JOINTS[side]
    shoulder = fk.data.oMi[fk.model.getJointId(joints[0])].translation.copy()
    wrist = fk.data.oMi[fk.model.getJointId(joints[-1])].translation.copy()
    # The vector downstream of J7 rotates rigidly with the configured approach.
    wrist_to_tip = np.asarray(goals[0]["xyz_m"]) - wrist
    parents = {j.find("child").get("link"): j for j in ElementTree.parse(urdf).findall("joint")}
    child = "robot2_base" if side == "right" else "robot_base"
    any_rotation_span = float(np.linalg.norm(tip_in_tool))
    wrist_span = 0.
    upstream_of_wrist = False
    while True:
        joint = parents[child]
        if joint.get("name") == joints[0]:
            break
        if joint.get("name") == joints[-1]:
            upstream_of_wrist = True
        length = float(np.linalg.norm(np.fromstring(joint.find("origin").get("xyz"), sep=" ")))
        any_rotation_span += length
        if upstream_of_wrist:
            wrist_span += length
        child = joint.find("parent").get("link")

    def distances(offset):
        return {p["name"]: float(np.linalg.norm(np.asarray(p["xyz_m"]) - offset - shoulder))
                for p in goals}

    fitted = pitch_delta(approach_pitch_deg, 1.) @ wrist_to_tip
    oriented = {p["name"]: float(np.linalg.norm(np.asarray(p["xyz_m"]) -
                (wrist_to_tip if p["name"] == "start" else fitted) - shoulder)) for p in goals}
    return dict(shoulder_base_m=shoulder.tolist(), max_any_rotation_m=any_rotation_span,
                distance_by_goal_m=distances(np.zeros(3)),
                max_shoulder_to_wrist_m=wrist_span, fixed_wrist_to_tip_m=wrist_to_tip.tolist(),
                required_shoulder_to_wrist_by_goal_m=oriented)


def build_preview(*, raw_left_xyz_m, lift_m, left_q_rad, right_q_rad, side="right",
                  tcp_offset_m=None, selected_tool=None, config=None, check_point=None, cancelled=None,
                  base_from_raw_left=None, camera_mount_source=None):
    """Generate Cartesian targets and evaluate their fixed-orientation IK with ideal tracking.

    raw_left_xyz_m is a visible bottle surface. The default pinch center comes
    from the UMI model. An explicit TCP offset is measured from the deployment
    assembly TCP in its axes. Outputs contain no motor commands.
    """
    import qpsolvers  # Load native solver libraries before Pinocchio.
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.upstream import PROJECT_ROOT

    raw = _vector(raw_left_xyz_m, 3, "Raw left eye XYZ")
    if raw[2] <= 0:
        raise ValueError("The target must lie in front of the left camera")
    assembly = load_assembly(PROJECT_ROOT / "configs/robot/maver_gp80.yaml")
    frame = assembly["camera"]["optical_frame"]
    if base_from_raw_left is None:
        if camera_mount_source == "head_landmark_candidate":
            raise ValueError("The candidate calibration requires its captured camera transform.")
        base_from_camera = urdf_camera_pose(PROJECT_ROOT / URDF, frame, lift_m)
    else:
        from .perception import _check_transform

        base_from_camera = np.asarray(base_from_raw_left, dtype=float)
        _check_transform(base_from_camera.tolist())
    target = base_from_camera[:3, :3] @ raw + base_from_camera[:3, 3]
    plan = build_base_preview(target_base_xyz_m=target, lift_m=lift_m,
                              left_q_rad=left_q_rad, right_q_rad=right_q_rad, side=side,
                              tcp_offset_m=tcp_offset_m, selected_tool=selected_tool, config=config or Config(speed_m_s=.025),
                              check_point=check_point, cancelled=cancelled)
    plan.update(camera_frame=frame, raw_left_xyz_m=raw.tolist(),
                camera_mount_source=camera_mount_source or "urdf_mount",
                camera_base_xyz_m=base_from_camera[:3, 3].tolist(),
                T_base_from_raw_left=base_from_camera.tolist())
    return plan


def build_base_preview(*, target_base_xyz_m, lift_m, left_q_rad, right_q_rad, side,
                       tcp_offset_m, config, selected_tool=None, check_point=None, cancelled=None):
    """Verify the configured pickup waypoints from a base-frame target and measured joints."""
    import qpsolvers  # Must precede Pink/Pinocchio shared libraries.
    from hexfellow_deploy.next.hardware_cartesian import FixedGoalAdmittance
    from hexfellow_deploy.robot.assembly import JOINTS, load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.upstream import PROJECT_ROOT
    from scipy.spatial.transform import Rotation

    if side not in ("left", "right") or not np.isfinite(lift_m):
        raise ValueError("Provide a finite lift position and select left or right")
    target = _vector(target_base_xyz_m, 3, "Target in robot base")
    q = np.r_[_vector(left_q_rad, 7, "Left joints"), _vector(right_q_rad, 7, "Right joints")]
    q_start = q.copy()
    if tcp_offset_m is None:
        tcp_offset_m, selected_tool = resolve_arm_tool({"side": side}, preview=True)
    offset = _vector(tcp_offset_m, 3, "Pinch offset")
    urdf = PROJECT_ROOT / URDF
    assembly = load_assembly(PROJECT_ROOT / "configs/robot/maver_gp80.yaml")
    fk = Kinematics(urdf, assembly)

    def pinch_pose(joints):
        fk.update(dict(zip(JOINTS, np.r_[lift_m, joints], strict=True)))
        pose = fk.pose(side)
        return pose.translation + pose.rotation @ offset, pose.rotation

    start, wrist = pinch_pose(q)
    names = ("start", "pregrasp", "grasp", "lift")
    points = (start, *(np.asarray(p) for p in config.approach_points(tuple(target))))
    goals = [dict(name="start", xyz_m=start.tolist(), nominal_travel_s=0.)]
    for name, p0, p1 in zip(names[1:], points[:-1], points[1:], strict=True):
        curve = (config.approach_segment(tuple(p0), tuple(p1)) if name == "pregrasp"
                 else Segment.between(tuple(p0), tuple(p1), config.speed_m_s))
        duration = curve.duration
        goals.append(dict(name=name, xyz_m=p1.tolist(), nominal_travel_s=duration))
    verification = dict(passed=False, stopped_at=None, reason="", waypoint_checks=[],
                        peak_tracking_error_m=0., max_wrist_error_deg=0.,
                        min_arm_joint_limit_margin_rad=None,
                        max_arm_joint_speed_rad_s=0., orientation_tol_deg=WRIST_TOL_DEG,
                        position_tol_m=config.position_tol_m)
    plan = dict(side=side, urdf=URDF, lift_m=float(lift_m),
                selected_tool=selected_tool or "specified pinch offset", pick_config=asdict(config),
                nominal_tcp_in_tool_m=assembly["gripper"]["tcp_in_tool_m"],
                tcp_offset_m=offset.tolist(), target_definition="observed bottle surface",
                target_base_xyz_m=target.tolist(),
                approach_pitch_deg=config.approach_pitch_deg,
                wrist_quaternion_xyzw=Rotation.from_matrix(wrist).as_quat().tolist(),
                peak_cartesian_speed_m_s=config.speed_m_s, waypoints=goals, samples=[],
                verification=verification,
                reach_bound=_reach_bound(urdf, fk, side, assembly["gripper"]["tcp_in_tool_m"] + offset,
                                         goals, config.approach_pitch_deg))

    def sample(t, stage, desired, actual):
        plan["samples"].append(dict(time_s=round(t, 6), segment=stage,
                                    desired_xyz_m=desired.tolist(), actual_xyz_m=actual.tolist(),
                                    left_q_rad=q[:7].tolist(), right_q_rad=q[7:].tolist()))

    sample(0., "start", start, start)
    inactive = slice(0, 7) if side == "right" else slice(7, 14)
    stage = "start"
    tick = 0
    actual = start
    with TemporaryDirectory(prefix="hexfellow-nominal-ik-") as temp:
        try:
            solver = FixedGoalAdmittance(lift_m, side, profile_directory=temp)
            dt = solver.core.config.control_dt
            plan.update(ik_dt_s=dt, collision_check=bool(solver.metadata["self_collision_enabled"]))
            velocity = np.zeros_like(q)
            q_low, q_high = (np.asarray(l)[1:] for l in
                             (solver.core.model.lowerPositionLimit, solver.core.model.upperPositionLimit))
            if np.any(q < q_low) or np.any(q > q_high):
                raise ValueError("Measured start is outside the IK joint limits")
            verification["min_arm_joint_limit_margin_rad"] = float(np.minimum(q-q_low, q_high-q).min())
            solver.start(q, velocity, 0.)
            poses = {k: p.copy() for k, p in solver.goals.items()}
            for stage, p0, p1 in zip(names[1:], points[:-1], points[1:], strict=True):
                curve = (config.approach_segment(tuple(p0), tuple(p1)) if stage == "pregrasp"
                         else Segment.between(tuple(p0), tuple(p1), config.speed_m_s))
                dwell = 0
                for _ in range(ceil((curve.duration + config.settle_timeout_s) / dt) + 1):
                    if cancelled is not None and cancelled():
                        raise InterruptedError("Reach verification cancelled")
                    tick += 1
                    stamp = tick * dt
                    desired = np.asarray(curve.advance(dt))
                    progress = curve.fraction if stage == "pregrasp" else 1.
                    delta = pitch_delta(config.approach_pitch_deg, progress)
                    set_pinch_goal(poses[side], solver.goals[side], start, desired, delta)
                    result = solver.core.step(np.r_[lift_m, q], poses, measured_velocity=np.r_[0., velocity],
                                              state_timestamp=stamp, control_timestamp=stamp,
                                              feedback_received=None, feedback_policy="strict")
                    if not result.executable or result.diagnostics.fault:
                        raise RuntimeError(str(result.diagnostics.fault or result.diagnostics.status))
                    next_q = np.asarray(result.positions[1:]).copy()
                    if (not np.isfinite(next_q).all() or np.any(next_q < q_low-1e-8) or
                            np.any(next_q > q_high+1e-8) or abs(result.positions[0]-lift_m)>1e-8 or
                            not np.allclose(next_q[inactive], q_start[inactive], atol=1e-8, rtol=0)):
                        raise RuntimeError("IK exceeded a joint limit or moved the locked lift or arm")
                    velocity = (next_q - q) / dt
                    q = next_q
                    actual, rotation = pinch_pose(q)
                    if check_point is not None:
                        check_point(actual)
                    error = float(np.linalg.norm(actual - desired))
                    angle = angular_error_deg(rotation, delta @ wrist)
                    v = verification
                    v["peak_tracking_error_m"] = max(v["peak_tracking_error_m"], error)
                    v["max_wrist_error_deg"] = max(v["max_wrist_error_deg"], angle)
                    v["max_arm_joint_speed_rad_s"] = max(v["max_arm_joint_speed_rad_s"], float(np.abs(velocity).max()))
                    margin = float(np.minimum(q-q_low, q_high-q).min())
                    v["min_arm_joint_limit_margin_rad"] = min(v["min_arm_joint_limit_margin_rad"], margin)
                    arrived = curve.elapsed >= curve.duration and error <= config.position_tol_m and angle <= v["orientation_tol_deg"]
                    dwell = dwell + 1 if arrived else 0
                    settled = dwell * dt >= config.settle_dwell_s
                    if tick % 5 == 0 or settled:
                        sample(stamp, stage, desired, actual)
                    if settled:
                        break
                verification["waypoint_checks"].append(dict(name=stage, reached=settled,
                        position_error_m=float(np.linalg.norm(p1-actual)), wrist_error_deg=angle, time_s=stamp))
                if not settled:
                    if plan["samples"][-1]["time_s"] != round(stamp, 6):
                        sample(stamp, stage, desired, actual)
                    raise RuntimeError(f"Did not reach {stage} within position/orientation tolerance before settling timeout")
            verification.update(passed=True, reason="Reached each waypoint with fixed lift and inactive arm")
        except (ValueError, RuntimeError) as exc:
            verification.update(stopped_at=stage, reason=str(exc))
            if stage != "start":
                verification.update(last_achieved_xyz_m=actual.tolist(),
                                    distance_to_failed_waypoint_m=float(np.linalg.norm(p1-actual)),
                                    failure_time_s=stamp)
                if plan["samples"][-1]["time_s"] != round(stamp, 6):
                    sample(stamp, stage, desired, actual)
    return plan
