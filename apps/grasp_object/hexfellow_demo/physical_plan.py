"""Read-only, measured Cartesian trajectory preview for a parked pickup."""
from concurrent.futures import ThreadPoolExecutor
from math import dist
from threading import Event
from time import monotonic
from types import SimpleNamespace

from .controller import Segment
from .hardware import _point
from .position_pick import check_start_pose, measured_pinch, stationary_lift


def _capture_pick(site, camera, *, reference=None, cancel=None):
    """Return the nominal pinch waypoints from a fresh observation and real encoders.

    Both arms are observed in the SDK's read-only shadow session. The camera
    receives the stationary lift's encoder reader when its calibration needs it.
    No hand, force model, IK executor or motor owner is opened by this function.
    """
    import qpsolvers  # Deployment native-library import order.
    import numpy as np
    from hexfellow_deploy.robot.assembly import JOINTS, load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.upstream import PROJECT_ROOT
    from hexfellow_deploy.robotics.hardware.position_stream import TargetSample, run_stream_hardware
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping

    reference = None if reference is None else _point(reference)
    cancel = Event() if cancel is None else cancel
    if cancel.is_set():
        raise RuntimeError("Trajectory preview cancelled")
    mapping = RobotMapping.load(site.mapping)
    if not mapping.effective_review.get("mapping_checked"):
        raise ValueError("Trajectory preview requires the reviewed arm mapping")
    fk = Kinematics(PROJECT_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                    load_assembly(PROJECT_ROOT / "configs/robot/maver_gp80.yaml"))
    pick = site.pick
    with stationary_lift(site.theta_url, mapping, pick.position_tol_m) as lift, \
            ThreadPoolExecutor(1, thread_name_prefix="preview-camera") as vision:
        if hasattr(camera, "with_lift_reader"):
            camera = camera.with_lift_reader(lift.read)

        frame = sample = plan = None

        def collect(frames, *, now, **_):
            nonlocal frame, sample, plan
            arms = [frames[side] for side in ("left", "right")]
            if any(not arm["row"]["calibrated"] or arm["row"]["session_holder"] for arm in arms):
                raise RuntimeError("Trajectory preview requires calibrated, unowned X7 arms")
            stamp, height = lift.read()
            measured_at = min(stamp, *(arm["row"]["received"] for arm in arms))
            if not 0 <= now - measured_at < .1:
                raise RuntimeError("Stale encoder during trajectory preview")
            joints = np.concatenate([arm["q"] for arm in arms])
            sample = TargetSample(measured_at, joints)
            if frame is None:
                frame = vision.submit(camera.observe, pick.label, reference, pick.target_tol_m)
                return
            if not frame.done():
                return
            obs = frame.result()
            frame = None
            if not pick.accepts_observation(obs, now):
                return
            if reference is not None and dist(reference, obs.position) > pick.target_tol_m:
                return
            start = measured_pinch(site.settings, fk, JOINTS, joints, height)
            points = (start, *pick.approach_points(obs.position))
            waypoints = []
            previous = start
            for name, point in zip(("start", "pregrasp", "grasp", "lift"), points):
                xyz = site.settings.check_point(point)
                curve = (pick.approach_segment(previous, xyz) if name == "pregrasp"
                         else Segment.between(previous, xyz, pick.speed_m_s))
                duration = curve.duration
                waypoints.append(dict(name=name, xyz_m=list(xyz), duration_s=duration))
                previous = xyz
            plan = dict(label=obs.label, side=site.settings.side, frame="maver_base",
                        measured_at=measured_at, observed_at=obs.captured_at,
                        start_q_rad=joints.tolist(), lift_m=float(height), mapping_sha256=mapping.sha256,
                        target_m=list(obs.position), depth_m=obs.depth_m, confidence=obs.confidence,
                        waypoints=waypoints)

        config = SimpleNamespace(arms=("left", "right"), pilot=False, execute=False,
                                 left_url=site.left_url, right_url=site.right_url, mapping=site.mapping,
                                 expected_mapping_sha256=mapping.sha256, observe_motion=False,
                                 cancelled=cancel.is_set, poll=lambda: ("finish",) if plan is not None else (),
                                 shadow_period_s=.02, max_seconds=pick.vision_timeout_s)
        source = SimpleNamespace(on_feedback=collect, latest=lambda: sample)
        outcome = run_stream_hardware(config, source)
    if cancel.is_set():
        raise RuntimeError("Trajectory preview cancelled")
    if not outcome["completed"] or plan is None:
        reasons = ", ".join(outcome.get("problems", {}))
        raise RuntimeError(outcome.get("failure") or
                           f"No stationary encoder pair and fresh depth-backed {pick.label} detection. {reasons}".rstrip())
    return plan


def preview_pick(site, camera, *, reference=None, cancel=None):
    """Screen the complete physical pickup against FK using its measured starting geometry."""
    from .nominal_preview import build_base_preview

    plan = _capture_pick(site, camera, reference=reference, cancel=cancel)
    q = plan["start_q_rad"]
    reach = build_base_preview(target_base_xyz_m=plan["target_m"], lift_m=plan["lift_m"],
                               left_q_rad=q[:7], right_q_rad=q[7:], side=site.settings.side,
                               tcp_offset_m=site.settings.tcp_offset_m, config=site.pick,
                               check_point=site.settings.check_point,
                               cancelled=cancel.is_set if cancel is not None else None)
    plan["selected_tool"] = getattr(site, "selected_tool", reach["selected_tool"])
    plan["tcp_offset_m"] = list(site.settings.tcp_offset_m)
    plan["verification"] = reach["verification"]
    plan["wrist_quaternion_xyzw"] = reach["wrist_quaternion_xyzw"]
    plan["approach_pitch_deg"] = reach["approach_pitch_deg"]
    plan["collision_check"] = reach.get("collision_check", False)
    plan["reach_bound"] = reach["reach_bound"]
    samples = reach["samples"]
    stride = max(1, (len(samples)+98)//99)
    plan["model_trace_m"] = [sample["actual_xyz_m"] for sample in samples[:-1:stride]]
    plan["model_trace_m"].append(samples[-1]["actual_xyz_m"])
    return plan


def verify_plan_start(site, camera, plan, *, cancel=None):
    """Check the target, both arm postures, mapping and lift before opening the hand."""
    if plan.get("verification", {}).get("passed") is not True:
        raise ValueError("The planned pickup did not pass kinematic verification.")
    current = _capture_pick(site, camera, reference=plan["target_m"], cancel=cancel)
    check_start_pose(plan, current["start_q_rad"], current["lift_m"], current["mapping_sha256"])
    if dist(plan["waypoints"][0]["xyz_m"], current["waypoints"][0]["xyz_m"]) > site.pick.position_tol_m:
        raise RuntimeError("Arm moved away from the planned pinch position. Generate a new trajectory.")
