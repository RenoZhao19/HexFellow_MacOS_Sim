"""Evaluate alternate parked lifts and approach pitches for one confirmed target."""
from dataclasses import replace
from math import atan2, degrees, isfinite, sqrt

import numpy as np

from .controller import Config
from .nominal_preview import build_base_preview


MAX_ATTEMPTS = 6


def _setup_candidates(plan, target, config):
    from hexfellow_deploy.control.lift_limits import FIXED_LIFT_MAX_M
    from scipy.spatial.transform import Rotation

    lift = plan["lift_m"]
    bound = plan["reach_bound"]
    shoulder = np.asarray(bound["shoulder_base_m"], dtype=float)
    grasp = np.asarray(config.approach_points(tuple(target))[1], dtype=float)
    delta = grasp - shoulder
    horizontal = float(np.linalg.norm(delta[:2]))
    max_span = bound["max_any_rotation_m"]
    # Aim below the shoulder, with some elbow bend. This only seeds the search.
    trial_span = .875 * max_span
    drop = sqrt(max(0., trial_span ** 2 - horizontal ** 2))
    ideal_height = lift + delta[2] + drop
    ideal_height = .02 * round(ideal_height / .02)
    z_axis = Rotation.from_quat(plan["wrist_quaternion_xyzw"]).as_matrix()[:, 2]
    initial_pitch = degrees(atan2(-z_axis[0], -z_axis[2]))

    # Include a lower shoulder position within the six-trial budget. The
    # bearing to the grasp alone does not account for elbow bend or tool offset.
    heights = [ideal_height, ideal_height - .04, ideal_height + .04]
    if np.linalg.norm(delta) <= max_span:
        heights.insert(0, lift)
    for height in heights:
        height = float(np.clip(height, 0., FIXED_LIFT_MAX_M))
        pitch = degrees(atan2(-delta[0], height - lift - delta[2])) - initial_pitch
        pitch = (pitch + 180.) % 360. - 180.
        # Try modest variations about the bearing of the gripper toward the target.
        pitch = float(np.clip(5. * round(pitch / 5.), -60., 60.))
        yield height, pitch
        # Try more tilt when lowering the shoulder and less tilt at its
        # current height, where the hand starts farther above the target.
        step = 5. if pitch >= 0. else -5.
        alternate = pitch + step if height < lift else pitch - step
        yield height, float(np.clip(alternate, -60., 60.))


def find_reach_setup(plan, *, config=None, tcp_offset_m=None, check_point=None,
                     cancelled=None, candidates=None):
    """Keep the base target and arm angles fixed. Test at most six alternate arm setups.

    A candidate assumes the lift is already parked at its proposed height. The
    move to that height, scene clearance, and suitability of the new jaw angle
    for the actual object and hand require separate checks. No actuator is used.
    """
    from hexfellow_deploy.control.lift_limits import FIXED_LIFT_MAX_M

    report = dict(status="none", candidate=None, attempts=[])
    if plan["verification"]["passed"]:
        report["status"] = "already_reachable"
        return report
    if config is None:
        if "pick_config" in plan:
            config = Config(**plan["pick_config"])
        elif "target_m" in plan or plan.get("selected_tool") == "specified pinch offset":
            raise ValueError("Supply the physical pickup configuration for the setup search")
        else:
            config = Config(speed_m_s=plan.get("peak_cartesian_speed_m_s", .025))
    recorded_offset = plan.get("tcp_offset_m")
    selected_tool = plan.get("selected_tool")
    if tcp_offset_m is None:
        tcp_offset_m = recorded_offset
        if tcp_offset_m is None and ("target_m" in plan or selected_tool):
            raise ValueError("The saved plan is missing its tool offset")
    elif not np.array_equal(tcp_offset_m, recorded_offset):
        selected_tool = None
    target = np.asarray(plan.get("target_base_xyz_m", plan.get("target_m")), dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("A finite confirmed target in base coordinates is required")
    q = plan.get("start_q_rad")
    if q is None:
        sample = plan["samples"][0]
        q = [*sample["left_q_rad"], *sample["right_q_rad"]]
    q = np.asarray(q, dtype=float)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise ValueError("Fourteen finite starting encoder angles are required")
    def evaluate(goal, height, pickup):
        if cancelled is not None and cancelled():
            raise InterruptedError("Reach setup search cancelled")
        if check_point is not None:
            # Check the requested pinch waypoints as well as the FK path evaluated below.
            try:
                for waypoint in pickup.approach_points(tuple(goal)):
                    check_point(waypoint)
            except ValueError as error:
                return {"verification": {"passed": False, "stopped_at": "workspace", "reason": str(error)}}
        return build_base_preview(target_base_xyz_m=goal, lift_m=height,
                                  left_q_rad=q[:7], right_q_rad=q[7:], side=plan["side"],
                                  tcp_offset_m=tcp_offset_m, selected_tool=selected_tool, config=pickup,
                                  check_point=check_point, cancelled=cancelled)

    current_setup = float(plan["lift_m"]), float(config.approach_pitch_deg)
    seen = {current_setup}
    if candidates is None:
        candidates = _setup_candidates(plan, target, config)
    for height, pitch in candidates:
        if cancelled is not None and cancelled():
            raise InterruptedError("Reach setup search cancelled")
        if not isfinite(height) or not 0 <= height <= FIXED_LIFT_MAX_M or not isfinite(pitch):
            raise ValueError("Check the proposed lift height and approach pitch")
        if (height, pitch) in seen:
            continue
        seen.add((height, pitch))
        candidate_config = replace(config, approach_pitch_deg=pitch)
        trial = evaluate(target, height, candidate_config)
        check = trial["verification"]
        record = dict(lift_m=height, approach_pitch_deg=pitch, passed=check["passed"],
                      stopped_at=check.get("stopped_at"), reason=check.get("reason", ""))
        report["attempts"].append(record)
        if check["passed"]:
            report.update(status="candidate",
                          candidate=dict(lift_m=height, approach_pitch_deg=pitch,
                                         selected_tool=trial["selected_tool"],
                                         verification=check, collision_check=trial["collision_check"]))
            raise_m = current_setup[0] - height
            if raise_m > .002:
                raised = target + [0., 0., raise_m]
                alternate = evaluate(raised, current_setup[0], candidate_config)["verification"]
                if alternate["passed"]:
                    report["raised_target"] = dict(raise_m=raise_m, target_base_xyz_m=raised.tolist(),
                                                   approach_pitch_deg=pitch, verification=alternate)
            break
        if len(report["attempts"]) >= MAX_ATTEMPTS:
            break
    return report
