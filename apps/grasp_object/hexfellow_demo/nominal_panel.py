"""Read stationary encoders and solve an offline URDF path from a frozen camera snapshot."""
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache
import json
import math
from pathlib import Path
from time import monotonic
from types import SimpleNamespace


def _deployment_root(root):
    root = Path(root)
    if (root / "configs/local/panel.json").is_file():
        return root
    site = json.loads((root / "physical_site.example.json").read_text())
    return (root / site["deployment_root"]).resolve()


@contextmanager
def nominal_mount_observer(root, *, lift_url=None, head_profile=None, factory_path=None):
    """Bracket a stereo snapshot with lift readings and resolve its camera mount."""
    import qpsolvers  # Deployment native-library import order.
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
    from .nominal_preview import urdf_camera_pose
    from .position_pick import stationary_lift

    app_root = Path(root)
    root = _deployment_root(root)
    cfg = json.loads((root / "configs/local/panel.json").read_text())
    if lift_url is None:
        from .physical_site import panel_endpoint
        lift_url = panel_endpoint(cfg, "lift")
    mapping = RobotMapping.load(root / cfg["mapping"])
    if not mapping.effective_review.get("mapping_checked"):
        raise ValueError("The URDF camera pose requires a reviewed lift mapping")
    urdf = root / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"

    @lru_cache(maxsize=2)
    def candidate(size):
        from .head_mount import Candidate
        from .physical_site import local_path

        return Candidate.load(local_path(head_profile, app_root), local_path(factory_path, app_root), size)

    @lru_cache(maxsize=4)
    def pose(height, size):
        if head_profile:
            return candidate(size).base_from_raw(urdf, height)
        return urdf_camera_pose(urdf, "zed_left_camera_frame_optical", height)

    with stationary_lift(lift_url, mapping, .002) as lift:
        def read_mount(eye_size=None):
            stamp, height = lift.read()
            # Capture size only becomes known when the camera replies. The
            # first encoder sample brackets capture; only the second needs FK.
            matrix = None if head_profile and eye_size is None else pose(height, eye_size)
            if head_profile and eye_size is not None:
                model = candidate(eye_size)
                return stamp, height, matrix, dict(camera_mount_profile_sha256=model.profile_sha256,
                                                   factory_sha256=model.factory_sha256,
                                                   camera_serial=model.serial)
            return stamp, height, matrix
        yield read_mount


def nominal_snapshot_position(observation, before, after):
    """Map the saved raw stereo point to base using an encoder sample bracketing its capture."""
    import numpy as np
    capture = observation.get("capture_monotonic_s")
    if (not isinstance(capture, (int, float)) or not before[0] <= capture <= after[0] or
            abs(after[1] - before[1]) > .002):
        raise ValueError("The stationary lift readings did not bracket this stereo capture")
    raw = np.asarray(observation.get("raw_left_xyz_m"), dtype=float)
    if raw.shape != (3,) or not np.isfinite(raw).all() or raw[2] <= 0:
        raise ValueError("No valid stereo surface point in this snapshot")
    matrix = after[2]
    return (matrix[:3, :3] @ raw + matrix[:3, 3]).tolist()


def _stationary_snapshot(root, cancel, urls=None):
    import qpsolvers  # Load the deployment libraries before robot kinematics.
    import numpy as np
    from hexfellow_deploy.robotics.hardware.position_stream import (
        MAX_START_VELOCITY_RAD_S, TargetSample, run_stream_hardware,
    )
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
    from .position_pick import stationary_lift

    cfg = json.loads((root / "configs/local/panel.json").read_text())
    if urls is None:
        from .physical_site import panel_endpoint
        urls = {role: panel_endpoint(cfg, role) for role in ("left", "right", "lift")}
    path = root / cfg["mapping"]
    mapping = RobotMapping.load(path)
    if not mapping.effective_review.get("mapping_checked"):
        raise ValueError("Planning requires the reviewed X7 encoder mapping")

    first_q = latest = last_stamps = None
    height = None
    count = 0
    with stationary_lift(urls["lift"], mapping, .002) as lift:
        def collect(frames, **_):
            nonlocal first_q, latest, last_stamps, height, count
            arms = [frames[side] for side in ("left", "right")]
            if any(not arm["row"]["calibrated"] or arm["row"]["session_holder"] for arm in arms):
                raise RuntimeError("Expected calibrated, unowned X7 arms for the stationary preview")
            if any(np.max(np.abs(arm["qdot"])) > MAX_START_VELOCITY_RAD_S for arm in arms):
                raise RuntimeError("The X7 arms must remain stationary during the preview capture")
            lift_stamp, height_now = lift.read()
            stamps = [lift_stamp, *(arm["row"]["received"] for arm in arms)]
            now = monotonic()
            if any(not 0 <= now - stamp < .1 for stamp in stamps):
                raise RuntimeError("Stale feedback while reading stationary preview encoders")
            q = np.concatenate([arm["q"] for arm in arms])
            if first_q is None:
                first_q = q.copy()
            if not np.isfinite(q).all() or np.max(np.abs(q-first_q)) > .01:
                raise RuntimeError("Invalid or changing arm configuration during preview capture")
            if last_stamps is None or all(x > y for x, y in zip(stamps, last_stamps)):
                latest = TargetSample(min(stamps), q)
                height = float(height_now)
                last_stamps = stamps
                count += 1

        config = SimpleNamespace(arms=("left", "right"), pilot=False, execute=False,
                                 left_url=urls["left"], right_url=urls["right"],
                                 mapping=path, expected_mapping_sha256=mapping.sha256,
                                 observe_motion=True, shadow_period_s=.02, max_seconds=3.,
                                 cancelled=cancel.is_set, poll=lambda: ("finish",) if count >= 5 else ())
        result = run_stream_hardware(config, SimpleNamespace(on_feedback=collect, latest=lambda: latest))
    if cancel.is_set():
        raise RuntimeError("Trajectory preview cancelled")
    if count < 5 or not result["completed"] or result["mode"] != "read_only":
        raise RuntimeError(result.get("failure") or f"Stationary X7 and Theta feedback unavailable: {result.get('problems')}")
    return latest.positions.tolist(), height, latest.time_s


def preview_settings(path, label):
    """Use the installed tool for factory-stereo planning, including during commissioning."""
    from .controller import Config
    from .hardware import PinchWorkspace
    from .umi_tool import resolve_arm_tool

    site = json.loads(path.read_text()) if path is not None and path.is_file() else {}
    arm = site.get("arm", {})
    pick = site.get("pick", {})
    values = {"label": label, "speed_m_s": .025}
    if pick.get("label") == label:
        values.update({k: v for k, v in pick.items() if v is not None})
    config = Config(**values)
    side = arm.get("side", "right")
    offset, selected_tool = resolve_arm_tool(arm, preview=True)
    bounds = [arm.get(k) for k in ("workspace_min_m", "workspace_max_m")]
    if (bounds[0] is None) != (bounds[1] is None):
        raise ValueError("Supply both bounds of the pinch workspace.")
    workspace = None
    if bounds[0] is not None:
        if offset is None:
            raise ValueError("Supply the measured tool offset for the configured pinch workspace.")
        workspace = PinchWorkspace(side, offset, *bounds)
    return config, side, offset, workspace, selected_tool


def build_panel_preview(root, observation, cancel, *, urls=None, site_path=None, head_profile=None):
    """Return a model-only trajectory to the physical pixel saved when the operator detected the object."""
    from .nominal_preview import build_preview

    raw = observation.get("raw_left_xyz_m")
    if (not isinstance(raw, (tuple, list)) or len(raw) != 3 or
            not all(type(v) in (int, float) and math.isfinite(v) for v in raw) or raw[2] <= 0):
        raise ValueError("Detect again to capture the exact stereo surface point for this target")
    if cancel.is_set():
        raise RuntimeError("Trajectory preview cancelled")
    matrix = observation.get("T_base_from_raw_left")
    source = observation.get("camera_mount_source")
    captured_height = observation.get("nominal_lift_m")
    if head_profile and (source != "head_landmark_candidate" or matrix is None or
                         observation.get("camera_mount_profile") != head_profile or captured_height is None):
        raise ValueError("Detect again with the selected head calibration and stationary lift feedback.")
    deployment = _deployment_root(root)
    if urls is None and observation.get("nominal_lift_url"):
        from .physical_site import panel_endpoint
        cfg = json.loads((deployment / "configs/local/panel.json").read_text())
        urls = {role: panel_endpoint(cfg, role) for role in ("left", "right", "lift")}
    if urls is not None and observation.get("nominal_lift_url", urls.get("lift")) != urls.get("lift"):
        raise ValueError("The confirmed lift changed. Detect and confirm a fresh object.")
    joints, lift_m, stamp = _stationary_snapshot(deployment, cancel, urls)
    if captured_height is not None and abs(captured_height - lift_m) > .002:
        raise ValueError("Lift height changed after detection. Detect and confirm a fresh object.")
    config, side, offset, workspace, selected_tool = preview_settings(site_path, observation["label"])
    plan = build_preview(raw_left_xyz_m=raw, lift_m=lift_m, left_q_rad=joints[:7], right_q_rad=joints[7:],
                         side=side, tcp_offset_m=offset, selected_tool=selected_tool, config=config,
                         base_from_raw_left=matrix, camera_mount_source=source,
                         check_point=workspace.check_point if workspace else None, cancelled=cancel.is_set)
    plan["start_q_rad"] = joints
    plan["pick_config"] = asdict(config)
    plan["pinch_workspace"] = asdict(workspace) if workspace else None
    if cancel.is_set():
        raise RuntimeError("Trajectory preview cancelled")
    plan["target_snapshot"] = dict(label=observation.get("label"), raw_left_xyz_m=list(raw),
                                   pixel_rectified_uv=observation.get("pixel_rectified_uv"),
                                   camera_request_monotonic_s=observation.get("capture_monotonic_s"))
    for field in ("eye_size_wh", "camera_serial", "factory_sha256", "camera_mount_source", "camera_mount_profile",
                  "camera_mount_profile_sha256", "nominal_lift_m", "nominal_lift_url", "T_base_from_raw_left"):
        if field in observation:
            plan["target_snapshot"][field] = observation[field]
    plan["encoder_monotonic_s"] = stamp
    plan["scope"] = "Read-only URDF preview using the confirmed stereo surface and current stationary encoders. Requires the base, lift and object to stay fixed between detection and planning."
    return plan
