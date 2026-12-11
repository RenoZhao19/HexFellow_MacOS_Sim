"""Read-only optical target and encoder capture for an offline URDF reach preview."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from .physical_site import panel_endpoint
from .uvc_camera import _next_frame, _open_capture, _preview_format, capture_helper


def _locate_frames(folder, job):
    """Infer in the camera's vision environment from the already synchronized capture."""
    import cv2
    import numpy as np
    from .perception import DeployYoloCamera
    from .uvc_camera import StereoGeometry, _surface_distance, factory_stereo_parameters

    optical = factory_stereo_parameters(job["factory"], job["eye_size_wh"])
    stereo = StereoGeometry(optical, (.35, 5.))
    k = np.asarray(stereo.intrinsics)
    matches = []
    with DeployYoloCamera(None, job["weights"], .25) as detector:
        for index in range(len(job["frames"])):
            packed = np.load(folder / f"pair-{index}.npy", allow_pickle=False)
            rgb, depth = stereo.register(packed)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            boxes = detector._visual_boxes(bgr, job["label"])
            if not boxes:
                continue
            box, confidence, _ = max(boxes, key=lambda item: item[1])
            surface = _surface_distance(depth, k, box)
            if surface is None:
                continue
            # Sample a real matched pixel near the middle of the selected coherent surface.
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            left, top = round(x1 + .30*w), round(y1 + .25*h)
            patch = depth[top:round(y1 + .80*h), left:round(x2 - .30*w)]
            yy, xx = np.nonzero(np.abs(patch-surface.depth_m) <= .025)
            if not len(yy):
                continue
            u, v = xx + left, yy + top
            i = np.argmin((u - (x1+x2)/2)**2 + (v - (y1+.55*h))**2)
            u, v = int(u[i]), int(v[i])
            z = float(depth[v,u])
            rectified = np.array([(u-k[0,2])*z/k[0,0], (v-k[1,2])*z/k[1,1], z])
            raw = stereo.raw_from_rectified[:3,:3] @ rectified
            matches.append(dict(frame=index, raw_left_xyz_m=raw.tolist(), depth_m=z,
                                range_m=float(np.linalg.norm(raw)), confidence=float(confidence),
                                match_count=len(boxes), box_xyxy=list(box), pixels_rectified_uv=[u,v]))
    if len(matches) < 2:
        raise RuntimeError(f"Fewer than two stereo pairs gave a coherent surface on the selected {job['label']}")
    points = np.asarray([row["raw_left_xyz_m"] for row in matches])
    separation = np.linalg.norm(points[:,None,:] - points[None,:,:], axis=2)
    # All successful detections must agree. This rejects switching between different bottles.
    if separation.max() > .03:
        raise RuntimeError("The selected surface moved or the highest-scoring object changed across frames")
    chosen = matches[int(np.argmin(separation.sum(axis=1)))]
    chosen["successful_stereo_pairs"] = len(matches)
    chosen["max_repeat_separation_m"] = float(separation.max())
    chosen["selection"] = "Highest-confidence detection of the requested class per frame; depth-backed surface near its center."
    if job["snapshot"]:
        packed = np.load(folder / f"pair-{chosen['frame']}.npy", allow_pickle=False)
        image = cv2.cvtColor(stereo.rectified_left(packed), cv2.COLOR_BGRA2BGR)
        x1, y1, x2, y2 = np.rint(chosen["box_xyxy"]).astype(int)
        cv2.rectangle(image, (x1,y1), (x2,y2), (40,200,40), 2)
        cv2.drawMarker(image, tuple(chosen["pixels_rectified_uv"]), (0,180,255), cv2.MARKER_CROSS, 13, 2)
        if not cv2.imwrite(str(folder / "selected.jpg"), image):
            raise RuntimeError("Could not encode the target snapshot")
    return chosen


def _capture_with_encoders(camera, eye_size, cfg, root, *, save_brackets=False):
    import numpy as np
    from hexfellow_deploy.robotics.hardware.position_stream import (
        MAX_START_VELOCITY_RAD_S, TargetSample, run_stream_hardware,
    )
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
    from .position_pick import stationary_lift

    mapping_path = root / cfg["mapping"]
    mapping = RobotMapping.load(mapping_path)
    if not mapping.effective_review.get("mapping_checked"):
        raise ValueError("A reviewed X7 mapping is required to interpret the arm encoders")
    def take_pairs():
        pairs = []
        for _ in range(8):
            start, pair = _next_frame(camera, eye_size)
            if pair is not None:
                pairs.append((start, monotonic(), pair))
                if len(pairs) == 4:
                    return pairs
        raise RuntimeError("Could not acquire four fresh synchronized ZED stereo pairs")

    future = sample = None
    encoders = []
    done = False
    with stationary_lift(panel_endpoint(cfg, "lift"), mapping, .002) as lift, ThreadPoolExecutor(1) as worker:
        def collect(frames, *, now, **_):
            nonlocal future, sample, done
            arms = [frames[s] for s in ("left", "right")]
            if any(not a["row"]["calibrated"] or a["row"]["session_holder"] for a in arms):
                raise RuntimeError("Both X7 arms must have calibrated encoders and be unowned")
            if any(np.max(np.abs(a["qdot"])) > MAX_START_VELOCITY_RAD_S for a in arms):
                raise RuntimeError("An X7 arm moved during the preview capture")
            lift_stamp, height = lift.read()
            stamps = [lift_stamp, *(a["row"]["received"] for a in arms)]
            if not 0 <= now-min(stamps) < .1:
                raise RuntimeError("Stale encoder reading during camera capture")
            joints = np.concatenate([a["q"] for a in arms])
            if encoders and np.max(np.abs(joints-encoders[0][2])) > .01:
                raise RuntimeError("The parked joint configuration changed during the capture")
            encoders.append((min(stamps), max(stamps), joints.copy(), height))
            sample = TargetSample(min(stamps), joints)
            if future is None:
                future = worker.submit(take_pairs)
            elif future.done():
                done = min(stamps) >= future.result()[-1][1]

        config = SimpleNamespace(arms=("left","right"), pilot=False, execute=False,
                                 left_url=panel_endpoint(cfg,"left"), right_url=panel_endpoint(cfg,"right"),
                                 mapping=mapping_path, expected_mapping_sha256=mapping.sha256,
                                 observe_motion=True, shadow_period_s=.02, max_seconds=8.,
                                 poll=lambda: ("finish",) if done else ())
        result = run_stream_hardware(config, SimpleNamespace(on_feedback=collect, latest=lambda: sample))
    if not done or not result["completed"]:
        raise RuntimeError(result.get("failure") or f"Could not pair stationary encoders and stereo: {result['problems']}")
    pairs = future.result()
    observations = []
    for start, finish, _ in pairs:
        if finish-start > .20:
            raise RuntimeError("Camera capture window exceeded 200 ms")
        center = (start+finish)/2
        early, late, joints, height = min(encoders, key=lambda e: abs((e[0]+e[1])/2-center))
        if max(abs(early-center),abs(late-center)) > .10:
            raise RuntimeError("No fresh X7 and lift encoders near the stereo capture")
        observations.append(dict(joints_rad=joints.tolist(), lift_m=float(height), camera_request_s=start,
                                 camera_received_s=finish, encoder_earliest_s=early, encoder_latest_s=late))
        if save_brackets:
            before = [row for row in encoders if row[1] <= start and start-row[0] <= .1]
            after = [row for row in encoders if row[0] >= finish and row[1]-finish <= .1]
            if before and after:
                observations[-1]["bracket"] = [
                    dict(earliest_s=lo, latest_s=hi, joints_rad=q.tolist(), lift_m=float(h))
                    for lo, hi, q, h in (before[-1], after[0])]

    return pairs, observations, mapping.sha256


def capture_nominal_inputs(root, *, label="bottle", snapshot_path=None):
    """Capture synchronized ZED/X7/Theta inputs using the robot repo's interpreter.

    Returns raw_left_xyz_m, 14 mapped joints_rad (left then right), lift_m and capture provenance.
    The optional snapshot_path must be a new file. Only a local read-only SDK shadow session runs.
    """
    import numpy as np
    root = Path(root).resolve()
    app = root/"apps/grasp_object"
    panel = json.loads((root/"configs/local/panel.json").read_text())
    weights = app/panel.get("grasp_weights","models/yolo11n.pt")
    factory = (app/panel["grasp_uvc_factory_calibration"]).resolve()
    if not factory.is_file() or not weights.is_file():
        raise ValueError("Missing configured factory camera calibration or YOLO weights")
    with capture_helper() as exe:
        devices = subprocess.check_output([exe,"devices"],text=True).splitlines()
        uid, name, size = _preview_format(devices,panel.get("grasp_uvc_device","ZED 2i"), None)
        with _open_capture(exe,uid,name,size) as camera:
            pairs, frames, mapping_hash = _capture_with_encoders(camera,size,panel,root)
    with TemporaryDirectory(prefix="hexfellow-nominal-preview-") as temp:
        folder=Path(temp)
        job=dict(factory=str(factory), weights=str(weights), eye_size_wh=list(size),
                 label=label, frames=frames, snapshot=snapshot_path is not None)
        (folder/"job.json").write_text(json.dumps(job))
        for index, (_, _, pair) in enumerate(pairs):
            np.save(folder/f"pair-{index}.npy",pair,allow_pickle=False)
        subprocess.run([str(app/".vision-venv/bin/python"),"-m","hexfellow_demo.nominal_input",str(folder)],
                       cwd=app,env=dict(os.environ, YOLO_CONFIG_DIR=str(app/".vision-cache")),
                       check=True,timeout=90)
        selected=json.loads((folder/"selected.json").read_text())
        if snapshot_path is not None:
            with Path(snapshot_path).open("xb") as output:
                output.write((folder/"selected.jpg").read_bytes())
    return dict(**frames[selected["frame"]], **selected, label=label, device_name=name,
                device_uid=uid, eye_size_wh=list(size), factory_file=factory.name,
                joint_order="left J1..J7 then right J1..J7", mapping_sha256=mapping_hash,
                encoder_mode="read-only", optical_frame="raw left optical")


if __name__ == "__main__":
    # This subprocess only processes a saved camera batch using the vision interpreter.
    folder = Path(sys.argv[1])
    selected = _locate_frames(folder, json.loads((folder/"job.json").read_text()))
    (folder/"selected.json").write_text(json.dumps(selected, allow_nan=False))
