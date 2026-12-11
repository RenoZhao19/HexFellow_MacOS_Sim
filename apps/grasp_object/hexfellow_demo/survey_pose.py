"""Measure the mounted ZED's raw-left-camera to Maver base transform with stationary marks.

Run capture once with the base parked and the lift at its measured encoder height.
Survey the centers of labeled crosses in robot-base XYZ, in metres. Spread the
fit marks across the work area. Reserve separate check marks before fitting.
A check mark on a block also tests height away from the tabletop.

Use pick to click each named center in both saved eye images, then solve with the
maximum position error allowed for the grasp. Supply an independently checked
near/far optical depth interval. The output is a new calibration file for review.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from .uvc_camera import (CalibratedStereo, _next_frame, _open_capture, _preview_format,
                         capture_helper, factory_stereo_parameters)


def _save_new(path, contents):
    """Publish the complete file atomically and preserve existing files."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.flush()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _json(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()


@contextmanager
def _lift_height(lift_m):
    if lift_m is not None:
        if not math.isfinite(lift_m):
            raise ValueError("Supply the stationary lift encoder height in metres")
        yield lambda: lift_m
        return
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
    from .physical_site import panel_endpoint
    from .position_pick import stationary_lift
    root = Path(__file__).resolve().parents[3]
    panel = json.loads((root / "configs/local/panel.json").read_text())
    mapping = RobotMapping.load(root / panel["mapping"])
    with stationary_lift(panel_endpoint(panel, "lift"), mapping, .002) as monitor:
        yield lambda: monitor.read()[1]


def capture(folder, factory_path, device, lift_m):
    import cv2
    if folder.exists():
        raise FileExistsError(f"Use a new capture directory: {folder}")
    with capture_helper() as exe:
        rows = subprocess.check_output([exe, "devices"], text=True).splitlines()
        uid, name, size = _preview_format(rows, device, None)
        optical = factory_stereo_parameters(factory_path, size)
        with _open_capture(exe, uid, name, size) as camera, _lift_height(lift_m) as height:
            before = height()
            for _ in range(8):
                _, pair = _next_frame(camera, size)
                if pair is not None:
                    break
            else:
                raise RuntimeError("No fresh synchronized stereo pair received")
            lift_m = height()
            if abs(lift_m - before) > .002:
                raise RuntimeError("The lift moved during the stereo capture")
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(pair, cv2.COLOR_BGRA2BGR))
    if not ok:
        raise RuntimeError("Could not encode the stereo pair")
    png = encoded.tobytes()
    metadata = dict(device_uid=uid, device_name=name, lift_m=lift_m, optics=optical,
                    factory_file=factory_path.name,
                    factory_sha256=hashlib.sha256(factory_path.read_bytes()).hexdigest(),
                    image_sha256=hashlib.sha256(png).hexdigest())
    folder.mkdir()
    try:
        _save_new(folder / "pair.png", png)
        _save_new(folder / "capture.json", _json(metadata))
    except BaseException:
        (folder / "pair.png").unlink(missing_ok=True)
        folder.rmdir()
        raise
    print(f"Saved the synchronized stereo pair and capture settings in {folder}")


def read_capture(folder):
    import cv2
    import numpy as np
    metadata = json.loads((folder / "capture.json").read_text())
    raw = (folder / "pair.png").read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["image_sha256"]:
        raise ValueError("Stereo image no longer matches its capture metadata")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    w, h = metadata["optics"]["eye_size_wh"]
    if image is None or image.shape[:2] != (h, 2*w):
        raise ValueError("Image size differs from native side-by-side capture")
    return metadata, image


def _click(title, view):
    import cv2
    clicked = []

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x, y))

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(title, mouse)
        cv2.imshow(title, view)
        while not clicked:
            if cv2.waitKey(25) == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Point selection cancelled")
        return clicked[0]
    finally:
        cv2.destroyWindow(title)
        cv2.waitKey(1)


def _pick_eye(image, eye, name):
    import cv2
    import numpy as np
    x, y = _click(f"{name} | {eye} eye | click near the cross (Esc cancels)", image)
    height, width = image.shape[:2]
    x0, y0 = max(0, x-45), max(0, y-45)
    detail = image[y0:min(height,y+46), x0:min(width,x+46)]
    scale = 5
    xx, yy = _click(f"{name} | {eye} detail | click the center (Esc cancels)",
                    cv2.resize(detail, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
    # OpenCV resize maps output pixel centers to source coordinates at half-pixel offsets.
    return [float(np.clip(x0+(xx+.5)/scale-.5, 0, width-1)),
            float(np.clip(y0+(yy+.5)/scale-.5, 0, height-1))]


def pick(folder, fit, check, output):
    if output.exists():
        raise FileExistsError(f"Use a new point file: {output}")
    meta, pair = read_capture(folder)
    w = meta["optics"]["eye_size_wh"][0]
    marks = []
    names = set()
    for role, rows in (("fit", fit), ("check", check)):
        for name, x, y, z in rows:
            point = [float(v) for v in (x, y, z)]
            if name in names or not all(map(math.isfinite, point)):
                raise ValueError("Supply unique mark names and finite base XYZ coordinates in metres")
            names.add(name)
            marks.append(dict(name=name, role=role, base_xyz_m=point))
    if len(fit) < 3 or not check:
        raise ValueError("Supply at least three fit marks and a separate check mark")
    for mark in marks:
        print(f"Select {mark['name']} in each eye. Click near it, then click its exact center in the zoom.", flush=True)
        mark["left_uv"] = _pick_eye(pair[:, :w], "left", mark["name"])
        mark["right_uv"] = _pick_eye(pair[:, w:], "right", mark["name"])
    _save_new(output, _json(dict(image_sha256=meta["image_sha256"], marks=marks)))
    print(f"Saved named pixel pairs and survey coordinates in {output}")


def _triangulate(optics, left, right, max_reprojection_px):
    import cv2
    import numpy as np
    eye_size = np.asarray(optics["eye_size_wh"])
    normalized = []
    for eye, uv in (("left", left), ("right", right)):
        if np.any(uv < 0) or np.any(uv >= eye_size):
            raise ValueError(f"{eye.title()} eye coordinates must be inside its native image")
        camera = np.asarray(optics[f"K_{eye}"], float)
        distortion = np.asarray(optics[f"D_{eye}"], float)
        normalized.append(cv2.undistortPoints(uv[:, None, :], camera, distortion)[:, 0, :].T)
    rotation = np.asarray(optics["R_right_from_left"], float)
    translation = np.asarray(optics["t_right_from_left_m"], float)
    homogeneous = cv2.triangulatePoints(np.eye(3, 4), np.column_stack((rotation, translation)), *normalized)
    if np.any(np.abs(homogeneous[3]) < 1e-10):
        raise ValueError("A paired mark has unmeasurable disparity")
    raw = (homogeneous[:3] / homogeneous[3]).T
    error = np.zeros(len(raw))
    for eye, points, observed in (("left", raw, left), ("right", raw @ rotation.T + translation, right)):
        if not np.isfinite(points).all() or np.any(points[:,2] <= 0):
            raise ValueError("A match triangulated behind the cameras. Check eye order and mark labels")
        projected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3),
                                         np.asarray(optics[f"K_{eye}"]), np.asarray(optics[f"D_{eye}"]))
        error = np.maximum(error, np.linalg.norm(projected[:, 0, :] - observed, axis=1))
    if np.any(error > max_reprojection_px):
        raise ValueError(f"Stereo pixel agreement failed; largest residual {error.max():.2f} px")
    return raw, error


def solve(metadata, document, depth_range, max_error_mm, max_reprojection_px):
    import numpy as np
    if not all(math.isfinite(v) and v > 0 for v in (max_error_mm, max_reprojection_px)):
        raise ValueError("Supply positive finite position and reprojection error tolerances")
    if document["image_sha256"] != metadata["image_sha256"]:
        raise ValueError("Landmarks were selected from a different stereo capture")
    rows = document["marks"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply the labeled fit and independent check marks")
    names = [r["name"] for r in rows]
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Mark names must be unique nonempty strings")
    roles = [r["role"] for r in rows]
    fit = np.array([r == "fit" for r in roles], dtype=bool)
    if any(r not in ("fit","check") for r in roles) or fit.sum() < 3 or fit.all():
        raise ValueError("Supply at least three fit marks and a separate check mark")
    arrays = []
    for field, width in (("base_xyz_m",3), ("left_uv",2), ("right_uv",2)):
        value = np.asarray([row[field] for row in rows], dtype=float)
        if (value.shape != (len(rows),width) or not np.isfinite(value).all()
                or len(np.unique(value, axis=0)) != len(value)):
            raise ValueError(f"Supply distinct finite {field} values for each mark")
        arrays.append(value)
    base, left, right = arrays
    raw, px_error = _triangulate(metadata["optics"], left, right, max_reprojection_px)
    source, destination = raw[fit], base[fit]
    raw_center, base_center = source.mean(axis=0), destination.mean(axis=0)
    a, b = source - raw_center, destination - base_center
    tol_m = max_error_mm / 1000
    for centered in (a, b):
        spread = np.linalg.svd(centered, compute_uv=False)
        if spread[1]/math.sqrt(len(centered)) <= max(tol_m, spread[0]/math.sqrt(len(centered))*.01):
            raise ValueError("Spread the fit marks in two directions relative to the requested tolerance")
    # Proper rigid least-squares fit, with scale fixed by the stereo baseline.
    U, _, Vt = np.linalg.svd(a.T @ b)
    sign = -1. if np.linalg.det(Vt.T @ U.T) < 0 else 1.
    rotation = Vt.T @ np.diag([1., 1., sign]) @ U.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = base_center - rotation @ raw_center
    predicted = raw @ rotation.T + transform[:3, 3]
    errors_mm = np.linalg.norm(predicted - base, axis=1)*1000
    results = [dict(name=name, role=role, base_xyz_measured_m=target.tolist(),
                    base_xyz_predicted_m=prediction.tolist(), error_mm=round(float(err), 3),
                    max_stereo_reprojection_px=round(float(pix), 3))
               for name, role, target, prediction, err, pix in zip(names, roles, base, predicted, errors_mm, px_error)]
    if np.any(errors_mm > max_error_mm):
        details = ", ".join(f"{r['name']} ({r['role']}) {r['error_mm']:.1f} mm" for r in results)
        raise ValueError(f"Base-frame error exceeds {max_error_mm:g} mm: {details}")
    calibration = dict(metadata["optics"], device_uid=metadata["device_uid"], device_name=metadata["device_name"],
                       lift_m=metadata["lift_m"], T_base_from_left_raw=transform.tolist(),
                       usable_depth_range_m=list(depth_range),
                       survey=dict(capture_sha256=metadata["image_sha256"], factory_file=metadata["factory_file"],
                                   factory_sha256=metadata["factory_sha256"], max_error_mm=max_error_mm,
                                   max_reprojection_px=max_reprojection_px, marks=results))
    CalibratedStereo(calibration)  # Confirm the panel can load this exact geometry and interval.
    return calibration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    take = commands.add_parser("capture", help="Save a raw synchronized stereo pair; camera access only")
    take.add_argument("folder", type=Path, help="New survey directory under an existing parent")
    take.add_argument("--factory", type=Path, required=True, help="Factory SN*.conf for the installed ZED")
    height = take.add_mutually_exclusive_group(required=True)
    height.add_argument("--read-lift", action="store_true", help="Read the live stationary Theta encoder from the panel configuration")
    height.add_argument("--lift-m", type=float, help="Stationary lift encoder reading in metres")
    take.add_argument("--device", default="ZED 2i", help="AVFoundation ZED name or unique ID")
    choose = commands.add_parser("pick", help="Click the same named cross center in each eye, using an offline pair")
    choose.add_argument("folder", type=Path, help="Directory created by capture")
    for arg in ("--fit", "--check"):
        choose.add_argument(arg, nargs=4, action="append", required=True, metavar=("NAME","X","Y","Z"),
                            help="Repeat for each named mark, XYZ in robot-base metres")
    choose.add_argument("--output", type=Path, help="New point JSON (defaults to FOLDER/marks.json)")
    fit = commands.add_parser("solve", help="Fit and check the base-frame transform offline; writes no panel settings")
    fit.add_argument("folder", type=Path, help="Directory created by capture")
    fit.add_argument("--marks", type=Path, help="Marks JSON (defaults to FOLDER/marks.json)")
    fit.add_argument("--max-error-mm", type=float, required=True, help="Largest allowed base position error")
    fit.add_argument("--max-reprojection-px", type=float, default=1.5,
                     help="Largest allowed raw pixel reprojection error in either eye (default 1.5)")
    fit.add_argument("--verified-depth-range-m", nargs=2, type=float, required=True, metavar=("NEAR","FAR"),
                     help="Independently verified optical depths for this setup, in metres")
    fit.add_argument("--output", type=Path, required=True, help="New stereo calibration JSON for review")
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            capture(args.folder, args.factory, args.device, args.lift_m)
        elif args.command == "pick":
            pick(args.folder, args.fit, args.check, args.output or args.folder/"marks.json")
        else:
            meta, _ = read_capture(args.folder)
            marks = json.loads((args.marks or args.folder/"marks.json").read_text())
            result = solve(meta, marks, args.verified_depth_range_m, args.max_error_mm, args.max_reprojection_px)
            _save_new(args.output, _json(result))
            for mark in result["survey"]["marks"]:
                print(f"{mark['name']} ({mark['role']}): {mark['error_mm']:.1f} mm")
            print(f"Saved {args.output}. Review the results before choosing this file in the panel.")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
