"""Preview the archived ZED head pose or check it against independent physical references.

The source maps SDK-rectified left optical coordinates to the moving lift. UVC
uses OpenCV factory rectification. Their axis alignment is an approximation
until the complete mapping is checked on the installed camera.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .nominal_preview import URDF, urdf_camera_pose
from .perception import _check_transform
from .survey_pose import _json, _save_new, _triangulate, read_capture
from .uvc_camera import CalibratedStereo, factory_stereo_parameters


LIFT_FRAME = "maver_x4_asm_URDF_link_1"
RECTIFICATION_ASSUMPTION = "Treat SDK and factory OpenCV rectified LEFT axes as aligned."
DEPLOYMENT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILE = DEPLOYMENT / "calibration/config/camera/camera_parameters_20261008.json"


def _positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


@dataclass(frozen=True, eq=False)
class Candidate:
    serial: str
    profile_sha256: str
    factory_sha256: str
    factory_name: str
    optics: dict
    rectified_from_raw: np.ndarray
    lift_from_optical: np.ndarray
    source_status: str
    source_accepted: bool

    @classmethod
    def load(cls, profile_path, factory_path, eye_size_wh):
        """Read a serial-bearing head calibration snapshot and matching native optics."""
        import cv2

        profile_path = Path(profile_path)
        factory_path = Path(factory_path)
        source = profile_path.read_bytes()
        head = json.loads(source)["cameras"]["head"]
        serial = head["serial"]
        if (not isinstance(serial, str) or not serial.isdecimal() or
                factory_path.name != f"SN{serial}.conf"):
            raise ValueError("Head profile serial must match the ZED factory SN<number>.conf filename")
        if (head.get("model") != "ZED 2i" or head.get("parent_frame") != LIFT_FRAME or
                head.get("camera_frame") != "zed_left_camera_frame_optical" or
                head.get("intrinsics", {}).get("view") != "SDK rectified LEFT" or
                head.get("calibration_type") != "eye_to_hand_relative_to_moving_lift"):
            raise ValueError("Expected ZED 2i SDK rectified LEFT optical to moving lift calibration")
        matrix = head["T_parent_from_optical"]
        _check_transform(matrix)
        if (not isinstance(head.get("status"), str) or not head["status"] or
                type(head.get("calibration_accepted")) is not bool):
            raise ValueError("Missing head calibration source status or acceptance annotation")
        if len(eye_size_wh) != 2 or any(type(v) is not int for v in eye_size_wh):
            raise ValueError("Supply the native eye size as two integers")
        optics = factory_stereo_parameters(factory_path, eye_size_wh)
        args = [np.asarray(optics[k], float) for k in ("K_left", "D_left", "K_right", "D_right",
                                                        "R_right_from_left", "t_right_from_left_m")]
        if any(not np.isfinite(a).all() for a in args):
            raise ValueError("Non-finite ZED factory optical parameters")
        if args[0][0, 0] <= 0 or args[0][1, 1] <= 0 or args[2][0, 0] <= 0 or args[2][1, 1] <= 0:
            raise ValueError("Invalid ZED factory focal lengths")
        if not .10 <= np.linalg.norm(args[5]) <= .14 or args[5][0] >= 0:
            raise ValueError("Invalid ZED factory baseline in metres")
        rectified_from_raw = np.eye(4)
        rectified_from_raw[:3, :3] = cv2.stereoRectify(
            *args[:4], tuple(eye_size_wh), *args[4:], flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)[0]
        _check_transform(rectified_from_raw.tolist())
        return cls(serial, sha256(source).hexdigest(), sha256(factory_path.read_bytes()).hexdigest(),
                   factory_path.name, optics, rectified_from_raw, np.asarray(matrix, float),
                   head["status"], head["calibration_accepted"])

    def base_from_raw(self, urdf_path, lift_m):
        """Return base←raw-left for this lift height for candidate review and verification."""
        from hexfellow_deploy.control.lift_limits import FIXED_LIFT_MAX_M, FIXED_LIFT_RANGE_ROUNDING_MAX_M

        if (type(lift_m) not in (int, float) or not isfinite(lift_m) or
                not -FIXED_LIFT_RANGE_ROUNDING_MAX_M <= lift_m <= FIXED_LIFT_MAX_M + FIXED_LIFT_RANGE_ROUNDING_MAX_M):
            raise ValueError("Expected a measured stationary lift encoder height in its operating range")
        base_from_lift = urdf_camera_pose(urdf_path, LIFT_FRAME, lift_m)
        return base_from_lift @ self.lift_from_optical @ self.rectified_from_raw


def _observations(candidate, meta, marks, max_reprojection_px):
    if (meta.get("factory_file") != candidate.factory_name or
            meta.get("factory_sha256") != candidate.factory_sha256 or
            meta.get("optics") != candidate.optics):
        raise ValueError("Capture factory calibration or native optics differ from the supplied serial profile")
    uid, name = meta.get("device_uid"), meta.get("device_name")
    if (not isinstance(uid, str) or not uid.strip() or not isinstance(name, str) or
            "zed 2i" not in name.lower()):
        raise ValueError("Expected the captured ZED 2i name and AVFoundation device ID")
    if not meta.get("image_sha256") or marks.get("image_sha256") != meta["image_sha256"]:
        raise ValueError("Reference pixels do not belong to this capture")
    if marks.get("reference_quality") == "diagnostic_only":
        raise ValueError("Diagnostic-only model correspondences cannot verify a physical camera profile")
    rows = marks["marks"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply physical references for each capture")
    names = [r["name"] for r in rows]
    if (any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(rows)
            or any(r.get("role") not in ("fit", "check") for r in rows)):
        raise ValueError("Give references unique names per capture and valid fit/check roles")
    coords = []
    for key, width in (("base_xyz_m", 3), ("left_uv", 2), ("right_uv", 2)):
        points = np.asarray([row[key] for row in rows])
        if (points.shape != (len(rows), width) or points.dtype.kind not in "ifu" or
                not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(rows)):
            raise ValueError(f"Expected distinct finite reference coordinates in {key}")
        coords.append(points.astype(float))
    base, left, right = coords
    raw, reprojection = _triangulate(candidate.optics, left, right, max_reprojection_px)
    return base, raw, reprojection


def verify_captures(candidate, captures, depth_range, max_error_mm, max_reprojection_px, urdf_path):
    """Verify the exact exported matrix on all references and poses. No parameters are fitted."""
    from .remote_camera import MAX_LIFT_DIFFERENCE_M

    if not all(_positive(n) for n in (max_error_mm, max_reprojection_px)):
        raise ValueError("Supply positive finite error tolerances in mm and pixels")
    if (len(depth_range) != 2 or not all(_positive(n) for n in depth_range) or
            depth_range[1] <= depth_range[0]):
        raise ValueError("Supply an independently verified positive increasing optical depth range")
    if not captures:
        raise ValueError("Supply at least one stereo capture with reference observations")
    first = captures[0][0]
    height = first["lift_m"]
    matrix = candidate.base_from_raw(urdf_path, height)
    observations, sources, positions, camera_points = [], [], [], []
    images = set()
    for meta, marks in captures:
        base, raw, px = _observations(candidate, meta, marks, max_reprojection_px)
        if meta["image_sha256"] in images:
            raise ValueError("Each input capture must be distinct")
        images.add(meta["image_sha256"])
        if (meta["device_uid"], meta["device_name"]) != (first["device_uid"], first["device_name"]):
            raise ValueError("Capture series must use the same ZED device")
        lift = meta["lift_m"]
        if type(lift) not in (int, float) or not isfinite(lift) or abs(lift - height) > MAX_LIFT_DIFFERENCE_M:
            raise ValueError("Capture series must use the same parked lift height")
        z = (raw @ candidate.rectified_from_raw[:3, :3].T)[:, 2]
        if np.any(z < depth_range[0]) or np.any(z > depth_range[1]):
            raise ValueError("Reference points lie outside the declared verified rectified optical depth interval")
        estimated = raw @ matrix[:3, :3].T + matrix[:3, 3]
        for row, b, predicted, error_px in zip(marks["marks"], base, estimated, px):
            observations.append(dict(name=row["name"], role=row["role"], capture_sha256=meta["image_sha256"],
                                     base_xyz_measured_m=b.tolist(), base_xyz_predicted_m=predicted.tolist(),
                                     error_mm=float(np.linalg.norm(predicted - b) * 1000.),
                                     max_stereo_reprojection_px=float(error_px)))
        positions.extend(base)
        camera_points.extend(raw)
        sources.append(dict(capture_sha256=meta["image_sha256"], marks_sha256=sha256(_json(marks)).hexdigest(),
                            reference_quality=marks.get("reference_quality", "surveyed_base_points"), lift_m=lift))
    if len(observations) < 3:
        raise ValueError("Supply at least three distinct spread-out base references including a check")
    if not any(row["role"] == "check" for row in observations):
        raise ValueError("Include an independent check reference")
    for points in map(np.asarray, (positions, camera_points)):
        spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False) / np.sqrt(len(points))
        if spread[1] <= max(max_error_mm / 1000., spread[0] * .01):
            raise ValueError("References must span two dimensions of the pickup area at the requested tolerance")
    if any(not isfinite(row["error_mm"]) or row["error_mm"] > max_error_mm for row in observations):
        detail = ", ".join(f"{r['name']} {r['error_mm']:.1f} mm" for r in observations)
        raise ValueError(f"Candidate exceeds the {max_error_mm:g} mm base error limit: {detail}")
    evidence = dict(serial=candidate.serial, source_status=candidate.source_status,
                    source_calibration_accepted=candidate.source_accepted,
                    urdf_sha256=sha256(Path(urdf_path).read_bytes()).hexdigest(),
                    profile_sha256=candidate.profile_sha256, factory_sha256=candidate.factory_sha256,
                    captures=sources, rectification_assumption=RECTIFICATION_ASSUMPTION, lift_frame=LIFT_FRAME,
                    max_error_mm=max_error_mm, max_reprojection_px=max_reprojection_px, references=observations)
    result = dict(candidate.optics, device_uid=first["device_uid"], device_name=first["device_name"],
                  lift_m=height, usable_depth_range_m=list(depth_range), T_base_from_left_raw=matrix.tolist(),
                  head_mount_validation=evidence)
    CalibratedStereo(result)
    return result


def verify(candidate, meta, marks, depth_range, max_error_mm, max_reprojection_px, urdf_path):
    return verify_captures(candidate, [(meta, marks)], depth_range, max_error_mm, max_reprojection_px, urdf_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="Check the unchanged lift-to-camera transform offline")
    check.add_argument("capture", type=Path, nargs="+", help="Stereo capture folders at a common parked lift height")
    check.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="Upstream consolidated camera snapshot")
    check.add_argument("--factory", type=Path, required=True, help="Factory calibration for the captured ZED")
    check.add_argument("--marks", type=Path, help="Independent base XYZ and raw pixels in each eye (default marks.json)")
    check.add_argument("--max-error-mm", type=float, required=True)
    check.add_argument("--max-reprojection-px", type=float, default=1.5)
    check.add_argument("--verified-depth-range-m", type=float, required=True, nargs=2, metavar=("NEAR","FAR"))
    check.add_argument("--output", type=Path, required=True, help="New fixed-lift UVC calibration file")
    args = parser.parse_args(argv)
    try:
        if args.marks and len(args.capture) != 1:
            raise ValueError("For multiple captures place marks.json in each capture directory")
        captures = []
        for folder in args.capture:
            meta, _ = read_capture(folder)
            marks = json.loads((args.marks or folder / "marks.json").read_bytes())
            captures.append((meta, marks))
        candidate = Candidate.load(args.profile, args.factory, captures[0][0]["optics"]["eye_size_wh"])
        result = verify_captures(candidate, captures, args.verified_depth_range_m, args.max_error_mm,
                                 args.max_reprojection_px, DEPLOYMENT / URDF)
        _save_new(args.output, _json(result))
        for row in result["head_mount_validation"]["references"]:
            print(f"{row['name']}: {row['error_mm']:.1f} mm")
        print(f"Saved verified fixed-lift profile to {args.output}")
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as err:
        parser.exit(1, f"{err}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
