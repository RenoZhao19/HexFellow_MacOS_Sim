"""Read the four calibration tags from a saved raw ZED pair."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .survey_pose import _json, _save_new, read_capture


def _base_point(forward_right_up_cm):
    values = np.asarray(forward_right_up_cm, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Supply three finite centimetre offsets from the front-left steering pivot")
    return np.array([.212, .140, .1625]) + values * [.01, -.01, .01]


def _tag_centers(image, optics, eye):
    aruco = cv2.aruco
    parameters = aruco.DetectorParameters()
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_4X4_50), parameters)
    corners, ids, _ = detector.detectMarkers(image)
    ids = np.array([], dtype=int) if ids is None else ids.ravel()
    matrix = np.array(optics[f"K_{eye}"], dtype=float)
    distortion = np.array(optics[f"D_{eye}"], dtype=float)
    centers = []
    for marker_id, name in enumerate("ABCD"):
        matches = np.flatnonzero(ids == marker_id)
        if len(matches) != 1:
            raise ValueError(f"{eye.capitalize()} eye sees {len(matches)} copies of {name} "
                             f"(ID {marker_id}). Capture one fully visible sheet in both eyes.")
        # Perspective maps a square's center to its diagonal intersection.
        # Work in undistorted optical coordinates, then restore native pixels for survey_pose.
        normalized = cv2.undistortPoints(corners[matches[0]].astype(float), matrix, distortion)
        homogeneous = np.column_stack([normalized.reshape(4, 2), np.ones(4)])
        diagonal_ac = np.cross(homogeneous[0], homogeneous[2])
        diagonal_bd = np.cross(homogeneous[1], homogeneous[3])
        center = np.cross(diagonal_ac, diagonal_bd)
        if not np.isfinite(center).all() or abs(center[2]) < 1e-12:
            raise ValueError(f"Degenerate corners on tag {name} in the {eye} eye")
        raw, _ = cv2.projectPoints(center / center[2], np.zeros(3), np.zeros(3), matrix, distortion)
        centers.append(raw.reshape(2).tolist())
    return centers


def read_sheet(folder, a_cm, d_cm):
    """A anchors a level axis-aligned print. D is surveyed independently for validation."""
    a, d = _base_point(a_cm), _base_point(d_cm)
    base = [a, a + [.160, 0, 0], a + [0, .140, 0], d]
    meta, pair = read_capture(folder)
    optics = meta["optics"]
    width = optics["eye_size_wh"][0]
    left = _tag_centers(pair[:, :width], optics, "left")
    right = _tag_centers(pair[:, width:], optics, "right")
    marks = [dict(name=name, role="check" if name == "D" else "fit", base_xyz_m=xyz.tolist(),
                  left_uv=l, right_uv=r) for name, xyz, l, r in zip("ABCD", base, left, right)]
    output = folder / "marks.json"
    _save_new(output, _json(dict(image_sha256=meta["image_sha256"], marks=marks)))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New survey_pose capture containing capture.json and pair.png")
    for flag in ("--a-cm", "--d-cm"):
        parser.add_argument(flag, type=float, nargs=3, required=True, metavar=("FORWARD", "RIGHT", "UP"),
                            help="Independent signed centimetres from the front-left pivot to this tag center")
    args = parser.parse_args(argv)
    try:
        output = read_sheet(args.folder, args.a_cm, args.d_cm)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved tags A, B, C and independent check D in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
