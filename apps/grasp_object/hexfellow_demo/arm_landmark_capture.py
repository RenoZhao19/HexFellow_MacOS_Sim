"""Observe natural robot landmarks using a raw stereo pair and bracketed arm encoders."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from .nominal_preview import URDF
from .survey_pose import _json, _pick_eye, _save_new, read_capture

ROOT = Path(__file__).resolve().parents[3]
ANCHORS = "calibration/artifacts/reference/camera-calibration/landmark-points.json"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bracketed_joints(frame):
    from .nominal_preview import _vector

    before, after = frame["bracket"]
    start, end = frame["camera_request_s"], frame["camera_received_s"]
    times = [before["earliest_s"], before["latest_s"], start, end,
             after["earliest_s"], after["latest_s"]]
    if (not np.isfinite(times).all() or times != sorted(times) or end-start > .20
            or start-times[0] > .10 or times[-1]-end > .10):
        raise ValueError("Need fresh stationary encoders bracketing the stereo exposure")
    q0 = _vector(before["joints_rad"], 14, "Before-capture encoders")
    q1 = _vector(after["joints_rad"], 14, "After-capture encoders")
    z0, z1 = float(before["lift_m"]), float(after["lift_m"])
    if not np.isfinite([z0,z1]).all() or np.max(np.abs(q1-q0)) > .01 or abs(z0-z1) > .002:
        raise ValueError("Robot pose changed across the stereo exposure")
    return (q0+q1)/2, (z0+z1)/2


def capture(output, root=ROOT):
    import cv2
    from .nominal_input import _capture_with_encoders
    from .uvc_camera import _open_capture, _preview_format, capture_helper, factory_stereo_parameters

    if output.exists():
        raise FileExistsError(f"Select a new capture folder: {output}")
    panel = json.loads((root/"configs/local/panel.json").read_bytes())
    factory = root/"apps/grasp_object"/panel["grasp_uvc_factory_calibration"]
    with capture_helper() as exe:
        devices = subprocess.check_output([exe, "devices"], text=True).splitlines()
        uid, name, size = _preview_format(devices, panel.get("grasp_uvc_device", "ZED 2i"), None)
        optics = factory_stereo_parameters(factory, size)
        with _open_capture(exe,uid,name,size) as camera:
            pairs, frames, mapping = _capture_with_encoders(camera, size, panel, root, save_brackets=True)
    for (_, _, pair), frame in zip(pairs, frames, strict=True):
        if "bracket" in frame:
            _, lift = _bracketed_joints(frame)
            break
    else:
        raise ValueError("No camera exposure bracketed by fresh encoder samples. Repeat the stationary capture.")
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(pair, cv2.COLOR_BGRA2BGR))
    if not ok:
        raise RuntimeError("Could not encode the raw stereo pair")
    image = encoded.tobytes()
    doc = dict(device_uid=uid, device_name=name, lift_m=float(lift), optics=optics,
               factory_file=factory.name, factory_sha256=_sha(factory),
               urdf=URDF, urdf_sha256=_sha(root/URDF), mapping_sha256=mapping,
               encoder_frame=frame, image_sha256=hashlib.sha256(image).hexdigest())
    output.mkdir()
    try:
        _save_new(output/"pair.png", image)
        _save_new(output/"capture.json", _json(doc))
    except BaseException:
        (output/"pair.png").unlink(missing_ok=True)
        (output/"capture.json").unlink(missing_ok=True)
        output.rmdir()
        raise


def references(root, ids, site_refs):
    if site_refs is None:
        path = root/ANCHORS
        archive = json.loads(path.read_bytes())
        rows = []
        for key in ids:
            if key not in archive["model_anchors"]:
                raise ValueError(f"Unknown archived feature {key}")
            anchor = archive["model_anchors"][key]
            rows.append(dict(name=archive["features"][key], frame=anchor["body_name"],
                             xyz_m=anchor["p_body_local"], feature_id=key))
        return rows, dict(reference_quality="diagnostic_only", reference_sha256=_sha(path),
                          reference_source=ANCHORS, reference_note=archive["status"])
    doc = json.loads(site_refs.read_bytes())
    source = doc.get("source")
    if not isinstance(source,str) or not source.strip() or doc.get("physically_identified") is not True:
        raise ValueError("Supply a reference source and confirm physically_identified for the installed landmarks")
    return doc["landmarks"], dict(reference_quality="independent_measured_geometry",
                                  reference_sha256=_sha(site_refs), reference_source=source,
                                  reference_note="Operator identified physical features and independently reviewed their CAD or measured link-frame coordinates.")


def base_points(urdf, joints, lift, rows):
    import qpsolvers  # Deployment native-library import order.
    import pinocchio as pin
    from hexfellow_deploy.robot.joints import JOINTS

    if not rows or any(not isinstance(row.get("name"),str) or not row["name"].strip() for row in rows):
        raise ValueError("Provide at least one named visible robot landmark")
    if len(set(row["name"] for row in rows)) != len(rows):
        raise ValueError("Use distinct landmark names")
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    q = pin.neutral(model)
    for name, angle in zip(JOINTS, (lift, *joints), strict=True):
        q[model.joints[model.getJointId(name)].idx_q] = angle
    pin.framesForwardKinematics(model,data,q)
    points = []
    for row in rows:
        local = np.asarray(row["xyz_m"], dtype=float)
        frame = row["frame"]
        if not isinstance(frame,str) or not model.existFrame(frame) or local.shape != (3,) or not np.isfinite(local).all():
            raise ValueError(f"Check the URDF link and finite local XYZ for {row['name']}")
        points.append((data.oMf[model.getFrameId(frame)] * local).tolist())
    return points


def pick(folder, ids, site_refs, root=ROOT, *, fit_names=()):
    rows, provenance = references(root,ids,site_refs)
    fit = set(fit_names)
    if fit:
        if site_refs is None:
            raise ValueError("Only independently identified physical references can be used to fit")
        names = {row["name"] for row in rows}
        if len(fit) != len(fit_names) or not fit <= names:
            raise ValueError("List distinct --fit names present in the reference file")
        if len(fit) < 3 or not names-fit:
            raise ValueError("Choose at least three fit references and leave a separate reference for checking")
    output = folder/("diagnostic_marks.json" if site_refs is None else "marks.json")
    if output.exists():
        raise FileExistsError(f"Point file already exists: {output}")
    meta, pair = read_capture(folder)
    if meta.get("urdf") != URDF or _sha(root/URDF) != meta.get("urdf_sha256"):
        raise ValueError("The captured forward-kinematics model differs from this checkout")
    joints, lift = _bracketed_joints(meta["encoder_frame"])
    if abs(lift-meta["lift_m"]) > 1e-9:
        raise ValueError("Lift differs from the original encoder bracket")
    points = base_points(root/URDF,joints,lift,rows)
    width = meta["optics"]["eye_size_wh"][0]
    marks = []
    for row, xyz in zip(rows, points, strict=True):
        name = row["name"]
        print(f"Select the exact same physical point for {name} in both raw eyes.")
        marks.append(dict(name=name, role="fit" if name in fit else "check", base_xyz_m=xyz, landmark=row,
                          left_uv=_pick_eye(pair[:,:width], "left", name),
                          right_uv=_pick_eye(pair[:,width:], "right", name)))
    _save_new(output, _json(dict(image_sha256=meta["image_sha256"], marks=marks, **provenance,
                                 capture_sha256=_sha(folder/"capture.json"))))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd",required=True)
    take = sub.add_parser("capture", help="Record a stationary ZED pair and unowned X7/Theta feedback")
    take.add_argument("folder",type=Path)
    choose = sub.add_parser("pick",help="Click named features in an existing capture")
    choose.add_argument("folder",type=Path)
    choose.add_argument("--fit", action="append", default=[], metavar="NAME",
                        help="Repeat to designate independent physical references for a new raw-camera fit. "
                             "Unlisted landmarks remain held out. Omit to check the existing candidate.")
    refs = choose.add_mutually_exclusive_group(required=True)
    refs.add_argument("--feature-ids",nargs="+",help="Archive feature IDs (1–10). Diagnostic only.")
    refs.add_argument("--references",type=Path,help="Independent physical reference JSON: source, physically_identified, landmarks [{name, frame, xyz_m}]")
    try:
        args=parser.parse_args(argv)
        if args.cmd=="capture":
            capture(args.folder)
            print(f"Saved stereo pair and bracketed feedback in {args.folder}")
        else:
            print(pick(args.folder, args.feature_ids, args.references, fit_names=args.fit))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1,f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
