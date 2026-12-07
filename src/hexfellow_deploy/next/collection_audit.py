"""Shared admission checks for simulated free-motion NEXT episodes."""
import json

import numpy as np


def inspect_episode(directory, returncode):
    """Reject invalid free-motion evidence without looking at estimator errors."""
    reasons = []
    result = {"duration_s": 0.0, "samples": 0}
    summary_path = directory / "summary.json"
    if returncode:
        reasons.append(f"benchmark exited with code {returncode}")
    if not summary_path.exists():
        return result, reasons + ["missing benchmark summary"]

    summary = json.loads(summary_path.read_text())
    if not summary.get("completed") or summary.get("failure"):
        reasons.append(f"benchmark failure: {summary.get('failure')}")
    contacts = summary.get("contacts")
    if contacts is None:
        reasons.append("missing physics contact/effort audit")
    else:
        if contacts.get("contact_steps") != 0:
            reasons.append("modeled contact occurred or its audit is missing")
        if contacts.get("saturated_steps") != 0:
            reasons.append("actuator torque saturation occurred or its audit is missing")

    checks = summary.get("constraint_checks")
    if checks is None:
        reasons.append("missing joint constraint checks")
    else:
        for key in ("reference_position_margin_rad", "measured_position_margin_rad"):
            if key not in checks or not np.isfinite(checks[key]) or checks[key] < -1e-6:
                reasons.append(f"joint position limit violation: {key}")
        for key in ("reference_velocity_ratio", "measured_velocity_ratio"):
            if key not in checks or not np.isfinite(checks[key]) or checks[key] > 1.0001:
                reasons.append(f"joint velocity limit violation: {key}")

    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        result.update({key: metadata[key] for key in ("motion_start_s", "motion_end_s")})
    else:
        reasons.append("missing motion timing metadata")

    path = directory / "plant" / "next_data.npz"
    if not path.exists():
        return result, reasons + ["missing NEXT recording; check recorder integration"]
    with np.load(path, allow_pickle=False) as data:
        times = data["time_s"]
        names = data["joint_names"]
        arrays = [data[key] for key in ("q", "qdot", "q_cmd", "tau_motor")]
        if times.ndim != 1 or len(times) < 50 or not np.isfinite(times).all():
            reasons.append("invalid or too-short timestamps")
        elif not np.allclose(np.diff(times), 0.01, atol=1e-6, rtol=0):
            reasons.append("recording is not continuously sampled at 100 Hz")
        else:
            result.update(duration_s=float(times[-1] - times[0]), samples=len(times))
        if names.shape != (14,) or any(array.shape != (len(times), 14) for array in arrays):
            reasons.append("expected 14 synchronized arm joints")
        if not all(np.isfinite(array).all() for array in arrays):
            reasons.append("recording contains nonfinite values")
    return result, reasons
