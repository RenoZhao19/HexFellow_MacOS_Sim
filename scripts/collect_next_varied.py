"""Collect 10 minutes of varied, continuous MuJoCo motion (8 train / 2 validation).

Save this one file in scripts/. Run from the repository root with your venv:
    python scripts/collect_next_varied.py --output runs/next_varied_v4 --seed 707

Ten 60-second episodes; every episode includes separate-arm broad excursions,
sparse requested-joint pulses, independent per-joint multisine motion, and holds
at nominal, heldout and randomized local poses. Planned joints generate TCP
references through FK, then the existing IK/controller and MuJoCo produce the
MEASURED recordings. Joint references bypass IK/QP; actual motion still depends on MIT tracking.

Uses existing simulation dependencies. No patch, extra helper files, or training.
Headless execution. The original 2-minute comparison set is never read here.
--plan-only prepares trajectories; --resume continues the same immutable plan.
coverage.json / coverage.csv report actual motion and remaining coverage gaps.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)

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

def geometry():
    from hexfellow_deploy.benchmark.run import initial_state
    from hexfellow_deploy.robot.joints import JOINTS
    source = ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
    nodes = {j.attrib["name"]: j for j in ET.parse(source).getroot().findall("joint")}
    lower = np.array([float(nodes[n].find("limit").attrib["lower"]) for n in JOINTS])
    upper = np.array([float(nodes[n].find("limit").attrib["upper"]) for n in JOINTS])
    starts = {p: initial_state(p) for p in ("nominal", "heldout")}
    return list(JOINTS), lower, upper, starts

RADIUS = np.array([.52, .26, .30, .38, .22, .14, .20])
PLANNED_DERIVATIVE_CAPS = np.array([.45, .9, 4.])
PULSE_DERIVATIVE_BOUNDS = np.array([3.81, 32.01, 253.])


def _smooth_transition(u):
    """Septic smoothstep; position through jerk match constant endpoints."""
    x = np.clip(np.asarray(u, dtype=float), 0., 1.)
    y = 1. - x
    return (x**4 * (35. + x * (-84. + x * (70. - 20.*x))),
            140.*x**3*y**3, 420.*x**2*y**2*(1.-2.*x))


def _smooth_pulse(u):
    """Compact C3 bump, max=1, with analytic first and second derivatives."""
    raw = np.asarray(u, dtype=float)
    x = np.clip(raw, 0., 1.)
    y = 1. - x
    valid = (raw > 0.) & (raw < 1.)
    return tuple(np.where(valid, v, 0.) for v in (
        256.*x**4*y**4,
        1024.*x**3*y**3*(1.-2.*x),
        1024.*x**2*y**2*(3.-14.*x+14.*x**2)))


def _scaled_amplitude(amplitude, derivative_bounds):
    """Bound requested velocity, acceleration and jerk before simulation."""
    bounds = np.abs(amplitude)[..., None] * np.asarray(derivative_bounds)
    ratios = np.divide(PLANNED_DERIVATIVE_CAPS, bounds,
                       out=np.ones_like(bounds), where=bounds > 0.)
    scale = np.minimum(1., ratios.min(axis=-1))
    return np.asarray(amplitude) * scale, scale


def _pulse_spec(amplitude, start, duration):
    amplitude = np.asarray(amplitude, dtype=float)
    start = np.broadcast_to(start, amplitude.shape).astype(float)
    duration = np.broadcast_to(duration, amplitude.shape).astype(float)
    bounds = PULSE_DERIVATIVE_BOUNDS / duration[:, None]**np.arange(1, 4)
    scaled, scale = _scaled_amplitude(amplitude, bounds)
    return dict(amplitude=scaled.tolist(), start_s=start.tolist(),
                duration_s=duration.tolist(), planned_amplitude_scale=scale.tolist())


def make_spec(seed, session_index, geo):
    names, lower, upper, starts = geo
    rng = np.random.default_rng(seed)
    posture = "nominal" if session_index % 2 == 0 else "heldout"
    initial = np.asarray(starts[posture], dtype=float).copy()
    center = .5 * (starts["nominal"] + starts["heldout"])
    radii = np.r_[0., RADIUS, RADIUS]
    lo = np.maximum(lower + .055, center-radii)
    hi = np.minimum(upper - .055, center+radii)
    lo[0] = hi[0] = initial[0]
    random_anchor = center + rng.uniform(-.25, .25, 15)*radii
    random_anchor[0] = initial[0]
    anchors = [np.asarray(starts["nominal"]).copy(),
               np.asarray(starts["heldout"]).copy(), random_anchor]
    anchor_names = ["nominal", "heldout", "local_random"]
    anchor_order = rng.permutation(3)
    families = list(rng.permutation(["broad", "sparse", "multisine"]))
    phases = []
    for index, family in enumerate(families):
        anchor_index = int(anchor_order[index])
        anchor = anchors[anchor_index]
        available = np.minimum(anchor-lo, hi-anchor)
        if np.min(available) < -1e-12:
            raise ValueError("An initial posture/anchor is outside the operating box")
        available = np.maximum(available, 0.)
        arms = ["left", "right"]
        if family == "broad":
            # Independent signed displacement and time support for every joint.
            amplitude = rng.choice([-1., 1.], 15)*rng.uniform(.55, .95, 15)*available
            arms = ["left"] if session_index % 2 == 0 else ["right"]
            if arms == ["left"]:
                amplitude[8:15] = 0.
            else:
                amplitude[1:8] = 0.
            duration = rng.integers(700, 1051, 15)/100.
            start = np.array([rng.integers(0, int(round((12.-d)*100.))+1)
                              for d in duration])/100.
            excitation = dict(kind=family, arms=arms,
                requested_joint_mask=(amplitude != 0.).tolist(),
                pulses=[_pulse_spec(amplitude, start, duration)])
        elif family == "sparse":
            left = 1 + (3*session_index) % 7
            right = 8 + (5*session_index+1) % 7
            supports = [([left], ["left"]), ([right], ["right"]),
                        ([1+(left-1+1) % 7, 8+(right-8+3) % 7], ["left", "right"])]
            pulses = []
            for part, (selected, arms) in enumerate(supports):
                amplitude = np.zeros(15)
                amplitude[selected] = (rng.choice([-1., 1.], len(selected))
                    * rng.uniform(.18, .40, len(selected))*available[selected])
                pulse = _pulse_spec(amplitude, float(4*part), 4.)
                pulse.update(arms=arms, requested_joint_indices=selected)
                pulses.append(pulse)
            excitation = dict(kind=family, arms=arms, pulses=pulses)
        else:
            frequencies = np.c_[rng.uniform(.07, .15, 15), rng.uniform(.16, .30, 15)]
            phases_rad = rng.uniform(-np.pi, np.pi, (15, 2))
            weights_first = rng.uniform(.35, .65, 15)
            weights = np.c_[weights_first, 1.-weights_first]
            omega = 2*np.pi*frequencies
            sums = [np.sum(weights*omega**power, axis=1) for power in (1, 2, 3)]
            b1, b2, b3 = PULSE_DERIVATIVE_BOUNDS / np.array([12., 12.**2, 12.**3])
            bounds = np.c_[b1+sums[0], b2+2*b1*sums[0]+sums[1],
                           b3+3*b2*sums[0]+3*b1*sums[1]+sums[2]]
            amplitude, scale = _scaled_amplitude(rng.uniform(.40, .85, 15)*available, bounds)
            excitation = dict(kind=family, amplitude=amplitude.tolist(),
                frequencies_hz=frequencies.tolist(), phases_rad=phases_rad.tolist(),
                weights=weights.tolist(), planned_amplitude_scale=scale.tolist(),
                arms=arms, requested_joint_mask=(amplitude != 0.).tolist())
        start = 1. + 19.*index
        phases.append(dict(family=family, anchor_name=anchor_names[anchor_index],
            anchor=anchor.tolist(), arms=arms, start_s=start,
            end_s=start+19., duration_s=19., transition_s=5., hold_s=2.,
            excitation_s=12., excitation_start_s=start+7., excitation=excitation))
    return dict(name=f"next_varied_{session_index:02d}", type="next_varied_session",
        posture=posture, arms=["left", "right"], sample_interval_s=.01,
        settle_s=1., final_hold_s=2., duration_s=60., joint_names=list(names),
        initial_joint_state=initial.tolist(), phases=phases, waypoint_seed=int(seed),
        planned_derivative_caps=dict(velocity_rad_s=.45, acceleration_rad_s2=.9, jerk_rad_s3=4.),
        operating_region=dict(lower=lo.tolist(), upper=hi.tolist(),
            description="Original nominal/heldout box; fixed lift, unchanged controller"),
        purpose="Independent temporal and sparse joint excitation; measured state remains the training input")


class ExcitationTrajectory:
    """One continuous varied session exposed only through existing FK/IK targets."""

    def __init__(self, model, initial_q, spec):
        import pinocchio as pin
        from hexfellow_deploy.robot.joints import JOINTS
        self.pin = pin
        if spec.get("type") != "next_varied_session" or model.nq != 15 or model.nv != 15:
            raise ValueError("Expected a next_varied_session for the fixed 15-coordinate model")
        if list(spec.get("joint_names", [])) != list(JOINTS):
            raise ValueError("Specification joint order differs from the runtime joint order")
        self.model, self.data = model, model.createData()
        self.q0 = self._array(initial_q, (15,), "initial state")
        initial = self._array(spec["initial_joint_state"], (15,), "specified initial state")
        if not np.allclose(initial, self.q0, atol=1e-12, rtol=0):
            raise ValueError("Initial state differs from the frozen specification")
        self.lower = self._array(spec["operating_region"]["lower"], (15,), "lower bounds")
        self.upper = self._array(spec["operating_region"]["upper"], (15,), "upper bounds")
        if np.any(self.lower > self.upper):
            raise ValueError("Inverted operating-region bounds")
        if (np.any(self.lower[1:] < model.lowerPositionLimit[1:] + .04 - 1e-12)
                or np.any(self.upper[1:] > model.upperPositionLimit[1:] - .04 + 1e-12)):
            raise ValueError("Operating region needs 0.04 rad joint-limit margin")
        if not (self.lower[0] == self.upper[0] == self.q0[0]
                and model.lowerPositionLimit[0] <= self.q0[0] <= model.upperPositionLimit[0]):
            raise ValueError("The lift must remain fixed and within its joint limits")
        self._inside(self.q0, "initial state")
        expected = dict(sample_interval_s=.01, settle_s=1., final_hold_s=2., duration_s=60.)
        for key, value in expected.items():
            if not np.isfinite(spec.get(key, np.nan)) or spec[key] != value:
                raise ValueError(f"Expected {key}={value}")
        self.sample_interval_s, self.settle_s, self.final_hold_s = .01, 1., 2.
        self.motion_end_s, self.duration_s, self.travel_s = 58., 60., 57.
        self.kind, self.dual, self.moving_arms = spec["name"], True, ["left", "right"]
        self.phases = []
        if len(spec.get("phases", [])) != 3:
            raise ValueError("Each session needs three 19-second phases")
        previous = self.q0
        for index, source in enumerate(spec["phases"]):
            start = 1.+19.*index
            timing = dict(start_s=start, end_s=start+19., duration_s=19.,
                          transition_s=5., hold_s=2., excitation_s=12., excitation_start_s=start+7.)
            if any(not np.isfinite(source.get(k, np.nan)) or source[k] != v for k, v in timing.items()):
                raise ValueError("Phase timing differs from the frozen 60-second schedule")
            anchor = self._array(source["anchor"], (15,), "anchor")
            self._inside(anchor, "anchor")
            if anchor[0] != self.q0[0]:
                raise ValueError("An anchor moves the lift")
            excitation = source["excitation"]
            if source["family"] != excitation.get("kind") or source["family"] not in ("broad", "sparse", "multisine"):
                raise ValueError("Invalid excitation family")
            if source.get("arms") != excitation.get("arms"):
                raise ValueError("Phase and excitation arm labels differ")
            parsed = self._parse_excitation(excitation, anchor)
            self.phases.append(dict(start_s=start, previous=previous.copy(), anchor=anchor,
                                    family=source["family"], excitation=parsed))
            previous = anchor
        if {p["family"] for p in self.phases} != {"broad", "sparse", "multisine"}:
            raise ValueError("Every session must contain all three excitation families")
        self.geometry_margin_rad = float(min(np.min(self.lower[1:]-model.lowerPositionLimit[1:]),
                                            np.min(model.upperPositionLimit[1:]-self.upper[1:])))
        self.frame_ids = {side: model.getFrameId(side+"_tcp") for side in self.moving_arms}
        if any(frame >= model.nframes for frame in self.frame_ids.values()):
            raise ValueError("Runtime model needs both TCP frames")
        pin.framesForwardKinematics(model, self.data, self.q0)
        self.initial = {side: self.data.oMf[frame].copy() for side, frame in self.frame_ids.items()}

    @staticmethod
    def _array(value, shape, description):
        value = np.asarray(value, dtype=float).copy()
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid finite {description}: expected shape {shape}")
        return value

    def _inside(self, q, description):
        if np.any(q < self.lower-1e-12) or np.any(q > self.upper+1e-12):
            raise ValueError(f"{description} exceeds operating-region bounds")

    def _parse_excitation(self, source, anchor):
        family = source["kind"]
        arms = source.get("arms")
        if arms not in (["left"], ["right"], ["left", "right"]):
            raise ValueError("Invalid requested moving arms")
        if family != "broad" and arms != ["left", "right"]:
            raise ValueError("Sparse/multisine families need both arms across their excitation")
        if family in ("broad", "sparse"):
            pulses = []
            expected_count = 1 if family == "broad" else 3
            if len(source.get("pulses", [])) != expected_count:
                raise ValueError("Wrong number of excitation pulses")
            for index, item in enumerate(source["pulses"]):
                amplitude = self._array(item["amplitude"], (15,), "pulse amplitudes")
                start = self._array(item["start_s"], (15,), "pulse starts")
                duration = self._array(item["duration_s"], (15,), "pulse durations")
                if (np.any(start < 0.) or np.any(duration <= 0.) or np.any(start+duration > 12.+1e-12)
                        or not np.allclose(start/.01, np.rint(start/.01), atol=1e-8, rtol=0)
                        or not np.allclose(duration/.01, np.rint(duration/.01), atol=1e-8, rtol=0)):
                    raise ValueError("Pulse supports must fit the 12-second 100-Hz grid")
                if amplitude[0] != 0.:
                    raise ValueError("Excitation moves the lift")
                self._inside(anchor+amplitude, "pulse peak")
                if family == "broad":
                    if len(arms) != 1 or np.any(amplitude[8:] if arms == ["left"] else amplitude[1:8]):
                        raise ValueError("Broad excitation must leave the opposite arm fixed")
                    if source.get("requested_joint_mask") != (amplitude != 0.).tolist():
                        raise ValueError("Broad requested joint mask differs from amplitudes")
                if family == "sparse":
                    if not np.all(start == 4.*index) or not np.all(duration == 4.):
                        raise ValueError("Sparse pulse supports must be sequential and nonoverlapping")
                    selected = np.flatnonzero(amplitude)
                    left, right = sum((selected >= 1) & (selected < 8)), sum(selected >= 8)
                    if (left, right) != ((1, 0), (0, 1), (1, 1))[index]:
                        raise ValueError("Sparse supports must be left-only, right-only, then both")
                    if (item.get("requested_joint_indices") != selected.tolist()
                            or item.get("arms") != (["left"], ["right"], ["left", "right"])[index]):
                        raise ValueError("Sparse labels differ from requested joint supports")
                pulses.append((amplitude, start, duration))
            return dict(kind=family, pulses=pulses)
        amplitude = self._array(source["amplitude"], (15,), "multisine amplitudes")
        frequencies = self._array(source["frequencies_hz"], (15, 2), "frequencies")
        phases = self._array(source["phases_rad"], (15, 2), "sine phases")
        weights = self._array(source["weights"], (15, 2), "sine weights")
        if (amplitude[0] != 0. or np.any(amplitude < 0.) or np.any(frequencies <= 0.)
                or np.any(weights < 0.) or not np.allclose(weights.sum(axis=1), 1., atol=1e-12, rtol=0)):
            raise ValueError("Invalid multisine coefficients")
        self._inside(anchor-amplitude, "multisine lower bound")
        self._inside(anchor+amplitude, "multisine upper bound")
        if source.get("requested_joint_mask") != (amplitude != 0.).tolist():
            raise ValueError("Multisine requested joint mask differs from amplitudes")
        return dict(kind=family, amplitude=amplitude, omega=2*np.pi*frequencies,
                    phases=phases, weights=weights)

    def joint_state(self, time_s):
        time_s = float(time_s)
        if not np.isfinite(time_s):
            raise ValueError("Sample time must be finite")
        if time_s <= self.settle_s:
            return self.q0.copy(), np.zeros(15), np.zeros(15)
        if time_s >= self.motion_end_s:
            return self.phases[-1]["anchor"].copy(), np.zeros(15), np.zeros(15)
        index = min(2, int((time_s-self.settle_s)//19.))
        phase = self.phases[index]
        elapsed = time_s-phase["start_s"]
        anchor = phase["anchor"]
        if elapsed < 5.:
            h, dh, ddh = _smooth_transition(elapsed/5.)
            delta = anchor-phase["previous"]
            return phase["previous"]+delta*h, delta*dh/5., delta*ddh/25.
        if elapsed <= 7.:
            return anchor.copy(), np.zeros(15), np.zeros(15)
        elapsed -= 7.
        source = phase["excitation"]
        if source["kind"] in ("broad", "sparse"):
            q, v, a = anchor.copy(), np.zeros(15), np.zeros(15)
            for amplitude, start, duration in source["pulses"]:
                w, dw, ddw = _smooth_pulse((elapsed-start)/duration)
                q += amplitude*w
                v += amplitude*dw/duration
                a += amplitude*ddw/duration**2
            return q, v, a
        w, dw, ddw = _smooth_pulse(elapsed/12.)
        dw, ddw = dw/12., ddw/144.
        theta = source["omega"]*elapsed+source["phases"]
        sine, cosine = np.sin(theta), np.cos(theta)
        signal = np.sum(source["weights"]*sine, axis=1)
        first = np.sum(source["weights"]*source["omega"]*cosine, axis=1)
        second = -np.sum(source["weights"]*source["omega"]**2*sine, axis=1)
        amp = source["amplitude"]
        return anchor+amp*w*signal, amp*(dw*signal+w*first), amp*(ddw*signal+2*dw*first+w*second)

    def joint_sample(self, time_s):
        return self.joint_state(time_s)

    def sample(self, time_s):
        pin = self.pin
        q, velocity, acceleration = self.joint_state(time_s)
        pin.computeJointJacobiansTimeVariation(self.model, self.data, q, velocity)
        pin.updateFramePlacements(self.model, self.data)
        poses, twists, derivatives = {}, {}, {}
        for side, frame in self.frame_ids.items():
            poses[side] = self.data.oMf[frame].copy()
            jac = pin.getFrameJacobian(self.model, self.data, frame, pin.LOCAL)
            jac_dot = pin.getFrameJacobianTimeVariation(self.model, self.data, frame, pin.LOCAL)
            twists[side] = jac@velocity
            derivatives[side] = jac@acceleration+jac_dot@velocity
        return poses, twists, derivatives

    def motion_mask(self, times):
        times = np.asarray(times)
        return (times >= self.settle_s) & (times <= self.motion_end_s)


def report(root):
    """Describe achieved motion coverage; warnings never reject or replace data."""
    import csv
    import json
    from collections import defaultdict
    from pathlib import Path
    import numpy as np

    root = Path(root).resolve()
    dt, history, moving_threshold = .01, 50, .02
    constant_std = 1e-6
    warnings, episodes, phases, held_arm = [], [], [], []
    arrays_by_split, splits, joint_names = {}, {}, None

    def occupancy(v):
        left = np.any(np.abs(v[:, :7]) > moving_threshold, axis=1)
        right = np.any(np.abs(v[:, 7:]) > moving_threshold, axis=1)
        return {"left_only": float(np.mean(left & ~right)),
                "right_only": float(np.mean(right & ~left)),
                "both": float(np.mean(left & right)),
                "neither": float(np.mean(~left & ~right))}

    def metrics(q, v, torque):
        if not len(q):
            raise ValueError("A reporting interval has no recorded rows")
        qp = np.percentile(q, [0, 5, 50, 95, 100], axis=0)
        tp = np.percentile(torque, [0, 1, 5, 50, 95, 99, 100], axis=0)
        return dict(rows=len(q), q_min_rad=qp[0].tolist(), q_p05_rad=qp[1].tolist(),
            q_median_rad=qp[2].tolist(), q_p95_rad=qp[3].tolist(), q_max_rad=qp[4].tolist(),
            q_p05_p95_span_rad=(qp[3]-qp[1]).tolist(),
            qdot_rms_rad_s=np.sqrt(np.mean(v*v, axis=0)).tolist(),
            qdot_abs_p99_rad_s=np.percentile(np.abs(v), 99, axis=0).tolist(),
            torque_min_nm=tp[0].tolist(), torque_p01_nm=tp[1].tolist(),
            torque_p05_nm=tp[2].tolist(), torque_median_nm=tp[3].tolist(),
            torque_p95_nm=tp[4].tolist(), torque_p99_nm=tp[5].tolist(),
            torque_max_nm=tp[6].tolist(), moving_occupancy=occupancy(v))

    def spectrum(x, names):
        centered = x - x.mean(axis=0)
        scale = np.sqrt(np.mean(centered*centered, axis=0))
        active = scale > constant_std
        z = np.zeros_like(centered)
        z[:, active] = centered[:, active] / scale[active]
        covariance = z.T @ z / len(z)
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0.)
        singular = np.sqrt(eigenvalues)
        maximum = float(singular[0]) if len(singular) else 0.
        ratios = singular / maximum if maximum else np.zeros_like(singular)
        return dict(joints=names, rows=len(x), standard_deviation=scale.tolist(),
            near_constant_joints=[name for name, enabled in zip(names, active) if not enabled],
            scaled_covariance=covariance.tolist(),
            scaled_singular_values=singular.tolist(), relative_singular_values=ratios.tolist(),
            effective_rank_at_relative_1pct=int(np.sum(ratios > .01)),
            effective_rank_at_relative_5pct=int(np.sum(ratios > .05)))

    def structure(q, v):
        return {field: {label: spectrum(x[:, part], joint_names[part])
                       for label, part in (("all", slice(None)), ("left", slice(0, 7)),
                                           ("right", slice(7, 14)))}
                for field, x in (("q", q), ("qdot", v))}

    def cross_arm(v):
        # Position/posture offsets and stationary rows can create misleading correlations.
        moving = (np.any(np.abs(v[:, :7]) > moving_threshold, axis=1)
                  & np.any(np.abs(v[:, 7:]) > moving_threshold, axis=1))
        x = v[moving]
        if len(x) < 2:
            return dict(both_moving_rows=len(x), pairs=[], maximum_absolute_correlation=None)
        centered = x-x.mean(axis=0)
        scale = np.sqrt(np.mean(centered*centered, axis=0))
        pairs = []
        for i in range(7):
            for j in range(7, 14):
                if scale[i] > constant_std and scale[j] > constant_std:
                    value = float(np.clip(np.mean(centered[:, i]*centered[:, j]) / (scale[i]*scale[j]), -1., 1.))
                    pairs.append(dict(left_joint=joint_names[i], right_joint=joint_names[j], correlation=value))
        return dict(both_moving_rows=len(x), pairs=pairs,
                    maximum_absolute_correlation=max((abs(p["correlation"]) for p in pairs), default=None))

    for role, expected_count in (("train", 8), ("validation", 2)):
        directory = root / role
        manifest = json.loads((directory / "manifest.json").read_text())
        rows = manifest.get("episodes", [])
        if (manifest.get("split_role") != role or not manifest.get("completed")
                or len(rows) != expected_count or any(row.get("accepted") is not True for row in rows)):
            raise ValueError(f"Expected all {expected_count} accepted {role} episodes")
        pieces, durations, seen = [], [], set()
        planned, measured, phase_counts = defaultdict(float), defaultdict(float), defaultdict(int)
        for row in rows:
            path = (directory / row["data_path"]).resolve()
            if path in seen:
                raise ValueError(f"Duplicate episode recording: {path}")
            seen.add(path)
            with np.load(path, allow_pickle=False) as data:
                names = data["joint_names"].astype(str).tolist()
                t = np.asarray(data["time_s"], dtype=float)
                q, v, torque, command = [np.asarray(data[key], dtype=float)
                    for key in ("q", "qdot", "tau_motor", "q_cmd")]
            if len(names) != 14 or len(set(names)) != 14:
                raise ValueError(f"Expected fourteen distinct arm joints: {path}")
            if joint_names is None:
                joint_names = names
            elif names != joint_names:
                raise ValueError(f"Joint order differs: {path}")
            if (t.ndim != 1 or len(t) < history
                    or any(x.shape != (len(t), 14) for x in (q, v, torque, command))
                    or not all(np.isfinite(x).all() for x in (t, q, v, torque, command))
                    or not np.allclose(np.diff(t), dt, rtol=0, atol=1e-6)):
                raise ValueError(f"Invalid recording dimensions, values or 100 Hz clock: {path}")
            duration = float(t[-1]-t[0])
            if not np.isclose(duration, 60., rtol=0, atol=1e-6):
                raise ValueError(f"Expected sixty recorded seconds: {path}")
            scored = tuple(x[history-1:] for x in (q, v, torque))
            pieces.append(scored)
            durations.append(duration)
            episodes.append(dict(split=role, episode=row["name"], duration_s=duration,
                model_windows=len(scored[0]), metrics=metrics(*scored),
                measured_structure=structure(scored[0], scored[1]),
                cross_arm_velocity=cross_arm(scored[1])))
            spec = json.loads((directory / row["spec_path"]).read_text())
            ticks = np.rint(t/dt).astype(np.int64)
            for index, phase in enumerate(spec.get("phases", [])):
                start, end = float(phase["start_s"]), float(phase["end_s"])
                if (not np.isfinite([start, end]).all() or end <= start
                        or not np.isclose(end-start, phase["duration_s"], rtol=0, atol=1e-8)):
                    raise ValueError(f"Invalid phase interval: {path}")
                arms = phase.get("arms", ["left", "right"])
                if isinstance(arms, str):
                    arms = ["left", "right"] if arms == "both" else [arms]
                if len(set(arms)) != len(arms) or any(a not in ("left", "right") for a in arms):
                    raise ValueError(f"Invalid phase arms: {path}")
                family = str(phase.get("family", phase.get("kind", "unlabeled")))
                category = family + "/" + ("both" if len(arms) == 2 else arms[0] if arms else "neither")
                mask = (ticks >= round(start/dt)) & (ticks < round(end/dt))
                planned[category] += end-start
                measured[category] += int(mask.sum())*dt
                phase_counts[category] += 1
                detail = dict(split=role, episode=row["name"], phase=index, family=family,
                    arms=arms, start_s=start, end_s=end, requested_duration_s=end-start,
                    measured_duration_s=int(mask.sum())*dt,
                    requested_joints=phase.get("requested_joints"), metrics=metrics(q[mask], v[mask], torque[mask]))
                phases.append(detail)
                # Phase arms describe excitation. Its preceding transition may
                # move both arms, so held-arm audits start at the excitation.
                intervals = []
                excitation_start = float(phase.get("excitation_start_s", start))
                excitation = phase.get("excitation", {})
                if len(arms) == 1:
                    intervals.append(dict(start_s=excitation_start, end_s=end,
                        arms=arms, pulse=None, requested_joints=phase.get("requested_joints")))
                for pulse_index, pulse in enumerate(excitation.get("pulses", []) if family == "sparse" else []):
                    pulse_arms = pulse["arms"]
                    offsets = np.asarray(pulse["start_s"], dtype=float).reshape(-1)
                    lengths = np.asarray(pulse["duration_s"], dtype=float).reshape(-1)
                    if (not len(offsets) or not len(lengths)
                            or not np.isfinite(offsets).all() or not np.isfinite(lengths).all()
                            or not np.allclose(offsets, offsets[0], rtol=0, atol=1e-8)
                            or not np.allclose(lengths, lengths[0], rtol=0, atol=1e-8)
                            or lengths[0] <= 0):
                        raise ValueError(f"Sparse pulse clocks do not define an aligned interval: {path}")
                    if len(pulse_arms) == 1:
                        pulse_start = excitation_start+float(offsets[0])
                        intervals.append(dict(start_s=pulse_start, end_s=pulse_start+float(lengths[0]),
                            arms=pulse_arms, pulse=pulse_index,
                            requested_joints=pulse.get("requested_joint_indices")))
                for interval in intervals:
                    if (interval["start_s"] < start-1e-8 or interval["end_s"] > end+1e-8
                            or interval["end_s"] <= interval["start_s"]
                            or interval["arms"][0] not in ("left", "right")):
                        raise ValueError(f"Invalid single-arm excitation interval: {path}")
                    held = "right" if interval["arms"][0] == "left" else "left"
                    part = slice(7, 14) if held == "right" else slice(0, 7)
                    guarded = (ticks >= round((interval["start_s"]+.5)/dt)) & (ticks < round(interval["end_s"]/dt))
                    if not guarded.any():
                        warnings.append(f"{role}/{row['name']}/phase {index}: no held-arm rows after 0.5 s guard.")
                        continue
                    hq, hv, ht = q[guarded, part], v[guarded, part], torque[guarded, part]
                    held_arm.append(dict(split=role, episode=row["name"], phase=index,
                        family=family, held_arm=held, guard_s=.5, rows=len(hq),
                        pulse=interval["pulse"], excitation_start_s=interval["start_s"],
                        excitation_end_s=interval["end_s"], requested_joints=interval["requested_joints"],
                        joints=joint_names[part], q_range_rad=np.ptp(hq, axis=0).tolist(),
                        qdot_rms_rad_s=np.sqrt(np.mean(hv*hv, axis=0)).tolist(),
                        qdot_abs_p99_rad_s=np.percentile(np.abs(hv), 99, axis=0).tolist(),
                        torque_range_nm=np.ptp(ht, axis=0).tolist(),
                        moving_fraction=float(np.mean(np.any(np.abs(hv) > moving_threshold, axis=1)))))
        combined = tuple(np.concatenate([p[i] for p in pieces]) for i in range(3))
        arrays_by_split[role] = combined
        splits[role] = dict(episodes=len(rows), recorded_duration_s=float(sum(durations)),
            model_windows=len(combined[0]), metrics=metrics(*combined),
            measured_structure=structure(combined[0], combined[1]),
            cross_arm_velocity=cross_arm(combined[1]), planned_seconds_by_category=dict(planned),
            measured_seconds_by_category=dict(measured), phase_counts_by_category=dict(phase_counts))
        m = splits[role]["metrics"]
        for i, name in enumerate(joint_names):
            if m["q_p05_p95_span_rad"][i] < .03 or m["qdot_rms_rad_s"][i] < .005:
                warnings.append(f"{role}/{name}: low measured excitation; position 5–95% span "
                    f"{m['q_p05_p95_span_rad'][i]:.4f} rad, velocity RMS {m['qdot_rms_rad_s'][i]:.4f} rad/s.")
        if not planned:
            warnings.append(f"{role}: no phase metadata for family-budget and held-arm audits.")

    train_q, _, train_torque = arrays_by_split["train"]
    val_q, _, val_torque = arrays_by_split["validation"]
    position_outside = ((val_q < train_q.min(axis=0)-.02) | (val_q > train_q.max(axis=0)+.02)).mean(axis=0)
    torque_outside = ((val_torque < train_torque.min(axis=0)-.01)
                      | (val_torque > train_torque.max(axis=0)+.01)).mean(axis=0)
    for i, name in enumerate(joint_names):
        if position_outside[i] > 0 or torque_outside[i] > 0:
            warnings.append(f"{name}: validation outside train range: {100*position_outside[i]:.2f}% position rows "
                f"(0.02 rad tolerance), {100*torque_outside[i]:.2f}% torque rows (0.01 Nm tolerance).")
    categories = set(splits["train"]["measured_seconds_by_category"]) | set(splits["validation"]["measured_seconds_by_category"])
    for key in sorted(categories):
        fractions = {role: splits[role]["measured_seconds_by_category"].get(key, 0.) / splits[role]["recorded_duration_s"] for role in splits}
        if not np.isclose(fractions["train"], fractions["validation"], rtol=0, atol=1e-6):
            warnings.append(f"Measured family budget {key}: {100*fractions['train']:.2f}% training versus "
                            f"{100*fractions['validation']:.2f}% validation.")
    for role in splits:
        for active in ("left", "right"):
            expected_held = "right" if active == "left" else "left"
            if not any(x["split"] == role and x["held_arm"] == expected_held for x in held_arm):
                warnings.append(f"{role}: no measured {active}-only phase for opposite-arm audit.")
    result = dict(schema_version=1, joint_names=joint_names, recorded_duration_s=sum(s["recorded_duration_s"] for s in splits.values()),
        history_samples=history, sample_interval_s=dt, moving_threshold_rad_s=moving_threshold,
        near_constant_standard_deviation_threshold=constant_std,
        low_excitation_warning_thresholds=dict(q_p05_p95_span_rad=.03, qdot_rms_rad_s=.005),
        definitions="Overall metrics omit each episode's first 49 history rows. Phase metrics use absolute recorded times. "
        "Ranks use singular values of centered, column-standardized measurements divided by sqrt(row count); "
        "near-constant columns are zeroed. Cross-arm velocity correlations use actual both-moving rows only. "
        "Held-arm audits omit phase transitions and the first 0.5 s of each one-arm excitation interval.",
        limitation="Coverage, rank and correlation are diagnostics, not accuracy guarantees or acceptance gates. "
        "Desired joint trajectories pass through FK and IK; measured joints can differ. Held TCP targets can permit joint drift. "
        "Warnings do not discard or regenerate validation data.",
        splits=splits, episodes=episodes, phases=phases, held_arm_audits=held_arm,
        validation_position_outside_train_fraction=position_outside.tolist(),
        validation_torque_outside_train_fraction=torque_outside.tolist(), warnings=warnings)
    temporary = root / "coverage.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    temporary.replace(root / "coverage.json")
    keys = [key for key, value in splits["train"]["metrics"].items() if isinstance(value, list)]
    with (root / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "scope", "episode", "phase", "joint", *keys])
        writer.writeheader()
        sources = ([dict(split=role, scope="split", episode="", phase="", metrics=s["metrics"]) for role, s in splits.items()]
                   + [dict(scope="episode", phase="", **e) for e in episodes]
                   + [dict(scope="phase", **p) for p in phases])
        for item in sources:
            for i, name in enumerate(joint_names):
                writer.writerow(dict(split=item["split"], scope=item["scope"], episode=item["episode"],
                    phase=item["phase"], joint=name, **{key: item["metrics"][key][i] for key in keys}))
    return result


def make_plan(output, seed, geo):
    if output.exists():
        raise FileExistsError("Output exists: use --resume for this frozen plan or choose a new directory")
    output.mkdir(parents=True)
    seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(12)]
    plan = dict(schema_version=1, generator="next_varied_v4", master_seed=seed,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                duration_s=600., split_seconds=dict(train=480., validation=120.),
                session_seconds=60., completed=False,
                note="Validation paths are frozen before any simulation; failed paths are not rerolled.")
    write_json(output / "collection.json", plan)
    for role, indices, role_seed in (("train", range(8), seeds[10]), ("validation", range(8, 10), seeds[11])):
        directory = output / role
        (directory / "specs").mkdir(parents=True)
        episodes = []
        for index in indices:
            name = f"episode_{index:03d}"
            spec = make_spec(seeds[index], index, geo)
            spec_path = directory / "specs" / f"{name}.json"
            write_json(spec_path, spec)
            episodes.append(dict(name=name, accepted=False, status="planned", duration_s=0.,
                data_path=f"{name}/plant/next_data.npz", summary_path=f"{name}/summary.json",
                metadata_path=f"{name}/metadata.json", spec_path=f"specs/{name}.json",
                spec_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                posture=spec["posture"], arms=spec["arms"], waypoint_seed=seeds[index], rejection_reasons=[]))
        write_json(directory / "manifest.json", dict(schema_version=1, kind="next_free_motion_test_suite",
            generator="next_varied_v4", seed=role_seed, split_role=role, completed=False,
            requested_duration_s=60. * len(episodes), accepted_duration_s=0., episodes=episodes))
    return plan

def validate_plan(output, seed, geo, manifests):
    """A partial or edited manifest must never silently become a smaller dataset."""
    seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(12)]
    for role, indices, role_seed in (("train", list(range(8)), seeds[10]),
                                    ("validation", list(range(8, 10)), seeds[11])):
        m = manifests[role]
        expected_names = [f"episode_{i:03d}" for i in indices]
        if (m.get("kind") != "next_free_motion_test_suite" or m.get("split_role") != role
                or m.get("seed") != role_seed or m.get("requested_duration_s") != len(indices) * 60.
                or [r.get("name") for r in m.get("episodes", [])] != expected_names):
            raise ValueError(f"Frozen {role} manifest does not contain the original session plan")
        for index, row in zip(indices, m["episodes"]):
            expected = make_spec(seeds[index], index, geo)
            name = row["name"]
            for key, suffix in (("data_path", "plant/next_data.npz"), ("summary_path", "summary.json"),
                                ("metadata_path", "metadata.json")):
                if row.get(key) != f"{name}/{suffix}":
                    raise ValueError(f"Frozen episode path changed: {role}/{name}/{key}")
            if row.get("spec_path") != f"specs/{name}.json":
                raise ValueError("Frozen specification path changed")
            path = output / role / row["spec_path"]
            if json.loads(path.read_text()) != expected or hashlib.sha256(path.read_bytes()).hexdigest() != row["spec_sha256"]:
                raise ValueError(f"Frozen specification changed: {path}")

def run_episode(directory, row, joint_names):
    spec_path = directory / row["spec_path"]
    if hashlib.sha256(spec_path.read_bytes()).hexdigest() != row["spec_sha256"]:
        raise ValueError(f"Frozen specification changed: {spec_path}")
    episode = directory / row["name"]
    # Reuse finished evidence after interruption, never overwrite a recording.
    if not (episode / "summary.json").exists():
        if episode.exists():
            raise RuntimeError(f"Partial episode at {episode}; inspect it before retrying. No files overwritten.")
        command = [sys.executable, str(Path(__file__).resolve()), "--_episode",
                   str(spec_path), str(episode)]
        print(f"Simulating {directory.name}/{row['name']} (60 s)", flush=True)
        with (directory / f"{row['name']}.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"), check=False)
        returncode = result.returncode
    else:
        returncode = 0 if json.loads((episode / "summary.json").read_text()).get("completed") else 1
    for key, suffix in (("data_sha256", "plant/next_data.npz"), ("summary_sha256", "summary.json")):
        if row.get(key) and (not (episode / suffix).is_file() or
                hashlib.sha256((episode / suffix).read_bytes()).hexdigest() != row[key]):
            raise ValueError(f"Previously recorded evidence changed: {episode / suffix}")
    details, reasons = inspect_episode(episode, returncode)
    if (episode / "metadata.json").exists():
        metadata = json.loads((episode / "metadata.json").read_text())
        if (metadata.get("trajectory_spec") != json.loads(spec_path.read_text())
                or not np.isclose(metadata.get("dt_s", 0.), .01)
                or metadata.get("arguments", {}).get("plant") != "mit"
                or metadata.get("arguments", {}).get("solver") != "direct"):
            reasons.append("Recorded metadata does not match the frozen 100 Hz MuJoCo specification")
    if abs(details.get("duration_s", 0.) - 60.) > 1e-6:
        reasons.append("Recording does not contain exactly 60 seconds")
    if (episode / "summary.json").exists():
        summary = json.loads((episode / "summary.json").read_text())
        checks = summary.get("constraint_checks") or {}
        for key in ("reference_acceleration_ratio", "reference_jerk_ratio"):
            if not np.isfinite(checks.get(key, np.nan)) or checks[key] > 1.0001:
                reasons.append(f"Failed controller constraint: {key}")
        if checks.get("planner_failures") != 0:
            reasons.append("Target planner audit failed")
    if not reasons:
        with np.load(episode / "plant/next_data.npz", allow_pickle=False) as data:
            if data["joint_names"].astype(str).tolist() != joint_names:
                reasons.append("Joint order mismatch")
    if not reasons:
        details.update(data_sha256=hashlib.sha256((episode / "plant/next_data.npz").read_bytes()).hexdigest(),
                       summary_sha256=hashlib.sha256((episode / "summary.json").read_bytes()).hexdigest())
    return dict(details, accepted=not reasons, status="accepted" if not reasons else "rejected",
                returncode=returncode, rejection_reasons=reasons)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New recording folder; default: timestamped folder under runs/")
    parser.add_argument("--seed", type=int, default=707)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue the same frozen plan without overwriting episodes")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    output = (args.output or ROOT / "runs" / datetime.now().strftime("next_varied_%Y%m%d_%H%M%S_%f")).resolve()
    print("Recording directory:", output, flush=True)
    geo = geometry()
    if args.resume:
        plan = json.loads((output / "collection.json").read_text())
        if (plan.get("generator") != "next_varied_v4" or plan["master_seed"] != args.seed
                or plan.get("script_sha256") != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
            parser.error("Resume must use this collector and the original seed")
    else:
        plan = make_plan(output, args.seed, geo)
    if args.plan_only:
        print("Frozen 10-session plan:", output)
        return
    manifests = {r: json.loads((output / r / "manifest.json").read_text()) for r in ("train", "validation")}
    validate_plan(output, args.seed, geo, manifests)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_episode, output / role, row, geo[0][1:]): (role, row)
                   for role, m in manifests.items() for row in m["episodes"]}
        for future in as_completed(futures):
            role, row = futures[future]
            try:
                row.update(future.result())
            except Exception as error:
                row.update(accepted=False, status="error", rejection_reasons=[f"{type(error).__name__}: {error}"])
            m = manifests[role]
            m["accepted_duration_s"] = sum(r["duration_s"] for r in m["episodes"] if r["accepted"])
            m["completed"] = all(r["accepted"] for r in m["episodes"])
            write_json(output / role / "manifest.json", m)
            print(f"{role}/{row['name']}: {row['status']} " + "; ".join(row["rejection_reasons"]), flush=True)
    plan["completed"] = all(m["completed"] for m in manifests.values())
    write_json(output / "collection.json", plan)
    if not plan["completed"]:
        raise RuntimeError(f"Dataset incomplete. Inspect rejection evidence in {output}; no validation reroll performed.")
    report(output)
    print("Completed 600 recorded seconds: 8 training sessions / 2 validation sessions.", flush=True)

def run_simulation(spec_path, output):
    """Use an isolated process-local target factory; repository files stay intact."""
    # This import preserves the runtime's qpsolvers-before-Pinocchio ordering.
    from hexfellow_deploy.benchmark import run as benchmark
    from hexfellow_deploy.benchmark import diverse

    spec_path, output = Path(spec_path).resolve(), Path(output).resolve()
    spec = json.loads(spec_path.read_text())
    if spec.get("type") != "next_varied_session":
        raise ValueError("This worker requires a next_varied_session specification")
    if not np.isclose(spec.get("sample_interval_s", 0.), .01, atol=1e-12, rtol=0):
        raise ValueError("This collector requires 100 Hz trajectories")
    original_factory = diverse.DiverseTrajectory
    original_argv = sys.argv

    def trajectory_factory(model, initial_q, trajectory_spec, speed):
        if trajectory_spec.get("type") == "next_varied_session":
            return ExcitationTrajectory(model, initial_q, trajectory_spec)
        return original_factory(model, initial_q, trajectory_spec, speed)

    try:
        diverse.DiverseTrajectory = trajectory_factory
        sys.argv = ["next-session-simulation", "--plant", "mit", "--solver", "direct", "--hz", "100",
                    "--derivatives", "--trajectory-spec", str(spec_path), "--output", str(output)]
        benchmark.main()
    finally:
        diverse.DiverseTrajectory = original_factory
        sys.argv = original_argv


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--_episode':
        if len(sys.argv) != 4:
            raise SystemExit('Internal worker requires a specification and output directory')
        run_simulation(sys.argv[2],sys.argv[3])
    else:
        main()
