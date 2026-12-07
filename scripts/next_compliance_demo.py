#!/usr/bin/env python3
"""NEXT-driven admittance experiments in MuJoCo; never opens hardware.

python scripts/next_compliance_demo.py --checkpoint runs/next_training_independent_v5/best.pt --mode static
Modes: static hand goal, elbow/posture reconfiguration, moving hand trajectory.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full
import sys
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src/hexfellow_deploy").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

from next_push_demo import RollingEstimator
from next_compliance_ui import Shared, start_server, render_worker


def smooth(u):
    u = min(1., max(0., float(u)))
    return u**3 * (10. - 15.*u + 6.*u*u)


def straight_line_motion(elapsed, length=.14, stroke_seconds=6.):
    """Forward/back scalar position and velocity with zero endpoint acceleration.

    The hand starts at its existing pose and travels +world X by ``length``.
    Each stroke is a minimum-jerk segment; no circular or lateral component.
    """
    if elapsed <= 0.:
        return 0., 0.
    phase = (elapsed % (2.*stroke_seconds))/stroke_seconds
    forward = phase < 1.
    u = phase if forward else phase-1.
    position = length*(smooth(u) if forward else 1.-smooth(u))
    speed = length*30.*u*u*(1.-u)**2/stroke_seconds
    return position, speed if forward else -speed


def elbow_sweep_direction(elapsed, arm):
    """Prescribed diagonal cone sweep, not contact-truth feedback.

    Center follows the nominal arm's useful elbow self-motion direction. The
    cone stays in one hemisphere, so a full circle cannot cancel the new posture.
    """
    import numpy as np
    # Back/down leaves more wrist-joint clearance than the opposite direction.
    center = -np.array([.690, .237 if arm == "left" else -.237, .684])
    center /= np.linalg.norm(center)
    tangent = np.cross(center, np.array([0., 0., 1.]))
    tangent /= np.linalg.norm(tangent)
    other = np.cross(center, tangent)
    direction = (center + .35*np.sin(2.*np.pi*elapsed/5.)*tangent
                 + .25*np.cos(2.*np.pi*elapsed/7.)*other)
    return direction/np.linalg.norm(direction)


@contextmanager
def anchored_scene():
    """Physically weld the mobile support to world for this arm-only experiment.

    Constraints are solved by MuJoCo. No joint state is overwritten during motion.
    This temporary scene builder does not change the repository's normal scenes.
    """
    import xml.etree.ElementTree as ET
    import numpy as np
    import mujoco
    import hexfellow_deploy.sim.scene as module
    original = module.build_scene

    def build(config, output):
        scene = original(config, output)
        root = ET.parse(scene.xml_path).getroot()
        equality = root.find("equality")
        if equality is None:
            equality = ET.SubElement(root, "equality")
        ET.SubElement(equality, "weld", name="compliance_support_weld", body1="mobile_base",
                      solref="0.004 1", solimp="0.99 0.999 0.001")
        old_model, old_data = scene.model, scene.data
        ET.indent(root, space="  ")
        scene.xml_path.write_text(ET.tostring(root, encoding="unicode") + "\n")
        model = mujoco.MjModel.from_xml_path(str(scene.xml_path))
        if (model.nq, model.nv, model.nu) != (old_model.nq, old_model.nv, old_model.nu):
            raise RuntimeError("Support constraint changed the robot command contract")
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("initial").id)
        data.qpos[:], data.qvel[:], data.ctrl[:] = old_data.qpos, old_data.qvel, old_data.ctrl
        mujoco.mj_forward(model, data)
        scene.model, scene.data = model, data
        return scene

    module.build_scene = build
    try:
        yield
    finally:
        module.build_scene = original


class DemoProgram:
    """Force commands belong to the simulated environment, not the controller."""
    def __init__(self, shared, args):
        self.shared, self.args = shared, args
        self.last_serial = 0
        self.start = 4. if args.auto else None
        self.manual = None
        self.hold_requested = False
        self.held = False
        self.phase = "Warmup / stationary bias calibration"

    def update(self, now):
        self.hold_requested = False
        with self.shared.lock:
            item = self.shared.command
        if item is None or item[0] <= self.last_serial:
            return
        serial, received, command = item
        self.last_serial = serial
        action = command["action"]
        if action == "push":
            self.manual = (received, command)
            self.force_cancelled = True
            # Explicit Run, not a force-button press, releases Stop/Hold.
        elif action == "run":
            self.start, self.manual, self.held = now, None, False
        elif action == "stop":
            self.manual = None
            # Release automatic force without changing the trajectory clock.
            self.force_cancelled = True
        elif action == "hold":
            self.manual, self.start = None, None
            self.held, self.hold_requested = True, True
        if action == "run":
            self.force_cancelled = False

    def force(self, now):
        arm, location = self.args.arm, ("elbow" if self.args.mode == "posture" else "tcp")
        axis = {"static": "x", "posture": "sweep", "trajectory": "oppose"}[self.args.mode]
        magnitude = 0.
        if self.manual is not None:
            received, command = self.manual
            if time.monotonic() - received < .3:
                self.phase = "Manual push"
                return command["arm"], command["location"], command["axis"], command["newtons"]
            self.manual = None
        if self.start is None or now < self.start:
            self.phase = "Hold" if self.held else ("Ready" if now >= 3. else "Warmup / bias calibration")
            return arm, location, axis, magnitude
        elapsed = now-self.start
        on, off = (2., 9.) if self.args.mode == "posture" else (2., 7.)
        ramp = smooth((elapsed-on)/.5) * (1.-smooth((elapsed-off)/.5))
        if self.args.mode == "trajectory":
            # Hinder the middle of each of the first two strokes, then let the
            # following cycle run freely. Do not push outward at a turnaround.
            stroke = self.args.stroke_seconds
            on, off = stroke/3., 2.*stroke/3.
            ramp = sum(smooth((elapsed-a)/.35)*(1.-smooth((elapsed-b)/.35))
                       for a, b in ((on, off), (stroke+on, stroke+off)))
        if not getattr(self, "force_cancelled", False):
            magnitude = self.args.force*ramp
        if magnitude:
            self.phase = ("Varying elbow push / reconfigure" if location == "elbow" else
                          "Opposing travel / hindering" if self.args.mode == "trajectory" else "Push / yield")
        elif elapsed < on:
            self.phase = "Trajectory / baseline" if self.args.mode == "trajectory" else "Baseline"
        else:
            self.phase = "Recover to moving trajectory" if self.args.mode == "trajectory" else (
                "Retain new posture" if self.args.mode == "posture" else "Return to hand goal")
        return arm, location, axis, magnitude

    def line_motion(self, now):
        if self.args.mode != "trajectory" or self.start is None or self.held:
            return 0., 0.
        return straight_line_motion(max(0., now-self.start), self.args.line_length,
                                    self.args.stroke_seconds)

    def force_vector(self, now, arm, axis, magnitude):
        """Physical force applied by the simulated experiment, never feedback."""
        import numpy as np
        force = np.zeros(3)
        if axis in ("x", "y", "z"):
            force[("x", "y", "z").index(axis)] = magnitude
        elif axis == "sweep":
            force = magnitude*elbow_sweep_direction(now-(self.start or 0.), arm)
        elif axis == "oppose":
            # Fade continuously at zero speed; always oppose, even if a manual
            # client's signed strength is negative. No actual velocity/truth is
            # needed to define this prescribed opposing-force experiment.
            _, speed = self.line_motion(now)
            force[0] = -abs(magnitude)*np.tanh(speed/.012)
        else:
            raise ValueError("Unknown physical push direction")
        return force


def save(output, rows, metadata, failure):
    import numpy as np
    summary = dict(metadata, failure=failure, samples=len(rows))
    if rows:
        data = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
        with (output/"compliance_data.npz").open("xb") as stream:
            np.savez_compressed(stream, **data)
        valid = data["ready"].astype(bool)
        active = valid & (np.linalg.norm(data["force_world"], axis=1) > .1)
        summary["metrics"] = dict(
            peak_position_error_m=data["position_error_m"].max(axis=0).tolist(),
            final_position_error_m=data["position_error_m"][-1].tolist(),
            final_orientation_error_deg=data["rotation_error_deg"][-1].tolist(),
            final_posture_change_rad=data["posture_change_rad"][-1].tolist(),
            final_elbow_displacement_m=data["elbow_displacement_m2"][-1].tolist(),
            peak_elbow_displacement_m=data["elbow_displacement_m2"].max(axis=0).tolist(),
            peak_posture_change_rad=data["posture_change_rad"].max(axis=0).tolist(),
            peak_compliant_offset_m=data["displacement_m"].max(axis=0).tolist(),
            ready_samples=int(valid.sum()), pushed_samples=int(active.sum()),
            saturated_samples=int(data["saturated"].sum()),
            contact_samples=int(data["other_contacts"].sum()),
            limited_samples=int(data["target_limited"].sum()),
            maximum_base_displacement_x_y_yaw=np.abs(data["base_displacement"]).max(axis=0).tolist())
        if np.any(valid):
            difference = data["tau_estimated_reaction"][valid] - data["tau_truth_reaction"][valid]
            summary["metrics"]["raw_torque_rmse_nm"] = float(np.sqrt(np.mean(difference**2)))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
        t = data["time_s"]
        for i, side in enumerate(("Left", "Right")):
            axes[0].plot(t, data["position_error_m"][:, i]*1000., label=side)
            axes[1].plot(t, data["posture_change_rad"][:, i], label=side)
            sl = slice(7*i, 7*i+7)
            axes[2+i].plot(t, np.linalg.norm(data["tau_truth_reaction"][:, sl], axis=1), label="MuJoCo")
            axes[2+i].plot(t, np.linalg.norm(data["tau_estimated_reaction"][:, sl], axis=1), label="NEXT raw")
            axes[2+i].set_ylabel(side+" torque norm\nNm")
        axes[0].set_ylabel("Hand position error\nmm")
        axes[1].set_ylabel("Joint configuration change\nrad (L2)")
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend(loc="upper right")
        axes[-1].set_xlabel("Simulation time (s)")
        fig.suptitle("NEXT admittance · "+metadata["scenario"]+" · raw estimator traces")
        fig.tight_layout()
        fig.savefig(output/"compliance_summary.png", dpi=150)
        plt.close(fig)
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Unsupported summary value: {type(value).__name__}")
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False, default=encode)+"\n")
    print(f"Saved: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=("static", "posture", "trajectory"), default="static")
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--force", type=float, default=8., help="Simulated push in N, 0 to 15; zero runs an undisturbed trajectory")
    parser.add_argument("--stiffness", type=float, default=100., help="Virtual translational stiffness, N/m")
    parser.add_argument("--damping-ratio", type=float, default=1.)
    parser.add_argument("--gate-on", type=float, default=1., help="Estimated arm torque norm to enable feedback, Nm")
    parser.add_argument("--gate-off", type=float, default=.60, help="Lower torque norm to release feedback, Nm")
    parser.add_argument("--line-length", type=float, default=.14, help="Trajectory forward stroke length in metres, 0.04 to 0.16")
    parser.add_argument("--stroke-seconds", type=float, default=6., help="Time for each one-way line stroke, 4 to 12 seconds")
    parser.add_argument("--disable-compliance", action="store_true", help="Comparison: original hand targets with NEXT observation only")
    parser.add_argument("--output", default="runs/next_compliance_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--duration", type=float, default=0.)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fps", type=float, default=10.)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if (not all(math.isfinite(x) for x in (args.force, args.duration, args.fps, args.stiffness,
                                         args.damping_ratio, args.gate_on, args.gate_off,
                                         args.line_length, args.stroke_seconds))
            or not 0 <= args.force <= 15 or args.duration < 0 or not 1 <= args.fps <= 30
            or not 0 <= args.port <= 65535 or not 40 <= args.stiffness <= 300
            or not .7 <= args.damping_ratio <= 2. or not 0 < args.gate_off < args.gate_on
            or not .04 <= args.line_length <= .16 or not 4. <= args.stroke_seconds <= 12.):
        parser.error("Invalid settings: force[0,15], stiffness[40,300], damping ratio[.7,2], fps[1,30], gate-on > gate-off > 0, line-length[.04,.16], stroke-seconds[4,12]")
    if args.fast and not args.headless:
        parser.error("--fast requires --headless")
    if args.headless and args.duration <= 0:
        parser.error("--headless requires --duration > 0")
    if not Path(args.checkpoint).expanduser().is_file():
        parser.error("Checkpoint does not exist: "+args.checkpoint)
    output = Path(args.output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)

    # Native library loading order is owned by the repository's benchmark module.
    from hexfellow_deploy.benchmark.run import (initial_state, poses, scene_for_run,
        experiment_profile, load_motion_profile, ContactAudit, JOINTS, SIDES, PROJECT_ROOT)
    import numpy as np
    import pinocchio as pin
    import yaml
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.simulation import SimulationPlant
    from hexfellow_deploy.next.compliance import ComplianceConfig, ArmAdmittance, TorqueFeedbackGate

    estimator = RollingEstimator(args.checkpoint, list(JOINTS[1:]), threads=1)
    if estimator.schema_version != 3 or estimator.feature_order != ["q", "qdot"]:
        raise ValueError("Use the independent q/qdot checkpoint for closed-loop compliance")
    settings = replace(ComplianceConfig(), stiffness_position=args.stiffness, damping_ratio=args.damping_ratio,
                       max_null_excursion=.85 if args.mode == "posture" else .60)
    profile_path = experiment_profile(output, hz=100, version="v1")
    document = yaml.safe_load(profile_path.read_text())
    document["posture_policy"] = None
    document["stationary_redundancy_hold"] = False
    document["controller_tuning"]["arm_manipulability_cost"] = 1e-6
    document["provenance"]["compliance"] = "Simulation experiment: adaptive null posture; motor gains and hard limits unchanged"
    profile_path.write_text(yaml.safe_dump(document))
    profile = load_motion_profile(profile_path)
    adapter_path = output/"controller.yaml"
    adapter_path.write_text(yaml.safe_dump(dict(motion_profile=str(profile_path),
        measured_pose_tracking=False, arm_velocity_limit_rad_s="profile", lift_velocity_limit_m_s=.025)))
    kinematics = Kinematics(PROJECT_ROOT/"robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                           load_assembly(PROJECT_ROOT/"configs/robot/maver_gp80.yaml"))
    adapter = UMIPinkIK(kinematics, adapter_path)
    core = adapter.core
    if list(core.model.names)[1:] != list(JOINTS):
        raise RuntimeError("Unexpected measured joint ordering")
    q_initial = initial_state("nominal")
    fk_data = core.model.createData()
    start = poses(core.model, fk_data, q_initial)
    policy = {s: start[s]*adapter.policy_T_umi[s].inverse() for s in SIDES}
    adapter.track({s: (p.translation, p.rotation) for s, p in policy.items()})
    adapter.initialize_reference(dict(timestamp_s=0., joint_positions=dict(zip(JOINTS, q_initial)),
        joint_velocities=dict(zip(JOINTS, np.zeros(15))), gripper_state=dict(left="closed", right="closed")))
    arm_slices = {"left": slice(1, 8), "right": slice(8, 15)}
    controllers = {s: ArmAdmittance(settings, q_initial[sl], core.model.lowerPositionLimit[sl],
                                    core.model.upperPositionLimit[sl]) for s, sl in arm_slices.items()}
    gates = {s: TorqueFeedbackGate(dt=settings.dt, activation_nm=args.gate_on,
                                  release_nm=args.gate_off) for s in SIDES}
    shared = Shared()
    program = DemoProgram(shared, args)
    held_goals = {s: p.copy() for s, p in start.items()}

    def nominal_goals(now):
        goals = {s: p.copy() for s, p in (held_goals if program.held else start).items()}
        if args.mode == "trajectory" and program.start is not None and not program.held:
            position, _ = program.line_motion(now)
            goals[args.arm].translation[0] += position
        return goals

    class PushedPlant(SimulationPlant):
        def _cycle(self):
            now = float(self.data.time)
            arm, location, axis, magnitude = program.force(now)
            force = program.force_vector(now, arm, axis, magnitude)
            if location == "tcp":
                site = self.model.site(arm+"_tcp")
                body_id = int(self.model.site_bodyid[site.id])
                point = self.data.site_xpos[site.id].copy()
            else:
                prefix = "maver_x4_asm_7_urdf_SLDASM"+("2" if arm == "right" else "")
                body_id = self.model.body(prefix+"_link_4").id
                point = self.data.xpos[body_id].copy()
            self.data.qfrc_applied[:] = 0.
            self.mj.mj_applyFT(self.model, self.data, force, np.zeros(3), point, body_id, self.data.qfrc_applied)
            self.push_force, self.push_point, self.push_arm = force, point, arm
            self.push_location = location
            super()._cycle()

    plant = rendering = server = audit = None
    rows, trace, calibration = [], deque(maxlen=1401), []
    last_external = np.zeros(14)
    bias, calibrated, failure = np.zeros(14), False, None
    metadata = dict(scenario=args.mode, arm=args.arm, checkpoint=str(estimator.checkpoint_path),
        checkpoint_sha256=hashlib.sha256(estimator.checkpoint_path.read_bytes()).hexdigest(),
        arguments=vars(args), settings=asdict(settings), model_inputs=estimator.feature_order,
        model_architecture=estimator.model_architecture, support="MuJoCo physical weld of mobile_base to world",
        controller="NEXT-driven Cartesian admittance plus retained nullspace posture; existing constrained MIT/IK inner loop",
        sign="Plot reaction=motor-predicted_free; force-on-robot controller input=-reaction minus stationary bias",
        truth_usage="MuJoCo applied forces and base pose are logging/rendering only; never estimator or controller inputs",
        nullspace="Posture mode adapts from estimated null torque; static and trajectory modes retain startup posture preference",
        disturbance="Static: +X; posture: prescribed tangent-biased diagonal cone sweep; trajectory: opposing planned +X/-X line velocity",
        bias_calibration="Frozen median of raw estimated torque-on-robot from initial stationary interval [1,3) seconds",
        target_timing="compliant_tcp was commanded at controller_timestamp_s; desired_tcp and measured_tcp are evaluated at time_s one cycle later",
        feedback_gate=f"Per arm: filtered estimated-torque norm activates at {args.gate_on} Nm and releases below {args.gate_off} Nm; no known-force labels")
    try:
        print("Building anchored MuJoCo scene…", flush=True)
        with anchored_scene():
            plant = PushedPlant(scene_for_run(output, q_initial, .01), output/"plant", profile=profile,
                                effort_limits=profile.mit_servo.torque_limit_nm, realtime=False)
        audit = ContactAudit(plant.physics_audit, plant.model)
        plant.physics_audit = audit
        base_q = [int(plant.model.joint(n).qposadr[0]) for n in plant.base_joints]
        base_initial = plant.data.qpos[base_q].copy()
        elbow_ids = [plant.model.body("maver_x4_asm_7_urdf_SLDASM"+
                     ("2" if s == "right" else "")+"_link_4").id for s in SIDES]
        elbow_initial = plant.data.xpos[elbow_ids].copy()
        # Visualization transform only. Control uses measured-encoder FK in robot base coordinates.
        display_offset = {s: plant.data.site(s+"_tcp").xpos.copy()-start[s].translation for s in SIDES}
        if not args.headless:
            context = mp.get_context("spawn")
            snapshots, frames, render_stopped = context.Queue(1), context.Queue(1), context.Event()
            rendering = context.Process(target=render_worker,
                args=(str(output/"plant/plant.mjb"), snapshots, frames, render_stopped, args.fps), daemon=True)
            rendering.start()
            server = start_server(shared, args.port)
            url = f"http://127.0.0.1:{server.server_port}"
            print(f"Dashboard: {url}\nClick Run demo after Ready. Ctrl-C saves and exits.", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
        plant.acquire()
        beginning = time.monotonic()
        next_render = next_publish = 0.
        next_report, sequence, frame_time = 5., 0, None
        while args.duration == 0 or float(plant.data.time) < args.duration-1e-9:
            measured = plant.read()
            now = float(measured["timestamp_s"])
            q = np.array([measured["joint_positions"][n] for n in JOINTS])
            qdot = np.array([measured["joint_velocities"][n] for n in JOINTS])
            measured_poses = poses(core.model, fk_data, q)
            program.update(now)
            if program.hold_requested:
                held_goals = {s: p.copy() for s, p in measured_poses.items()}
                for controller in controllers.values():
                    controller.reset_motion(retain_posture=True)
                for gate in gates.values():
                    gate.reset()
            goals = nominal_goals(now)
            targets, observations = {}, {}
            used_torque = np.zeros(14)
            feedback_active = []
            controller_enabled = calibrated and not program.held and not args.disable_compliance
            posture = q_initial.copy()
            for i, side in enumerate(SIDES):
                sl = arm_slices[side]
                jac = pin.computeFrameJacobian(core.model, fk_data, q, core.model.getFrameId(side+"_tcp"),
                                               pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, sl]
                torque = last_external[7*i:7*i+7]-bias[7*i:7*i+7]
                if not controller_enabled:
                    torque = np.zeros(7)
                gate_result = gates[side].step(torque)
                torque = gate_result["torque"]
                feedback_active.append(bool(gate_result["active"]))
                # Separate the requested experiments. Elbow mode adapts only
                # redundant posture; hand-push modes retain startup posture.
                # This also prevents errors in the unused estimate channel
                # from changing the other task. Only encoder FK enters here.
                scaled_jac = jac.copy()
                scaled_jac[3:] *= settings.angular_length_scale
                _, singular, vh = np.linalg.svd(scaled_jac, full_matrices=True)
                rank = int(np.sum(singular > settings.rank_rtol*singular[0])) if singular[0] > 0 else 0
                null = vh[rank:].T
                null_torque = null @ (null.T @ torque)
                torque = null_torque if args.mode == "posture" else torque-null_torque
                used_torque[7*i:7*i+7] = torque
                obs = controllers[side].step(torque, jac)
                observations[side] = obs
                target = goals[side].copy()
                target.translation += obs["offset"][:3]
                target.rotation = pin.exp3(obs["offset"][3:]) @ target.rotation
                targets[side] = target
                posture[sl] = obs["posture"]
            # This is the strict nullspace task. The 'posture_target' step keyword
            # is intentionally NOT used: it selects joint preparation instead of TCP tracking.
            core.arm_posture_task.set_target(posture)
            result = core.step(q, targets, measured_velocity=qdot, state_timestamp=now, control_timestamp=now,
                feedback_received={s: now for s in ("left", "right", "theta", "base")}, feedback_policy="strict")
            if not result.executable or result.diagnostics.fault:
                raise RuntimeError(result.diagnostics.fault or result.diagnostics.status)
            before_contact, before_saturation = audit.steps, audit.saturated_steps
            plant.submit(sequence, dict(joint_positions=dict(zip(JOINTS, map(float, result.positions))),
                base_velocity_body=[0., 0., 0.], gripper_open=dict(left=None, right=None)), result.mit)
            before_rows = len(plant.next_recorder.samples)
            plant.advance(.01)
            if plant.acknowledgement(sequence) is None or len(plant.next_recorder.samples) != before_rows+1:
                raise RuntimeError("Missing synchronized 100 Hz actuator/encoder record")
            row = dict(plant.next_recorder.samples[-1])
            inference = estimator.append_record(row)
            residual, prediction = inference["residual"], inference["prediction"]
            current = float(row["time_s"])
            if residual is not None:
                last_external = -residual.copy()
                if 1. <= current < 3.:
                    calibration.append(last_external.copy())
                if current >= 3. and not calibrated:
                    if len(calibration) < 100:
                        raise RuntimeError("Insufficient stationary estimator samples for bias calibration")
                    bias = np.median(calibration, axis=0)
                    metadata["stationary_torque_bias_on_robot_nm"] = bias.tolist()
                    calibrated = True
                    print("Ready: stationary bias fixed; estimated-torque feedback active.", flush=True)
            # Everything below is observation/evaluation: it cannot affect control.
            truth = -plant.data.qfrc_applied[plant.next_dof_indices].copy()
            q_after = np.r_[plant.read()["joint_positions"][JOINTS[0]], row["q"]]
            actual = poses(core.model, fk_data, q_after)
            goals = nominal_goals(current)
            position_error = np.array([np.linalg.norm(actual[s].translation-goals[s].translation) for s in SIDES])
            rotation_error = np.array([np.linalg.norm(pin.log3(goals[s].rotation.T@actual[s].rotation))*180/np.pi for s in SIDES])
            displacement = np.array([np.linalg.norm(observations[s]["offset"][:3]) for s in SIDES])
            posture_change = np.array([np.linalg.norm(q_after[arm_slices[s]]-q_initial[arm_slices[s]]) for s in SIDES])
            elbow_world = plant.data.xpos[elbow_ids].copy()
            elbow_displacement = np.linalg.norm(elbow_world-elbow_initial, axis=1)
            _, planned_speed = program.line_motion(current)
            planned_velocity = np.array([planned_speed, 0., 0.])
            estimated = np.full(14, np.nan) if residual is None else residual.copy()
            limited = any(o["limited"] for o in observations.values())
            row.update(tau_predicted_free=np.full(14, np.nan) if prediction is None else prediction,
                tau_estimated_reaction=estimated, tau_truth_reaction=truth,
                controller_torque_on_robot=used_torque,
                controller_timestamp_s=now,
                controller_enabled=controller_enabled, torque_feedback_active=np.array(feedback_active),
                controller_wrench=np.array([observations[s]["wrench"] for s in SIDES]),
                controller_null_torque=np.array([observations[s]["null_torque"] for s in SIDES]),
                force_world=plant.push_force.copy(), push_arm=plant.push_arm, push_location=plant.push_location,
                desired_tcp=np.array([goals[s].homogeneous for s in SIDES]),
                compliant_tcp=np.array([targets[s].homogeneous for s in SIDES]),
                measured_tcp=np.array([actual[s].homogeneous for s in SIDES]),
                position_error_m=position_error, rotation_error_deg=rotation_error,
                displacement_m=displacement, posture_change_rad=posture_change,
                elbow_world=elbow_world, elbow_displacement_m2=elbow_displacement,
                planned_velocity_world=planned_velocity,
                nullspace_posture_reference=posture[1:].copy(), ready=calibrated,
                target_limited=limited, saturated=audit.saturated_steps > before_saturation,
                other_contacts=audit.steps > before_contact,
                base_displacement=plant.data.qpos[base_q].copy()-base_initial,
                inference_ms=inference["inference_ms"])
            rows.append(row)
            if sequence % 2 == 0:
                trace.append(dict(t=current, truth14=truth.tolist(), estimate14=None if residual is None else residual.tolist(),
                    position_error_m2=position_error.tolist(), rotation_error_deg2=rotation_error.tolist()))
            elapsed_wall = time.monotonic()-beginning
            if elapsed_wall >= next_publish:
                with shared.lock:
                    shared.state = dict(time_s=current, phase=program.phase, scenario=args.mode, arm=args.arm,
                        ready=calibrated, held=program.held, running=(program.start is not None and not program.held
                            and (args.mode == "trajectory" or current-program.start < 20.)),
                        model_architecture=estimator.model_architecture, controller_source="next",
                        trace=list(trace), force_world=plant.push_force.tolist(), push_arm=plant.push_arm,
                        position_error_m2=position_error.tolist(), rotation_error_deg2=rotation_error.tolist(),
                        displacement_m2=displacement.tolist(), posture_change_rad2=posture_change.tolist(),
                        elbow_displacement_m2=elbow_displacement.tolist(),
                        planned_velocity_world=planned_velocity.tolist(),
                        target_limited=limited, saturated=bool(row["saturated"]),
                        torque_feedback_active=feedback_active,
                        status=("Stop/Hold latched · click Run demo to resume" if program.held else
                            "Comparison: compliance disabled" if args.disable_compliance else "Estimated-torque feedback · anchored support · simulation only"),
                        rtf=current/max(elapsed_wall, 1e-9), inference_ms=inference["inference_ms"], frame_time_s=frame_time)
                next_publish = elapsed_wall+.08
            if rendering is not None:
                try:
                    frame_time, png, error = frames.get_nowait()
                    if error:
                        raise RuntimeError("MuJoCo rendering: "+error)
                    with shared.lock:
                        shared.frame = png
                except Empty:
                    pass
                if not rendering.is_alive():
                    raise RuntimeError("Renderer exited unexpectedly")
                if elapsed_wall >= next_render:
                    path = []
                    if args.mode == "trajectory":
                        for distance in np.linspace(0., args.line_length, 21):
                            path.append(start[args.arm].translation+display_offset[args.arm]+np.array([distance, 0., 0.]))
                    extra = dict(goals_world=np.array([goals[s].translation+display_offset[s] for s in SIDES]),
                        compliant_world=np.array([targets[s].translation+display_offset[s] for s in SIDES]), path_world=np.asarray(path))
                    if args.mode == "posture":
                        extra.update(elbow_initial_world=elbow_initial, elbow_world=elbow_world)
                    try:
                        snapshots.put_nowait((plant.data.qpos.copy(), plant.data.qvel.copy(), plant.push_force.copy(),
                            plant.push_arm, current, plant.push_point.copy(), extra))
                    except Full:
                        pass
                    next_render = elapsed_wall+1./args.fps
            if current >= next_report:
                print(f"t={current:.1f}s | {program.phase} | hand error={position_error*1000}mm | posture={posture_change}rad", flush=True)
                next_report += 5.
            sequence += 1
            if not args.fast:
                remaining = beginning+current-time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, .01))
    except KeyboardInterrupt:
        print("Saving compliance demo…", flush=True)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        print(failure, file=sys.stderr, flush=True)
    finally:
        if plant is not None:
            plant.data.qfrc_applied[:] = 0.
            plant.close()
        if rendering is not None:
            render_stopped.set()
            until = time.monotonic()+3.
            while rendering.is_alive() and time.monotonic() < until:
                try:
                    frames.get(timeout=.05)
                except Empty:
                    pass
                rendering.join(.05)
            if rendering.is_alive():
                rendering.terminate()
                rendering.join(1.)
            snapshots.cancel_join_thread()
            frames.cancel_join_thread()
        if server is not None:
            server.shutdown()
            server.server_close()
        if audit is not None:
            metadata["physics_audit"] = audit.report()
        save(output, rows, metadata, failure)
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
