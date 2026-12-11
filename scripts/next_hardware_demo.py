#!/usr/bin/env python3
"""Real-arm NEXT torque display and fixed-goal admittance through native POSITION.

--check and --replay open no devices. --hardware observes by default. Holding
or yielding requires --execute and the existing on-site motion confirmations.
The browser is read-only. Enter arms, Space holds, Q finishes, Esc/Ctrl-C cancels.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Joint admittance lets a hand move the arm. Once the hand overpowers the servo the
# reference is dragged 0.040 rad behind (the session's leash), and the 0.010 rad left
# below the usual 0.050 rad tracking limit was used up at 0.44-0.46 rad/s of joint
# speed (two sessions of 2026-12-09). Joints 1 to 4 get 0.060 rad; the leash, not this
# limit, bounds the servo torque. Every other route keeps 0.050 rad.
JOINT_ADMITTANCE_TRACKING_LIMIT_RAD = (.060, .060, .060, .060, .050, .050, .050)
# A hand moves a yielding joint faster than the reference speed. The command may
# follow it at up to 0.6 rad/s, where the stream's measured-speed brake stops it.
JOINT_ADMITTANCE_STEP_CAP_RAD = .006


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    route = p.add_mutually_exclusive_group(required=True)
    route.add_argument("--check", action="store_true", help="Validate checkpoint offline and exit")
    route.add_argument("--replay", type=Path, help="Replay one model-coordinate NPZ to the read-only display")
    route.add_argument("--hardware", action="store_true", help="Connect actual arm endpoints; observe unless --execute")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mode", choices=("monitor", "compliance"), default="monitor")
    p.add_argument("--arm", choices=("left", "right", "both"), default="right",
                   help="Arm allowed to yield; both arms are measured and held. 'both' needs --admittance joint")
    p.add_argument("--admittance", choices=("joint", "hand"), default="joint",
                   help="joint: every joint of the yielding arm has its own virtual spring (no solver). "
                        "hand: one virtual spring at the hand through the IK solver, 2 cm at first")
    p.add_argument("--joint-stiffness", type=float, nargs=7, metavar="NM_RAD",
                   help="Joint admittance: virtual springs of joints 1 to 7, Nm/rad (default 30 30 20 20 3 3 3); "
                        "travel is (estimated torque - deadband) / stiffness")
    p.add_argument("--joint-deadband", type=float, nargs=7, metavar="NM",
                   help="Joint admittance: estimated torque that moves nothing, joints 1 to 7, Nm "
                        "(default 3 3 1.5 1.5 0.3 0.3 0.3)")
    p.add_argument("--joint-speed-deadband", type=float, nargs=7, metavar="NM_S_RAD",
                   help="Joint admittance: how much the deadband widens per rad/s of measured joint speed, "
                        "joints 1 to 7 (default 15 15 15 10 1.5 1.5 1.5); it must exceed the estimate's "
                        "error per rad/s on a moving, untouched arm")
    p.add_argument("--contact-damping", type=float, default=4.,
                   help="Joint admittance: how many times stronger the damper is on a pushed joint (1-10); "
                        "raise it if the arm shakes while held, lower it if a push feels sluggish")
    p.add_argument("--max-excursion", type=float, default=.35,
                   help="Joint admittance: largest reference travel of a joint from its goal, rad (0.02-0.6)")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--left-url")
    p.add_argument("--right-url")
    p.add_argument("--robot-mapping", type=Path)
    p.add_argument("--lift-position", type=float,
                   help="Measured, physically fixed lift coordinate in metres; required for --admittance hand")
    for name in ("zero-checked", "workspace-clear", "estop-ready", "fixed-support", "estimator-checked"):
        p.add_argument("--confirm-"+name, action="store_true")
    p.add_argument("--gate-on", type=float, default=1., help="Estimated per-arm joint torque norm activation threshold, Nm")
    p.add_argument("--gate-off", type=float, default=.6)
    p.add_argument("--stiffness", type=float, default=100., help="Virtual hand spring, N/m (20-2000); lower yields further per newton")
    p.add_argument("--max-force", type=float, default=8., help="Clip on the estimated hand force, N (8-40)")
    p.add_argument("--force-deadband", type=float, default=.3,
                   help="Estimated hand force that moves nothing, N (0 to below --max-force); "
                        "travel is (force - deadband) / stiffness")
    p.add_argument("--max-rotation", type=float, default=.05,
                   help="Largest virtual hand rotation from the goal, rad (0.001-0.05); less leaves the wrist more travel")
    p.add_argument("--nominal-gain-scale", type=float, default=1.,
                   help="Scale on the servo gains the solver assumes when it bounds the gap between its "
                        "reference and a measured joint (0.3-1); 0.4 lets a hand slide a joint 2.5 times further "
                        "before the session stops. Nothing sent to the robot uses these gains")
    p.add_argument("--rezero-after-arming", action="store_true",
                   help="After Enter, wait for 1 s of stationary untouched feedback and retake the bias before yielding")
    p.add_argument("--max-translation", type=float, default=.02, help="Largest virtual hand travel from the goal, m (0.005-0.10)")
    p.add_argument("--reference-speed", type=float,
                   help="Largest joint reference speed, rad/s: 0.05-0.40 and 0.30 by default for joint admittance, "
                        "0.05-0.135 and 0.135 for hand admittance, whose hand speed scales with it")
    reach = p.add_mutually_exclusive_group()
    reach.add_argument("--reach", type=float, nargs=3, metavar=("X", "Y", "Z"),
        help="Joint admittance on one arm: once armed, take the tool point in a straight line to this "
             "base-frame point (m). A push moves the arm off the path; released, it returns and goes on")
    reach.add_argument("--reach-move", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
        help="The same reach, its target given as a displacement (m, base axes) from where the tool point is when first armed")
    p.add_argument("--reach-approach", type=float, nargs=3, default=(0., 0., 0.), metavar=("DX", "DY", "DZ"),
        help="Pass through the target plus this offset first (m), e.g. 0 0 0.08 to come down onto it")
    p.add_argument("--reach-tool-offset", type=float, nargs=3, default=(0., 0., 0.), metavar=("X", "Y", "Z"),
        help="The tool point that reaches the target, from the model TCP in TCP axes (m)")
    p.add_argument("--reach-speed", type=float, default=.05, help="Peak hand speed along the path, m/s (0.01-0.10)")
    p.add_argument("--reach-lift", type=float, default=0., metavar="M",
        help="After the arrival and 4.5 s, in which a gripper closes: straight up by this much and back down, "
             "feedback off (0-0.15 m; next_grasp.py)")
    p.add_argument("--reach-bias", type=Path, metavar="RUN",
        help="An untouched run of this same reach: its estimate along the path is subtracted, so the "
             "arm yields to a light push without the estimator's posture error moving it")
    p.add_argument("--reach-via", type=float, nargs=7, metavar="RAD",
        help="First move the arm joint by joint to this posture (J1..J7, model radians), then the straight "
             "line; --reach-move then counts from the tool point at this posture. Use it to start from home")
    p.add_argument("--seconds", type=float, default=120.)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--output", type=Path, default=Path("runs")/("next_hardware_"+datetime.now().strftime("%Y%m%d_%H%M%S")))
    return p


def validate(p, args):
    if not args.checkpoint.is_file():
        p.error("--checkpoint must be an existing model file")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        p.error("--seconds must be finite and positive")
    if not 0 <= args.port <= 65535:
        p.error("--port must be in [0,65535]")
    if not all(math.isfinite(x) for x in (args.gate_on, args.gate_off)) or not args.gate_on > args.gate_off > 0:
        p.error("Require gate-on > gate-off > 0")
    joint = args.admittance == "joint"
    if args.reference_speed is None:
        args.reference_speed = .30 if joint else .135
    if args.arm == "both" and not (joint and args.mode == "compliance"):
        p.error("--arm both needs --mode compliance with --admittance joint")
    for name, low in (("joint_stiffness", 1.), ("joint_deadband", 0.), ("joint_speed_deadband", 0.)):
        values = getattr(args, name)
        if values is not None and not all(math.isfinite(x) and low <= x <= 500. for x in values):
            p.error(f"--{name.replace('_', '-')} needs seven values within [{low:g}, 500]")
    for name, low, high in (("stiffness", 20., 2000.), ("max_translation", .005, .10),
                            ("reference_speed", .05, .40 if joint else .135),
                            ("max_force", 8., 40.), ("force_deadband", 0., 39.), ("max_rotation", .001, .05),
                            ("nominal_gain_scale", .3, 1.), ("max_excursion", .02, .6),
                            ("contact_damping", 1., 10.)):
        if not (math.isfinite(getattr(args, name)) and low <= getattr(args, name) <= high):
            p.error(f"--{name.replace('_', '-')} must be within [{low:g}, {high:g}]")
    if args.force_deadband >= args.max_force:
        p.error("--force-deadband must be below --max-force")
    if args.execute and not args.hardware:
        p.error("--execute is only valid with --hardware")
    if args.hardware and not all((args.left_url, args.right_url, args.robot_mapping)):
        p.error("Both real arm URLs and --robot-mapping are required; missing arms are not zero-filled")
    if args.execute and not all((args.confirm_zero_checked, args.confirm_workspace_clear, args.confirm_estop_ready)):
        p.error("--execute requires the existing zero-checked, workspace-clear and estop-ready confirmations")
    if args.mode == "compliance" and not args.check:
        if not joint and (args.lift_position is None or not math.isfinite(args.lift_position)):
            p.error("Hand admittance needs the actual fixed --lift-position in model metres")
        if args.execute and not (args.confirm_fixed_support and args.confirm_estimator_checked):
            p.error("Compliance execution requires fixed-support and estimator-checked confirmations after observation tests")
    if args.replay is not None and not args.replay.is_file():
        p.error("--replay must be an existing NPZ recording")
    args.reach_plan = None
    if args.reach is not None or args.reach_move is not None:
        if not (args.mode == "compliance" and joint and args.arm != "both"
                and args.lift_position is not None and math.isfinite(args.lift_position)):
            p.error("A reach needs --mode compliance --admittance joint, one arm and the actual --lift-position")
        numbers = [*(args.reach or args.reach_move), *args.reach_approach, *args.reach_tool_offset,
                   *(args.reach_via or ())]
        if not all(math.isfinite(x) for x in numbers) or not .01 <= args.reach_speed <= .10:
            p.error("Reach points must be finite and --reach-speed within [0.01, 0.10] m/s")
        if not 0. <= args.reach_lift <= .15:
            p.error("--reach-lift must be within [0, 0.15] m")
        args.reach_plan = dict(target_m=args.reach, move_m=args.reach_move, approach_m=list(args.reach_approach),
                               tool_offset_m=list(args.reach_tool_offset), hand_speed=args.reach_speed,
                               via_rad=None if args.reach_via is None else list(args.reach_via),
                               **(dict(lift_m=args.reach_lift) if args.reach_lift else {}))
        if args.reach_bias is not None:
            import json
            from hexfellow_deploy.next.reach import path_bias
            before = json.loads((args.reach_bias / "invocation.json").read_text())
            same = {key: value for key, value in (before.get("reach_plan") or {}).items() if key != "bias_nm"}
            if (same != args.reach_plan or before.get("arm") != args.arm
                    or Path(before.get("checkpoint") or "").resolve() != Path(args.checkpoint).resolve()):
                # another model's estimate along the path is not this one's
                p.error(f"--reach-bias: {args.reach_bias} is not a run of this reach with this arm and checkpoint")
            with open(args.reach_bias / "diagnostic_samples.jsonl") as rows:
                args.reach_plan["bias_nm"] = path_bias(map(json.loads, rows), args.arm).tolist()


class ModelCoordinates:
    """Replay already stores signed model-coordinate Nm. Never used for hardware."""
    sha256 = "offline-model-coordinates"
    def arm_effort(self, side, values):
        import numpy as np
        return np.array(values, dtype=float, copy=True)


def replay(args, source, console, report):
    import numpy as np
    from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES
    with np.load(args.replay, allow_pickle=False) as data:
        names = data["joint_names"].tolist()
        if names != HEXFELLOW_JOINT_NAMES:
            raise ValueError("Replay joint names must match the exact model order")
        times = np.array(data["time_s"], dtype=float)
        values = {name: np.array(data[name], dtype=float) for name in ("q", "qdot", "tau_motor")}
        if "valid_mask" in data and (data["valid_mask"].shape != times.shape or not np.all(data["valid_mask"] == 1)):
            raise ValueError("Replay contains invalid rows; export a contiguous accepted episode first")
    if (times.ndim != 1 or len(times) < 1 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or any(v.shape != (len(times), 14) or not np.isfinite(v).all() for v in values.values())):
        raise ValueError("Replay requires finite monotonic time and aligned (N,14) arrays")
    started = time.monotonic()
    count = 0
    for i, elapsed in enumerate(times-times[0]):
        if elapsed >= args.seconds or console.cancelled() or "finish" in console.poll():
            break
        deadline = started+float(elapsed)
        while time.monotonic() < deadline:
            if console.cancelled():
                break
            time.sleep(min(.005, max(0., deadline-time.monotonic())))
        if console.cancelled():
            break
        frames = {}
        for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
            frames[side] = dict(q=values["q"][i, sl], qdot=values["qdot"][i, sl],
                row=dict(received=deadline, timestamp=float(times[i]), effort_sdk_nm=values["tau_motor"][i, sl]))
        source.on_feedback(frames, now=time.monotonic(), reference=None, state="shadow")
        source.latest()
        if source.fault:
            raise RuntimeError(source.fault)
        report(dict(state="shadow", elapsed_s=float(elapsed)))
        count += 1
    return dict(completed=not console.cancelled(), mode="offline_replay", samples=count,
                duration_s=time.monotonic()-started, motion_commands=0)


def main(argv=None, console=None):
    """Run one session. ``console`` replaces the keyboard, as the control panel does:
    it needs the keyboard console's methods and may have ``publish(state)``, which
    receives what the dashboard shows."""
    # Bound CPU pools before Torch/Pinocchio are imported in this or child processes.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    p = parser()
    args = p.parse_args(argv)
    validate(p, args)
    if args.check:
        from hexfellow_deploy.next.live import LiveTorqueEstimator
        estimator = LiveTorqueEstimator(args.checkpoint, threads=1)
        print(json.dumps(estimator.metadata, indent=2))
        print("Checkpoint contract valid. This does not establish physical torque accuracy.")
        return 0

    from hexfellow_deploy.next.hardware_runtime import PositionStreamSource, plain
    from next_hardware_ui import Shared, start_server
    # Reuse Frank's existing POSIX keyboard implementation; no leader device opens.
    sys.path.insert(0, str(ROOT / "leader_tools"))
    from run_leader_hardware import Console
    if args.hardware:
        from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
        mapping = RobotMapping.load(args.robot_mapping)
    else:
        mapping = ModelCoordinates()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "invocation.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()}, indent=2)+"\n")
    # A model is one folder, checkpoints/<name>/best.pt: the folder is its name.
    model_label = (args.checkpoint.resolve().parent.name if args.checkpoint.name == "best.pt"
                   else args.checkpoint.name)
    source = PositionStreamSource(args.checkpoint, mapping, args.output, mode=args.mode, arm=args.arm,
        lift_position=args.lift_position, gate_on=args.gate_on, gate_off=args.gate_off,
        stiffness=args.stiffness, max_translation=args.max_translation, reference_speed=args.reference_speed,
        max_force=args.max_force, force_deadband=args.force_deadband,
        rezero_after_arming=args.rezero_after_arming, max_rotation=args.max_rotation,
        nominal_gain_scale=args.nominal_gain_scale, admittance=args.admittance,
        joint_stiffness=args.joint_stiffness, joint_deadband=args.joint_deadband,
        joint_speed_deadband=args.joint_speed_deadband, max_excursion=args.max_excursion,
        contact_damping=args.contact_damping if args.admittance == "joint" else None,
        reach=args.reach_plan)
    console, shared = console or Console(), Shared()
    publish = getattr(console, "publish", lambda state: None)
    server = url = None
    result = dict(completed=False, failure="startup incomplete")
    previous_handlers = {}
    report_at = 0.
    reach_done = False

    def report(status):
        nonlocal report_at, reach_done
        console.report(status)
        now = time.monotonic()
        if now < report_at:
            return
        report_at = now+.1
        current = source.snapshot()
        current.update(execute=args.execute, mode=args.mode, elapsed_s=status.get("elapsed_s", 0.),
                       checkpoint=model_label, transport_state=status.get("state"),
                       environment="physical robot" if args.hardware else "offline replay; no robot commands")
        if status.get("state") == "hold" and current.get("ready"):
            current["phase"] = "holding"
        current = plain(current)
        reach = current.get("reach")
        if reach is not None:
            # The dashboard's status line; the panel reads the reach fields themselves.
            text = (f"Reach {100*reach['progress']:.0f}%: tool point {1e3*reach['tool_error_m']:.0f} mm from the target"
                    + (" - arrived, feedback off" if reach["done"] else ""))
            if reach["done"] and not reach_done:
                print(text, flush=True)
            reach_done = reach["done"]
            shared.publish(dict(current, reason=text))
        else:
            shared.publish(current)
        publish(dict(current, dashboard=url))

    try:
        source.start()  # Invalid checkpoint fails before any hardware endpoint opens.
        (args.output / "model_contract.json").write_text(json.dumps(plain(source.metadata), indent=2)+"\n")
        shared.publish(dict(phase="warming", execute=args.execute, mode=args.mode,
            checkpoint=model_label, reason="Keep both arms stationary and untouched during startup"))
        server = start_server(shared, args.port)
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Read-only torque dashboard: {url}", flush=True)
        print("Enter after Ready = arm/resume; Space = hold; Q = finish; Esc/Ctrl-C = cancel.", flush=True)
        if not args.execute:
            print("Observation only: no ownership or motor commands.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda *_: console.cancel.set())
        console.start()
        if args.hardware:
            from hexfellow_deploy.robotics.hardware.position_stream import run_stream_hardware
            from hexfellow_deploy.robotics.hardware.reference_shaper import ShaperSettings

            def poll():
                events = console.poll()
                if not source.snapshot().get("ready", False):
                    events = [event for event in events if event != "resume"]
                return events

            config = SimpleNamespace(arms=("left", "right"), pilot=False, execute=args.execute,
                left_url=args.left_url, right_url=args.right_url, mapping=args.robot_mapping,
                confirm_zero_checked=args.confirm_zero_checked, confirm_workspace_clear=args.confirm_workspace_clear,
                confirm_estop_ready=args.confirm_estop_ready, max_seconds=args.seconds,
                # The transport's own limit stays one ninth above the reference generator's.
                settings=ShaperSettings(max_speed_rad_s=args.reference_speed/.9,
                                        max_accel_rad_s2=.5*args.reference_speed/.135),
                poll=poll, cancelled=console.cancelled, report=report,
                observe_motion=True, shadow_period_s=.01, expected_mapping_sha256=mapping.sha256)
            if args.mode == "compliance" and args.admittance == "joint":
                config.tracking_error_rad = JOINT_ADMITTANCE_TRACKING_LIMIT_RAD
                config.settings = replace(config.settings, step_cap_rad=JOINT_ADMITTANCE_STEP_CAP_RAD)
            result = run_stream_hardware(config, source)
        else:
            result = replay(args, source, console, report)
    except BaseException as error:
        result = dict(completed=False, failure=f"{type(error).__name__}: {error}")
    finally:
        latest = source.snapshot() if source.started else {}
        source.close()
        console.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        result.update(checkpoint=str(args.checkpoint), model_contract=source.metadata,
            mapping_sha256=mapping.sha256, actual_hardware=args.hardware,
            execution_requested=args.execute, validation="Physical performance must be measured on site",
            recording_purpose="Push/estimation diagnostics; not a free-motion training dataset",
            final_estimator=plain(latest))
        (args.output / "result.json").write_text(json.dumps(plain(result), indent=2, allow_nan=False)+"\n")
        final = dict(phase="finished" if result.get("completed") else "fault", mode=args.mode,
            execute=args.execute, reason=result.get("failure") or "Session ended; see saved recording")
        shared.publish(final)
        publish(dict(final, dashboard=None))
        if server is not None:
            server.shutdown()
            server.server_close()
    print(json.dumps(plain(result), indent=2, allow_nan=False), flush=True)
    return 0 if result.get("completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
