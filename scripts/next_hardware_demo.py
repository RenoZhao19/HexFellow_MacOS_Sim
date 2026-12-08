#!/usr/bin/env python3
"""Real-arm NEXT torque display and fixed-goal admittance through native POSITION.

--check and --replay open no devices. --hardware observes by default. Holding
or yielding requires --execute and the existing on-site motion confirmations.
The browser is read-only. Enter arms, Space holds, Q finishes, Esc/Ctrl-C cancels.
"""
from __future__ import annotations

import argparse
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


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    route = p.add_mutually_exclusive_group(required=True)
    route.add_argument("--check", action="store_true", help="Validate checkpoint offline and exit")
    route.add_argument("--replay", type=Path, help="Replay one model-coordinate NPZ to the read-only display")
    route.add_argument("--hardware", action="store_true", help="Connect actual arm endpoints; observe unless --execute")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mode", choices=("monitor", "compliance"), default="monitor")
    p.add_argument("--arm", choices=("left", "right"), default="right", help="Arm allowed to yield; both arms are measured and held")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--left-url")
    p.add_argument("--right-url")
    p.add_argument("--robot-mapping", type=Path)
    p.add_argument("--lift-position", type=float, help="Measured, physically fixed lift coordinate in metres; required for compliance")
    for name in ("zero-checked", "workspace-clear", "estop-ready", "fixed-support", "estimator-checked"):
        p.add_argument("--confirm-"+name, action="store_true")
    p.add_argument("--gate-on", type=float, default=1., help="Estimated per-arm joint torque norm activation threshold, Nm")
    p.add_argument("--gate-off", type=float, default=.6)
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
    if args.execute and not args.hardware:
        p.error("--execute is only valid with --hardware")
    if args.hardware and not all((args.left_url, args.right_url, args.robot_mapping)):
        p.error("Both real arm URLs and --robot-mapping are required; missing arms are not zero-filled")
    if args.execute and not all((args.confirm_zero_checked, args.confirm_workspace_clear, args.confirm_estop_ready)):
        p.error("--execute requires the existing zero-checked, workspace-clear and estop-ready confirmations")
    if args.mode == "compliance" and not args.check:
        if args.lift_position is None or not math.isfinite(args.lift_position):
            p.error("Compliance needs the actual fixed --lift-position in model metres")
        if args.execute and not (args.confirm_fixed_support and args.confirm_estimator_checked):
            p.error("Compliance execution requires fixed-support and estimator-checked confirmations after observation tests")
    if args.replay is not None and not args.replay.is_file():
        p.error("--replay must be an existing NPZ recording")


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


def main(argv=None):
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
    source = PositionStreamSource(args.checkpoint, mapping, args.output, mode=args.mode, arm=args.arm,
        lift_position=args.lift_position, gate_on=args.gate_on, gate_off=args.gate_off)
    console, shared = Console(), Shared()
    server = None
    result = dict(completed=False, failure="startup incomplete")
    previous_handlers = {}
    report_at = 0.

    def report(status):
        nonlocal report_at
        console.report(status)
        now = time.monotonic()
        if now < report_at:
            return
        report_at = now+.1
        current = source.snapshot()
        current.update(execute=args.execute, mode=args.mode, elapsed_s=status.get("elapsed_s", 0.),
                       checkpoint=args.checkpoint.name, transport_state=status.get("state"),
                       environment="physical robot" if args.hardware else "offline replay; no robot commands")
        if status.get("state") == "hold" and current.get("ready"):
            current["phase"] = "holding"
        shared.publish(plain(current))

    try:
        source.start()  # Invalid checkpoint fails before any hardware endpoint opens.
        (args.output / "model_contract.json").write_text(json.dumps(plain(source.metadata), indent=2)+"\n")
        shared.publish(dict(phase="warming", execute=args.execute, mode=args.mode,
            checkpoint=args.checkpoint.name, reason="Keep both arms stationary and untouched during startup"))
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
                settings=ShaperSettings(max_speed_rad_s=.15, max_accel_rad_s2=.5),
                poll=poll, cancelled=console.cancelled, report=report,
                observe_motion=True, shadow_period_s=.01, expected_mapping_sha256=mapping.sha256)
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
        shared.publish(dict(phase="finished" if result.get("completed") else "fault", mode=args.mode,
            execute=args.execute, reason=result.get("failure") or "Session ended; see saved recording"))
        if server is not None:
            server.shutdown()
            server.server_close()
    print(json.dumps(plain(result), indent=2, allow_nan=False), flush=True)
    return 0 if result.get("completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
