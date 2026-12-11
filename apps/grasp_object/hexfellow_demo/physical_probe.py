"""Observe the two X7 arms and print the estimated force at one custom pinch point."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from math import hypot, isfinite
from pathlib import Path
from types import SimpleNamespace

from .physical_site import panel_endpoint, panel_files
from .umi_tool import resolve_arm_tool


def probe(path, output, seconds):
    import qpsolvers  # Deployment native library import order.
    import hexfellow_deploy
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robotics.hardware.position_stream import run_stream_hardware
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
    from .next_force import ForceLimits, NextPushForce, next_monitor

    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("--seconds must be positive and finite")
    document = json.loads(path.read_text())
    arm = document["arm"]
    offset, tool = resolve_arm_tool(arm)
    if arm.get("side") not in ("left", "right") or offset is None:
        raise ValueError("Set arm.side and either arm.tool_model or arm.tcp_offset_m in the site file")
    root, panel, mapping_path, checkpoint = panel_files(document, path.parent)
    if not Path(hexfellow_deploy.__file__).resolve().is_relative_to(root):
        raise ValueError(f"Run with the deployment interpreter in {root}/.venv/bin")
    mapping = RobotMapping.load(mapping_path)
    if not mapping.effective_review.get("mapping_checked"):
        raise ValueError("Signed force estimates require the team's reviewed joint mapping")
    settings = document.get("force_limits") or {}
    limits = None
    if all(settings.get(name) is not None for name in ForceLimits.__dataclass_fields__):
        limits = ForceLimits(**settings)
    fk = Kinematics(root / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                    load_assembly(root / "configs/robot/maver_gp80.yaml"))
    # This SDK path disables device-periodic senders and calls shadow(). It never
    # acquires the arms or offers an operator event for enabling control.
    config = SimpleNamespace(arms=("left", "right"), pilot=False, execute=False,
                             left_url=panel_endpoint(panel, "left"), right_url=panel_endpoint(panel, "right"),
                             mapping=mapping_path, expected_mapping_sha256=mapping.sha256,
                             observe_motion=True, shadow_period_s=.01, max_seconds=seconds)
    state = None
    estimator = NextPushForce(lambda: state, fk, arm["side"], offset, limits)
    output.mkdir(parents=True, exist_ok=False)
    n = 0
    last_stamp = None
    next_print = 0.
    with next_monitor(checkpoint, mapping, output, side=arm["side"]) as monitor, \
            (output / "pinch_force.jsonl").open("x") as samples:
        def report(status):
            nonlocal state, n, last_stamp, next_print
            state = monitor.snapshot()
            elapsed = status["elapsed_s"]
            line = state.get("reason") or status.get("reason") or "Waiting for NEXT"
            if state.get("ready") and status["reason"] in ("aligned", "not aligned"):
                try:
                    reading = estimator.measure()
                except (KeyError, TypeError, ValueError, RuntimeError) as error:
                    line = str(error)
                else:
                    quality = "uncommissioned"
                    if limits is not None:
                        try:
                            reading.check(limits)
                            quality = "within site limits"
                        except RuntimeError as error:
                            quality = str(error)
                    if reading.sample_s != last_stamp:
                        row = dict(**asdict(reading), elapsed_s=elapsed, quality=quality)
                        samples.write(json.dumps(row, allow_nan=False) + "\n")
                        n += 1
                        last_stamp = reading.sample_s
                    x, y, z = reading.force_base_n
                    line = (f"base force ({x:+.2f}, {y:+.2f}, {z:+.2f}) N  |F| {hypot(x, y, z):.2f} N  "
                            f"unexplained {reading.unexplained_torque_nm:.3f} Nm  "
                            f"min singular {reading.min_singular_m:.4f} m  [{quality}]")
            if elapsed >= next_print:
                print(f"{elapsed:6.2f}s  {line}", flush=True)
                next_print = elapsed + .2

        config.report = report
        tag = "site limits loaded" if limits else "force limits uncommissioned"
        print(f"Read-only X7 force probe, {arm['side']} pinch, {tool}, {tag}. "
              "Keep both arms still and untouched during bias capture.", flush=True)
        outcome = run_stream_hardware(config, monitor)
    print(f"Saved {n} distinct force readings in {output / 'pinch_force.jsonl'}", flush=True)
    if not outcome["completed"]:
        raise RuntimeError(outcome.get("failure") or "Physical observer stopped")
    if not n:
        raise RuntimeError("No fresh, observable pinch-force samples during the requested interval")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True, help="Pickup site JSON with the installed tool geometry")
    parser.add_argument("--seconds", type=float, default=30., help="Observation duration after connecting")
    parser.add_argument("--output", type=Path, default=None, help="New directory for force readings and NEXT trace")
    args = parser.parse_args(argv)
    output = args.output or Path("runs") / datetime.now().strftime("physical_force_%Y%m%d_%H%M%S_%f")
    try:
        probe(args.site.expanduser(), output.expanduser(), args.seconds)
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, TypeError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Force probe: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
