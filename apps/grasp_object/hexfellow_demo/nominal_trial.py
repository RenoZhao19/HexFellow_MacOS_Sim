"""Preview one URDF-based reach from a live stereo pair and stationary encoders."""
import argparse
from datetime import datetime
import json
from pathlib import Path


def write_new(path, document):
    with path.open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("right", "left"), default="right")
    parser.add_argument("--label", default="bottle")
    parser.add_argument("--output", type=Path, help="New directory for the detection and read-only path")
    args = parser.parse_args()

    from .nominal_input import capture_nominal_inputs
    from .nominal_preview import build_preview
    from .nominal_plot import write_nominal_plot

    app = Path(__file__).resolve().parents[1]
    directory = args.output or app / "runs" / datetime.now().strftime("urdf_preview_%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Saving the stereo snapshot and model preview in {directory}", flush=True)
    observation = capture_nominal_inputs(app.parents[1], label=args.label, snapshot_path=directory / "detection.jpg")
    write_new(directory / "observation.json", observation)
    print(f"Captured {args.label} and the stationary encoder state. Solving the {args.side}-arm reach.", flush=True)
    joints = observation["joints_rad"]
    plan = build_preview(raw_left_xyz_m=observation["raw_left_xyz_m"], lift_m=observation["lift_m"],
                         left_q_rad=joints[:7], right_q_rad=joints[7:], side=args.side)
    write_new(directory / "trajectory.json", plan)
    write_nominal_plot(plan, directory / "trajectory.png")
    print(f"Preview saved in {directory}", flush=True)
    check = plan["verification"]
    if not check["passed"]:
        print(f"Offline IK stopped at {check['stopped_at']}. {check['reason']}", flush=True)
        return 2
    print("Offline IK reached all requested waypoints.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
