"""Replay a recorded stereo observation and encoders with the UMI CAD tool, offline."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from .controller import Config
from .nominal_plot import write_nominal_plot
from .nominal_preview import build_base_preview, build_preview
from .nominal_trial import write_new
from .reach_setup import find_reach_setup
from .umi_tool import resolve_arm_tool


def replay(recording, opening_deg=None):
    """Return a compact reach report, the selected path, and its target label."""
    if "start_q_rad" in recording:
        joints = recording["start_q_rad"]
        left, right = joints[:7], joints[7:]
    elif "joints_rad" in recording:
        joints = recording["joints_rad"]
        left, right = joints[:7], joints[7:]
    else:
        first = recording["samples"][0]
        left, right = first["left_q_rad"], first["right_q_rad"]

    side = recording.get("side", "right")
    offset, tool = resolve_arm_tool(dict(side=side, tool_model="umi_v1.1", tool_opening_deg=opening_deg))
    config = Config(**recording.get("pick_config", {"speed_m_s": recording.get("peak_cartesian_speed_m_s", .025)}))
    inputs = dict(left_q_rad=left, right_q_rad=right, side=side, selected_tool=tool, tcp_offset_m=offset)
    original = build_preview(raw_left_xyz_m=recording["raw_left_xyz_m"], lift_m=recording["lift_m"],
                             config=config, base_from_raw_left=recording.get("T_base_from_raw_left"),
                             camera_mount_source=recording.get("camera_mount_source"), **inputs)
    search = find_reach_setup(original, config=config, tcp_offset_m=offset)
    chosen = original
    scenario = "recorded_target"
    target_label = "Recorded bottle surface"
    candidate = search["candidate"]
    if candidate is not None:
        # Recreate the full FK trace. The setup search retains only compact verification metrics.
        raised = search.get("raised_target")
        if raised:
            scenario = "raised_target"
            target = raised["target_base_xyz_m"]
            height = original["lift_m"]
            target_label = f"Modeled bottle surface (+{100 * raised['raise_m']:.1f} cm)"
        else:
            scenario = "alternate_parked_lift"
            target = original["target_base_xyz_m"]
            height = candidate["lift_m"]
        config = replace(config, approach_pitch_deg=candidate["approach_pitch_deg"])
        chosen = build_base_preview(target_base_xyz_m=target, lift_m=height, config=config, **inputs)

    keys = ("target_base_xyz_m", "lift_m", "approach_pitch_deg", "waypoints", "verification", "collision_check")
    summary = dict(camera_mount_source=original["camera_mount_source"],
                   T_base_from_raw_left=original["T_base_from_raw_left"], scope="Offline kinematic replay. Bottle contact, custom hand and table clearance, "
                         "and the camera mount on the physical robot are unverified.",
                   selected_tool=tool, tcp_offset_m=offset, side=side, tool_opening_deg=opening_deg,
                   raw_left_xyz_m=recording["raw_left_xyz_m"], original={k: original[k] for k in keys},
                   setup_search=search, plotted_scenario=scenario, plotted_pick_config=asdict(config),
                   plotted_trajectory={k: chosen[k] for k in keys})
    return summary, chosen, target_label


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Saved trajectory or nominal stereo/encoder observation JSON")
    parser.add_argument("--opening-deg", type=float,
                        help="Zero-shear CAD opening for the pad-face midpoint. Default uses the named TCP.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for reach.json and trajectory.png")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Select a new output directory: {args.output}")
    raw = args.recording.read_bytes()
    summary, plan, target_label = replay(json.loads(raw), args.opening_deg)
    summary["recording_sha256"] = sha256(raw).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    write_new(args.output / "reach.json", summary)
    write_nominal_plot(plan, args.output / "trajectory.png", target_label=target_label)
    print(f"{summary['selected_tool']} | {summary['plotted_scenario']} | {plan['verification']['reason']}")
    print(f"Saved {args.output / 'reach.json'} and {args.output / 'trajectory.png'}")
    return 0 if plan["verification"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
