#!/usr/bin/env python3
"""Before and after a reach session (Demo 2b). Opens no device.

    preview: plan the reach from the arm posture in a recorded run, as Enter would,
             and draw the path. Record the posture with a monitor session first.
    plot:    draw a reach session: the measured tool point against the planned one,
             when the arm was pushed, how far it was carried and how it came back.

    .venv/bin/python scripts/next_reach.py preview runs/next_hw_observe_01 --arm right \\
        --reach-move 0.10 -0.03 -0.05 --reach-approach 0 0 0.05
    .venv/bin/python scripts/next_reach.py plot runs/next_hw_reach_right_01
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ARM14 = {"left": slice(0, 7), "right": slice(7, 14)}
# The session keeps references inside the SDK limits less 0.05 + 0.02 rad. The SDK
# limits are only known on the robot; the model limits stand in for them here.
MARGIN_RAD = .07
# Both arms hanging straight down, as measured at home on 2026-12-11 (runs/next_hw_reach_right_01).
HOME = np.array([1.572, 1.566, 1.567, .006, -.001, -.004, -.001, -1.567, 1.564, -1.572, .007, -.002, -.003, -.001])


def kinematics():
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    return Kinematics(ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                      load_assembly(ROOT / "configs/robot/maver_gp80.yaml"))


def tool_points(kin, side, lift, rows14, tool_offset):
    from hexfellow_deploy.robot.joints import JOINTS
    points = []
    for q in rows14:
        kin.update(dict(zip(JOINTS, np.r_[lift, q])))
        pose = kin.pose(side)
        points.append(pose.translation + pose.rotation @ np.asarray(tool_offset, dtype=float))
    return np.array(points)


def read_trace(run):
    rows = []
    with (Path(run) / "diagnostic_samples.jsonl").open() as trace:
        for line in trace:
            rows.append(json.loads(line))
    return rows


def resting_posture(run):
    """The last sample of both arms at rest in a recorded run."""
    for row in reversed(read_trace(run)):
        if row.get("q") is not None and row.get("qdot") is not None and np.max(np.abs(row["qdot"])) <= .01:
            return np.array(row["q"], dtype=float)
    raise SystemExit(f"{run}: no sample with both arms at rest")


def preview(args):
    from hexfellow_deploy.next.reach import Reach
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = HOME.copy() if str(args.run) == "home" else resting_posture(args.run)
    kin = kinematics()
    base = q.copy()
    if args.reach_via:
        base[ARM14[args.arm]] = args.reach_via
    start = tool_points(kin, args.arm, args.lift_position, [base], args.reach_tool_offset)[0]
    target = np.array(args.reach) if args.reach else start + args.reach_move
    approach = np.array(args.reach_approach)
    points = [target] if not approach.any() else [target + approach, target]
    try:
        plan = Reach.plan(kin, args.arm, args.lift_position, q, q, points, tool_offset=args.reach_tool_offset,
                          hand_speed=args.reach_speed, joint_speed=.5 * args.reference_speed,
                          via=args.reach_via, via_speed=.65 * args.reference_speed)
    except ValueError as error:
        raise SystemExit(f"Not plannable from this posture: {error}")
    rows = np.repeat(q[None], len(plan.increments), axis=0)
    rows[:, ARM14[args.arm]] += plan.increments
    path = tool_points(kin, args.arm, args.lift_position, rows, args.reach_tool_offset)
    low = kin.model.lowerPositionLimit[kin.arm_indices[args.arm]]
    high = kin.model.upperPositionLimit[kin.arm_indices[args.arm]]
    arm = rows[:, ARM14[args.arm]]
    margin = np.minimum(arm - low, high - arm).min(axis=0)
    print("Posture: home" if str(args.run) == "home" else f"Posture: last resting sample of {args.run}")
    now = tool_points(kin, args.arm, args.lift_position, [q], args.reach_tool_offset)[0]
    print(f"Tool point now   {np.round(now, 3).tolist()} m (base frame, lift {args.lift_position} m)")
    if args.reach_via:
        print(f"Via posture      {np.round(start, 3).tolist()} m, reached joint by joint; the line starts here")
    for name, point in zip(("Approach point" if len(points) == 2 else "", "Target"), points):
        if name:
            print(f"{name:16} {np.round(point, 3).tolist()} m")
    print(f"Duration {len(plan.increments) / 100:.1f} s, peak joint speed "
          f"{np.max(np.abs(np.diff(plan.increments, axis=0))) / .01:.3f} rad/s")
    print("Joint travel (rad)        " + " ".join(f"{v:+.3f}" for v in plan.increments[-1]))
    print("Closest to model limit    " + " ".join(f"{v:6.3f}" for v in margin))
    if margin.min() < MARGIN_RAD:
        joint = int(np.argmin(margin)) + 1
        print(f"REFUSE: J{joint} comes within {margin.min():+.3f} rad of its model limit; the session refuses "
              f"paths closer than about {MARGIN_RAD} rad (SDK bounds). Choose a smaller or different move.")
    else:
        print(f"OK: every joint stays at least {MARGIN_RAD} rad inside its model limit.")

    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, (i, j, a, b) in zip(axes, ((0, 1, "x (forward)", "y (left)"), (0, 2, "x (forward)", "z (up)"))):
        axis.plot(path[:, i], path[:, j], "-", color="tab:blue", label="planned tool point")
        axis.plot(*now[[i, j]], "o", color="tab:green", label="now")
        axis.plot(*start[[i, j]], "s", color="tab:gray", label="line starts")
        axis.plot(*np.array(points)[:, [i, j]].T, "x", color="tab:red", ms=10, label="approach / target")
        axis.set(xlabel=f"{a}, m", ylabel=f"{b}, m", aspect="equal")
        axis.grid(alpha=.3)
    axes[0].legend()
    figure.suptitle(f"{args.arm} arm reach, {len(plan.increments) / 100:.1f} s")
    output = (Path(args.run) if str(args.run) != "home" else ROOT / "runs") / "reach_preview.png"
    figure.savefig(output, dpi=120, bbox_inches="tight")
    print(f"Saved {output}")


def intervals(flags, times):
    flags = np.r_[False, flags, False]
    edges = np.flatnonzero(np.diff(flags.astype(int)))
    return [(times[a], times[b - 1]) for a, b in zip(edges[::2], edges[1::2])]


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(args.run)
    invocation = json.loads((run / "invocation.json").read_text())
    reach, side, lift = invocation.get("reach_plan"), invocation["arm"], invocation["lift_position"]
    if not reach:
        raise SystemExit(f"{run} is not a reach session")
    rows = [row for row in read_trace(run) if row.get("reach") and row.get(side, {}).get("offset") is not None]
    if not rows:
        raise SystemExit(f"{run}: no reach samples (was the session armed?)")
    offset = np.zeros((len(rows), 14))
    offset[:, ARM14[side]] = [row[side]["offset"] for row in rows]
    measured_q = np.array([row["q"] for row in rows])
    # The plan is joint travel from the posture at arming (reach.py): the measured arm,
    # servo droop included, is meant to follow q_armed + (goal - goal_armed).
    # Space and Enter arm again and plan anew: each arming has its own start.
    goal = np.array([row["target"] for row in rows]) - offset
    arming = np.array([row.get("generation", 0) for row in rows])
    first = np.array([int(np.argmax(arming == value)) for value in arming])
    planned_q = measured_q[first] + goal - goal[first]
    arrived = next((index for index, row in enumerate(rows) if row["reach"]["done"]), None)
    if arrived is not None:
        # From here the goal also carries the sag correction; the plan stays where it ended.
        planned_q[arrived:] = planned_q[arrived]
    times = np.array([row["time_s"] for row in rows])
    times -= times[0]
    kin = kinematics()
    tool = reach.get("tool_offset_m") or (0., 0., 0.)
    measured = tool_points(kin, side, lift, measured_q, tool)
    planned = tool_points(kin, side, lift, planned_q, tool)
    deviation = 1e3 * np.linalg.norm(measured - planned, axis=1)
    to_target = 1e3 * np.array([row["reach"]["tool_error_m"] for row in rows])
    progress = 100 * np.array([row["reach"]["progress"] for row in rows])
    pushed = np.array([bool(row[side].get("gate_active")) for row in rows])
    drive = np.linalg.norm([row[side].get("torque_beyond_deadband_nm") or np.zeros(7) for row in rows], axis=1)
    done = next((t for t, row in zip(times, rows) if row["reach"]["done"]), None)

    print(f"{run.name}: {side} arm, {times[-1]:.1f} s of reach")
    for start, end in intervals(pushed, times):
        during = (times >= start) & (times <= end)
        after = times >= end + 1.
        back = deviation[after][0] if after.any() else float("nan")
        print(f"  pushed {start:5.1f}-{end:5.1f} s: carried up to {deviation[during].max():.0f} mm off the plan, "
              f"{back:.1f} mm off it 1 s after the release, progress stood at {progress[during].min():.0f}-{progress[during].max():.0f}%")
    print(f"  untouched following: {np.median(deviation[~pushed]):.1f} mm median from the plan (servo lag)")
    print(f"  done: {'at %.1f s' % done if done is not None else 'no'}; "
          f"tool point {to_target[-1]:.1f} mm from the target at the end")

    figure, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for axis in axes:
        for start, end in intervals(pushed, times):
            axis.axvspan(start, end, color="tab:orange", alpha=.15, lw=0)
        if done is not None:
            axis.axvline(done, color="tab:green", ls=":", lw=1)
        axis.grid(alpha=.3)
    for i, (name, color) in enumerate(zip("xyz", ("tab:blue", "tab:red", "tab:purple"))):
        axes[0].plot(times, measured[:, i], color=color, label=f"{name} measured")
        axes[0].plot(times, planned[:, i], "--", color=color, alpha=.7, label=f"{name} planned")
    axes[0].set_ylabel("tool point, m (base)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].plot(times, deviation, color="black", label="measured - planned")
    axes[1].plot(times, to_target, color="tab:green", label="measured - target")
    axes[1].set_ylabel("distance, mm")
    axes[1].set_yscale("symlog", linthresh=5)
    axes[1].legend(fontsize=8)
    axes[2].plot(times, progress, color="tab:blue", label="plan progress, %")
    axes[2].set_ylabel("progress, %")
    twin = axes[2].twinx()
    twin.plot(times, drive, color="tab:orange", lw=.8, label="torque beyond deadband, Nm")
    twin.set_ylabel("Nm", color="tab:orange")
    axes[2].set_xlabel("time since arming, s (orange: pushed, green: done)")
    figure.suptitle(f"{run.name}: push, comply, return to the plan, arrive")
    output = run / "reach_plot.png"
    figure.savefig(output, dpi=120, bbox_inches="tight")
    print(f"Saved {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("preview", help="Plan from a recorded resting posture and draw the path")
    first.add_argument("run", type=Path, help='A run directory with diagnostic_samples.jsonl, e.g. a monitor '
                       'session, or "home" for both arms hanging straight down')
    first.add_argument("--reach-via", type=float, nargs=7)
    first.add_argument("--arm", choices=("left", "right"), default="right")
    target = first.add_mutually_exclusive_group(required=True)
    target.add_argument("--reach", type=float, nargs=3)
    target.add_argument("--reach-move", type=float, nargs=3)
    first.add_argument("--reach-approach", type=float, nargs=3, default=(0., 0., 0.))
    first.add_argument("--reach-tool-offset", type=float, nargs=3, default=(0., 0., 0.))
    first.add_argument("--reach-speed", type=float, default=.05)
    first.add_argument("--reference-speed", type=float, default=.30)
    first.add_argument("--lift-position", type=float, default=.3,
                       help="Matters only for --reach: a relative move is the same at every lift height")
    second = commands.add_parser("plot", help="Draw a finished reach session")
    second.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    (preview if args.command == "preview" else plot)(args)


if __name__ == "__main__":
    main()
