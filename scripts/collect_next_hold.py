"""Plan and simulate the hold trajectories for the NEXT known-weight test.

Eight 60-second episodes in the same format as collect_next_varied.py, so the
existing preview gallery, Trajectory recording page and exporter run them
unchanged. Each episode starts at the nominal start pose and:

    1-6 s    moves both arms to a pre-pose 0.12 rad (6.9 deg) away from the target
             on J1-J4 (the approach direction: "plus" or "minus")
    6-20 s   holds the pre-pose
    20-25 s  moves to the target pose
    25-60 s  holds the target pose still: the window for hanging the weight

Use of the still window, counted from the moment the arms stop after the second
move: hang the weight gently at 8 s, take it off at 23 s. The scoring script
leaves out 3 s on each side of both moments, so it scores 1-5 s (no weight),
11-20 s (weight on) and 26 s to the end (weight off again). Being a second or
two early or late does not matter.

The targets are the nominal training pose (P0) and three poses with the hands
out to the side (P1 high, P2 low and back, P3 middle), where a weight at the
gripper loads the shoulder joints well above their static friction. The right
arm mirrors the left. With both arms out, keep about 1.6 m of width clear.

The ExcitationTrajectory format needs three phases that use all three
excitation families. Here the excitations are zero (broad, multisine) or
0.0001 rad on J7 during the pre-pose hold (sparse), so nothing moves during the
measurement window. The specs keep type "next_varied_session" for that reason
and carry a "hold_test" block describing the test.

These recordings contain intended external loading. Do not export them on the
Trajectory page: that export means "no contact" (export_training refuses these
plans). scripts/next_weight_test.py score reads the raw recording itself.

Run from the repository root:
    python scripts/collect_next_hold.py --output runs/next_hold_v1
then build the gallery for the Trajectory page:
    python scripts/preview_next_trajectories.py --data runs/next_hold_v1 \\
        --planned --flip-j5 --preserve-tool-axes --all --fps 10 --output runs/next_hold_v1_preview
(the same wrist branch as the next_varied hardware recordings).
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qpsolvers  # noqa: F401,E402  (keep the collector's qpsolvers-before-Pinocchio import order)
import collect_next_varied as varied  # noqa: E402

GENERATOR = "next_hold_v1"
MIRROR = np.array([-1., 1., -1., 1., -1., 1., -1.])   # right arm = MIRROR * left arm
APPROACH_RAD = .12                                     # pre-pose offset on J1-J4
STILL_WINDOW_S = (25., 60.)
HANG_AFTER_STILL_S, REMOVE_AFTER_STILL_S, GUARD_S = 8., 23., 3.   # next_weight_test.py scores by these
# Left-arm J1-J4 offsets from the nominal start pose, in rad. J5-J7 stay nominal.
POSES = {
    "P0_nominal": [0., 0., 0., 0.],
    "P1_side_high": [-.2795, -.4443, .5374, -.5468],
    "P2_side_low_back": [.3698, -.4471, -.5029, -.5484],
    "P3_side_middle": [.1408, -.4386, .1197, -.5202],
}
APPROACHES = {"plus": 1., "minus": -1.}


def episodes():
    return [(pose, approach) for pose in POSES for approach in APPROACHES]


def both_arms(nominal, left_offset):
    """15-coordinate pose: lift fixed, left = nominal + offset, right mirrored."""
    offset = np.zeros(7)
    offset[:4] = left_offset
    q = np.asarray(nominal, dtype=float).copy()
    q[1:8] += offset
    q[8:15] += MIRROR * offset
    return q


def make_hold_spec(index, pose, approach, geo):
    names, lower, upper, starts = geo
    initial = np.asarray(starts["nominal"], dtype=float).copy()
    target = both_arms(initial, POSES[pose])
    pre = both_arms(initial, np.asarray(POSES[pose]) + APPROACHES[approach] * APPROACH_RAD)
    used = np.stack([initial, pre, target])
    for label, q in (("initial", initial), ("pre-pose", pre), ("target", target)):
        if np.any(q[1:] < np.asarray(lower[1:]) + .06) or np.any(q[1:] > np.asarray(upper[1:]) - .06):
            raise ValueError(f"{pose}/{approach}: {label} is within 0.06 rad of a joint limit")
    # Operating region: a box around the poses this episode uses, like the varied plans' box.
    lo = np.round(np.maximum(used.min(0) - .08, np.asarray(lower) + .05), 6)
    hi = np.round(np.minimum(used.max(0) + .08, np.asarray(upper) - .05), 6)
    lo[0] = hi[0] = initial[0]

    zero = np.zeros(15)
    tiny = 1e-4
    sparse_pulses = []
    for part, (selected, arms) in enumerate((([7], ["left"]), ([14], ["right"]), ([7, 14], ["left", "right"]))):
        amplitude = np.zeros(15)
        amplitude[selected] = tiny
        pulse = varied._pulse_spec(amplitude, float(4 * part), 4.)
        pulse.update(arms=arms, requested_joint_indices=selected)
        sparse_pulses.append(pulse)
    excitations = [
        ("sparse", pre, ["left", "right"],
         dict(kind="sparse", arms=["left", "right"], pulses=sparse_pulses)),
        ("broad", target, ["left"],
         dict(kind="broad", arms=["left"], requested_joint_mask=[False] * 15,
              pulses=[varied._pulse_spec(zero, 0., 12.)])),
        ("multisine", target, ["left", "right"],
         dict(kind="multisine", amplitude=zero.tolist(), frequencies_hz=[[.1, .2]] * 15,
              phases_rad=[[0., 0.]] * 15, weights=[[.5, .5]] * 15,
              planned_amplitude_scale=[1.] * 15, arms=["left", "right"],
              requested_joint_mask=[False] * 15)),
    ]
    anchor_names = ["pre_pose", "target", "target"]
    phases = []
    for i, (family, anchor, arms, excitation) in enumerate(excitations):
        start = 1. + 19. * i
        phases.append(dict(family=family, anchor_name=anchor_names[i], anchor=anchor.tolist(), arms=arms,
                           start_s=start, end_s=start + 19., duration_s=19., transition_s=5., hold_s=2.,
                           excitation_s=12., excitation_start_s=start + 7., excitation=excitation))
    return dict(
        name=f"next_hold_{index:02d}", type="next_varied_session", posture="nominal",
        arms=["left", "right"], sample_interval_s=.01, settle_s=1., final_hold_s=2., duration_s=60.,
        joint_names=list(names), initial_joint_state=initial.tolist(), phases=phases, waypoint_seed=0,
        planned_derivative_caps=dict(velocity_rad_s=.45, acceleration_rad_s2=.9, jerk_rad_s3=4.),
        operating_region=dict(lower=lo.tolist(), upper=hi.tolist(),
                              description="Box of 0.08 rad around this episode's poses; fixed lift"),
        hold_test=dict(pose=pose, approach=approach, approach_offset_rad=APPROACHES[approach] * APPROACH_RAD,
                       left_offset_J1_J4_rad=POSES[pose], still_window_s=list(STILL_WINDOW_S),
                       hang_after_still_s=HANG_AFTER_STILL_S, remove_after_still_s=REMOVE_AFTER_STILL_S,
                       guard_s=GUARD_S,
                       suggested="count from the moment the arms stop: hang gently at 8 s, take off at 23 s",
                       contains_external_load=True),
        purpose="Known-weight NEXT test. Hardware recordings contain intended external load: "
                "never export them as training data; score them with next_weight_test.py.")


def write_plan(output, geo):
    if output.exists():
        raise FileExistsError("Output exists: use --resume or choose a new directory")
    output.mkdir(parents=True)
    n = len(episodes())
    plan = dict(schema_version=1, generator=GENERATOR,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                duration_s=60. * n, split_seconds=dict(test=60. * n), session_seconds=60., completed=False,
                note="Hold trajectories for the known-weight test; not training data.")
    varied.write_json(output / "collection.json", plan)
    directory = output / "test"
    (directory / "specs").mkdir(parents=True)
    rows = []
    for index, (pose, approach) in enumerate(episodes()):
        name = f"episode_{index:03d}"
        spec_path = directory / "specs" / f"{name}.json"
        varied.write_json(spec_path, make_hold_spec(index, pose, approach, geo))
        rows.append(dict(name=name, accepted=False, status="planned", duration_s=0.,
                         data_path=f"{name}/plant/next_data.npz", summary_path=f"{name}/summary.json",
                         metadata_path=f"{name}/metadata.json", spec_path=f"specs/{name}.json",
                         spec_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                         posture="nominal", arms=["left", "right"], hold_pose=pose, approach=approach,
                         rejection_reasons=[]))
    varied.write_json(directory / "manifest.json", dict(
        schema_version=1, kind="next_hold_test_suite", generator=GENERATOR, split_role="test",
        completed=False, requested_duration_s=60. * n, accepted_duration_s=0., episodes=rows))
    return plan


def check_plan(output, geo):
    """Regenerate every spec and refuse a plan that was edited by hand."""
    manifest = json.loads((output / "test" / "manifest.json").read_text())
    if [r["name"] for r in manifest["episodes"]] != [f"episode_{i:03d}" for i in range(len(episodes()))]:
        raise ValueError("Episode list differs from this generator")
    for index, (row, (pose, approach)) in enumerate(zip(manifest["episodes"], episodes())):
        path = output / "test" / row["spec_path"]
        if json.loads(path.read_text()) != make_hold_spec(index, pose, approach, geo):
            raise ValueError(f"Specification changed: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["spec_sha256"]:
            raise ValueError(f"Specification hash changed: {path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New collection folder")
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--plan-only", action="store_true", help="Write the specs without simulating")
    parser.add_argument("--resume", action="store_true", help="Simulate the remaining episodes of an existing plan")
    args = parser.parse_args()
    output = args.output.resolve()
    geo = varied.geometry()
    if args.resume:
        plan = json.loads((output / "collection.json").read_text())
        if plan.get("generator") != GENERATOR:
            parser.error("Resume needs a collection made by this script")
    else:
        plan = write_plan(output, geo)
    print("Collection:", output, flush=True)
    if args.plan_only:
        return
    manifest = check_plan(output, geo)
    directory = output / "test"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(varied.run_episode, directory, row, geo[0][1:]): row for row in manifest["episodes"]}
        for future in as_completed(futures):
            row = futures[future]
            try:
                row.update(future.result())
            except Exception as error:
                row.update(accepted=False, status="error", rejection_reasons=[f"{type(error).__name__}: {error}"])
            manifest["accepted_duration_s"] = sum(r["duration_s"] for r in manifest["episodes"] if r["accepted"])
            manifest["completed"] = all(r["accepted"] for r in manifest["episodes"])
            varied.write_json(directory / "manifest.json", manifest)
            print(f"{row['name']} ({row['hold_pose']}, {row['approach']}): {row['status']} "
                  + "; ".join(row["rejection_reasons"]), flush=True)
    plan["completed"] = manifest["completed"]
    varied.write_json(output / "collection.json", plan)
    if not plan["completed"]:
        raise RuntimeError(f"Some episodes were rejected; see {directory}")
    print(f"Done: {len(manifest['episodes'])} hold episodes. Next: preview_next_trajectories.py --planned", flush=True)


if __name__ == "__main__":
    main()
