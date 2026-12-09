# NEXT known-weight test

Hang a weight of known mass from one gripper while the robot holds a pose, and
compare each NEXT estimator's external torque with the true value
`tau_true = -J(q)^T F`, `F = (0, 0, -m g)` at the gripper TCP. Only geometry
enters the truth, so it does not depend on the model errors being tested.

Three estimators are compared. All are trained only on free-motion recordings:

| | Inputs | Predicts |
|---|---|---|
| A | `q, qdot, q_cmd - q` | motor torque |
| B | `q, qdot` | motor torque |
| C | `q, qdot`, last motion direction of each joint | motor torque minus MuJoCo gravity |

The weight recordings are test data only. They are never used for training.

This covers the static part of step 2 in [NEXT_FINAL_PROJECT_PLAN.md](NEXT_FINAL_PROJECT_PLAN.md):
four postures, each reached from two directions. The weight is hung during the hold, so each
recording carries its own no-weight reference. The report gives two truths that check each other,
like the plan's "same trajectory with and without the mass":
- the formula `J^T m g`;
- the measured step in motor torque when the weight goes on.

## 1. Hold trajectories (once, on a computer with the simulator)

```bash
.venv/bin/python scripts/collect_next_hold.py --output runs/next_hold_v1 --workers 2
.venv/bin/python scripts/preview_next_trajectories.py --data runs/next_hold_v1 \
  --planned --flip-j5 --preserve-tool-axes --all --fps 10 --output runs/next_hold_v1_preview
```

`--flip-j5 --preserve-tool-axes` runs the wrist on the same branch as the free-motion
recordings: J5 is offset by half a turn, and J6/J7 are mirrored so the tool axes are kept.
The `next_varied` recordings carry `j5_offset_rad = [pi, -pi]` and
`preserve_tool_axes_after_j5 = true`. Leaving the flags out would put the wrist in a
configuration the models never saw.

The first command writes eight 60-second episodes in the same format as
`collect_next_varied.py` and runs each once in MuJoCo, which also checks limits,
speeds and contacts. The second builds the gallery for the Trajectory page.

| Episode | Target pose | Approach |
|---|---|---|
| 000 / 001 | P0, nominal training pose | J1–J4 come in from + / − |
| 002 / 003 | P1, hands out to the side, high | + / − |
| 004 / 005 | P2, hands out to the side, low and back | + / − |
| 006 / 007 | P3, hands out to the side, middle | + / − |

Each episode starts at the nominal start pose. At 1–6 s both arms move to a pre-pose
6.9° from the target on J1–J4, which sets the approach direction. At 20–25 s they
move into the target. **From 25 s to the end (60 s) nothing moves.** That is the
window for the weight. The right arm mirrors the left, and with both arms out the
robot needs about 1.6 m of clear width.

Load from 1 kg at the gripper (MuJoCo, Nm on J1 / J2 / J3 / J4):
- P0: 3.9 / 1.1 / 3.2 / 1.7
- P1: 3.5 / 4.2 / 3.2 / 0.4
- P2: 0.6 / 5.0 / 0.6 / 2.1
- P3: 3.1 / 4.8 / 3.0 / 1.3

Static friction is about ±1.3 Nm on the shoulders, so use at least about 1 kg.

## 2. Recording on the robot

Open the control panel on the hold gallery with **its own recordings folder**,
separate from the free-motion recordings:

```bash
bash scripts/panel.sh --output runs/next_hold_v1_preview --recordings runs/next_hold_hardware
```

The default replay limits are enough: the hold trajectories peak at 0.29 rad/s.

For each trial:
1. Select the episode, then **Check start pose**, **Align to start**, and **Start recording**.
2. Wait until the arms have stopped at the target (25 s into the episode).
3. **Baseline:** about 5 s with no weight.
4. **Hang the weight** on one gripper, gently and without swinging. A strap loop
   closed in the gripper works well. Let go and keep hands away for about 15 s.
5. **Remove the weight** gently, and leave at least 5 s with no weight before the episode ends at 60 s.
6. Export the recording on the page. Because the gallery's only split is `test`,
   the export is labeled `test` and is never part of a train or validation set.
   Keep these folders away from the free-motion data anyway.
7. Add one line to the trial log (below).

Suggested round:
- Left arm, all eight episodes, with one weight of about 1–2 kg.
- Then the same with a second weight, or with the right arm.
- Start with something light (about 0.5 kg) on P0 to check that nothing is near its limits.
- Keep the e-stop at hand. One person handles the weight, one runs the page.

### Trial log

A CSV file, one line per weight recording. `recording` is the record folder name, or any part of its path that is unique:

```csv
recording,arm,mass_g,t_on,t_off,notes
20261210_101500_123456_000_record,left,1234,,,1.2 L bottle + strap
20261210_101700_654321_001_record,left,1234,,,
```

- **`mass_g`:** everything that hangs, including the strap or bag, weighed on a kitchen scale. Any mass works.
- **`t_on` / `t_off`:** optional, in seconds from the start of the recording. Leave them empty and the script finds the hang from the torque step (the step must reach half of the logged mass; change this with `--detect-fraction`).
- **Pose and approach:** read from the recording's own metadata, so they don't go in the log.

## 3. Analysis

The analysis needs `torch` and `matplotlib` in the environment (`uv pip install --python .venv/bin/python torch matplotlib`).

```bash
# Train A, B and C on the free-motion recordings (the 10 next_varied record folders)
.venv/bin/python scripts/next_weight_test.py train \
  --free-motion /path/to/free_motion_records \
  --plant runs/next_hold_v1/test/episode_000/plant/plant.mjb \
  --out runs/weight_test_models

# Score them on the weight recordings
.venv/bin/python scripts/next_weight_test.py score \
  --models runs/weight_test_models \
  --recordings runs/next_hold_hardware \
  --log weight_trials.csv \
  --out runs/weight_test_report
```

`runs/weight_test_report` then contains:
- **`report.md`:** the summary table and one line per trial, including the measured torque step divided by the formula truth (about 1 means the mass, the attach point and the torque scale agree).
- **`summary.png`:** gain per model, estimated vs true force, and false torque.
- **`trial_*.png`:** J1–J4 of the loaded arm over time, truth vs each model.
- **`metrics.json`:** all numbers, per joint, raw and with the pre-hang baseline subtracted.

What the numbers mean:
- **gain:** slope of the estimate against the truth on joints loaded by at least 1.5 Nm. 1 means the whole weight is seen.
- **estimated / true vertical force:** the joint estimates converted back to a force at the gripper, compared with m·g.
- **false torque:** RMS estimate while still with no weight (J1–J4).
- **baseline-subtracted:** the estimate minus its own value in the 5 s before the hang.

### Dry run without the robot

`synth` copies a recording and adds exactly the torque a hanging weight would add.
Scoring that copy should give a baseline-subtracted gain and force ratio of 1:

```bash
.venv/bin/python scripts/next_weight_test.py synth \
  --source runs/next_hold_v1/test/episode_002/plant/next_data.npz \
  --arm left --mass-g 1000 --t-on 30 --t-off 45 \
  --plant runs/next_hold_v1/test/episode_002/plant/plant.mjb --out runs/synthetic_weight_002
printf 'recording,arm,mass_g,t_on,t_off,notes\nsynthetic_weight_002,left,1000,,,dry run\n' > /tmp/synthetic_log.csv
.venv/bin/python scripts/next_weight_test.py score --models runs/weight_test_models \
  --recordings runs/synthetic_weight_002 --log /tmp/synthetic_log.csv --out runs/synthetic_report
```

The synthetic copy adds torque without the small sag that a real weight causes,
so it tests the pipeline, not the estimators.
