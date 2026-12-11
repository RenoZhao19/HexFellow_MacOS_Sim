# NEXT known-weight test

Hang a weight of known mass from the last wrist joint (J7) of one arm while the robot
holds a pose, and compare each NEXT estimator's external torque with the true value
`tau_true = -J(q)^T F`, `F = (0, 0, -m g)` at the point the weight hangs from. Only
geometry enters the truth, so it does not depend on the model errors being tested.

Three estimators are trained by the test itself, only on free-motion recordings:

| | Inputs | Predicts |
|---|---|---|
| A | `q, qdot, q_cmd - q` | motor torque |
| B | `q, qdot` | motor torque |
| C | `q, qdot`, last motion direction of each joint | motor torque minus MuJoCo gravity |

`score --checkpoint` also scores a checkpoint from `hexfellow_deploy.next.train_suite`,
such as the one the compliance demo loads. That trainer has the same three input choices:
`--architecture independent-error` (A), `independent` (B) and `independent-direction`
(C's inputs). All three predict motor torque there, so its direction model differs from
its `q, qdot` model in that one input and not in the gravity term. To compare inputs on
equal data, train with `--reuse-split-checkpoint` pointing at an existing checkpoint: it
keeps exactly that checkpoint's training and validation recordings and ignores recordings
exported since, and copies of its own recordings. The hardware estimator
(`hexfellow_deploy/next/live.py`) loads the direction checkpoint (schema 5) as well as the
`q, qdot` one and carries the direction from sample to sample, and the gravity checkpoint
below (schema 6) with the robot model built from this checkout's assets; see "Model
contract" in `docs/NEXT_HARDWARE_DEMOS.md`. The simulated push demo still takes
`q, qdot` only.

`--architecture independent-direction-gravity --plant PLANT.mjb` (schema 6) is C in full:
the direction inputs, with the networks predicting motor torque minus the gravity torque of
the robot model (`hexfellow_deploy/next/gravity.py`, measured joint positions only). The
checkpoint stores that torque at eight fixed poses. Loading it needs the same model
(`score --plant`, `evaluate --plant`) and fails with any model whose torques differ, so
no consumer can take the residual for motor torque.
On the hardware recordings of 2026-12-08 it lowers the free-motion error of the direction
checkpoint from 0.347 to 0.291 Nm on validation and from 0.399 to 0.320 Nm on the 16 test
recordings. On the known-weight holds of 2026-12-09 it is no closer to the formula than
the direction checkpoint (mean distance on J1 to J4 0.66 against 0.63 Nm, five trials at
one pose): see `runs/next_weight_eval_20261211_gravity/results/summary.md`.

The weight recordings are test data only. They are never used for training, and they are
**never exported on the Trajectory page**: that button means "no contact" and writes a
free-motion training folder. The page refuses the export for a hold plan, and the score
step reads the raw recording itself.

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
Leaving the flags out would put the wrist in a configuration the models never saw.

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

### Where the weight hangs

**The weight hangs from J7**, at a fixed hang point on the last wrist joint, not from the
fingers. The robot carries a custom gripper that the robot model does not describe; a
point on the J7 axis is the same on the robot and in the model whatever gripper is mounted.
It also puts almost nothing on the wrist joints J5–J7.

Only the vertical line through the hanging weight matters for the truth; how far below the
hang point the weight sits does not. So:
- The bag must hang free. It must not rest on the gripper, the fingers, the cables, the
  other arm or the floor. Anything it leans on moves its vertical line.
- It must hang from the same spot in every trial.
- `score` assumes that vertical line passes through the J7 axis. **1 cm sideways changes the
  truth by about 0.1 Nm per kg** (4–5%). If the bag hangs from a point beside the axis, measure
  it and pass `--hang-offset-m ALONG RADIAL` (metres along the J7 axis towards the gripper,
  and away from the axis towards the fingertips of the model's gripper). At P0 the J7 axis is
  nearly vertical, so a loop around the joint lets the bag hang at one side of it, off the
  axis by the radius of that part.

Load from 1 kg at J7 (MuJoCo, Nm on J1 / J2 / J3 / J4):
- P0: 2.4 / 1.9 / 1.8 / 0.9
- P1: 2.1 / 3.7 / 1.8 / 0.2
- P2: 0.1 / 4.4 / 0.1 / 1.5
- P3: 1.6 / 4.3 / 1.5 / 1.0

That is 40–50% less on J1, J3 and J4 at P0 than the same weight at the fingertips, and about
the same on J2 at the side poses.

### Which weight

One bag and three bottles, weighed on a scale:

| In the bag | `mass_g` | P0 load (Nm, J1 / J2 / J3 / J4) | J2 load at P1 / P2 / P3 (Nm) |
|---|---|---|---|
| bottle 1 (with the bag) | 765 | 1.8 / 1.4 / 1.3 / 0.7 | 2.8 / 3.4 / 3.3 |
| bottles 1 + 2 | 1389 | 3.3 / 2.6 / 2.4 / 1.2 | 5.1 / 6.1 / 6.0 |
| bottles 1 + 3 | 1535 | 3.7 / 2.8 / 2.7 / 1.3 | 5.7 / 6.8 / 6.6 |
| bottles 1 + 2 + 3 | 2159 | 5.2 / 4.0 / 3.8 / 1.9 | 8.0 / 9.5 / 9.3 |

Bottle 2 alone is 624 g and bottle 3 alone is 770 g; the 765 g includes the bag.

The loads have to be compared with static friction. In the free-motion recordings the same
pose is held with torques that differ by 3.1–3.6 Nm on J1/J2 and 1.1–1.7 Nm on J3/J4,
depending on how the joint arrived. A load below that may not show in the motor torque at
all, and how much shows depends on the approach direction. This is why every pose is run
from both directions and the report averages the pair, and why P0 needs more than one bottle:
- **P0: 1535 g is the main weight.** With 765 g only J1 is loaded by more than the 1.5 Nm
  the report asks for, and by less than its friction band. 765 g at P0 is a first check only.
- **P1–P3: 765 g.** There J2 already carries the outstretched arm, and the tracking limit
  below leaves room for little more.

### Tracking limit

The host stops a recording when a joint is more than 0.050 rad from its command
(`MAX_FOLLOWING_ERROR_RAD`). The arm is position controlled, so holding torque is error:
a weight moves each joint by torque / Kp (312 Nm/rad on J1/J2, 249 on J3/J4).

- **P0 runs with the default limits.** The ten `next_varied` hardware recordings start at
  this pose with errors of 0.022 / 0.024 / 0.016 / 0.007 rad on J1–J4 (motor torque
  6.2 / 8.0 / 3.5 / 2.1 Nm). A weight at J7 adds about 0.008 rad per kg on J1 and 0.006 on
  J2: about 0.033 rad with 1535 g and 0.038 rad with 2159 g, plus up to 0.005 from friction.
- **P1–P3 need J1/J2 raised to 0.065 rad.** No recording has held J2 this far out yet. From
  the model's gravity scaled to the measured holding torques, J2 is estimated at 0.041–0.047
  rad at P1 and 0.047–0.054 rad at P2/P3 with 765 g. Each further kg adds 0.012–0.014 rad, so
  1389 g would reach about 0.054 at P1 and 0.062 at P2/P3.
  At 0.065 rad a blocked J1/J2 reaches about 20 Nm before the host brakes, against 16 Nm at
  0.050. See [NEXT_TRAJECTORY_PREVIEW.md](NEXT_TRAJECTORY_PREVIEW.md) for the option.
- **Step up by measurement, not by these estimates.** The report prints "largest tracking
  error with the weight" for every trial. Before a heavier bag at the same pose, add the growth
  above to that number and go on only if the sum stays 0.007 rad below the limit.

P1–P3 are also 0.3–0.5 rad outside the poses of the free-motion recordings so far. A poor
result there says the model does not extrapolate; P0 is the test inside the training data.

## 2. Recording on the robot

Open the control panel on the hold gallery with **its own recordings folder**,
separate from the free-motion recordings:

```bash
# P0 (episodes 000 and 001): default limits
bash scripts/panel.sh --output runs/next_hold_v1_preview --recordings runs/next_hold_hardware
```

```bash
# P1–P3 (episodes 002 to 007): J1/J2 tracking limit 0.065 rad
bash scripts/panel.sh --output runs/next_hold_v1_preview --recordings runs/next_hold_hardware \
  --replay-tracking-limit 0.065 0.065 0.050 0.050 0.050 0.050 0.050
```

The plan speed needs no change: the hold trajectories peak at 0.29 rad/s.

For each trial, with a stopwatch and the bag already packed with the bottles of that trial:
1. Select the episode, then **Check start pose**, **Align to start**, and **Start recording**.
   Nothing hangs from the arm yet.
2. The arms move twice. **Start the stopwatch when they stop after the second move**
   (25 s into the episode).
3. **0–8 s:** nothing. Hands away.
4. **At 8 s: hang the bag on the hang point at J7**, gently and without swinging. Let go,
   check that it hangs free, and keep hands away.
5. **At 23 s: take the bag off** gently, then hands away until the episode ends (35 s).
6. Add one line to the trial log (below). Do not export on the page.

The score step leaves out 3 s on each side of 8 s and 23 s. It uses 1–5 s (before),
11–20 s (with the weight) and 26–34.5 s (after). Being a second or two off is fine. If a
trial went differently, write the real times in the log (`t_on`, `t_off`) or repeat it.

Order, left arm first:

| | Episodes | In the bag | Limits |
|---|---|---|---|
| 1 | 000 (P0, +) | bottle 1, 765 g | default |
| 2 | 000 and 001 (P0, + and −) | bottles 1 + 3, 1535 g | default |
| 3 | 002 to 007 (P1–P3, + and −) | bottle 1, 765 g | J1/J2 0.065 |

1. Score trial 1 before going on. It shows that the timing and the log work, and its
   "largest tracking error with the weight" should be near 0.03 rad.
2. Score the two 1535 g trials and read "motor step / true". Near 1 on average of the two
   approaches means mass, hang point and torque scale agree, and the side poses are worth
   the raised limit. Far from 1 in both directions means something in the setup is off
   (most likely where the bag really hangs); fix that first.
3. Optional at P0: all three bottles (2159 g), if the 1535 g trials stayed below 0.036 rad.
4. At P1–P3, if a recording stops on the tracking limit when the weight goes on, leave that
   pose out; do not raise the limit further. A heavier bag there only by the rule above.
5. Then the right arm if there is time.

Keep the e-stop at hand. One person handles the bag, one runs the page.

### Trial log

A CSV file, one line per weight recording. `recording` is the record folder name, or any part of its path that is unique:

```csv
recording,arm,mass_g,t_on,t_off,notes
20261210_101500_123456_000_record,left,765,,,bag + bottle 1
20261210_101700_654321_000_record,left,1535,,,bag + bottles 1 and 3
```

- **`mass_g`:** everything that hangs, bag included: 765, 1389, 1535 or 2159.
- **`t_on` / `t_off`:** leave empty when the weight went on and off at 8 s and 23 s. Otherwise
  give both, in seconds from the start of the recording (the time axis of the trial plot).
- **Pose and approach:** read from the recording's own metadata, so they don't go in the log.

## 3. Analysis

The analysis needs `torch` and `matplotlib` in the environment (`uv pip install --python .venv/bin/python torch matplotlib`).

```bash
# Train A, B and C on free-motion record folders
.venv/bin/python scripts/next_weight_test.py train \
  --free-motion /path/to/free_motion_records \
  --plant runs/next_hold_v1/test/episode_000/plant/plant.mjb \
  --out runs/weight_test_models

# Score them, and the deployed checkpoint, on the weight recordings
.venv/bin/python scripts/next_weight_test.py score \
  --models runs/weight_test_models \
  --checkpoint demo=/path/to/best.pt \
  --recordings runs/next_hold_hardware \
  --log weight_trials.csv \
  --out runs/weight_test_report
```

`score` aligns each raw recording (`<record>/replay/next_raw`) to 100 Hz itself and keeps the
result in `runs/weight_test_report/aligned`. `--models` and `--checkpoint` can each be left
out; without `--models` give `--plant`. The truth is taken on the J7 axis unless
`--hang-offset-m` moves it or `--hang tcp` puts it at the fingertips of the model's gripper;
the report names the hang point in its first line.

Joint angles are used as recorded, for training and for scoring. Hardware recordings run the
wrist on the flipped branch, so J5 reads half a turn from the plan and J6/J7 have the other
sign. The robot model at those angles is the pose the robot is in, so the truth needs no
conversion, and every hardware recording (`next_varied`, sweeps, multi) is in the same
coordinates. `train` refuses a folder that contains a weight recording.

`runs/weight_test_report` then contains:
- **`report.md`:** the summary table, the two approach directions of each pose with their mean, and one line per trial. It is rewritten after every trial, so a trial that fails is listed under "Not scored" and the others stay.
- **`summary.png`:** per model, the three numbers below.
- **`trial_NN_<record>.png`:** J1–J4 of the loaded arm over time, truth and each model; the three scored windows are shaded.
- **`metrics.json`:** all numbers, per joint.

What the numbers mean. Every "step" is the mean with the weight minus the mean before it, in the same recording:
- **largest tracking error with the weight:** how close the trial came to the tracking limit, and on which joint. Use it before putting more in the bag.
- **motor step / true torque:** the measured motor torque step against the formula, on joints loaded by at least 1.5 Nm. This is the ceiling for any estimator on that trial. Below 1 in one approach direction and above in the other is static friction; take the mean of the pair.
- **estimated step / true torque:** how much of the weight the estimator reports.
- **estimated step / motor torque step:** what the estimator did with the torque that reached the motor. 1 means it kept all of it as external torque; lower means it predicted part of the weight away. This is the number that compares the models, because friction cancels.
- **estimated / true vertical force:** the joint steps converted back to a force at the hang point, compared with m·g.
- **estimate before the weight:** RMS estimate while still with no weight (J1–J4). It should be near zero.
- **motor after / true:** torque that stayed once the weight was off. When the motor torque shows it, that is friction hysteresis, not model error.

The motor torque also cross-checks the timing. A note appears on the trial when the torque
never rose by half the weight (`--detect-fraction`), rose or fell more than 3 s from the
expected moment, or stayed up after removal. A note never changes the scored windows.

### Dry run without the robot

`synth` copies a recording and adds exactly the torque a weight hanging from J7 would add, at
the planned times. Scoring that copy should give 1 in every ratio:

```bash
.venv/bin/python scripts/next_weight_test.py synth \
  --source runs/next_hold_v1/test/episode_002/plant/next_data.npz \
  --arm left --mass-g 765 \
  --plant runs/next_hold_v1/test/episode_002/plant/plant.mjb --out runs/synthetic_weight_002
printf 'recording,arm,mass_g,t_on,t_off,notes\nsynthetic_weight_002,left,765,,,dry run\n' > /tmp/synthetic_log.csv
.venv/bin/python scripts/next_weight_test.py score --models runs/weight_test_models \
  --recordings runs/synthetic_weight_002 --log /tmp/synthetic_log.csv --out runs/synthetic_report
```

`--motor-fraction 0.45` lets only 45% of the load reach the motor torque (friction carries the
rest) and `--after-fraction 1` keeps the torque up after removal. Both cases must still score:
the first gives 0.45 for "step / true" and 1 for "step / motor step". Use the same `--hang`
options for `synth` and `score`.

The synthetic copy adds torque without the small sag that a real weight causes,
so it tests the pipeline, not the estimators.
