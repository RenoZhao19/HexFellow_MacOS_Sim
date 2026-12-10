# NEXT known-weight test

Hang a weight of known mass from one gripper while the robot holds a pose, and
compare each NEXT estimator's external torque with the true value
`tau_true = -J(q)^T F`, `F = (0, 0, -m g)` at the gripper TCP. Only geometry
enters the truth, so it does not depend on the model errors being tested.

Three estimators are trained by the test itself, only on free-motion recordings:

| | Inputs | Predicts |
|---|---|---|
| A | `q, qdot, q_cmd - q` | motor torque |
| B | `q, qdot` | motor torque |
| C | `q, qdot`, last motion direction of each joint | motor torque minus MuJoCo gravity |

`score --checkpoint` also scores a checkpoint from `hexfellow_deploy.next.train_suite`,
such as the one the compliance demo loads.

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

Load from 1 kg at the gripper (MuJoCo, Nm on J1 / J2 / J3 / J4):
- P0: 3.9 / 1.1 / 3.2 / 1.7
- P1: 3.5 / 4.2 / 3.2 / 0.4
- P2: 0.6 / 5.0 / 0.6 / 2.1
- P3: 3.1 / 4.8 / 3.0 / 1.3

### Which weight

The weight on hand is **0.775 kg**. Multiply the table by 0.775: about 3.0 / 0.9 / 2.5 / 1.3 Nm
at P0 and 2.7 / 3.3 / 2.5 / 0.3 Nm at P1.

- That is about the size of the static friction of the shoulder. In the free-motion recordings
  the same pose is held with torques that differ by 3.1–3.6 Nm on J1/J2 and 1.1–1.7 Nm on J3/J4,
  depending on how the joint arrived. So part of the weight may never show in the motor
  torque, and how much depends on the approach direction. This is why every pose is run from
  both directions and the report averages the pair. J3/J4 have the thinnest friction band and
  give the cleanest numbers.
- Do not stack two plates (1.55 kg): at the side poses that goes past the tracking limit
  below.

### Tracking limit

The host stops a recording when a joint is more than 0.050 rad from its command
(`MAX_FOLLOWING_ERROR_RAD`). The arm is position controlled, so holding torque is error:
a weight moves each joint by torque / Kp (312 Nm/rad on J1/J2, 249 on J3/J4).

- **P0 runs with the default limits.** J2 is nearly unloaded there.
- **P1–P3 need J1/J2 raised to 0.065 rad.** With the arm out to the side J2 already holds the
  arm's own weight, and the measured holding torque on this robot is 1.3–1.8 times the model's.
  With 0.775 kg added, J2 is estimated at 0.043–0.046 rad at P1 and 0.049–0.053 rad at P2/P3.
  These are extrapolations: no recording has held J2 this far out yet.
  At 0.065 rad a blocked J1/J2 reaches about 20 Nm before the host brakes, against 16 Nm at
  0.050. See [NEXT_TRAJECTORY_PREVIEW.md](NEXT_TRAJECTORY_PREVIEW.md) for the option.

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

For each trial, with a stopwatch:
1. Select the episode, then **Check start pose**, **Align to start**, and **Start recording**.
2. The arms move twice. **Start the stopwatch when they stop after the second move**
   (25 s into the episode).
3. **0–8 s:** nothing. Hands away.
4. **At 8 s: hang the weight** on one gripper, gently and without swinging. A strap loop
   closed in the gripper works well. Let go and keep hands away.
5. **At 23 s: take the weight off** gently, then hands away until the episode ends (35 s).
6. Add one line to the trial log (below). Do not export on the page.

The score step leaves out 3 s on each side of 8 s and 23 s. It uses 1–5 s (before),
11–20 s (with the weight) and 26–34.5 s (after). Being a second or two off is fine. If a
trial went differently, write the real times in the log (`t_on`, `t_off`) or repeat it.

Order:
1. **Start with P0, both approaches (episodes 000 and 001), left arm.** Score these two
   before anything else and read "motor step / true" in the report. Near 1 on average means
   mass, attach point and torque scale agree, and the side poses are worth the raised limit.
   Far from 1 in both directions means something in the setup is off; fix that first.
2. Then P1, P2, P3 with the raised limit. If a recording stops on the tracking limit when the
   weight goes on, leave that pose out; do not raise the limit further.
3. Then the right arm if there is time.

Keep the e-stop at hand. One person handles the weight, one runs the page.

### Trial log

A CSV file, one line per weight recording. `recording` is the record folder name, or any part of its path that is unique:

```csv
recording,arm,mass_g,t_on,t_off,notes
20261210_101500_123456_000_record,left,775,,,plate + strap
20261210_101700_654321_001_record,left,775,,,
```

- **`mass_g`:** everything that hangs, including the strap or bag, weighed on a kitchen scale.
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
result in `runs/weight_test_report/aligned`. `--models` and `--checkpoint` can each be left out.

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
- **motor step / true torque:** the measured motor torque step against the formula, on joints loaded by at least 1.5 Nm. This is the ceiling for any estimator on that trial. Below 1 in one approach direction and above in the other is static friction; take the mean of the pair.
- **estimated step / true torque:** how much of the weight the estimator reports.
- **estimated step / motor torque step:** what the estimator did with the torque that reached the motor. 1 means it kept all of it as external torque; lower means it predicted part of the weight away. This is the number that compares the models, because friction cancels.
- **estimated / true vertical force:** the joint steps converted back to a force at the gripper, compared with m·g.
- **estimate before the weight:** RMS estimate while still with no weight (J1–J4). It should be near zero.
- **motor after / true:** torque that stayed once the weight was off. When the motor torque shows it, that is friction hysteresis, not model error.

The motor torque also cross-checks the timing. A note appears on the trial when the torque
never rose by half the weight (`--detect-fraction`), rose or fell more than 3 s from the
expected moment, or stayed up after removal. A note never changes the scored windows.

### Dry run without the robot

`synth` copies a recording and adds exactly the torque a hanging weight would add, at the
planned times. Scoring that copy should give 1 in every ratio:

```bash
.venv/bin/python scripts/next_weight_test.py synth \
  --source runs/next_hold_v1/test/episode_002/plant/next_data.npz \
  --arm left --mass-g 775 \
  --plant runs/next_hold_v1/test/episode_002/plant/plant.mjb --out runs/synthetic_weight_002
printf 'recording,arm,mass_g,t_on,t_off,notes\nsynthetic_weight_002,left,775,,,dry run\n' > /tmp/synthetic_log.csv
.venv/bin/python scripts/next_weight_test.py score --models runs/weight_test_models \
  --recordings runs/synthetic_weight_002 --log /tmp/synthetic_log.csv --out runs/synthetic_report
```

`--motor-fraction 0.45` lets only 45% of the load reach the motor torque (friction carries the
rest) and `--after-fraction 1` keeps the torque up after removal. Both cases must still score:
the first gives 0.45 for "step / true" and 1 for "step / motor step".

The synthetic copy adds torque without the small sag that a real weight causes,
so it tests the pipeline, not the estimators.
