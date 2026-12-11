# NEXT on the real robot: plan (2026-12-09)

Goal: reproduce NEXT on the real HexFellow and drive admittance control with it; leader-arm force feedback comes after admittance.
This file holds the plan and its evidence only. Results go to `docs/validation/` and the `runs/` directory of each run.

## Status on 2026-12-11

The plan below is as written on 12/09. Since then:

- Step 1: 14 teleoperated takes were recorded on the robot on 12/10 and exported
  (`runs/next_teleop_eval_20261210/README.md`).
- Step 2: the static known-weight test was recorded and scored ([NEXT_WEIGHT_TEST.md](NEXT_WEIGHT_TEST.md)).
- Step 3: the hysteresis input became a checkpoint type, the last motion direction of each joint
  (`qv_dir`), and a version that predicts torque minus model gravity (`qv_dir_gravity`). Both load
  in the hardware demo. Models with and without the teleop takes are in `checkpoints/`.
  Neither new input has run in a session on the robot.
- Step 5: leader force feedback is implemented; its leader half was checked on 12/09 and sessions
  ran from the panel on 12/10 ([LEADER_FORCE_FEEDBACK.md](LEADER_FORCE_FEEDBACK.md)).
- Preparation items 1 and 2 are done.

## Where things stand

- Models trained on hardware data (validation RMSE, Nm, `runs/next_hw_20261208_overfit/`):
  - q, q̇, TE: 0.15, but the tracking-error input predicts the external force away, so it cannot be used to estimate it.
  - q, q̇ + hysteresis states: 0.39–0.42 (3 seeds); exists only in the experiment script, there is no checkpoint.
  - q, q̇: 0.48, `checkpoints/qv_script_1208/best.pt` (was `runs/next_hw_20261208_qv`). On 12/08 it was the only one the hardware demo could load; since 12/11 the demo also loads the direction and gravity models in `checkpoints/`.
- In multi-joint motion the shoulder and elbow error is 1–3 Nm. It is a slow drift (a 1 s average does not remove it) and largest at rest. External force has not been checked against a ground truth yet.
- Speed range of the collected data: about 0.33 rad/s on J1/J2, about 0.62 rad/s on J3–J7. The demo will exceed it.
- Admittance: all 8 compliance sessions of 12/7 stopped on an error, with the simulation-trained model. Joint-space admittance has since run on the robot (12/9); see step 4.

## Step 0: find the demo speed limit

The wish is 1 rad/s. The limit is the firmware's POSITION-mode control law, which fits the collected records (250 Hz raw frames) closely; the 99th percentile of the residual is at most 0.002 rad:

    tracking error = torque / Kp + lag × speed

| Joint | Kp (Nm/rad) | Lag (s) | Speed under today's 0.050 rad fault limit: heaviest load / medium load | Fault limit needed for 1 rad/s | Motor torque at that fault limit |
|---|---|---|---|---|---|
| J1, J2 | 312 | 0.048 | 0.31–0.37 / about 1.0 rad/s | about 0.082 rad | about 26 Nm (15.6 today) |
| J3, J4 | 249 | 0.046 | 0.60–0.66 / about 1.0 rad/s | about 0.067 rad | about 17 Nm (12.5 today) |
| J5–J7 | 150 | 0.021 | above 2.1 | no change | – |

- Heaviest load means lifting against gravity. With gravity, or in a posture with little load, J1–J4 reach about 1 rad/s under today's fault limit.
- Leader following also has a 0.040 rad leash: beyond it the reference is held back, which raises no error but caps the speed. Under the heaviest load J1/J2 reach only 0.10–0.17 rad/s.
- The replay has two more host limits: the plan speed is at most 0.70 rad/s, and it brakes at a measured 0.6 rad/s or 1.2 times the plan's peak.
- So the wrist reaches 1 rad/s once the plan speed limit is raised. J1–J4 over their whole range also need a higher fault limit and leash, or a controller with feedforward.
- The replay's plan speed limit and fault limit can now be raised when the panel is started (steps below); the defaults are unchanged. The leash of leader following has not been touched.

### Graded tracking test (prepared, `runs/tracking_test_20261209/`)

Purpose: confirm that the control law above still holds beyond 0.62 rad/s, then use it to set a limit for each joint.

- 25 single-joint trajectories, 9.4 minutes in all: each runs the left arm and then the right, one joint moving at a time; the stroke is placed where that joint carries the least load and reaches the target speed in both directions.
- Every stroke lies inside what the 12/7 hardware sweeps already covered; all pass in simulation (no contact, no torque saturation, at least 0.136 rad from the joint limits).
- `levels.json` lists the predicted tracking error and the limits each trajectory needs:

| Level | Trajectories | Condition |
|---|---|---|
| A (9) | J1/J2 0.35, 0.50; J3/J4 0.65; J5–J7 0.65 | Runs under today's limits |
| B (7) | J4 0.80; J5–J7 0.85, 1.00 | Plan speed limit raised to 1.0 rad/s |
| C (9) | J1/J2 0.65, 0.80, 1.00; J3 0.80, 1.00; J4 1.00 | Fault limit raised as well |

Procedure (one session on the robot; after each level run the analysis before going on):

1. Level A, default limits:
   `bash scripts/panel.sh --output runs/tracking_test_20261209_preview --recordings runs/tracking_test_20261209_hardware`
   On the Trajectory page record the 9 trajectories from the slowest up. `track_j1_v065` and `track_j2_v065` belong to level C; do not run them yet:
   below 0.70 rad/s they are not refused, but the predicted error is 0.048–0.049 rad and the fault limit would probably brake them.
2. Analysis: `.venv/bin/python runs/tracking_test_20261209/analyze.py runs/tracking_test_20261209_hardware`
   Look at each trajectory's peak error, its deviation from the control law and its margin to the fault limit; records that stopped on an error are analysed too. Go on only if the deviation is within 0.006 rad.
3. Level B: restart the panel with `--replay-plan-speed 1.0`. Record the 0.85 ones, then the 1.00 ones, then J4 at 0.80. Analyse again.
4. Level C: add `--replay-tracking-limit 0.085 0.085 0.070 0.070 0.050 0.050 0.050`.
   Start with those that need the smallest limit (J4 1.00, J1/J2 0.65, J3 0.80), then the faster ones. Clear the workspace and keep someone at the emergency stop.

Stop as soon as any trajectory deviates clearly more from the control law; do not go higher. Both options apply to that panel session only; without them the limits are the usual ones.
A raised fault limit lets a blocked joint push harder before the host brakes (about 27 Nm on J1/J2 instead of 16 Nm).

These records are also the fast-sweep data of step 1 and can go into training once exported.

## Step 1: collect faster data (about 1–1.5 hours)

| Data | Content | Length for training |
|---|---|---|
| Fast sweeps | One or two speed levels above the two each joint has | about 15 minutes |
| Multi-joint replay | Fast and slow mixed, many pauses, the same position reached from different directions | about 20 minutes |
| Leader teleoperation takes | Free motion up to the demo speed limit, no contact | about 15 minutes |

- Record separate validation and test segments for each kind.
- Multi-joint data is the scarcest; keep it first if time runs short.

## Step 2: external-force ground truth from known masses (about 1 hour)

- Two or three masses (for example 0.5 kg and 1 kg) fixed to the gripper at a point whose position is known, as rigidly as possible.
- Run the same trajectory without and with the mass. That gives two ground truths that check each other:
  - Formula: τ = J(q)ᵀ·[0, 0, −mg].
  - Measured difference: motor torque with the mass minus motor torque without it.
- Content: 8–10 static postures (each reached from two directions), one slow back-and-forth and one motion at demo speed; both arms.
- Record the mass and where it is fixed relative to the flange.
- For evaluation only; it does not go into training.

## Step 3: training and model selection

- Train two versions, q, q̇ and q, q̇ + hysteresis states, on all data, old and new; one LSTM per arm, loss weighted by each joint's variance.
- Evaluation: free-motion error by data kind and by speed; gain, error and zero-load offset on the known masses; read the test segments once, at the end.
- Select the model by the known-mass results, not by free-motion RMSE.

## Step 4: admittance

- With a new model, monitor first without feeding it back; confirm the external-force estimate is near zero at rest and in free motion, then enable compliance.
- Set the deadband from the per-joint error measured in step 3, in place of one 4 Nm gate.

### Diagnosis of the 12/8 session (`HexFellow_MacOS_Sim_hardware_demos/runs/next_hw_fixcheck_03`, 14 pushes)

| What it felt like | Measured | Cause |
|---|---|---|
| Hard to move | The virtual offset was at its 2 cm limit in every push; the hand moved 17–80 mm (median 47 mm) | Control settings: 2 cm travel limit, force clipped at 8 N; the travel beyond that was the hand forcing the position servo |
| Large force to start | 4 Nm gate (about 9–15 N); the residual at rest was 1.4 Nm (median), 2.3 Nm (95%) | NEXT: it cannot predict the holding torque that static friction leaves behind, so the gate cannot come down |
| Slow return | After release the virtual offset was back in 0.8 s; the arm stopped after about 1.9 s, 5–12 mm from its goal | Control settings: reference speed 0.135 rad/s, 5 cm/s at the hand, 0.5 rad/s² in the transport; the rest error is the servo's standing error and static friction |
| J1–J3 fault on a pull | The reference trailed the measured joint by up to 0.12 rad; the error came at 0.17 rad | Control code: the solver computes torque for a 250 Nm/rad MIT servo, while the real POSITION servo gives way at 13–15 Nm |

Near a fixed posture the external-force estimate, after the bias, is essentially the change of the servo torque; NEXT's prediction barely changes.
So today's demo does not use what NEXT can do, and another model will not improve the first three rows.

### Order of improvements

1. Control side (independent of a new model, can be replayed offline on existing recordings first): travel of 8–10 cm, proportional to force;
   reference speed and acceleration comparable to the hand (a hand moved the joints at 0.14–0.32 rad/s);
   when a joint is forced past the leash, let the reference follow the measured position instead of raising an error.
2. NEXT side: retake the bias when the arm has been at rest with the gate closed for 1 s; one gate per joint; a model with hysteresis states.
3. Make the demo use NEXT: tell a push from the arm's own weight while the arm moves or changes posture.

### Conclusions on the control side (12/9, offline)

- The errors come from the inverse-kinematics solver. It was written for an MIT servo and carries torque estimation, measured overspeed, stationary initialisation,
  reference acceleration and jerk limits; once a hand moves the arm these constraints contradict each other.
- Two local fixes did not work and were reverted: dropping the MIT model is refused by the configuration check (the collision check among others depends on it);
  re-anchoring the reference on the measured position when it trails raises "reference speed limit" or "stationary initialisation requires a stationary robot".
- Joint-space admittance was chosen and implemented (12/9, `HexFellow_MacOS_Sim_hardware_demos`, branch `next-hardware-demos`, commits `f2e138b` and `874d899`):
  `src/hexfellow_deploy/next/hardware_joint.py`, the default of `scripts/next_hardware_demo.py --mode compliance`;
  `--admittance hand` keeps the old hand-goal route. It is described under Demo 2 in that worktree's `docs/NEXT_HARDWARE_DEMOS.md`.
  - One virtual spring and damper per joint, no inverse kinematics and no solver; speed limit, leash, bounds and braking stay with the transport.
  - Defaults: stiffness 30/30/20/20/3/3/3 Nm/rad, deadband 3/3/1.5/1.5/0.3/0.3/0.3 Nm, travel 0.35 rad, reference speed 0.30 rad/s;
    `--arm both` lets both arms yield; no lift coordinate is needed.
  - The deadband widens with the joint's measured speed (15/15/15/10/1.5/1.5/1.5 Nm per rad/s): in the recordings the estimate's error follows the joint speed,
    up to +11 Nm per rad/s along the motion on J1–J3 with a hardware-trained model; left alone, the arm swings between its travel limits in a closed-loop simulation.
  - Four sessions on the robot on 12/9 (right arm, model `next_hw_20261208_qv`, `runs/next_hw_qv_joint_right_01`–`04`):
    travel per push 0.15–0.18 rad (median), back within 10% 0.5–0.8 s after release, no swinging; at rest the model's estimate is 8–14% of the deadband.
  - Three changes after those sessions: the goal is the commanded position, not the measured one (rest error 9–13 → 2–3 mrad);
    the damper of a pushed joint is 4 times stronger (the 1.2–1.5 Hz shake of a held arm is gone);
    this demo's tracking fault limit on J1–J4 is 0.060 rad instead of 0.050, which alone gained little;
    this demo's command step cap is 0.006 rad a tick (0.6 rad/s) instead of 0.0045, so the command keeps up with a joint a hand moves.
  - Three more sessions on 12/9 (`runs/next_hw_qv_joint_right_05`, `runs/next_hw_qv_joint_both_01`–`02`):
    seven holds of 4.2–6.0 s without shaking; both arms yield and a pushed arm does not move the other;
    pushes at 0.55 and 0.48 rad/s no longer stop the session, one that reached 0.6 rad/s ended it at the measured-speed brake, as intended.
  - After a push J2 of either arm keeps an estimate of 1.8–2.5 Nm at rest against its 3.0 Nm deadband (0.1 Nm before the first push); the margin is thin.
  - On the robot the speed deadband was 5/5/5/5/1.5/1.5/1.5 and the J3/J4 deadband 2.0 (command-line options; the defaults are unchanged).
  - Not yet checked: a push on the held arm with one arm selected, and the comparison with the baselines.

### Baselines and metrics

- Baselines: position servo alone; low-gain MIT joint impedance with gravity feedforward (whether it can run on the robot is open); admittance with "motor torque minus frozen bias" in place of NEXT.
- Metrics: free-motion tracking error, force to move 5 cm, return time and rest error, largest travel without an error, smallest detectable force, false triggers in motion.

## Step 5: leader force feedback

- The leader motors XM430-W210 and XC330-T288 support current control.
- Start with one joint, at the wrist (estimate error about 0.1–0.25 Nm).
- The leader bus runs at about 80 Hz and the leader-to-robot delay has not been measured; use a low gain with a deadband, a low-pass filter and a clip.

## Step 6: material for the report

Available: ablation table, data-amount comparison, hysteresis-state comparison, error by speed.
Missing: known-mass comparison figure (steps 2 and 3), admittance video (step 4).

## Preparation that needs no robot

1. Hysteresis states in the regular trainer, the checkpoint format and live inference.
2. Offline evaluation script for the known masses.
3. Faster sweep and multi-joint replay plans, checked for collisions and limits in simulation first.
4. Plan of the graded tracking test (step 0): done, see `runs/tracking_test_20261209/`.
