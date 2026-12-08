# NEXT on the actual HexFellow

This adds two demos on top of Frank's `teleop` branch, based on commit
`a79355942772367012d1bafc49cd064fb58855c3`:

1. **Monitor:** hold the measured startup posture and show separate left/right
   external joint-torque magnitudes on a read-only laptop dashboard.
2. **Compliance:** hold one hand's measured goal, yield to an estimated push,
   and return after release. The other arm, lift and base stay fixed.

The new code has offline tests; these two demos have **not been run on a physical
robot**. Frank's existing teleoperation POSITION path has physical validation;
that evidence does not validate this estimator or the new feedback loop.

## How it connects

Measured SDK q, qdot and joint effort are mapped into model coordinates. Independent
left/right LSTMs predict free-motion motor torque from each arm's own q/qdot history.
Measured effort never enters the model input.

```
reaction residual = measured motor torque - predicted free-motion motor torque
on-robot external torque estimate = -(reaction residual - frozen startup bias)
```

The compliance mode converts the selected arm's observable task-space torque into
an equivalent TCP wrench, integrates `M delta_ddot + D delta_dot + K delta = wrench`,
and passes the displaced hand goal through the owned `PinkIKCore`. Frank's existing
reference shaper and wire gate then send SDK **POSITION** references. This is
Cartesian admittance around a position servo, not direct torque-mode impedance.
The real servo's stiffness/delay differ from the simulation's MIT actuator.

There is no MuJoCo ground-truth signal on hardware. Dashboard values are joint
torque vector L2 norms, **Nm**, not Cartesian force in N. Raw residual and frozen
bias-corrected residual are both shown; a fluctuation alone does not prove force
accuracy. Inspect the signed joint values too.

## Setup and checkpoint check

Run all commands from the repository root on the computer connected to the robot.
Use Frank's reviewed mapping and real endpoints; this guide deliberately supplies
no guessed device address or calibration. Stop any other arm command session before
running an executing demo. The base/lift must remain physically fixed for compliance.

If this checkout has not been set up:

```bash
bash scripts/setup_sim.sh
```

Install the hardware and inference dependencies in that same environment:

```bash
uv pip install --python .venv/bin/python 'hex-device==1.4.10' 'torch==2.5.1' pytest
```

Set these to your real files and endpoints (the capitalized values are placeholders):

```bash
export NEXT_CHECKPOINT='/absolute/path/to/YOUR_APPROVED_CHECKPOINT/best.pt'
export NEXT_MAPPING='/absolute/path/to/YOUR_VERIFIED_MAPPING.json'
export NEXT_LEFT_URL='YOUR_LEFT_ARM_WEBSOCKET_URL'
export NEXT_RIGHT_URL='YOUR_RIGHT_ARM_WEBSOCKET_URL'
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

.venv/bin/python scripts/next_hardware_demo.py --check \
  --checkpoint "$NEXT_CHECKPOINT"
```

`--check` opens no devices. It verifies schema 3, independent-arm q/qdot LSTMs,
14 exact joint names, Nm targets, normalization and a 100 Hz history contract.
It does **not** test physical accuracy. Shared-arm models, tracking-error-input
models and other schema versions are deliberately rejected. A replacement model
loads through `--checkpoint` at the next session; no controller edits are needed
when the contract is unchanged. No weights are included in this change.

## Passive observation first

```bash
.venv/bin/python scripts/next_hardware_demo.py --hardware --mode monitor \
  --checkpoint "$NEXT_CHECKPOINT" --robot-mapping "$NEXT_MAPPING" \
  --left-url "$NEXT_LEFT_URL" --right-url "$NEXT_RIGHT_URL" \
  --seconds 120 --output runs/next_hw_observe_01
```

Without `--execute`, the program reads both arms, takes no ownership and sends no
motor commands. It does not hold or brake the robot. Begin with both arms stationary
and untouched until Ready: the model fills its history, then takes 200 stationary
samples for a fixed median bias. That bias never adapts away a subsequent push.
Moving/untouched observations should use the same POSITION mode and payload as
the future compliance session. A separately authorized teleop session may supply
motion during passive observation; this observer itself supplies none.

The page opens at `http://127.0.0.1:8766`. If the robot-connected computer is separate
from your laptop, run this on the laptop and open that URL locally:

```bash
ssh -N -L 8766:127.0.0.1:8766 USER@ROBOT_COMPUTER
```

The dashboard is read-only and bound to loopback. Keyboard control stays in the
robot program's terminal. `--no-browser` is useful over SSH. Use `--port` to change
the port. Every `--output` must name a new directory.

## Demo 1: held posture and torque display

After the existing robot checks are complete, use the following command. The
confirmation flags attest that the operator has performed those checks; they
do not perform calibration or validate the model.

```bash
.venv/bin/python scripts/next_hardware_demo.py --hardware --execute --mode monitor \
  --checkpoint "$NEXT_CHECKPOINT" --robot-mapping "$NEXT_MAPPING" \
  --left-url "$NEXT_LEFT_URL" --right-url "$NEXT_RIGHT_URL" \
  --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready \
  --seconds 120 --output runs/next_hw_hold_01
```

The command session starts holding the measured posture, with no home-position
move. Wait for Ready without touching either arm; then apply small, deliberate
pushes and release. Monitor mode never feeds estimated torque back into motion.
The robot's physical deflection depends on its native POSITION servo.
Record the screen with the robot visible if desired. Observe each arm separately:
the untouched arm should remain near its no-contact residual, and both should
return near baseline after release. Evaluate direction, magnitude, delay and
false responses during untouched motion before progressing to compliance.

## Demo 2: fixed hand goal, yield and return

First determine the actual fixed lift coordinate in **model metres** and set it:

```bash
export NEXT_LIFT_M='YOUR_MEASURED_FIXED_LIFT_COORDINATE'
```

With the rig fixed and the estimator's no-contact/push behavior checked:

```bash
.venv/bin/python scripts/next_hardware_demo.py --hardware --execute --mode compliance \
  --arm right --lift-position "$NEXT_LIFT_M" \
  --checkpoint "$NEXT_CHECKPOINT" --robot-mapping "$NEXT_MAPPING" \
  --left-url "$NEXT_LEFT_URL" --right-url "$NEXT_RIGHT_URL" \
  --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready \
  --confirm-fixed-support --confirm-estimator-checked \
  --seconds 120 --output runs/next_hw_compliance_right_01
```

Wait for Ready with the arms stationary and untouched, then press **Enter**.
After alignment dwell, the selected hand captures its current pose as its goal.
Apply a small push near that hand, then release. A push above the activation
threshold moves the compliant target; the virtual spring returns it after release.
Use `--arm left` and a new output directory for the other arm. These demos do not
command the mobile base, lift or grippers, and do not implement elbow repositioning.

| Key | Effect |
|---|---|
| Enter | Arm/resume after Ready and stationary feedback; capture the current hand goal on activation. |
| Space | Decelerate and hold; do not continue returning to the old goal. A later Enter captures a new goal. |
| Q | Finish through the existing deceleration, brake and release sequence. |
| Esc / Ctrl-C | Cancel through the existing stop path. A fault requires a new session. |

Initial reference settings: 2 cm maximum virtual translation, 0.05 rad rotation,
0.15 rad/s joint reference speed, 0.5 rad/s² acceleration, 0.15 rad total joint
reference excursion, and damping ratio 1.2. These are bounded starting settings,
not physically validated response specifications. They intentionally prioritize
small, smooth commissioning motion over a dramatic displacement.

The gate defaults to 1.0 Nm activation and 0.6 Nm release on the filtered projected
arm torque norm. They are adjustable with `--gate-on` / `--gate-off`, but must be
chosen from measured no-contact residuals and push response. These are not a
Cartesian force threshold or an assertion that 1 Nm is detectable accurately.
Do not increase push strength merely to overcome an inaccurate model or a gate.

The GP80 profile currently lacks qualified collision geometry. This change does
not add collision protection or identify the POSITION servo. Existing feedback,
tracking-error, position-bound, ownership, send-lease, braking and release checks
remain in effect. An operator must keep this small fixed-goal demo clear of
objects and have access to the existing E-stop. Surface-contact demos need
separate validation after the free-space push loop works.

## What is recorded and tested

Each run saves `invocation.json`, `model_contract.json`, `diagnostic_samples.jsonl`
and `result.json`. Compliance also saves the derived controller profile and its
hash. Diagnostics retain signed measured/predicted/residual torques, frozen bias,
q/qdot, targets, sample clocks and controller status. They are **push diagnostics**,
not automatically accepted free-motion training episodes.

Torch and IK run in a spawned process. The SDK transport only enqueues detached
feedback and reads the latest reference; it never waits for inference or disk.
The worker uses a causal 100 Hz host-receive grid (source age <=25 ms, arm skew
<=10 ms). It integrates every valid grid when catching up, and faults active
compliance on a missing grid. Control completion must be within 40 ms of the
sample; the source refuses active references older than 75 ms. No future sample
interpolation or invented feedback timestamps are used.

Offline checks, with no robot attached:

```bash
MUJOCO_GL=egl .venv/bin/python -m pytest -q \
  tests/test_next_live.py tests/test_next_hardware_runtime.py \
  tests/test_hardware_cartesian.py tests/test_next_hardware_native_runtime.py \
  tests/test_next_hardware_demo_cli.py \
  tests/test_next_hardware_ui.py tests/test_position_stream.py \
  tests/test_position_stream_observer.py tests/test_reference_shaper.py
```

On macOS use `MUJOCO_GL=cgl`. Native IK tests use an ideal position follower, so
their push direction/return and reference-limit results are not robot results.
The dashboard has also been exercised in Chromium at desktop and mobile sizes.

An already exported, contiguous accepted model-coordinate episode can exercise
the actual inference process and dashboard without opening devices:

```bash
.venv/bin/python scripts/next_hardware_demo.py --replay /path/to/next_data.npz \
  --checkpoint "$NEXT_CHECKPOINT" --seconds 46 \
  --output runs/next_hw_replay_01
```

Replay never sends commands, even with `--mode compliance`; it validates inference
and display, not a physical closed loop. Begin with an untouched stationary segment
if you want the startup-bias-corrected magnitude to become available.

## Frank's collector and the next model

Frank's `teleop` branch has actual teleoperation and scripted hardware recording,
but does not yet record NEXT episodes from teleoperation. Keep that collector as
a separate change; this pipeline does not claim to implement it.

Ask the collector to retain:

- Every measured q, qdot and SDK effort frame for both arms; host receive and device
  timestamps separately, units, joint order, mapping hash and calibration revision.
- Actual post-validation POSITION references and send receipts; commanded mode,
  fixed lift/base state, gripper/tool/payload and robot identity.
- Episode boundaries, invalid/missing-frame masks, operator holds, faults and a
  free-motion/contact label. Never manufacture absent arm readings.

Collect teleoperated **contact-free follower motion** at varied poses, speeds and
directions; the operator moves the leader, not the follower by hand. Contact
episodes are reserved for evaluating external torque, not free-motion labels.
More teleop variety may improve coverage; it does not guarantee correction of
friction hysteresis, biased effort, timing errors or mode/payload mismatch.

The committed hardware ablation (`docs/validation/next_hardware_ablation_20261207/REPORT.md`)
already shows that q/qdot can fail to explain different motor efforts at similar
held poses. Tracking-error inputs improve its free-motion RMSE but attenuate a
constructed contact response. That construction is not a physical push test.
This active path therefore retains the independent q/qdot model contract; do not
choose a contact-feedback model using free-motion RMSE alone.

The live grid uses **causal host-receive sampling**. The older offline hardware
exporter uses device-clock interpolation. Align the training exporter with the
live sampling policy before claiming equivalence; preserve raw recordings so
that this can be corrected without recollecting. Split whole episodes/sessions
into train/validation/test, not overlapping windows. Repeated tuning on the old
two-minute test makes it a development set; retain a fresh final holdout.

Once the collector/exporter produces independent accepted suites with the correct
sampling contract, the existing trainer and evaluator can be used:

```bash
.venv/bin/python -m hexfellow_deploy.next.train_suite \
  --architecture independent --train runs/teleop_free_train --val runs/teleop_free_val \
  --epochs 50 --batch-size 128 --output runs/teleop_qv_model_01

.venv/bin/python -m hexfellow_deploy.next.evaluate \
  --checkpoint runs/teleop_qv_model_01/best.pt --data runs/teleop_free_test \
  --output runs/teleop_qv_model_01/test_evaluation

export NEXT_CHECKPOINT="$PWD/runs/teleop_qv_model_01/best.pt"
.venv/bin/python scripts/next_hardware_demo.py --check --checkpoint "$NEXT_CHECKPOINT"
```

Then repeat passive and held-push evaluation before enabling compliance with the
new checkpoint. Assess untouched-arm false responses, per-joint bias, push sign,
lag, release behavior and worst errors; a single aggregate RMSE is insufficient.

## File map

| File | Purpose |
|---|---|
| `scripts/next_hardware_demo.py` | Check/replay/hardware routes, keyboard, connection and recording. |
| `scripts/next_hardware_ui.py` | Read-only left/right torque dashboard. |
| `src/hexfellow_deploy/next/live.py` | Strict checkpoint loading, causal sampling and online inference. |
| `src/hexfellow_deploy/next/hardware_runtime.py` | Spawned worker, frozen bias, state/freshness and source adapter. |
| `src/hexfellow_deploy/next/hardware_cartesian.py` | Fixed-goal admittance, measured goal capture and owned IK. |
| `src/hexfellow_deploy/next/compliance.py` | Virtual dynamics copied unchanged from `main`. |
| `src/hexfellow_deploy/robotics/hardware/position_stream.py` | Frank's existing transport, extended with optional feedback hooks and mapping-revision checking. |
