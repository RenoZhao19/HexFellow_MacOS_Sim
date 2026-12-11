# NEXT on the actual HexFellow

This adds two demos on top of Frank's `teleop` branch, based on commit
`a79355942772367012d1bafc49cd064fb58855c3`:

1. **Monitor:** hold the measured startup posture and show separate left/right
   external joint-torque magnitudes on a read-only laptop dashboard.
2. **Compliance:** hold one hand's measured goal, yield to an estimated push,
   and return after release. The other arm, lift and base stay fixed.

The compliance demo has run on the robot with the simulation-trained checkpoint
(2026-12-07 and 2026-12-08, right arm, results below). `--rezero-after-arming`,
`--max-force` and `--force-deadband` have offline tests only. Frank's existing teleoperation POSITION path has physical validation;
that evidence does not validate this estimator or the new feedback loop.

## How it connects

Measured SDK q, qdot and joint effort are mapped into model coordinates. Independent
left/right LSTMs predict free-motion motor torque from each arm's own q/qdot history.
Measured effort never enters the model input.

```
reaction residual = measured motor torque - predicted free-motion motor torque
on-robot external torque estimate = -(reaction residual - frozen startup bias)
```

The compliance mode has two reference generators. `--admittance joint` (default)
gives every joint of the yielding arm its own virtual spring, damper and mass and
needs no kinematics or solver. `--admittance hand` converts the selected arm's observable task-space torque into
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
uv pip install --python .venv/bin/python 'hex-device==1.4.10' 'torch==2.14.1' pytest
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

`--check` opens no devices. It verifies independent-arm LSTMs of schema 3
(inputs q, qdot), schema 5 (q, qdot and each joint's last motion direction) or
schema 6 (schema 5 predicting motor torque minus model gravity, with its gravity model),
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

## Demo 2: joint by joint, yield and return

The control panel runs this demo and the passive observation from its Compliance
page, without the command line: see [CONTROL_PANEL.md](CONTROL_PANEL.md#compliance).

Each joint of the yielding arm follows

```
m * offset_ddot + d * offset_dot + k * offset = estimated torque beyond the deadband
```

about the POSITION reference being held at Enter, and the result is sent as a POSITION
reference. (The goal is the held reference, not the measured posture: the servo rests
0.004 to 0.012 rad short of its reference under gravity, and with the measured posture
as the goal both arms sagged that much at Enter and the yielding arm rested that far
from its goal after every push.) Nothing else is computed: no hand pose, no solver, no servo model. A
hand that moves the arm faster or further than the reference can follow cannot
make this step fail, which is what stopped the hand-goal demo below. Speed,
acceleration, the 0.04 rad leash, the position bounds, the 0.6 rad/s
measured-speed brake and release are the POSITION session's and unchanged. Two
of its limits are wider for this demo only, after the fast pushes described
below: the command's step cap is 0.006 rad a tick (0.6 rad/s) instead of 0.0045,
so that the leashed command keeps up with a joint a hand moves, and the tracking
check is 0.060 rad on joints 1 to 4 (0.050 rad on the wrist and on every other
route). The session
accepts `tracking_error_rad` per joint up to the replay's ceilings (0.090, 0.090,
0.075, 0.075, then 0.050) and records it as `tracking_error_limit_rad` in
`result.json`. The leash, not this limit, bounds the servo torque: about 12 Nm on
joints 1 and 2.

```bash
.venv/bin/python scripts/next_hardware_demo.py --hardware --execute --mode compliance \
  --arm right --checkpoint "$NEXT_CHECKPOINT" --robot-mapping "$NEXT_MAPPING" \
  --left-url "$NEXT_LEFT_URL" --right-url "$NEXT_RIGHT_URL" \
  --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready \
  --confirm-fixed-support --confirm-estimator-checked --rezero-after-arming \
  --seconds 120 --output runs/next_hw_joint_right_01
```

No lift coordinate is needed. `--arm both` lets both arms yield; with one arm
selected the other is held at its posture, and a hand that moves a held arm by
0.05 rad still ends the session on the tracking check. Keys are as in the table
below.

| Option | Default (joints 1 to 7) | Meaning |
|---|---|---|
| `--joint-stiffness` | 30 30 20 20 3 3 3 Nm/rad | Travel is (torque - deadband) / stiffness. |
| `--joint-deadband` | 3 3 1.5 1.5 0.3 0.3 0.3 Nm | Estimated torque that moves nothing. |
| `--joint-speed-deadband` | 15 15 15 10 1.5 1.5 1.5 Nm per rad/s | Widening of the deadband with the joint's measured speed. |
| `--contact-damping` | 4 (1-10) | How many times stronger the damper is on a pushed joint than on a released one. |
| `--max-excursion` | 0.35 rad (0.02-0.6) | Largest reference travel of a joint. |
| `--reference-speed` | 0.30 rad/s (0.05-0.40) | Largest reference speed; the session's limit is a ninth higher and its acceleration scales with it (1.1 rad/s² at 0.30). |

Where the defaults come from (sessions of 2026-12-08, right arm):

- **Deadband.** The estimate of an untouched arm at rest reached 3.8 / 2.4 / 1.3 /
  1.3 Nm on joints 1 to 4 and 0.17 Nm on the wrist. Travel is proportional beyond
  the deadband, so an estimate just above it moves a joint slightly instead of
  switching feedback on, and there is no gate to stay open.
- **Stiffness.** Firm pushes put 13-19 Nm on joints 1 and 2, 8-11 Nm on joints 3
  and 4 and about 1 Nm on joint 5: about a third of a radian beyond the deadband.
- **Speed deadband.** While an untouched arm returned, the estimate followed the
  joint's speed: up to +11 Nm per rad/s on joints 1 to 3 with the hardware-trained
  checkpoint (along the motion), -8 with the simulation-trained one (against it),
  about 1 on the wrist. An error along the motion drives the joint further. In a
  closed loop with the session's shaper and a servo trailing by 0.04 s, 1.3 times
  those slopes kept the arm swinging between its travel limits; with the widening
  it comes to rest at the goal for -1.3 to +1.3 times. It also slows a push: 90% of
  a 0.3 rad travel takes about 1.9 s instead of 1.2 s.
- **Lead.** The reference never leaves the measured joint by more than 0.08 rad, so
  when a hand is stronger than the servo the spring stays with the arm and the
  return after the release starts there.

On the robot (2026-12-09, right arm, `runs/next_hw_qv_joint_right_01` and `_02`,
checkpoint `next_hw_20261208_qv`, 39 pushes, goal still the measured posture):

- Travel per push 0.17-0.18 rad (median), up to 0.28 rad; the reference followed the
  hand and never went through the goal after a release.
- Back within 10% of the rest position 0.6-0.8 s (median) after the release; the
  return ran at the session's 0.33 rad/s speed limit.
- Untouched and at rest the estimate stayed inside the deadband except joint 4
  (up to 1.55 Nm against 1.5), which opened briefly three or four times a session.
- While the untouched arm returned, the estimate followed the joint speed by at most
  2.3 Nm per rad/s with this checkpoint; `--joint-speed-deadband 5 5 5 5 1.5 1.5 1.5`
  was used in the second session without retriggering.
- The first session ended on the tracking check (0.050 rad): a 21 Nm shove took joint
  1 to 0.44 rad/s in 0.25 s. The 0.04 rad leash plus the feedback delay reaches the
  limit at about 0.43 rad/s of hand-driven joint speed.
- The second ended on `Estimator history interrupted`: no feedback from either arm
  for 50 ms. One occurrence in nine sessions; the cause is not known.

A third session (`runs/next_hw_qv_joint_right_03`, 26 pushes, 120 s, completed) used the
held reference as the goal: the arm did not move at Enter and rested 2 to 3 mrad on average
(at most 7) from where it was before the first push, against 9 to 13 mrad before. It showed the next fault:
**held in place by a hand, the arm shook** at 1.2 to 1.5 Hz, the reference by 0.04 to
0.06 rad and at its speed limit a third of the time, the estimate between 2 and 11 Nm.
A hand that holds is a spring: as the reference yields the torque falls and the
reference comes back, late by the filter, the session's acceleration limit and the
servo. A closed-loop simulation with a spring for the hand reproduced it (1.2 to 1.4
Hz, 0.03 to 0.04 rad). A damper 2 times stronger on a pushed joint removed it there, 3
times still did with 60 ms more delay; the default is now 4 (`--contact-damping`). It
costs speed under a steady push: 90% of the travel in 1.1 s instead of 0.8 s against a
soft hand in the simulation. The return after a release is unchanged.

A fourth session (`runs/next_hw_qv_joint_right_04`, 9 pushes, 37 s) ran the contact
damper: in three pushes held 2.4 to 3.2 s the reference did not reverse once (2.5 to 3
reversals a second before) and the arm stood still to within a milliradian once it had
settled. No push was held longer. The session ended on the tracking check again: a 21
Nm push took joint 2 to 0.46 rad/s in 0.4 s. Above about 12 Nm on joints 1 and 2 the
hand overpowers the servo (0.04 rad leash times its stiffness), the reference is
dragged 0.04 rad behind, and about 22 ms of feedback delay times the joint speed
uses up the 0.01 rad left below the 0.05 rad limit at 0.44 to 0.46 rad/s. The
reference speed does not change that. The limit of joints 1 to 4 is therefore
0.060 rad in this demo. That gains little: the transport also caps the command's
step at 0.0045 rad a tick, which is 0.45 rad/s, so the command falls behind any
joint a hand moves faster than that whatever the limit. The first session with
both arms (below) stopped that way at 0.53 rad/s.

A fifth session (`runs/next_hw_qv_joint_right_05`, 20 pushes, 120 s, completed) held
seven pushes for 4.2 to 6.0 s. In the six where the hand held still the reference
never reversed; after the first 2 s the arm stayed within 1 to 5 mrad in the three
steadiest and otherwise followed the hand's slowly changing force. The reference
reached 0.02 rad 0.21 s (median) after a push began, against 0.15 s without the
contact damper. The arm rested 1 to 5 mrad from its posture before the first push.
No push was faster than 0.39 rad/s and the tracking error stayed below 0.040 rad,
so the 0.060 rad limit was in force but never needed.

The first session with `--arm both` (`runs/next_hw_qv_joint_both_01`, 54 s) had 6
pushes on the right arm, 7 on the left and 13 s with a hand on each. The left arm
behaved like the right: 0.13 rad of travel (median), no swinging. A pushed arm did
not move the other: its reference stayed at zero and it moved less than 0.004
rad/s. The session stopped on `left: excessive POSITION tracking error (0.060
rad)`: a hand took left joint 2 from rest to 0.53 rad/s in 0.24 s with 21 to 24 Nm.
Replaying the transport on the recording gives a command 0.048 rad behind at its
0.45 rad/s step cap; the feedback delay accounts for the rest.

The step cap of this demo is therefore 0.006 rad a tick (`step_cap_rad` in the
shaper settings, recorded in `result.json`). Replayed on the three sessions that
stopped, the command then stays within 0.050 to 0.052 rad of the joint, feedback
delay included, against the 0.060 rad limit. A joint moved faster than 0.6 rad/s
still ends the session, at the measured-speed brake.

The second session with both arms (`runs/next_hw_qv_joint_both_02`, 53 s, 5 pushes
on each arm) ran with that cap. Two pushes took left joint 2 to 0.55 and 0.48
rad/s, above 0.45 rad/s for 0.23 and 0.12 s, and the session went on; its largest
tracking error was 0.051 rad. The replay puts the first of them at 0.070 rad
under the old cap. A third push with 22 to 24 Nm reached 0.6 rad/s in 0.27 s and
ended the session as intended: `left: measured speed outside playback envelope`.
Again a pushed arm did not move the other.

After a push joint 2 of either arm keeps an estimate of 1.8 to 2.5 Nm at rest,
against a 3.0 Nm deadband and 0.1 Nm before the first push. It crossed the
deadband for 0.1 to 0.2 s eight times and moved the reference by 1 to 8 mrad.

Not yet run on the robot: a push on the held arm with one arm selected.

Checked offline:

- Four recordings of 2026-12-08, two of which had stopped the hand-goal solver,
  passed through the controller (measured joints and estimate as recorded): no
  exception; with nobody touching a resting arm the reference moved in at most
  0.1% of the samples and by at most 0.011 rad; during the recorded pushes it
  moved up to 0.22 rad along them.
- `tests/test_hardware_joint.py`: proportional travel and return, both arms,
  speed, travel and bound limits, a hand sliding a joint 0.5 rad with no
  estimated torque, the closed loop with the shaper, and the speed-following
  estimate error above.
- The demo script end to end on a recorded episode with
  `--replay ... --mode compliance --arm both` and a hardware-trained checkpoint
  (replay only observes; no reference is followed).

Not known until a session on the robot: the feel, whether the measured-speed
brake or the tracking check ends a session when a hand moves a joint quickly, and
how far the arm rests from its goal after a release. Start with the defaults and
one arm.

## Demo 2b: a planned reach that yields to a push and returns to its path

Demo 2 with a goal that moves. Once armed, the selected arm takes its tool point in
a straight line to a target; the reference sent is

```
planned joint path at the plan clock  +  the joint admittance offset of Demo 2
```

- **Path.** Solved once, when Enter arms the session, from the measured posture:
  the tool point moves along a straight line (through `target + approach` first, when
  an approach offset is given) and the hand keeps the orientation it has. Each leg
  starts and ends at rest. The path is applied as joint travel from the held
  reference, so the measured tool point, servo droop included, is what arrives.
- **Push.** The springs of Demo 2 act about the moving goal. A push moves the arm
  off the path; when it ends, the arm comes back to the path by itself.
- **Clock.** The plan clock slows as the admittance offset grows and stands still
  above 0.06 rad on any joint (about 3 cm at the hand; a firm push gives 0.2 to
  0.3 rad), so a pushed arm returns to where it left the path and goes on from there.
- **Arrival.** When the path has ended and the offset has stayed below 0.03 rad for
  0.3 s (nobody is pushing) the feedback is switched off and the springs close
  what is left of the offset. Below 0.002 rad the reach is done and the arm holds
  the target: this is the moment to close a gripper. Nothing else is checked.

```bash
.venv/bin/python scripts/next_hardware_demo.py --hardware --execute --mode compliance \
  --arm right --checkpoint "$NEXT_CHECKPOINT" --robot-mapping "$NEXT_MAPPING" \
  --left-url "$NEXT_LEFT_URL" --right-url "$NEXT_RIGHT_URL" \
  --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready \
  --confirm-fixed-support --confirm-estimator-checked --rezero-after-arming \
  --lift-position "$NEXT_LIFT_M" --reach-move 0.10 -0.03 -0.05 --reach-approach 0 0 0.05 \
  --seconds 120 --output runs/next_hw_reach_right_01
```

| Option | Meaning |
|---|---|
| `--reach X Y Z` | Target of the tool point, robot base frame, metres (for a target from the camera). |
| `--reach-move DX DY DZ` | The same target as a displacement from where the tool point is at the first Enter. |
| `--reach-approach DX DY DZ` | Go through `target + offset` first; default none. |
| `--reach-tool-offset X Y Z` | The point that reaches the target, from the model TCP in TCP axes; default the TCP. |
| `--reach-speed` | Peak hand speed, 0.01 to 0.10 m/s, default 0.05. Joints stay below half the reference speed. |
| `--reach-bias RUN` | An untouched, finished run of this same reach. Its estimate along the path is subtracted, so soft springs (`--joint-stiffness 5 5 5 5 3 3 3`) and the default deadband can be used. |
| `--reach-via J1..J7` | First move joint by joint to this arm posture (model rad), then the line; `--reach-move` counts from the tool point there. From home (arm straight down) no straight hand line leads forward, so start there with a via posture. |

`--lift-position` is the lift's actual coordinate in model metres: the base-frame
target depends on it. Space holds the arm where it is; Enter then plans a new reach
from there to the same target. The dashboard's status line and each row of
`diagnostic_samples.jsonl` carry `reach.progress`, `reach.done` and
`reach.tool_error_m`, the distance of the measured tool point from the target. A
target the arm cannot reach with its present hand orientation, or a path that leaves
the joint bounds, ends the session when Enter is pressed, before any motion.

### From home

Both arms hanging straight down is easy to return to between tries. From there:

```bash
.venv/bin/python scripts/next_hardware_demo.py --hardware --execute --mode compliance \
  --arm right --checkpoint "$NEXT_CHECKPOINT" --robot-mapping "$NEXT_MAPPING" \
  --left-url "$NEXT_LEFT_URL" --right-url "$NEXT_RIGHT_URL" \
  --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready \
  --confirm-fixed-support --confirm-estimator-checked --rezero-after-arming --lift-position 0.3 \
  --joint-stiffness 5 5 5 5 3 3 3 --reach-bias runs/next_hw_reach_home_01 \
  --reach-via -1.728 1.282 -1.198 1.79 -0.166 0.364 0.13 \
  --reach-move 0.15 0 -0.05 --reach-approach 0 0 0.05 --output runs/next_hw_reach_home_03
```

The via posture is one the right arm was in on 2026-12-11 (`runs/next_hw_reach_pose_01`),
hand in front at (0.40, -0.14, 0.82) m. The arm rises to it joint by joint in about
17 s (the tool point stays between y = -0.28 and -0.14 m and above its start), then
goes 15 cm forward and 5 cm down in straight lines; 28 s in all. In the simulation a
3 s push on either part carried the hand 8 to 16 cm, the plan waited, and the arm
was back on it 0.9 s after the release. `next_reach.py preview home --reach-via ...`
draws it.

On the robot on 2026-12-11 (`runs/next_hw_reach_home_01` untouched, `_02` pushed six
times): every push carried the hand 6 to 16 cm, the plan waited, and the arm was
back within the following lag of the plan about 1 s after the release. Two things
were corrected afterwards and are not yet measured:

- The bias is taken at home, where gravity loads no joint. With the arm raised the
  untouched estimate reached 4.6 Nm on joints 1 and 2 and 2.6 Nm on joint 4, above
  the default deadband, which moved the arm 0.04 rad and slowed the plan; with the
  5 Nm/rad springs wanted for a light hand it would move it 0.3 rad. That error is
  the same within 0.3 Nm at the same progress in both runs, so `--reach-bias RUN`
  takes it from an untouched run of the same reach (`path_bias` in `reach.py`, 101
  rows against progress) and subtracts it. Replayed on `_01` itself, the samples
  past the default deadband fall from 72% to none. The run given must be untouched,
  of the same arm and reach options, and must have finished; default springs are
  the ones to record it with.
- The servos sag with the arm held out: both runs ended 21 mm from the target
  (J1 0.025 rad, J4 0.008 rad low). After arrival the command is now moved by the
  measured joint error (`SAG_TIME_S`, `SAG_MAX_RAD` in `reach.py`).

With both in place (`runs/next_hw_reach_home_03` untouched, `_04` pushed, 5 Nm/rad on
joints 1 to 4, default deadband, `--reach-bias runs/next_hw_reach_home_01`):

- Untouched, the offset stayed below 0.016 rad and the reach was done 29.8 s after
  arming, as planned. The tool point was 20.6 mm from the target at arrival, 3.4 mm
  1 s later and 0.04 mm at the end.
- Six pushes of 7 to 11 Nm on joints 1 and 2 (13 to 21 Nm with the default springs)
  moved a joint 0.11 to 0.24 rad and the hand up to 18 cm. The plan waited each time,
  the offset had closed 0.8 s or less after the release, and the tool point ended
  0.2 mm from the target.
- After arrival the feedback is off: a push then works against the position servo.
  In `_04` such a push moved the hand 14 cm; it came back to 0.2 mm.

- In `_04` the arm did not stay where the hand held it: it yielded and came back at
  the 0.3 rad/s speed limit, 0.05 to 0.1 rad every 0.5 to 0.8 s. The panel session of
  the same morning with the same springs and the direction model did the same, so
  it is the springs, not the reach: a spring's damper falls with it. The contact
  damper is now the default springs' (`CONTACT_MEMORY_S` in `hardware_joint.py` has
  the rest). Simulated only; a light push then carries the hand 9 to 12 cm and the
  arm is back on the plan 0.7 to 0.8 s after the release.

All four reach runs used `runs/next_hw_20261208_qv/best.pt`, not the panel's
`checkpoints/qv_dir_script_teleop_1210/best.pt`. `--reach-bias` refuses a run made
with another checkpoint: its estimate along the path is another one.

### First test on the robot: arm only

1. Park the arm where the reach should start and record it without moving anything
   (a monitor session sends no command). Stop it after Ready.

   ```bash
   .venv/bin/python scripts/next_hardware_demo.py --hardware --mode monitor \
     --checkpoint "$NEXT_CHECKPOINT" --robot-mapping "$NEXT_MAPPING" \
     --left-url "$NEXT_LEFT_URL" --right-url "$NEXT_RIGHT_URL" --output runs/next_hw_reach_pose_01
   ```

2. Plan from that posture, offline, and look at `reach_preview.png` in the same folder:
   where the tool point is now, the two legs, the duration and each joint's travel.
   A target out of reach is reported here instead of at Enter.

   ```bash
   .venv/bin/python scripts/next_reach.py preview runs/next_hw_reach_pose_01 --arm right \
     --reach-move 0.10 -0.03 -0.05 --reach-approach 0 0 0.05
   ```

3. Run the reach command above without moving the arm in between. Do one run
   untouched, then one with a push of a few seconds partway along and a release.
4. Draw each run. Orange is pushed, green dotted is done. The terminal lists each
   push: how far the tool point was carried off the plan, how far it still was 1 s
   after the release, and where the plan clock stood while it was held.

   ```bash
   .venv/bin/python scripts/next_reach.py plot runs/next_hw_reach_right_01
   ```

What stands behind it:

- `tests/test_next_reach.py`: the robot model plans; the arm is a synthetic servo
  (0.04 s lag, 0.005 to 0.015 rad droop) behind the session's shaper. Untouched, the
  tool point stays within 1.2 mm of the two lines and arrives. Pushed for 3 s with
  11 / 9 / 6 / 5 Nm on joints 1 to 4, it is carried 12 cm off the path, the clock
  stands still, it is back within 3 mm of the path 1 s after the release having
  advanced by 2%, and it arrives. A push in the last half second delays the
  arrival until the arm is back. An estimate that stays 0.9 Nm outside the deadband
  of joint 1 for the whole motion carries the arm beside the path and slows the
  reach, and the arm still arrives, because the feedback is off at the end.
- The real estimator worker process driven in real time by the same synthetic
  servo: planned at arming (5 ms) and finished without a deadline fault.

Not known until a session on the robot: how far the tool point rests from the
target (the synthetic servo's droop is the same everywhere along the path; the real
one's is not), and how the estimate behaves along a reach faster than the pushes
recorded so far. The camera target and the gripper of the grasp demo are not
connected to this yet.

## Demo 3: fixed hand goal, yield and return (`--admittance hand`)

Every stop of 2026-12-07 and 2026-12-08 on the yielding arm came from this route's
solver: it was written for an MIT servo and bounds the gap, speed and acceleration
between its own reference and the measured arm, which a hand moving the arm
violates. Prefer Demo 2; the notes below record what was measured with this route.

First determine the actual fixed lift coordinate in **model metres** and set it:

```bash
export NEXT_LIFT_M='YOUR_MEASURED_FIXED_LIFT_COORDINATE'
```

With the rig fixed and the estimator's no-contact/push behavior checked:

```bash
.venv/bin/python scripts/next_hardware_demo.py --hardware --execute --mode compliance \
  --admittance hand --arm right --lift-position "$NEXT_LIFT_M" \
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
0.135 rad/s joint reference speed, 0.15 rad total joint reference excursion, and
damping ratio 1.2. The POSITION session shapes what is sent to 0.15 rad/s and
0.5 rad/s². These are bounded starting settings,
not physically validated response specifications. They intentionally prioritize
small, smooth commissioning motion over a dramatic displacement.

`--max-translation` (0.005-0.10 m), `--reference-speed` (0.05-0.135 rad/s; hand
speed and the transport's own speed and acceleration limits scale with it),
`--stiffness` (20-2000 N/m), `--max-force` (8-40 N) and `--force-deadband`
(0 to below the clip) change these for one session. No reference speed
above the default is offered: the arm trails its reference by about 0.14 s of
travel, and at 0.27 rad/s both sessions of 2026-12-07 stopped on their first push. The joint excursion
guard grows with the translation: 0.15 rad per 2 cm. The virtual force is clipped
at 8 N, so with the default 100 N/m a push that opens a 4 Nm gate already asks for
the whole travel; a lower stiffness then changes little. On 2026-12-07 every push
reached the 2 cm limit and the reference speed limit was active for a quarter of
the contact time, which the operator felt as a stiff arm.

Recomputed without the clip, the equivalent hand force of that day's 97 s
session was 15.5 N at the median while the gate was open and 8.9 N at the 10th
percentile, so the 8 N clip was active for nearly every sample and each push
asked for the same travel. Hand travel is `(force - deadband) / stiffness`, up
to the clip. To make travel follow the push, put the clip above the pushes, the
deadband at the force that opens the gate, and size the spring to the travel:
`--max-force 30 --force-deadband 8 --stiffness 1100` for 2 cm. The recorded
torque of that session, passed through the virtual dynamics alone, then spends
3% of the contact time at the limit instead of 75%, and the fourteen pushes
peak between 0 and 20 mm (median 9 mm). That replay is open loop: the arm did
not move under these settings, and it is not a hardware result.

`--max-rotation` (0.001-0.05 rad) limits how far the hand may turn. On
2026-12-08 the first session with the solver changes ran three pushes without a
solver or deadline stop and then ended on the 0.15 rad joint excursion guard:
pushed sideways at the last link, the reference was at both limits (2 cm,
0.05 rad) and right joint 7 was 0.15 rad from its goal. The recorded torque,
fed again to the reference generator with joints trailing by 0.14 s, repeats
that 0.15 rad; with `--max-rotation 0.005` the largest excursion is 0.11 rad.
The moment that turns the hand is an equivalent at the TCP for a push somewhere
on the last link and was at its clip throughout.

Two more sessions followed that day with `--max-rotation 0.005`, 4.0 / 3.0 Nm
gate and otherwise the settings of 2026-12-07. The second ran seven pushes and
stopped on the last with `NoSolutionFound`: a push down and back of about 44 N
moved the hand 12 cm and right joint 1 at 0.39 rad/s, the reference may move at
0.135 rad/s and its travel ends at 2 cm, and it fell 0.17 rad behind. The
retained nominal-effort row takes joint 1 for a 250 Nm/rad servo with 46.8 Nm
to spend, which that gap and speed use up; the estimated torque on the joint
was 15.5 Nm. The row was left as it is. The third session ran its full 120 s:
fourteen pushes on the right hand of 17-68 N estimated (hand travel 16-80 mm),
and about fifteen on the locked left arm, which the right arm ignored. The
largest gap was 0.12 rad, the largest joint excursion 0.11 rad, and the most any
joint used of its nominal effort was 68%. No tick exceeded 14 ms and no 100 Hz
grid was missed. With the gate closed and the arm at rest the filtered norm was
1.1 Nm at the median and 3.1 Nm at most, and every opening was a push. Pushing
down or back, keep the hand's travel under about 8 cm.

Two later sessions stopped on that same row: one with `--max-force 30
--force-deadband 8 --stiffness 1100 --rezero-after-arming` (right joint 2, a
37 N push that moved the hand 10 cm), and the first with a hardware-trained
checkpoint (`official_f0_separate_te0_s1207.pt`, gate 5.5 / 4.2 Nm), where a
push on the locked left arm slid its joint 2 by 0.16 rad and the solver reported
`inactive coordinate violates a hard inequality`. In the first, the bias was
retaken 1.5 s after Enter and the resting residual fell from 0.83 to 0.11 Nm, and
travel followed force at 0.89 mm/N. In the second, the right hand yielded to
four pushes and returned without opening the gate again; the residual peaked at
5.2 Nm on a return and 4.4 Nm at rest, so use 6.5 / 5.0 Nm with that checkpoint.

What these stops share: the transport never sends a POSITION command further
than its 0.04 rad leash from the measured joint. Motor torque against the gap
rises at about 300 Nm/rad and then stays near 13-15 Nm on joints 1 and 2 and
9 Nm on joint 3, however large the gap. A hand that applies more than that slides
the joint, and the hand sets the speed. The solver's row knows no leash: it
multiplies the whole gap by 250 Nm/rad and stops near 0.17 rad, at a third of the
torque it counts. An arm pushed down or back is not softer than sideways; it
reaches that plateau on joint 1 at a smaller force.

`--nominal-gain-scale` (0.3-1, default 1) scales the gains that row assumes.
With 0.4 a joint may be slid about 0.45 rad before the session stops. The three
stopped recordings, fed again to the reference generator, stop at the recorded
step with 1 and are accepted throughout with 0.4; the 120 s recording gives the
same reference with both. No command, limit or check of the transport depends
on these gains: its leash, its 0.6 rad/s measured-speed brake and its position
bounds are unchanged. How the arm returns from a gap larger than 0.17 rad has
not been observed on the robot.

With 5 cm of travel (`--max-translation 0.05 --stiffness 440`) the offline
follower still stops with `MIT measured overspeed` when a hand holds the arm
rigid for the whole push and then lets go; the 8 N settings do the same at 5 cm.
Try 2 cm first.

The solver may change its own reference speed at up to 8 rad/s² and 800 rad/s³
(never above the source profile). The profile first allowed 0.5 rad/s² and
5 rad/s³. The solver keeps rows that bound a nominal MIT servo's torque, which
for a wrist joint means the reference may lead the measured joint by about
0.041 rad. A hand that held or slowed a joint left the reference ahead, the rows
required it to slow at once, the two limits forbade that, and the session
stopped with `NoSolutionFound` (four sessions on 2026-12-07). With the present
limits the reference slows and waits for the arm. An unobstructed push in the
offline test still peaks near 0.33 rad/s² and 9 rad/s³, because the virtual
mass, the Cartesian target limits and the acceleration cost set its shape.
Replays of the four recordings and a closed-loop simulation with the transport
shaper pass at 0.135 rad/s; that is not a hardware result.

A rejected reference now names the limits in conflict, for example
`right joint 6: JointReferenceLimit needs at least ... but JerkLimit allows at
most ...`, and how far the reference led the measured joint.

The solver's nominal MIT effort preview is off in this profile: it predicts a
torque that is never sent, assuming the measured joint keeps its speed for the
whole braking horizon, and a hand moving the arm fails it.

The gate defaults to 1.0 Nm activation and 0.6 Nm release on the filtered projected
arm torque norm. They are adjustable with `--gate-on` / `--gate-off`, but must be
chosen from measured no-contact residuals and push response.

The powered sessions of 2026-12-07 give those residuals (filtered norm of the
selected arm against the frozen bias, nobody touching):

| State | Residual |
|---|---|
| Held, after the startup bias | 0.1-0.2 Nm |
| After Enter, before the first push | 0.9-1.2 Nm (median of each of four sessions) |
| Held without feedback, after a push and release | 0.9-2.6 Nm, for as long as the arm rests (67 s observed) |

The second row is the arming step: Enter puts the reference at the measured
posture, the arm sags by the servo's standing error (0.02 rad on right joint 2,
16 mm at the hand) and the held torque changes by 1.3 Nm. The third is static
friction: a released joint stops short of where it was and the servo holds a
different torque there. A released arm therefore looks like a push of up to
2.6 Nm in the same direction, and no threshold below that can tell them apart.
The defaults open on the arming step and never close; 4.0 / 3.0 Nm is what
those sessions support. `--rezero-after-arming` removes the second row: after
Enter the arm holds its goal without yielding until both arms have been at rest
for 1 s, the bias is taken again, and only then does a push move it. Keep the
arms untouched for that second, as at startup. The bias does not change again
until the next Enter.

The checkpoint does not move these numbers. Run again over the same recordings,
the three hardware-trained independent q/qdot checkpoints of
`next_hardware_ablation_20261207` and the simulation-trained one give the same
residual at rest to within 0.3 Nm in every row above, and the hardware ones are
not lower while the released arm returns (peaks of 3.6-6.8 Nm). Around a held posture the
prediction barely changes (0.03 Nm for the simulation model, about 1 Nm for the
hardware ones) while the measured torque changes by 2-3 Nm on joints 1 to 3:
after the bias is subtracted the estimate is the change in servo torque. A
different checkpoint is not a reason to lower the gate. These are not a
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
q/qdot, targets, sample clocks and controller status, one row for every 100 Hz
grid. A stop adds a last `"phase": "fault"` row with the measurements the failing
step received and, for a solver rejection, the conflicting limits under
`ik_failure`. They are **push diagnostics**,
not automatically accepted free-motion training episodes.

Torch and IK run in a spawned process. The SDK transport only enqueues detached
feedback and reads the latest reference; it never waits for inference or disk.
The worker uses a causal 100 Hz host-receive grid (source age <=25 ms, arm skew
<=10 ms), selected from every telemetry frame (about 250 Hz) rather than only those
the control loop reads. It integrates every valid grid when catching up, and faults active
compliance on a missing grid. Control completion must be within 40 ms of the
sample; the source refuses active references older than 75 ms. No future sample
interpolation or invented feedback timestamps are used.

Inference plus IK take about 8 ms of each 10 ms grid. On macOS the worker thread
asks for periodic time-constraint scheduling (no privilege, this thread only) so
another program's burst does not push a step past the deadline; the outcome is
saved as `worker_scheduling` in `model_contract.json`. It is a request, not a
real-time guarantee. A deadline fault reports sample age, packet delivery and
worker compute time separately.

Offline checks, with no robot attached:

```bash
MUJOCO_GL=egl .venv/bin/python -m pytest -q \
  tests/test_next_live.py tests/test_next_hardware_runtime.py \
  tests/test_hardware_cartesian.py tests/test_hardware_joint.py tests/test_next_hardware_native_runtime.py \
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

## Collecting data and the next model

Scripted trajectories are recorded from the panel's Trajectory page and teleoperated
takes from its Teleop page ([CONTROL_PANEL.md](CONTROL_PANEL.md),
[LEADER_HARDWARE_TELEOP.md](LEADER_HARDWARE_TELEOP.md)); both export NEXT episodes. The
models trained on them are in `checkpoints/`, named by their inputs and data.

A recording keeps:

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
This active path therefore reads measured q and qdot only, never the command; do not
choose a contact-feedback model using free-motion RMSE alone.

### Model contract: q, qdot, and optionally the last motion direction and model gravity

The estimator loads a schema-3 checkpoint (q, qdot), a schema-5 one or a schema-6 one.
Schema 5 adds the sign of each joint's most recent measured motion (above 0.003 rad/s).
That input says on which side of its friction band a resting joint was left, which q and
qdot do not. The estimator carries it from sample to sample:

- It starts at 0 for every joint ("not seen moving yet", as at the start of a training
  recording) and follows every accepted sample, also while the 0.5 s window warms up.
  Until a joint first moves in a session the model knows no more than the q, qdot model.
- A skipped grid clears the window as before. The direction is kept if the break is at
  most 0.5 s and returns to 0 after a longer one, a rejected sample or a new session.
- Each completed grid in the session trace records it as `motion_direction`.

Schema 6 has the inputs of schema 5; its networks predict motor torque minus the gravity
torque of the robot model, and the estimator adds that torque back, so the reported free
torque and residual mean the same for every schema. The gravity model is the robot of
this checkout, built from its own assets when the session starts (0.8 s; 9 microseconds
per sample), from measured joint positions only. It gives exactly the torques of the
`plant.mjb` the checkpoint of 2026-12-11 was trained with. A checkpoint stores those
torques at eight poses, and loading fails if the assets no longer reproduce them; then
retrain, or score offline with the recording's own `plant.mjb`. No option selects it:
`--checkpoint` is all a session needs.

Checked offline on 2026-12-11 by replaying the raw frames of four hardware recordings
through the sampler and the estimator (`runs/next_live_direction_check_20261211`): the
live direction differs from the exported recording's in at most 0.03% of joint-samples,
the live prediction from the offline one by at most 0.006 Nm RMS, and inference takes
2.4 ms, for all three schemas. `--replay` of a recorded hold runs a schema-6 session end
to end. **Neither the direction nor the gravity checkpoint has yet run in a session on
the robot.**
When a joint reverses, its prediction steps by about the width of that joint's friction
band (1.3 to 3.1 Nm on J1 to J4 at the pose of the weight test). With compliance on, the
controller's own motion causes such reversals, so start with low gains and watch for
chatter. The startup bias is taken while the direction is still 0 and is not retaken when
a joint first moves. The bias is retaken one second after each Enter, so Space and Enter
again once the arms have moved if the residual at rest is offset.

The live grid uses **causal host-receive sampling**; the offline exporter uses
device-clock interpolation. The replay check above bounds what that changes in the
prediction (0.006 Nm RMS). Preserve raw recordings. Split whole episodes/sessions
into train/validation/test, not overlapping windows. Repeated tuning on the old
two-minute test makes it a development set; retain a fresh final holdout.

Train and evaluate on independent accepted suites with:

```bash
.venv/bin/python -m hexfellow_deploy.next.train_suite \
  --architecture independent --train runs/teleop_free_train --val runs/teleop_free_val \
  --epochs 50 --batch-size 128 --output checkpoints/qv_teleop_01

.venv/bin/python -m hexfellow_deploy.next.evaluate \
  --checkpoint checkpoints/qv_teleop_01/best.pt --data runs/teleop_free_test \
  --output runs/qv_teleop_01_test_evaluation

export NEXT_CHECKPOINT="$PWD/checkpoints/qv_teleop_01/best.pt"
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
| `src/hexfellow_deploy/next/hardware_joint.py` | Joint-by-joint admittance; no kinematics or solver. |
| `src/hexfellow_deploy/next/reach.py` | Planned straight-line reach: the path, its clock and the pause while pushed. |
| `scripts/next_reach.py` | Reach preview from a recorded posture, and the plot of a finished reach session. |
| `src/hexfellow_deploy/next/hardware_cartesian.py` | Fixed-goal hand admittance, measured goal capture and owned IK. |
| `src/hexfellow_deploy/next/compliance.py` | Virtual dynamics copied unchanged from `main`. |
| `src/hexfellow_deploy/robotics/hardware/position_stream.py` | Frank's existing transport, extended with optional feedback hooks and mapping-revision checking. |
