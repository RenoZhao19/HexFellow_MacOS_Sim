# Leader force feedback

Status (2026-12-11): implemented and tested offline (mocked servos, a mocked session, and
real recordings replayed through the real estimator). On the leader, the zero-torque
write/read cycle and the direction check of all 14 joints passed on 12/09. Sessions with
feedback were run from the panel on 12/10; **which of stages 3 to 5 below passed is not
recorded here.** Follow the commissioning order below.

## What it does

While both robot arms follow the leader ([LEADER_HARDWARE_TELEOP.md](LEADER_HARDWARE_TELEOP.md)),
the NEXT estimator of the Compliance page's monitor runs on the measured robot joints. The
outside torque it estimates on the robot is passed back to the leader joint by joint, in the
same direction: if a table pushes the robot's elbow up, the leader's elbow is pushed up and the
operator feels the table.

```
external  = -(measured motor torque - predicted free-motion torque - startup bias)   robot, Nm
band      = deadband + speed_deadband * |robot joint speed|
leader Nm = clip(gain * sign(external) * max(|external| - band, 0), -cap, +cap)        8 Hz low-pass
```

- **Coordinates.** Model joint coordinates, like the leader angles. The leader mapping's
  direction signs turn a model torque into the servo's current direction.
- **Deadband.** Hides the estimate's own error, which grows with joint speed. It works like
  the Compliance page's joint admittance and uses the same defaults.
- **Gain.** Leader Nm per robot Nm. The leader is a 65 % copy with servos of about 1 Nm
  (J1–J2) and 0.35 Nm (J3–J7), so useful gains are about 0.05–0.2. Default 0.1.
- **When it acts.** Only while following. It fades in over 0.5 s each time following
  starts and falls to zero within 0.1 s otherwise.
- **Startup.** Following waits until the estimator is ready: 0.5 s of history plus 2 s with
  both arms still, at the start of the session. If it is not ready within 30 s, the session
  stops.
- **Gap in the robot feedback.** The estimator is always told the session is only observing.
  Told "following", it would stop for good at the first gap in the 100 Hz robot feedback, as
  the compliance demo requires. Here a gap only pauses feedback for about 0.5 s while the
  estimator refills its history, keeping the startup bias. The page shows "Paused" and counts
  the gaps.
- **Estimator fault mid-session.** Feedback turns off, the leader goes limp, and teleop
  continues without it.
- **Bias.** The bias taken at the start is subtracted by default, as in Compliance.
  `--feedback-no-bias` passes the raw residual on instead.

## Leader servos

| Joints | Servo | Torque constant (datasheet stall, 12 V) | Goal Current unit | Default cap | Ceiling |
|---|---|---|---|---|---|
| J1, J2 | XM430-W210 | 1.30 Nm/A | 2.69 mA | 0.6 Nm | 1.0 Nm |
| J3, J4 | XC330-T288 | 1.14 Nm/A | 1 mA | 0.25 Nm | 0.35 Nm |
| J5–J7 | XC330-T288 | 1.14 Nm/A | 1 mA | 0.15 Nm | 0.35 Nm |

Current and output torque are only roughly proportional (gear friction, efficiency). Treat the
gain as a feel setting, not a calibration.

**Session start** (in the leader reader process, before the first read is used):
1. Refuse any servo whose torque is already on (another program owns it).
2. Record each servo's operating mode.
3. Switch to Current Control Mode. This is an EEPROM write, so torque must be off.
4. Set the goal current to zero, then turn the torque on.
5. On firmware 38 or later, set a 240 ms bus watchdog: the servo's own fail-safe if the reader
   process dies.

**During the session:** each leader read (about 80 Hz) is followed by one SYNC_WRITE of the
newest torque from the control loop. A torque older than 100 ms is sent as zero.

**Session end** (also after faults): zero current, torque off, watchdog cleared, and the
recorded operating mode restored. If that fails, the run says so: turn the torque off in
DYNAMIXEL Wizard.

## Commissioning order

| Stage | What | Pass |
|---|---|---|
| 0 | `bash scripts/leader.sh test` and `pytest tests/test_leader_feedback_stream.py tests/test_next_panel.py` | all pass |
| 1 | `feedback-replay` of the chosen model on two free-motion recordings, with a push | free motion: leader above 0.05 Nm in under ~10 % of ticks; the push comes through on its joint only, with the expected sign |
| 2 | `feedback-check`: every joint of each leader, `--nm 0.1` and `--nm -0.1`, robot off | every joint `OK` |
| 3 | Teleop with `--feedback --feedback-gain 0.05`, free motion only | no noticeable push with nothing touching the robot |
| 4 | Gain 0.1: press one robot link gently by hand while following | the leader joint pushes the same way |
| 5 | Touch a soft object with the gripper | contact is felt on the leader |

A second person stays at the keyboard or panel and the E-stop, as for any teleop session.
Teleop safety is unchanged: the leash, the tracking limit and the measured-speed brake still
bound what the robot does.

### Stage 1: what the leader would feel, offline

```bash
bash scripts/leader.sh feedback-replay --recording <free-motion episode.npz> \
    --checkpoint checkpoints/<model>/best.pt --push-joint 2 --push-nm 8
```

This replays the recording in real time through the real estimator worker. The robot is held
for 3 s first, then the recording plays as if following. `--push-nm` is added to the measured
motor torque of `--push-joint` (1–14) for 5 s, so the outside torque is about minus that.

The script prints, and writes to `leader_replay.json`:
- how often the leader would be pushed during free motion, and the largest push per joint;
- the estimate and the leader torque during the push.

Other options:
- `--gain`, `--deadband`, `--speed-deadband`, `--max-nm` and `--no-bias` try other settings.
- `--gap-at S ...` drops 50 ms of robot feedback at those seconds, to see the recovery.

Result, 2026-12-09, a q/qdot model trained here for 2 epochs on 8 of the real recordings, two
unseen recordings at the defaults:

| Recording | Ready after | Free motion: above 0.05 Nm | Largest free push | Push (measured) | Estimate | Leader | Other joints |
|---|---|---|---|---|---|---|---|
| r009 | 2.5 s | 7.0 % of ticks (0.1 Nm: 2.0 %) | 0.26 Nm, left J2 | +8 Nm, left J2 | −9.0 Nm | −0.59 Nm | 0.001 Nm |
| r008 | 2.5 s | 2.4 % (0.1 Nm: none) | 0.08 Nm, left J2 | −6 Nm, right J2 | +6.0 Nm | +0.30 Nm | 0 |

- **Without the bias:** above 0.05 Nm in 5.5 % of ticks (r009) and 2.6 % (r008). The startup
  bias was under 1 Nm on both, so it matters little here; the default keeps it.
- **Gaps:** r009 with three 50 ms dropouts (one during the push) recovered each time after
  about 0.5 s; the push still gave −0.58 Nm on the leader.
- **Along the motion:** on J1–J4 the estimate's error grows with joint speed, with either sign,
  up to about ±9 Nm per rad/s depending on joint and recording. Where it grows *along* the
  motion, the leader would be pushed the way it already moves, which feels like the arm pulling
  ahead. With the default speed deadband (5 Nm per rad/s), 0–21 % of the leader pushes in free
  motion were along the motion; the rest were against it. Watch for this in stage 3; if the leader
  seems to pull, raise `--feedback-speed-deadband`.

### Stage 2: direction, one joint at a time

```bash
bash scripts/leader.sh feedback-check --side left --joint 1 --nm 0.1
```

This pushes one leader joint for 2 s, ramped, and prints how its mapped angle moves. A
positive torque must raise the mapped angle, the angle the preview shows and the robot follows.

- **Holding the arm:** hold it so the joint can turn a little without falling under gravity.
  J1 and the wrist are easy; for J2–J4, support the arm near the joint.
- **`NOT CHECKED`:** the joint did not move; free it a little and repeat.
- **`WRONG DIRECTION`:** do not use `--feedback` until the servo's Drive Mode and the mapping
  sign are understood.

## Running it

**Panel (Teleop page):**
1. Tick **Force feedback**, pick the model (the Compliance page's list) and a gain.
2. Start teleop, keeping both arms still until the Force feedback card says ready.
3. While teleop runs, the switch and the gain act at once.

The card shows, for each joint:
- the estimated outside torque on the robot (shaded zone: the deadband);
- the torque sent to the leader (full bar: its cap).

**Terminal:**

```bash
bash scripts/leader.sh teleop --execute --arms both --left-url <left> --right-url <right> \
    --robot-mapping <verified mapping.json> --confirm-zero-checked --confirm-workspace-clear \
    --confirm-estop-ready --feedback --checkpoint checkpoints/<model>/best.pt --feedback-gain 0.05
```

- **Keys:** F switches feedback off and on; + and − change the gain by 0.025.
- **Status line:** shows the feedback state and the largest leader torque.
- **Options:** `--feedback-max-nm`, `--feedback-deadband` and `--feedback-speed-deadband` take
  seven values, J1..J7, for both arms. `--feedback-no-bias` skips the startup bias.

**Model.** Any model the Compliance page lists (`checkpoints/<name>/best.pt`): independent
LSTMs per arm at 100 Hz with inputs `qv`, `qv_dir` or `qv_dir_gravity`. Models with the
tracking-error input are refused, as there: that input explains a push away.

**Output.** Each run folder also holds:
- `leader_feedback.csv`: about 80 Hz; leader angles and the torque sent, both arms;
- `diagnostic_samples.jsonl`: the estimator at 100 Hz (residual, bias, prediction);
- `force_feedback` in `result.json`: settings and the model's hash.

## Files

| File | Role |
|---|---|
| `leader_tools/leader_feedback.py` | Servo side: current mode, torque to goal current, restore. |
| `leader_tools/leader_source.py` | The reader process also writes the goal current, from shared memory. |
| `leader_tools/force_feedback.py` | Robot side: the law, and `FeedbackSource` (leader targets + estimator + torque back). |
| `leader_tools/run_leader_hardware.py`, `panel_teleop.py` | `--feedback` options, keys, status. |
| `scripts/next_panel.py`, `scripts/panel/teleop.html` | Panel options, live switch and gain, the Force feedback card. |
| `leader_tools/feedback_check.py`, `feedback_replay.py` | Commissioning tools. |
| `leader_tools/test_force_feedback.py`, `tests/test_leader_feedback_stream.py` | Tests. |

## Known risks

- **Sign on the robot side.** `feedback-check` checks only the leader half: current to leader
  angle. The robot half is whether the motor torque and the joint angle share a sign in the robot
  mapping. Frank's compliance demo yielded the right way on the joints it ran, but stage 4 checks
  every joint end to end.
  - A wrong sign makes positive feedback: the leader is pushed further into the contact. The
    leash, the tracking limit and the leader cap still bound it.
- **Outside the training region.** Teleop goes further than the excitation trajectories; there
  the model extrapolates and can push the leader with nothing touching the robot, up to the cap.
- **Contact delay.** Contact reaches the leader about 100 ms late: the robot lags the reference
  by about 45 ms, plus the 8 Hz filter, the estimator grid and the leader write. A hard contact
  may bounce. Start with soft objects.
- **Faint feel.** The operator already carries the leader's weight, so small pushes may go
  unnoticed. Gains up to 0.2–0.3 are fine; the caps still apply.
- **Old firmware.** Servos below firmware 38 have no bus watchdog. If the reader process is
  killed outright, they keep the last current (at most the cap) until power is cut. Check the
  firmware in Wizard.

## Not done

- **Gravity compensation of the leader.** FACTR's leader carries its own weight; this one is
  held by the operator, as before.
- **Calibrated torque.** Current to torque is the datasheet ratio, not measured on this leader.
- **Robot-arm safety.** Feedback changes what the operator feels, not how the robot moves.
