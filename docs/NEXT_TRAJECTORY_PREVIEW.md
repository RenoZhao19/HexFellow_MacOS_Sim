# NEXT collection trajectory preview

## Load a downloaded collection such as next_varied_v4

Pass its root directory directly. The exporter reads `collection.json` and
combines the declared `train/manifest.json` and `validation/manifest.json` into
one page, preserving split labels. All paths are resolved relative to those
manifests, so a dataset copied from another computer works without editing it.
Frozen spec hashes and the agreement between `specs/*.json` and each episode's
metadata are checked before export. The input directory is never written.

```bash
.venv/bin/python scripts/preview_next_trajectories.py \
  --data /Users/gong208/Downloads/next_varied_v4 --list

.venv/bin/python scripts/preview_next_trajectories.py \
  --data /Users/gong208/Downloads/next_varied_v4 \
  --planned --all --fps 10 --output runs/next_varied_v4_preview
open runs/next_varied_v4_preview/index.html
```

The supplied collection has eight train and two validation episodes, each 60 s.
`--planned` displays the stored plan parameters through the current direct joint
planner. Without it, the page replays the stored simulation, which used Pink IK
for this particular dataset. The webpage plays the generated local videos;
it does not scan Downloads or execute trajectory files in the browser.

## Record through the local preview page

This is the Trajectory page of the [control panel](CONTROL_PANEL.md), which can
also find and confirm the endpoints. To launch it with everything given:
serve the directory of an existing full `--planned` gallery. Supply the locally
reviewed POSITION mapping and all three device endpoints. The gallery is served
on `127.0.0.1` and retains the same episode selector and videos.

```bash
.venv/bin/python scripts/preview_next_trajectories.py --serve --port 8765 \
  --output runs/next_direct_plan_preview_20261206/next_varied_v4 \
  --recordings runs/next_varied_v4_hardware \
  --mapping /path/to/local/position_mapping_review.json \
  --left-url "$HEX_LEFT_URL" --right-url "$HEX_RIGHT_URL" --theta-url "$HEX_THETA_URL"
```

Select an episode and use **Check start pose** for a read-only comparison. The
page displays the maximum arm error and the actual and target lift heights.
**Align to start** requires on-site confirmation. It screens the lift and arm
approach, aligns the lift, then moves both arms on a common time axis.
The approach recording is excluded from NEXT training. For recording admission,
the measured arm pose must be within 0.045 rad (about 2.58°) of the first target
and the lift must be within 3 mm of its target.

**Start recording** rechecks the measured start and blends from that pose to the first
target at no more than 5°/s per joint. This setup and the episode share one arm
control session. The setup frames are outside the NEXT recording. The selected
episode then runs in native SDK POSITION with a nominal 100 Hz cadence,
independently of preview video speed. Execution uses an elastic clock: small
delays extend the recording instead of skipping points, sending catch-up bursts,
or aborting because of accumulated lag against the plan. All references must
receive per-arm SDK send receipts, and recording includes fresh feedback after
the final send before braking. SDK send receipts are host transport evidence,
not hardware execution acknowledgements. Completion does not assert exact
settling at the final target.

Opening an arm's SDK session sometimes brings no data, most often right after another
session to the same arm has closed. The page then showed `timed out waiting for an
Archer X7 H1` and nothing had moved. The connection is now opened up to three times
per arm, 5 s each with 1 s between, before that error is shown. Only opening the session
is repeated: it happens before the start check, before the SDK validator is installed
and before any command. The terminal prints each further attempt, the error names the
arm, and `result.json` records `connection_attempts` per arm.

The 100 ms send-receipt deadline starts at each arm's actual SDK submission;
feedback reads and validation do not consume that transport deadline. A command
is valid for 150 ms from its generation and from the receipt of the feedback it
was computed on, and a tick refuses feedback older than 112 ms. These host
leases were 45, 40, 30 and 20 ms; stalls of 20-45 ms measured on the collection
computer aborted recordings although the arm only holds its last target while
the host is late and every frame and send time is still recorded. A longer
stall still brakes. Motor health, tracking error, position/speed limits,
session ownership and emergency-stop protections remain enforced.

A plan may reach 0.70 rad/s (0.45 before 2026-12-07). A run brakes at a measured
0.6 rad/s, or 1.2 times its own planned peak if higher. These are host limits. The
0.05 rad tracking-error limit is unchanged, and it is what bounds J1 and J2: in the
recorded replays the error is torque/kp plus 0.043 s times the speed on J1-J4.

Both limits can be raised for one panel session, for the graded tracking test in
`runs/tracking_test_20261209/`:

```bash
bash scripts/panel.sh --output runs/tracking_test_20261209_preview \
  --recordings runs/tracking_test_20261209_hardware \
  --replay-plan-speed 1.0 --replay-tracking-limit 0.085 0.085 0.070 0.070 0.050 0.050 0.050
```

`--replay-plan-speed` goes up to 1.0 rad/s, where a 100 Hz plan still stays below the
SDK validator's 0.015 rad step on J1-J4. `--replay-tracking-limit` sets the limit of
each joint J1-J7, the same on both arms, up to 0.090 rad on J1/J2 and 0.075 on J3/J4.
The wrist stays at 0.050: it needs about 0.021 rad at 1 rad/s. A raised tracking limit
also raises the torque a blocked joint reaches before the host brakes, by Kp times the
increase (312 Nm/rad on J1/J2, 249 on J3/J4): 0.085 rad is about 27 Nm on J1/J2 against
16 Nm at 0.050. The terminal prints the limits in force at launch, and every run records
them in `result.json` and the raw log's metadata. The start-pose check, alignment and
recording use the same limits; the pilot refuses raised ones. Without the options nothing
changes.

An expired command cannot be reauthorized by a late control tick. Raw command
events distinguish nominal plan time from actual generation/submission times.
The page reports planned and actual recording durations.

A recording stopped by a host timing fault keeps the frames before the fault.
Host timing faults are the leases the computer itself missed: command expiry,
stale feedback and a missing SDK send receipt. The arms are braked as for any
other fault, and the page then offers **Confirm no contact and export** for the part before the
stop, with the fault shown. The export ends at each arm's last SDK send receipt,
because the wire gate can brake before the control loop logs the fault; no kept
row reads a later frame. Faults from a check of the robot (tracking error, motor
health, limits, session ownership, emergency stop), an operator stop, a
recording failure and an unconfirmed brake or release are never exportable. A
new start check is required before the next recording.

Recording is separate from control. The arms report at 250 Hz, and each frame
carries position, velocity and effort from one robot sample together with the
robot's monotonic timestamp. During the episode every accepted frame is queued
on the SDK receive thread and written by a recorder thread. Control ticks still
read the latest frame for their safety checks, but neither their timing nor the
elastic clock decides which frames are kept. A full frame buffer or a writer
failure stops the run. Frames from the setup blend remain outside the recording.

Export places each arm's frames on the host clock by adding the smallest
observed receive delay to the robot timestamps, then interpolates position,
velocity and effort linearly to a uniform 100 Hz grid. Frame spacing therefore
comes from the robot, not from host receive jitter. Two neighbouring frames more
than 25 ms apart are a gap: those grid rows are invalid and split the exported
training segments, as do frames without effort. The reference of each row is
the latest per-arm SDK send receipt at that sample time, so its timing keeps the
unknown transport and firmware delay. The result is not compressed back to the
planned duration. Interpolation uses the following frame, up to one frame
interval later; a live estimator that holds the latest frame differs by that
much. Recordings made before this change logged one frame per control tick.
Their device timestamps are used the same way when they increase strictly.
`quality.json` states the time basis and the frame count and intervals per arm.
**Stop** cancels execution and requests a safe stop. Raw logs preserve planned
targets, decoded wire references, measured joint position, velocity, SDK effort,
and timing. POSITION sends joint position only. The SDK's separate POS_VEL_ACC
mode specifies velocity and acceleration limits for a trapezoidal profile.
After observing the run, **Confirm no contact and export** writes the aligned NEXT NPZ files
and split manifest. Conditional data admission requires successful recording
and valid synchronized feedback with effort. Preserve the train and validation
split declared by the selected episode's source manifest.

To generate a revised wrist orientation, add `--flip-j5` to a `--planned`
gallery export. Each arm receives one constant half-turn on J5 for the entire
episode. J6 and J7 retain their joint-local references and follow the J5 link
in space. The gallery saves a separate `position_plan` NPZ per episode with
the revised references. The live page verifies those samples against the planner
before using the corresponding approach and recording targets.
Add `--preserve-tool-axes` with `--flip-j5` to mirror the J6 and J7 reference
angles. The resulting forward tool direction and undirected jaw opening axis
follow the original plan, and the two jaw sides are exchanged by the tool roll.

Do not use `--flip-j5` here for single-joint sweeps: a J5 sweep shifted by a half-turn
leaves its joint limits. Generate them with `collect_next_joint_sweeps.py --flip-j5`,
which plans about the flipped posture, and preview with `--planned` alone. `--spec`
sets a range and speed per sweep, for bounds that the simulator does not know (SDK
joint limits, tracking error on the robot).

For motions of several joints at once, `scripts/collect_next_plans.py --plans <plans.json>
--output <new folder>` simulates point-to-point plans given as a file and writes a
collection with the same plan format. Preview it with `--planned` alone. Its plans must
end at their starting posture, so consecutive episodes need no alignment in between.

## Current direct-joint plans

Use `--planned` for the modified direct joint collection path. This calls the
**current merged checkout's** `ExcitationTrajectory.joint_sample()` for varied
episodes and `collect_next_joint_sweeps.sample()` for sweeps. Frozen parameters
come from the existing episode metadata/plan JSON; old measured `q` and applied
`q_cmd` are not the planned motion. The timeline starts at plan time zero.
Both panels display the same planned poses from two different camera angles.
No IK/QP, MIT controller, physics integration or hardware is run.

```bash
.venv/bin/python scripts/preview_next_trajectories.py \
  --data ../HexFellow_MacOS_Sim/runs/planned_combined_20261206/train \
  --planned --all --fps 10 --output runs/next_direct_plan_preview
open runs/next_direct_plan_preview/index.html
```

Use `--episodes 0 8 9 22 23` instead of `--all` for a smaller selection. The
preview manifest includes the planner source hash and exact frozen parameters.
It uses the saved model for geometry and the initial non-arm posture. This
shows the current planner applied to those parameters, not a newly randomized
plan or a completed direct-mode dynamics run. Transitions between episodes and
hardware execution admission are not established by a kinematic preview.

## Recorded simulation replay

`scripts/preview_next_trajectories.py` exports a browser gallery of saved collection
episodes. The left panel shows the applied `q_cmd`; the right shows recorded
simulated `q`, on the same recorded time axis. The browser provides pause, seek,
speed selection and an episode selector. MP4 files also play independently.

Rendering the gallery opens no devices or control sessions. It loads each saved
`plant.mjb`, assigns poses for **offline
rendering only**, and calls `mj_forward`. It does not modify the shared runtime.

From this merged repository, with the existing training checkout next to it:

```bash
.venv/bin/python scripts/preview_next_trajectories.py \
  --data ../HexFellow_MacOS_Sim/runs/planned_combined_20261206/train --list

# Multi-joint motion, left joint 0 slow/fast, right joint 0 slow/fast.
.venv/bin/python scripts/preview_next_trajectories.py \
  --data ../HexFellow_MacOS_Sim/runs/planned_combined_20261206/train \
  --episodes 0 8 9 22 23 --output runs/next_trajectory_preview

open runs/next_trajectory_preview/index.html  # macOS
```

Use `--all` instead of `--episodes ...` to render all 36 training episodes
(about 26 minutes of video). Choose a new output directory each time. Change
`--data` to the validation or test manifest to inspect those collections. Any
compatible manifest may be supplied; no sibling checkout is imported or needed
when the recordings and saved models are available elsewhere.

For an interrupted export, repeat the exact command with `--resume`. Completed
clips are retained after checking their data hashes and playback settings; the
unfinished clip is regenerated. The page updates as clips finish; the manifest's
`completed` field becomes true only when the whole selection has finished.

Optional `--azimuth 45` provides another view; `--fps 10` reduces export cost.
`--duration 5` exports only the first five seconds of each selected episode for
a rendering smoke check. Exported clips default to recorded 1x time regardless
of render speed. `preview_manifest.json` records paths, data hashes, selected
episodes, frame rate and any duration truncation.

The renderer needs MuJoCo, NumPy, Pillow and imageio-ffmpeg in the environment.
On macOS it uses the CGL desktop graphics context; a sandbox without graphics
access may report `invalid CoreGraphics connection`. Run from a normal desktop
terminal. Rendering uses the saved MuJoCo binary model; use a compatible MuJoCo
version with the one that created it.

## Interpretation

- `q_cmd` is the applied joint reference after the collection controller/IK,
  not the upstream Cartesian target or an unexecuted new planner proposal.
- Each episode is independent. Switching clips resets pose; it does not display
  a planned transition between episodes.
- Multi-joint episodes use their saved full-state trace for non-arm joints.
  Single-joint sweeps without that trace use their saved initial non-arm posture.
  Those runs fixed the base/lift; non-arm motion is not reconstructed as measured.
- Offline videos show nominal geometry and motion. Hardware recording requires
  the separately configured local recording service and live preflight.
- Contact truth, force-estimation accuracy and actual hardware feedback are not
  inferred from the pictures.
