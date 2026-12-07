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

Serve the directory of an existing full `--planned` gallery. Supply the locally
reviewed POSITION mapping and all three device endpoints. The gallery is served
on `127.0.0.1` and retains the same episode selector and videos.

```bash
.venv/bin/python scripts/preview_next_trajectories.py --serve --port 8765 \
  --output runs/next_direct_plan_preview_20261206/next_varied_v4 \
  --recordings runs/next_varied_v4_hardware \
  --mapping /path/to/local/position_mapping_review.json \
  --left-url "$HEX_LEFT_URL" --right-url "$HEX_RIGHT_URL" --theta-url "$HEX_THETA_URL"
```

Select an episode and use **检查实机起点** for a read-only comparison. The
page displays the maximum arm error and the actual and target lift heights.
**对齐规划起点** requires on-site confirmation. It screens the lift and arm
approach, aligns the lift, then moves both arms on a common time axis.
The approach recording is excluded from NEXT training. For recording admission,
the measured arm pose must be within 0.045 rad (about 2.58°) of the first target
and the lift must be within 3 mm of its target.

**开始录制** rechecks the measured start and blends from that pose to the first
target at no more than 5°/s per joint. This setup and the episode share one arm
control session. The setup frames are outside the NEXT recording. The selected
episode then runs in native SDK POSITION at 100 Hz on its original trajectory
time axis, independently of preview video speed.
**停止** cancels execution and requests a safe stop. Raw logs preserve planned
targets, decoded wire references, measured joint position, velocity, SDK effort,
and timing. POSITION sends joint position only. The SDK's separate POS_VEL_ACC
mode specifies velocity and acceleration limits for a trapezoidal profile.
After observing the run, **确认无接触并导出** writes the aligned NEXT NPZ files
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
