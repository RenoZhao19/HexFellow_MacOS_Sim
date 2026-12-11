# See the bottle, reach for it, close the jaws

`scripts/next_grasp.py` joins three parts into one run:

1. The head ZED 2i finds the bottle (YOLO) and gives its grasp point in the robot base frame.
2. The right arm reaches for that point from home with the compliant reach of
   [NEXT_HARDWARE_DEMOS.md](NEXT_HARDWARE_DEMOS.md): pushed, it yields; released, it
   returns to the planned path and goes on.
3. When the reach has arrived, the UMI gripper closes until both fingertips press on
   the bottle.
4. The hand lifts the bottle 10 cm straight up, sets it down where it stood, the jaws
   open and the session ends.

There is no obstacle avoidance. The control panel's Grasp page
([CONTROL_PANEL.md](CONTROL_PANEL.md)) shows the camera live and starts the same run
with one button.

| File | What it does |
| --- | --- |
| `src/hexfellow_deploy/next/target_camera.py` | ZED capture, rectification and depth, camera pose, finding the object |
| `src/hexfellow_deploy/next/umi_gripper.py` | The gripper's serial protocol: open, grasp, release |
| `scripts/next_grasp.py` | `camera`, `gripper` and `run` commands |
| `scripts/next_grasp_yolo.py` | The detector, run in its own environment |
| `scripts/next_grasp_camera.py` | The live camera and detector for the panel's Grasp page |
| `scripts/panel/grasp.html`, `Grasp` in `scripts/next_panel.py` | That page |
| `tests/test_next_grasp.py` | All of it without a camera, a gripper or a robot |

## Setting

- Both arms hang at home; the lift is at the height given as `--lift-position` (0.3 m).
  The camera and the arms ride on the lift together, so a wrong height shifts the
  printed z but not where the hand goes.
- The bottle stands upright on a table in front of the right arm. With the table top
  0.545 m high at lift 0.3 (the table of 2026-12-11) the arm reaches grasp points
  within about x 0.38 to 0.54 m, y -0.35 to -0.05 m, z 0.62 to 0.76 m (base frame: x
  forward, y to the robot's left, z up). `run` plans the reach before anything moves
  and stops if the point is outside.
- **The table edge must be at x 0.33 m or further, the table top no higher than
  0.55 m at lift 0.3.** On the way up from home the gripper stays behind x 0.26 m
  until it is 6 cm above that height; `camera` prints the table's height and edge.
- YOLO picks the bottle among other things; of several bottles the most confident
  box with usable depth is taken.

## The three parts

**Camera.** On macOS the ZED is a plain USB camera sending both raw eyes side by side
(2560 x 720). Its factory file rectifies them, block matching gives depth, and the
camera pose on the lift carriage (`calibration/config/camera/camera_parameters_20261008.json`,
`cameras.head`) gives base-frame points. That pose is a provisional fit: held-out
error 15 px, 1 to 2 cm at 0.7 m.

Reading the camera follows the grasp application on the main branch
(`apps/grasp_object/hexfellow_demo/uvc_camera.py`, `head_mount.py`), in its own short
code:

- the lens model is the factory file's `LEFT_DISTO`/`RIGHT_DISTO` sections, with the
  rational terms k4 to k6 (the five numbers in the `CAM_HD` sections alone leave the
  picture bent and the depth wrong);
- a depth counts only where the left-to-right and right-to-left matches agree within
  a pixel and both patches have texture; plain wood and plain plastic give none;
- base from camera is the lift carriage's pose times the calibrated matrix.

YOLO11n looks for `--label` (default `bottle`) in the rectified left image, three times
at full resolution: the whole image, and two windows on its lower half, where the
table in front of the robot is. Shrunk to the model's usual 640 pixels the bottle is
35 pixels wide and was missed in three frames of six (confidence under 25%); in the
three views the best box has 53 to 73% in all six. Inside its
box, what stands more than 2 cm above the table is the bottle's side facing the
camera; its width across the line of sight gives the radius, the axis is one radius
behind the middle of that side, and the grasp point is on the axis half way between
the table and the bottle's top. (Main takes the depth that agrees with the median in
the middle of the box; this camera looks 60 degrees down on a bottle 0.4 m ahead, so
that middle holds cap, wall and table at once.) `--click` gives the box by two clicks
instead. `--offset DX DY DZ` is added to the camera's point; its default, 0 -0.03 0, is
the 3 cm to the robot's right by which the first run's hand missed the bottle.

YOLO needs its own Torch build, so it has its own environment and the robot's stays
as the torque estimator needs it. `next_grasp.py` runs `next_grasp_yolo.py` there on
the image and reads the boxes back; this takes 5 to 15 s. Installed on this Mac on
2026-12-11 (1 GB, machine-local, not in git):

```bash
uv venv --python .venv/bin/python configs/local/vision-venv
uv pip install --python configs/local/vision-venv/bin/python ultralytics==8.4.233
curl -L -o configs/local/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
```

**Reach.** `run` passes `next_hardware_demo.py` a reach to the grasp point with

- `--reach-via`: a posture with the hand in front of the chest, the fingers pointing
  forward and 20 degrees down and the jaws opening sideways, pinch point at
  (0.25, -0.12, 0.44 + lift) m, reached joint by joint;
- `--reach-approach -0.094 0 0.034`: the last 10 cm go straight along the fingers;
- `--reach-tool-offset -0.0557 0 -0.0032`: the UMI pinch point from the model TCP;
- `--reach-lift 0.10` (`--pick-up`): 4.5 s after the arrival, in which the jaws close,
  the tool point goes straight up 10 cm and back down. The compliance is off for this
  part: the weight of the bottle is not a push;
- `--reach-speed 0.07 --reference-speed 0.36`, a little above the session's own 0.05 m/s
  and 0.30 rad/s: 25 s from home to the bottle in place of 30 s, 11 s for the lift;
- `--joint-deadband 6 6 1.5 3.5 0.3 0.5 0.3` and `--rezero-after-arming`, as in the
  runs of 2026-12-11.

**Firm and soft.** Those runs felt stiff to push: the session's own springs (30, 30,
20, 20 Nm/rad on joints 1 to 4) and a deadband of 6 Nm on joints 1 and 2, widened for
an older model's error along the path. `run --soft`, and Soft on the panel's page,
give `--joint-stiffness 12 12 10 10 3 3 3 --joint-deadband 3.5 3.5 2.2 2.5 0.3 0.5 0.3`.
With the panel's model the untouched estimate along this reach stayed below 2.7, 2.5,
1.6 and 1.9 Nm on joints 1 to 4 (`runs/next_grasp_20261211_075052`, one run), 0.6 to
1 Nm under that deadband. Not tried on the robot. In the simulated session (default
deadband, a torque held 4 s on the way) 5.5 Nm on joint 1 moved it 0.15 rad in place of
0.08 rad, 11 Nm 0.35 rad (the travel limit) in place of 0.25 rad, the offset had closed
0.9 to 1.3 s after the release in place of 0.6 to 1.0 s, and the reach arrived.
The 5 Nm/rad springs of [NEXT_HARDWARE_DEMOS.md](NEXT_HARDWARE_DEMOS.md) need
`--reach-bias`, which takes one fixed target; a camera's target differs every time.

**How the path is planned.** There is no search and no collision check; the path is
three pieces, made in about 5 ms when the session is armed
(`hexfellow_deploy/next/reach.py`):

1. Home to the via posture: every joint goes straight from its home angle to its via
   angle, all in the same time, starting and ending at rest. No kinematics at all;
   the posture itself was found once, offline, by inverse kinematics.
2. Via posture to 10 cm before the bottle, then to the bottle: the pinch point moves
   on a straight line in 5 mm steps. Each step is solved by a few damped least-squares
   iterations of differential inverse kinematics: the arm's Jacobian says which joint
   changes move the pinch point by the step while the hand keeps its orientation. The steps are
   then timed (quintic, at rest at both ends of each line) under the hand and joint
   speed limits.
3. The lift: the same lines, 10 cm up and back.

A target is refused when a step finds no solution or a joint would leave its range.

Every option `run` does not know goes to `next_hardware_demo.py` unchanged; the
robot's addresses, mapping and checkpoint come from `configs/local/panel.json` when
not given.

**Gripper.** The jaws open to 33 degrees (10 cm between the pads) before the session
starts and the load cells are zeroed there. One second after the reach reports its
arrival they close at 13 deg/s and stop where the mean fingertip force reaches 5 N
(`--grip-force`; 2.5 N held the bottle loosely). When the lift has set the bottle down
they open and the session is ended. With `--pick-up 0` they stay closed until the
session has ended and Enter is pressed. The board has no watchdog: with torque
on the servos hold until released; `next_grasp.py gripper release` switches it off.

## Commands

Once, the camera's factory calibration:

```bash
curl -o configs/local/SN32701991.conf 'https://calib.stereolabs.com/?SN=32701991'
```

The camera alone. It prints the grasp point and saves `runs/next_grasp_<time>_camera.png`
(the red cross must sit on the bottle) and `_raw.png`:

```bash
.venv/bin/python scripts/next_grasp.py camera
```

The gripper alone: opens, waits for Enter, closes on what is between the pads, waits
for Enter, opens:

```bash
.venv/bin/python scripts/next_grasp.py gripper grasp
```

The whole run, arms at home:

```bash
.venv/bin/python scripts/next_grasp.py run --hardware --execute --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready --confirm-fixed-support --confirm-estimator-checked
```

Enter after Ready starts the reach; the session ends by itself when the bottle is set
down (Q ends it before). `--target X Y Z` skips the camera, `--no-gripper` the gripper.

Or in the panel (`bash scripts/panel.sh`, from Terminal.app): the Grasp page, Execute.

## Measured

2026-12-11: the gripper driver read the connected 003R (servos 12.3 V, 26 degrees
open, 630 load-cell records a second). YOLO found the bus (94%) in its own sample
picture, and in a synthetic stereo frame of that picture the camera command placed
the grasp point on it. With the hardware connected, the
gripper opened to 33.0 degrees, closed on nothing to its 2 degree floor in 2.4 s at
0.00 N, opened again and released.

The first real frame (`runs/next_grasp_check_01_raw.png`, read again with `--image`):
YOLO finds the bottle (45%); it is 191 mm tall and 62 mm wide, on a table 0.545 m high
whose edge is at x 0.354 m; grasp point x 0.452, y -0.106, z 0.640 m. The letter sheet
under it measures 0.217 m across on that table plane (0.216 m in fact). The reach to
that point plans in 37 s from home, with the gripper at least 8 cm over the table.
The first reading of this frame, with the five-term lens model, no agreement check
and a searched box that began at x 0.45 m, put the bottle at x 0.43, y -0.09, z 0.67 m
and refused it as outside that box.

The first whole run (`runs/next_grasp_20261211_074532`, target x 0.451, y -0.109,
z 0.638 m): the reach arrived and the jaws closed on the bottle, 3 cm to
its left and loosely. The session ended 70 s later on `Estimator history interrupted
during active feedback`. Since then the camera's point is shifted 3 cm to the right
and the grip force is 5 N; the next run grasped the bottle well with both.

Not yet run on the robot: the lift after the grasp, the higher speeds, and the
panel's Grasp page with the live camera (it was looked at with saved frames).

The camera needs macOS's permission, which the Claude app's shell cannot get: run
the camera and whole-run commands in Terminal.app (the first run asks; allow it and
run again).
