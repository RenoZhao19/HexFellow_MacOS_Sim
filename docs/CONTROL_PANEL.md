# Control panel

One local web page for connecting to the robot, recording planned trajectories,
teleoperating the arms with the leader, running the NEXT compliance demo and grasping
a bottle the head camera sees. It
replaces typing endpoint URLs before launch.

```bash
bash scripts/panel.sh
open http://127.0.0.1:8765/
```

## Setup

On a new machine, set up the simulator environment first ([MACOS.md](MACOS.md): Apple
Command Line Tools, `uv`, a native Apple Silicon terminal), then add the panel's
dependencies to the same `.venv`, which `panel.sh` runs:

```bash
bash scripts/setup_sim.sh
uv pip install --python .venv/bin/python --no-build-isolation -e '.[sim,dev,panel]'
```

The `panel` extra is `hardware` (`hex-device`, all pages that open the robot), `leader`
(`dynamixel-sdk`, `pyserial`, Teleop) and `torch==2.14.1` (Compliance). Two more things
come from the machine, not from Python:

- **Scan** runs macOS's `dns-sd`. Elsewhere, enter the addresses by hand or save
  `arm_host` and `lift_host`.
- Teleop needs the leader on USB and its calibration
  ([leader_tools/README.md](../leader_tools/README.md)).

These inputs are not in git (`configs/local/`, `runs/` and the preview folders are
ignored):

| Input | Used by |
| --- | --- |
| `configs/local/panel.json` (optional, below) | all pages |
| The position mapping, `configs/local/position_mapping_review.json` by default | Trajectory, Teleop |
| A completed trajectory preview ([NEXT_TRAJECTORY_PREVIEW.md](NEXT_TRAJECTORY_PREVIEW.md)) | Trajectory only; without one the panel starts with the other pages |
| A NEXT model, `checkpoints/<name>/best.pt` | Compliance, Teleop force feedback |

For the EECS 206A robot all but the preview are kept in
[deployments/eecs206a](../deployments/eecs206a/README.md), which says how to copy them
into place. For another robot, make them on it.

The network interface, the controller addresses and the controller names need no
file: on the Connection page, pick the interface (the list comes from `ifconfig`),
**Scan**, **Check** and **Confirm**. Confirm saves all three to `panel.json`, and the
saved names tell the controllers apart on the next scan.

`panel.sh` reads `configs/local/panel.json` (not tracked). Every field is optional;
command-line options of `preview_next_trajectories.py --serve` override it. Without an
`output` that holds a completed preview the panel still starts, given a `mapping`: the
Trajectory page then only offers a folder to choose, and recordings of Return to zero go
to `recordings`, by default `runs/hardware_recordings`.

```json
{
  "output": "path/to/planned_gallery",
  "recordings": "runs/hardware_recordings",
  "mapping": "configs/local/position_mapping_review.json",
  "interface": "en7",
  "arm_host": "hexfellow-<arm controller id>",
  "lift_host": "hexfellow-<lift controller id>"
}
```

The panel adds the confirmed `endpoints`, the `leader_port` and the `checkpoint` last
used on the Compliance page to this file, and replaces `output` and `recordings` when
another trajectory folder is chosen on the Trajectory page. The
confirmation itself is not saved: each launch checks and confirms again. Passing all
three of `--left-url`, `--right-url` and `--theta-url` skips that step, as before.

## Connection

1. **Scan** browses `_hexfellow._tcp` on the selected interface, resolves each
   controller and fills in the addresses. The arm, base and lift controllers all
   listen on both arm ports, so they are told apart by the saved `arm_host` and
   `lift_host`, or by a read-only identification when either is not saved.
2. **Check** pings each endpoint, opens its port and identifies the device through
   a read-only SDK connection. Right is 8439 and left is 9439 unless changed.
3. **Confirm** unlocks the other pages. Without the lift, only the zero check and
   teleoperation are available.

**Release left/right arm** releases one arm for the mechanical zero check. It uses the gated
zero-torque session in `manual_release.py` rather than the vendor's
`arm_release.py`: no download, no gripper command, no calibration, and refusal when
the arm is owned, moving, uncalibrated or stopped. Support the arm until the page
says it is locked again. It is also the way back for an arm that stopped past a joint limit
(a fast teleop motion into a limit can end there): Teleop and Trajectory refuse to start
within 0.07 rad of a limit and nothing else lets the arm be moved, so Release starts there
too, records `outside_limits`, and the page lists how far each joint still is from clear.
Carry those joints back before locking, then run **Check**. If that arm also reads
*Communication timeout* or *Not calibrated*, clear the timeout or calibrate it first: both
accept an arm past a limit for the same reason, and Release refuses a stopped or
uncalibrated arm. If the page says the brake is not confirmed, do not let go; use the E-stop.

**Calibrate left/right arm** is for an arm that reads *Not calibrated*. The vendor SDK
sends `calibrate` by itself whenever it holds such an arm, which is how running the
vendor's `arm_release.py` used to clear this. Every session here blocks that, except this
one, which the operator starts for one arm (`arm_calibration.py`). It takes control,
lets the SDK's `calibrate` through for at most 5 s, sends no motor target but BRAKE, and
releases the arm. An arm that is already calibrated is refused before control is taken.
The vendor does not document whether the command moves the arm or changes its zero, so
support the arm. The session stops if any joint reading changes by more than 0.02 rad;
check the mechanical zero then. It has run only against a simulated controller so far.

**Clear left/right arm timeout** is for an arm whose check reads *Communication timeout*:
the controller stops an arm by itself when commands stop arriving (parking stop category
5). The vendor SDK clears that and takes control again; every session here blocks both.
This one (`arm_clear_stop.py`), started by the operator for one arm, sends a single
`clear_parking_stop` without taking control, and no motor target. It refuses any other
stop, the E-stop included, and an arm that is owned, moving or faulty, and it reports
whether the stop cleared and how far the arm moved. Nothing resumes: run **Check** again
and start over. It has run only against a simulated controller so far.

## Trajectory

The recording page described in [NEXT_TRAJECTORY_PREVIEW.md](NEXT_TRAJECTORY_PREVIEW.md).
Its title is the trajectory directory, which is read again on every load.

**Trajectory folder** lists every completed preview in the repository, in `runs/` and
beside the folder the panel was launched with, if any. Choosing one shows its trajectories and
records from it; the next launch opens the same folder. It cannot be changed while
anything runs or while a recording waits for review, and a start-pose check made in
one folder does not carry over to another. The page shows where recordings go:

- the folder given at launch keeps the launch's `recordings` directory;
- any other folder records beside itself, to `<name>_hardware` for a folder called
  `<name>_preview`.

A `position_pose_hold.txt` in a recordings directory used earlier in the same launch
keeps blocking motion after the switch.

## Teleop

- **Return to zero** moves both arms to the chosen pose at no more than 5°/s per joint. The
  path is a straight blend in joint space. It is screened for collisions at the measured
  lift height in the simulation model saved with the trajectory folder, or, without one,
  the same model built from the robot assets of this checkout, and checked against the SDK
  limits before anything moves; a path with contact is refused, not replanned.
  Two poses: the leader's reference pose (arms hanging), and the mechanical zero
  (all SDK angles 0, which on this robot stretches both arms out to the sides).
- **Start teleop** runs the session in
  [LEADER_HARDWARE_TELEOP.md](LEADER_HARDWARE_TELEOP.md). Unlike the terminal, it is
  armed at once: following starts when the leader matches the robot. J6 and J7 have
  start windows of their own; inside them the joint closes the remaining offset as
  soon as following starts.
- **Hold** (Space), **Resume**, **Stop teleop** (decelerate, brake, release) and
  **Brake now** (Esc) are the terminal's Space, Enter, Q and Esc. A session runs until
  it is stopped.
- **Start recording** and **Stop recording** bound a NEXT take while teleop keeps running;
  starting or stopping teleop is separate. The page shows the command and feedback rates
  of the take. Recording needs both arms. Stop teleop keeps a take still being recorded,
  Brake now and faults do not.
- **Confirm no contact and export** turns a take into training data, as train or
  validation, while teleop is stopped. A take that is not exported is never trained on.
  See [Recording takes](LEADER_HARDWARE_TELEOP.md#recording-takes).
- **Delete** takes a take out of the list and out of the training data, exported or
  not, while teleop is stopped. Its folder moves to `runs/next_teleop_removed/`, where
  training does not look; nothing is erased until that folder is deleted by hand.
- **Force feedback** (both arms, a model from the Compliance page's list, a gain) pushes
  the leader with the outside torque the model estimates on the robot
  ([LEADER_FORCE_FEEDBACK.md](LEADER_FORCE_FEEDBACK.md)). Following waits until the model
  is ready, about 3 s with both arms still. While teleop runs, the switch and the gain
  act at once, and a Force feedback card shows, per joint, the estimated outside torque
  on the robot (the shaded zone is the deadband) and the torque sent to the leader (a
  full bar is its cap).

Each joint shows measured speed and acceleration. A full bar is the limit set for the
session, the notch is the commanded value. From 80% the joint is marked near its
limit, from 100% at it. The limits bound the command: reaching them means the leader
is moving faster than the robot may. Only measured speed has a limit that brakes
(0.6 rad/s, or 1.2 times a speed limit above 0.5), marked from 90%. The arm does not
report acceleration; it is the derivative of measured speed after a 50 ms low-pass,
so it is delayed and includes sensor noise.

## Compliance

The joint-space admittance demo of [NEXT_HARDWARE_DEMOS.md](NEXT_HARDWARE_DEMOS.md), run
by `scripts/panel_compliance.py`, which is `next_hardware_demo.py` with the panel in
place of the keyboard. It needs both arms confirmed on the Connection page; not the
lift and not the leader.

- **Model** lists the models in `checkpoints/`, one folder each
  (`checkpoints/<name>/best.pt`, not tracked), with their inputs (`qv`: q, qdot; `qv_dir`:
  plus each joint's last motion direction; `qv_dir_gravity`: the same, predicting torque
  minus model gravity) and what they were trained on (`script`, `teleop`,
  `script+teleop`). The Teleop page's force feedback has the same list. A model is chosen
  before a session starts and loaded by that session; there is no switching inside one,
  because a new model needs its window, its direction state and the bias at rest again.
  A folder whose name starts with `_` holds a model the hardware estimator does not run
  (a tracking-error or shared-arm model) and is not listed. After training into
  `checkpoints/`, `.venv/bin/python scripts/next_checkpoints.py --mark` loads every model
  as a session does and sets those names. The model's contract is checked again before
  any endpoint opens.
- **Start monitor** observes only: no arm is taken and nothing is sent, so it asks for
  no confirmation. The page shows, per joint, the torque the model estimates from
  outside. Use it first, with the arms still and then moved by hand through the
  controller's own hold, to see that the estimate stays inside the deadband.
- **Start compliance** takes both arms and holds them in POSITION (asks for
  confirmation: zero checked, area clear, fixed support, E-stop, estimator checked in
  Monitor). Nothing yields yet. Keep the arms still and untouched until the page says
  *Ready*.
- **Start yielding** is the terminal's Enter: the selected arm, or both, then follows
  each joint's virtual spring. With *Retake the bias* ticked, keep the arms untouched
  for one more second.
- **Hold** (Space), **Resume**, **Stop** (decelerate, brake, release) and **Brake now**
  (Esc) are the terminal's Space, Enter, Q and Esc. The session also ends at its time
  limit (10 to 600 s).
- The settings are the script's options and limits. They are kept in the browser. The
  page starts from the values of the sessions on the robot of 2026-12-09 (deadband
  3 3 2 2 0.3 0.3 0.3 Nm, 5 5 5 5 1.5 1.5 1.5 Nm per rad/s), not from the script's
  wider defaults; **Restore defaults** returns to them.
- Each joint shows the estimate against its deadband (white notch), the reference's
  travel from the goal, and the measured speed against the 0.6 rad/s at which the
  arms brake. *Yielding* marks a joint beyond its deadband, *pushed ahead of the
  command* one a hand moves faster than the command follows.
- **Open the torque display** is the script's read-only dashboard, on a port of its own
  while the session runs.

Each session is saved in `runs/next_compliance/panel_<time>_<mode>` with the same files
as a terminal session. Started from the panel it has run only against recorded
feedback, not on the robot.

## Grasp

The head camera's picture with the detector's boxes, and one button: see
[NEXT_GRASP.md](NEXT_GRASP.md) for what it runs and what it needs (the ZED's factory
file, the detector's environment, the UMI gripper on USB).

- While the page is open, `scripts/next_grasp_camera.py` runs in the detector's
  environment: the picture is refreshed seven times a second, and about twice a second
  the bottle is looked for and its grasp point shown (red cross; the numbers include
  the constant correction of `next_grasp.py`). It holds no arm, so the other pages stay
  free. It stops 5 s after the page is closed. The first start asks macOS for the
  camera, for the terminal `panel.sh` runs in.
- **Execute** is enabled when the connection is confirmed, a grasp point less than 3 s
  old is shown and a model has been chosen on the Compliance page. It plans the reach
  first and refuses a point the arm cannot reach; then it runs
  `next_grasp.py run --panel`: the gripper opens, the model loads, and as soon as the
  estimator is ready the right arm goes from home to the bottle, yielding to a push on
  the way; the jaws close, the hand lifts the bottle 10 cm, sets it down and lets go,
  and the session ends. There is no second button and no checklist: Execute is the
  operator's statement that both arms hang at home, the workspace is clear and the
  E-stop is in reach.
- **Push** is how the arm answers a push on the way: Firm is the setting of the runs of
  2026-12-11; Soft (`next_grasp.py run --soft`) lets a lighter push move it further and
  has not been tried on the robot. **Largest travel** is the session's `--max-excursion`:
  how far a push may move a joint off the path, 0.02 to 0.6 rad, 0.35 unless changed
  (about 17 cm at the hand; near the bottle the hand is 8 cm above the table, and a
  joint also stops at its own range). Both are kept by the browser.
- While the arm moves the camera only shows the picture: the detector would take
  processor time from the 100 Hz control loop.
- **Stop** ends the session where the arm is; **Brake now** (Esc) brakes. If the jaws
  are still closed then, they open when the session has ended.

`NEXT_GRASP_IMAGES=a_raw.png:b_raw.png bash scripts/panel.sh` shows saved frames in
place of the camera, to look at the page without one.

## Stopping

One hardware activity runs at a time, and **Stop** is on every page. The zero
check, teleoperation and compliance also stop when no panel page has been open for 3 s, when the
panel exits, and when it is killed: they run in their own processes and stop the
robot when the panel goes quiet. Trajectory recording and Return to zero run inside the
panel process; Ctrl-C or closing the terminal stops them first.

Use the E-stop whenever the robot does something unexpected. No panel control
replaces it.
