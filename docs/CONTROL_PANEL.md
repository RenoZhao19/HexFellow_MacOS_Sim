# Control panel

One local web page for connecting to the robot, recording planned trajectories,
teleoperating with optional leader force feedback, and running the NEXT compliance
demo. It replaces typing endpoint URLs before launch.

```bash
bash scripts/panel.sh
open http://127.0.0.1:8765/
```

## Setup

The team hardware setup targets Apple Silicon Macs running macOS 14 or newer.
Install Xcode Command Line Tools and `uv`, then run from the repository root:

```bash
bash scripts/setup_panel.sh --deployment eecs206a
bash scripts/panel.sh
```

Setup installs the simulation/native libraries, hardware SDK, leader reader and
NEXT inference dependencies in `.venv`. It copies the explicit
[team deployment](../deployments/eecs206a/README.md) without overwriting existing
local settings, calibration or models. It opens no robot connections. For a
setup report without installing or copying anything:

```bash
bash scripts/setup_panel.sh --check
```

For another robot, omit `--deployment` and supply its verified mapping and model.
A copied team mapping is not evidence that another robot has the same joint zero.
The Connection page can open without a mapping, checkpoint or trajectory gallery;
operations that need them stay unavailable until the files are valid.

| Input | Used by |
| --- | --- |
| `configs/local/panel.json` (optional) | Remembering local choices |
| Verified POSITION mapping and any files it references | Teleop, Compliance, trajectory recording and Return to zero |
| NEXT checkpoint, usually `runs/*/best.pt` | Compliance, torque monitoring and optional leader force feedback |
| Leader calibration in `configs/local/leader_arm/` | Teleop |
| A completed trajectory preview | Trajectory selection and recording only |

**Scan** uses macOS's `dns-sd`; the interface selector reads `ifconfig`. Choose the
interface connected to the robot, then **Scan → Check → Confirm**. This saves the
local interface and discovered endpoints. Do not use another laptop's interface
name as a default. Linux discovery and other hardware platforms require separate
validation; simulator support is described in [STANDALONE.md](STANDALONE.md).

`panel.sh` reads `configs/local/panel.json`. Command-line options override its
values. Paths under the repository should be relative to its root. A typical
configuration is:

```json
{
  "mapping": "configs/local/position_mapping_review.json",
  "checkpoint": "runs/next_hw_20261208_qv/best.pt",
  "recordings": "runs/hardware_recordings"
}
```

The panel remembers the selected network interface, controller names and
endpoints, leader port, checkpoint and trajectory folder. Connection confirmation
is not saved: each launch checks and confirms again. Existing configurations with
an `output` gallery still work. If a saved gallery is missing, the panel starts
without it. A copied gallery may contain paths to its creator's source data;
regenerate it locally or transfer its dependencies before replaying trajectories.

## Connection

1. **Scan** browses `_hexfellow._tcp` on the selected interface, resolves each
   controller and fills in the addresses. The arm, base and lift controllers all
   listen on both arm ports, so they are told apart by the saved `arm_host` and
   `lift_host`, or by a read-only identification when either is not saved.
2. **Check** pings each endpoint, opens its port and identifies the device through
   a read-only SDK connection. Right is 8439 and left is 9439 unless changed.
3. **Confirm** unlocks the available operations. Both arms are needed for
   Compliance; the lift is not. Trajectory recording and Return to zero also need
   the lift. Each operation still checks its required mapping and model files.

**Release left/right arm** releases one arm for the mechanical zero check. It uses the gated
zero-torque session in `manual_release.py` rather than the vendor's
`arm_release.py`: no download, no gripper command, no calibration, and refusal when
the arm is owned, moving, uncalibrated or stopped. Support the arm until the page
says it is locked again. If the page says the brake is not confirmed, do not let go;
use the E-stop.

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
- **Force feedback** is off by default. It sends NEXT's estimated external joint
  torque back to the leader and requires **Both** arms, a compatible model from the
  Compliance page's list, and a gain. Complete the
  [leader feedback checks](LEADER_FORCE_FEEDBACK.md#commissioning-order) before
  enabling it; the estimate and the leader's current-to-torque conversion are not
  calibrated force measurements. Following waits until the model is ready, about
  3 s with both arms still. In a session started with feedback, its switch and gain
  act at once. The Force feedback card shows the estimated robot torque and the
  torque sent to each leader joint; shading shows the deadband, a full bar its cap.
  The caps limit the commanded leader torque, not contact force on the robot.

Leader force feedback changes what the operator feels while following. The
**Compliance** page instead makes the robot yield through joint-space admittance;
these are separate session modes.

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

- **Model** lists `runs/*/best.pt`. The model's contract is checked before any
  endpoint opens. An incompatible model is refused with its contract error.
- **Start monitor** observes only: it takes no arm ownership and sends no motor
  commands. Keep both arms stationary and untouched through startup. Inspect the
  per-joint estimates, resting bias and feedback freshness before enabling compliance.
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

NEXT first computes `measured motor torque - predicted free-motion torque`. The
controller subtracts a fixed startup bias and reverses the sign to estimate torque
applied **to** the robot. That bias removes a resting offset; it does not improve
the learned model or remove motion-dependent errors. Raw and bias-corrected
residuals remain available in the torque display and saved diagnostics. See the
[estimator convention](NEXT_HARDWARE_DEMOS.md) before comparing measurements.

Each session is saved in `runs/next_compliance/panel_<time>_<mode>` with the same files
as a terminal session. See [the hardware demo record](NEXT_HARDWARE_DEMOS.md) for
measured sessions and limitations. A successful setup or checkpoint check does not
validate the estimator or controller on another laptop.

CI checks calibration and gap handling with recorded-time tests, then runs the
real spawned estimator as a timing probe. Its `ci-replay` artifacts retain the
trace and host qualification result. A shared runner may miss the 100 Hz cadence
and correctly remain unready; passing software tests does not certify that host
for robot control. On each demo laptop, verify sustained fresh feedback and Ready
in the monitor before commanding motion.

## Stopping

One hardware activity runs at a time, and **Stop** is on every page. The zero
check, teleoperation and compliance also stop when no panel page has been open for 3 s, when the
panel exits, and when it is killed: they run in their own processes and stop the
robot when the panel goes quiet. Trajectory recording and Return to zero run inside the
panel process; Ctrl-C or closing the terminal stops them first.

Use the E-stop whenever the robot does something unexpected. No panel control
replaces it.
