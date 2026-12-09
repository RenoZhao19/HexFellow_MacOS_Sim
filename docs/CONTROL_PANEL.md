# Control panel

One local web page for connecting to the robot, recording planned trajectories and
teleoperating the arms with the leader. It replaces typing endpoint URLs before launch.

```bash
bash scripts/panel.sh
open http://127.0.0.1:8765/
```

`panel.sh` reads `configs/local/panel.json` (not tracked). Every field is optional;
command-line options of `preview_next_trajectories.py --serve` override it.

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

The panel adds the confirmed `endpoints` and the `leader_port` to this file. The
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

## Teleop

- **Return to zero** moves both arms to the chosen pose at no more than 5°/s per joint. The
  path is a straight blend in joint space. It is screened for collisions in the
  saved simulation model at the measured lift height and checked against the SDK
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

Each joint shows measured speed and acceleration. A full bar is the limit set for the
session, the notch is the commanded value. From 80% the joint is marked near its
limit, from 100% at it. The limits bound the command: reaching them means the leader
is moving faster than the robot may. Only measured speed has a limit that brakes
(0.6 rad/s, or 1.2 times a speed limit above 0.5), marked from 90%. The arm does not
report acceleration; it is the derivative of measured speed after a 50 ms low-pass,
so it is delayed and includes sensor noise.

## Stopping

One hardware activity runs at a time, and **Stop** is on every page. The zero
check and teleoperation also stop when no panel page has been open for 3 s, when the
panel exits, and when it is killed: they run in their own processes and stop the
robot when the panel goes quiet. Trajectory recording and Return to zero run inside the
panel process; Ctrl-C or closing the terminal stops them first.

Use the E-stop whenever the robot does something unexpected. No panel control
replaces it.
