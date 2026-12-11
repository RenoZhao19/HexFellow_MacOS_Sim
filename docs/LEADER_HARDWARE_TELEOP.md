# Leader teleoperation of the real HexFellow arms

Status (2026-12-07): control is implemented and has followed with both physical arms
in three sessions at the default limits (see Verification). Motion stays behind
`--execute` and the three on-site confirmations; the default mode only observes.
NEXT recording is optional. On 2026-12-10, 14 takes were recorded on the robot from the
panel's Teleop page and exported for training (`runs/next_teleop_eval_20261210/README.md`).

## What it does

The leader arms drive the real arms joint for joint in the SDK's native POSITION
mode, at a nominal 100 Hz, through the same wire gate, SDK validator, feedback
checks, leases and stop sequence as the POSITION replay
(`src/hexfellow_deploy/robotics/hardware/next_position.py`).

Included: the left arm, the right arm or both (J1–J7 each), and NEXT recording with both.

Not included: lift, base, grippers, cameras, MIT mode. Absolute
leader position control in MIT mode remains simulation-only.

Optional, both arms only: force feedback (`--feedback`), which pushes the leader with the
outside torque NEXT estimates on the robot. The leader servos are then written to as
well as read. See [LEADER_FORCE_FEEDBACK.md](LEADER_FORCE_FEEDBACK.md).

## Usage

The [control panel](CONTROL_PANEL.md) runs the same session from a web page. From a terminal:

Run from the repository root. Capture the leader references first
(`leader_tools/README.md`), close DYNAMIXEL Wizard, and pause any GPU training:
it stalled the simulator on this computer and would stall this loop too.

```bash
# 1. Shadow: read the leader and the robot, send nothing. This is the default.
bash scripts/leader.sh teleop --arms both --left-url <left> --right-url <right> \
    --robot-mapping <model-to-SDK mapping.json>

# 2. Pilot: only left J7 follows, within 0.020 rad of where it started.
bash scripts/leader.sh teleop --pilot --execute --left-url <left> \
    --robot-mapping <mapping.json> \
    --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready

# 3. One arm, then both. Needs a mapping marked as locally verified.
bash scripts/leader.sh teleop --arms left --execute --left-url <left> \
    --robot-mapping <verified mapping.json> \
    --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready
```

Keys during `--execute`:

| Key | Effect |
|---|---|
| Enter | Arm. Following starts once every followed leader joint stays within its start window of the robot for 0.3 s: 25° for J6, 5° for the others by default. |
| Space | Hold: the reference decelerates to rest and the arm keeps its position. Enter arms again. |
| R | With `--record`: start or stop recording a take. |
| Q | Stop: decelerate, brake, release the API sessions. The run counts as completed. |
| Esc, Ctrl-C | Cancel: brake and release immediately. The run counts as failed. |

The session starts in HOLD on the measured posture, so nothing moves before Enter.
`--seconds` ends the session like Q; with `--execute` it defaults to 120 s. A session
from the panel has no time limit.
`--max-speed` (default 0.30, at most 1 rad/s) and `--max-accel` (default 0.5,
at most 4 rad/s²) set the reference limits.

J6 has its own start window because it cannot be posed accurately on this leader:
`--align-j6-deg` (default 25, at most 30). J7 has one too, `--align-j7-deg` (default
5, at most 30). **The joint then moves by the whole remaining offset as soon as
following starts**, at the normal speed limits: 25° takes
about two seconds at the defaults and 0.7 s at 1 rad/s and 4 rad/s². Keep the wrist clear before pressing Enter. The
same window applies when following resumes after a hold.

The terminal prints one status line a second: the state, which joints are outside
their start window (`LJ3 +10` means the left leader J3 is 10° ahead of the robot), the
tracking error of each arm, joints stopped at a limit and joints the robot is
lagging on. Each run writes `invocation.json` and `result.json` under
`runs/leader_arm/hardware_*`.

Both hands are on the leader and the grip triggers (IDs 8 and 18) do not answer on
the bus, so there is no enable switch. **A second person must be at the keyboard
and the E-stop.**

## Design

```
leader reader process ──newest angles (shared memory)──▶ reference shaper ──▶ PositionGate ──▶ SDK POSITION ──▶ arm
      (read-only)                                             ▲                                                │
                                                              └────── measured q, q̇ each tick ◀── TelemetryTap ◀┘
```

| File | Role |
|---|---|
| `leader_tools/leader_source.py` | Reads the leader in its own process and publishes the newest joint angles. |
| `src/hexfellow_deploy/robotics/hardware/reference_shaper.py` | Turns a live target into a reference the arm can follow. Pure numpy. |
| `src/hexfellow_deploy/robotics/hardware/position_stream.py` | The session: `stream()`, `shadow()`, `run_stream_hardware()`. |
| `src/hexfellow_deploy/robotics/hardware/stream_recording.py` | NEXT takes during a session. |
| `leader_tools/run_leader_hardware.py` | Launcher, keyboard and status line. |

The package defines the target interface (`TargetSample`, a `latest()` method) and
does not import `leader_tools`; the leader tools remain an optional plugin.

### Leader reader

One SYNC_READ of both arms busy-polls the serial port for about 12 ms inside the
Dynamixel SDK, which does not fit in a 10 ms control tick. The port therefore lives
in a spawned process that writes each sample, with its `time.monotonic()` stamp, to
shared memory. The control loop copies the newest sample and never waits. Measured
on the physical leader: about 80 samples per second, samples at most 12 ms old.

A sample older than 100 ms, a non-finite sample, or a jump of more than 20° between
consecutive samples puts the session in HOLD. If the reader process fails or exits,
the session decelerates, brakes and releases.

### Reference shaper

Each tick, per joint, in this order:

| Step | Rule | Default |
|---|---|---|
| Bounds | The target is clipped to the SDK limits, less the replay's 0.05 rad margin, less a further 0.02 rad. | — |
| Speed and acceleration | The reference moves toward the target at the fastest speed from which it can still stop on the target. Speed builds at the acceleration limit. | 0.30 rad/s, 0.5 rad/s² |
| Leash | The reference stays within the leash of the measured joint. | 0.040 rad |
| Step cap | The reference changes by at most 12 ms of full speed per tick (and at least 0.0045 rad), however late the tick. | 0.0045 rad |

Why these values:

- The ten recorded POSITION replays peaked at 0.34 rad/s and reached a tracking
  error of 0.043 rad, against a fault limit of 0.050 rad. Following starts below
  that speed, and the leash keeps the reference from outrunning the arm, so a
  blocked or slow arm stalls the reference instead of tripping the fault or
  building up force.
- The pinned SDK validator moves J1–J4 by at most 0.015 rad per 250 Hz send and
  slews a larger step by itself. The wire gate then sees a target it did not
  authorize and brakes. The step cap reaches 0.012 rad at 1 rad/s; ordinary ticks
  take 10.25 ms. The replay has its own 0.70 rad/s plan limit.
- The extra 0.02 rad keeps tracking overshoot inside the margin that `read_arm`
  enforces on the measured position. A session does not start with a joint
  inside that band.

- The leash, not `--max-speed`, limits J1–J3. In the recorded replays the arms lag
  the reference by about 45 ms (J1–J3), 37 ms (J4) and 20 ms (J5, J7), and J1–J3 also
  sag by up to 0.018 rad. At a 0.040 rad leash that extrapolates to about 0.4–0.6
  rad/s for J1–J3 against the sag and 0.9 rad/s for J4; the wrist can reach 1 rad/s.

HOLD and stopping decelerate at 2 rad/s², or at `--max-accel` if that is higher
(about 0.15 s from 0.30 rad/s, and 0.25 s and 7° from 1 rad/s at 4 rad/s²).

### Session

`stream()` checks that each arm is healthy, calibrated, unowned, at rest and clear
of its limits, then acquires the API sessions, rechecks the posture and starts the
reference on the measured joints. Each tick it waits for the previous frame's send
receipts, reads both arms, steps the shapers and submits one authorized POSITION
frame per arm with a 150 ms lease. A fault never rearms; it ends the session.

Unchanged from the replay: feedback freshness, motor health, parking/E-stop,
session ownership, tracking error (0.050 rad), the
0.003 rad wire comparison, blocked calibration, BRAKE and confirmed release.
A late host leaves the arm on its last target; a stall beyond the lease brakes.
The replay brakes at a measured 0.6 rad/s, or 1.2 times its planned peak; a session with `--max-speed` above 0.5
brakes at 1.2 times its own limit instead.

The SDK thread builds its 250 Hz resends outside the gate lock, so a resend of the
previous target can reach the gate just after the next one is authorized. At
0.30 rad/s one 10.25 ms tick is 0.0031 rad, more than the 0.003 rad comparison
allows, and this most likely braked a run on 2026-12-07. The gate now also accepts
the previous target, under its own lease and only until the new one is first sent;
it gives no receipt for the new frame. Every other mismatch still brakes. The
replay shares this gate.

`run_stream_hardware()` repeats the replay's arm connection setup (about 30 lines);
the two should share one helper.

### Recording takes

The panel always offers recording when both arms follow; a terminal session needs
`--record <new folder>`. A take starts and stops on request in any state, including
HOLD, and a session can hold many. Each is a folder of its own:

```
runs/next_teleop/<session>/take_001/
    next_raw/    targets sent, SDK send receipts and every feedback frame (250 Hz)
    take.json    length, frame counts and whether it is usable
    training/    after export: NPZ at 100 Hz, manifest.json, quality.json
```

- `q_cmd` is the target sent to the arm after the shaper and the SDK validator, not
  the leader angle. `q`, `qdot` and `tau_motor` come from the feedback frames. Export
  and time alignment are those of the replay
  ([NEXT_TRAJECTORY_PREVIEW.md](NEXT_TRAJECTORY_PREVIEW.md)).
- `q_cmd_leashed` marks joints whose target the leash held back. There `q_cmd`
  depends on the measured joint, so it is not an independent input.
- A recording failure ends the take, not the session. A saved take stays usable
  whatever happens later.
- Stop (Q) keeps the take being recorded. A cancel or a robot fault does not; a host
  timing fault keeps the part before it.
- The writer process of a take starts outside the control loop. Starting it delayed a
  2 ms timer loop on this computer by at most 15 ms, against leases of 150 ms.
- Nothing detects contact. Self-collision is not screened during teleoperation, so
  the operator confirms each take before export.
- The panel's Delete moves a take's folder to `runs/next_teleop_removed/<session>/`.
  Training reads every exported take under the folder it is given, so a take that should
  not be trained on must leave `runs/next_teleop`; moving it back restores it.

Train on everything exported, each take in the split chosen for it:

```bash
.venv/bin/python -m hexfellow_deploy.next.train_suite \
    --train runs/next_teleop --val runs/next_teleop --output runs/<new folder>
```

## Commissioning order

Each stage must pass before the next. From stage 2 on, a second person holds the
keyboard and the E-stop.

| Stage | What | Motion | Pass |
|---|---|---|---|
| 0 | Offline tests (below) | none | all pass |
| 1 | Shadow with both arms | none | with the leader posed like the robot every offset is near zero; each leader joint changes its own offset in the expected direction; five minutes without a leader problem |
| 2 | `--pilot` | left J7, ±0.020 rad | no fault; tracking error below 0.040 rad |
| 3 | `--arms left` | left arm | two minutes without a fault; Enter, Space, Q and Esc behave as described |
| 4 | `--arms both` | both arms | as stage 3 |

Record the outcome of each stage in `docs/validation/`.

## Verification so far

- `tests/test_reference_shaper.py` (18): speed, acceleration, no overshoot, bounds,
  leash, hold, step cap with a late tick, selected joints, rejected settings.
- `tests/test_position_stream.py` (40): mocked two-arm sessions through the real
  `PositionGate` and protobuf packets — follow, unmatched leader, hold and re-arm,
  stale/jumping/invalid samples, failed source, blocked arm, tracking fault,
  cancel, host stall inside and beyond the lease, time limit, pilot, uncalibrated
  or owned arm, start near a limit or in motion, shadow, confirmations.
- `tests/test_stream_recording.py` (9): takes inside mocked sessions, up to exported
  training data — several takes, hold, stop, cancel, late host, failed writer.
- `leader_tools/test_leader_source.py` (7) and `test_leader_hardware.py` (12): the
  reader process with a fake serial reader, and the launcher's argument checks.
- A real-clock run of the mocked arms driven by the spawned reader process held
  96 Hz with a longest tick of about 40 ms.
- The reader process was run against the physical leader arms (read-only).

- Physical robot, both arms, 0.30 rad/s and 0.5 rad/s²: three sessions followed the
  leader (2026-12-07, 15:10, 15:14 and 15:18; `runs/leader_arm/hardware_execute_both_*`).
  97.6 Hz, longest tick 13 ms, tracking error up to 0.040 rad. Two ran to their time
  limit; the first braked on the resend described under Session.

- Physical robot, both arms, `--max-speed 0.45 --max-accel 3`: one full 120 s session
  (15:32), tracking error up to 0.040 rad, the leash active in 2.3% of the followed
  frames. The step cap of that version (0.0045 rad) held the speed to 0.439 rad/s.

- Physical robot, both arms, `--max-speed 0.5 --max-accel 4`: one full 120 s session
  (15:39), tracking error up to 0.038 rad, the leash active in 3.4% of the followed
  frames.

Not verified on the robot: any speed above 0.5 rad/s.
The delay from leader to robot has not been measured from the takes recorded on 2026-12-10.

## Deferred

- **Enable switch.** A pedal or working grip triggers would remove the need for a
  second operator.
- **Grippers and lift.**
- **Higher speed.** Raise `--max-speed` only from measured tracking error. A leader
  rate above 80 Hz needs a second U2D2 for the right arm.
