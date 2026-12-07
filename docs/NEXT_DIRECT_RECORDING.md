# NEXT direct MIT collection and full recording

For physical POSITION replay and the complete record/export/train commands, see
[the hardware recording workflow](NEXT_HARDWARE_RECORDING.md).

All `scripts/collect_next*.py` collectors now select direct joint-space MIT
tracking. The general IK benchmark still defaults to Pink for its existing
Cartesian tests; collectors explicitly pass `--solver direct` and never fall
back to IK. Cartesian-only trajectories fail in direct mode.

Joint targets are obtained from analytic `joint_sample(t)` functions. The
existing nominal model, gravity compensation, actuator gains, measured feedback,
MuJoCo integration, ownership and hardware wire gates remain in use. Direct
collection checks reference/measured position and speed, reference acceleration,
discrete jerk and position increments. Invalid references are rejected rather
than silently clipping the planned excitation. Contacts, saturation and measured
limit violations stop direct collection. There is no runtime joint-state teleport.

## Reference policies

Direct collection defaults to zero MIT velocity reference and nominal gravity
feedforward, matching position-following semantics. A moving position reference
can legitimately have a zero MIT velocity field. The derivative of the planned
position is used for trajectory-limit checks, never substituted for the actual
MIT velocity field in the recording.

`benchmark.run --solver direct` and `collect_next_joint_sweeps.py` accept:

- `--reference-velocity zero|trajectory` (default `zero`).
- `--feedforward gravity|zero` (default `gravity`).

Other collector wrappers use these defaults. Keep these policies, gains and
payload consistent with deployment, or stratify experiments by their metadata.
The controller object is still constructed to load the existing calibrated model
and profile; direct execution does not initialize its reference or call its
IK/QP solve. A regression test makes both QP and adapter-step calls fail.

## Files

For each simulation episode:

```
metadata.json                  trajectory, profile hash, code hashes, control mode
summary.json                   contact/saturation/constraint acceptance
plant/next_data.npz             legacy-compatible 100 Hz full MIT snapshots
plant/next_raw/metadata.json    schema 3, units, clocks, torque source, provenance
plant/next_raw/events.jsonl.gz  independent command/application/feedback events
plant/next_raw/quality.json     event counts, missing torque, flags, writer status
```

The event writer uses a bounded asynchronous queue. Overflow stops collection
and marks the log incomplete for training; writing never waits for disk in the
control loop. Existing episode directories cannot be overwritten. Incomplete
logs remain evidence but cannot be admitted by the exporter.

Commands preserve `command_id`, `t_generated`, `t_submit`, `q_target`, `q_ref`,
`qdot_ref`, `tau_ff`, `kp`, and `kd`. `q_target_available` explicitly distinguishes
an upstream original target from a reference fallback. Script direct commands
supply the original target. Hardware's current controller interface only exposes
the final MIT reference; its upstream original target is marked unavailable.

Feedback is recorded independently per arm with its source/receive timestamps,
`q`, `qdot`, `tau_motor`, optional raw SDK effort and validity flags. Simulation
logs every physics feedback step, including the confirmed active command ID.
Torque labels are MuJoCo actuator effort or SDK measured effort, never reconstructed
from PD gains. SDK missing torque stays null and cannot become a training label.

`plant/next_data.npz` retains `time_s`, `joint_names`, `q`, `qdot`, `q_cmd`,
`tau_motor`, and adds all MIT fields, `q_target`, per-arm command IDs, feedback
source times/ages, application confirmation, application time and `valid_mask`.
`q_cmd` is exactly `q_ref`. Independent V5 models use only measured `q` and `qdot`;
legacy shared models also use `q_cmd-q`. Their input definitions are unchanged.
Training/evaluation reject invalid rows or contradictory reference aliases.
Old recordings without the extra fields remain readable.

## Raw export and training

Run from this repository root, using a new output directory:

```bash
MUJOCO_GL=cgl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  -m hexfellow_deploy.benchmark.run --plant mit --solver direct \
  --trajectory joint_curve --dual --distance .02 --speed .03 --hz 100 \
  --output runs/direct_example

.venv/bin/python scripts/export_next_recording.py \
  runs/direct_example/plant/next_raw --output runs/direct_example_aligned --split train
```

Use `MUJOCO_GL=egl` on headless Linux. The example opens no devices.

The exporter outputs numbered NPZ episodes, `quality.json` and `manifest.json`.
Pass the exported directory to `hexfellow_deploy.next.train_suite --train` or
`--val`, or the evaluator's data argument. Collect validation/test separately:
never randomly split overlapping windows from the same raw recording.

Export defaults are 100 Hz, feedback age <=25 ms, inter-arm skew <=10 ms and
minimum 50 rows per episode. Both feedback and command association are causal.
Commands are paired at the feedback source timestamp, not the later grid time.
Exact simulation command IDs disambiguate feedback immediately before a new
command at the same timestamp. Missing torque, stale/skewed feedback, contacts,
saturation and limit flags split valid segments. A fault/stop/mode-change cuts
the episode; resumption requires a new recording. Export preserves the actual
100 Hz grid separately from the original per-arm timestamps and command times.

## Hardware and teleop

Hardware recording is opt-in with `interface.backend.record_next=true`; it does
not connect or arm hardware by itself, and does not change existing execute,
commissioning or on-site readiness requirements. The native driver records the
per-arm state/effort from the same feedback snapshot, raw SDK effort, and actual
per-arm SDK first-dispatch receipts. An SDK-send return is **not motor application
confirmation**: exported hardware `application_confirmed_*` is false.

Schema-3 raw feedback preserves three distinct clocks when available:

- `time_s` / `t_receive`: host monotonic callback receive time, used for export.
- `t_device`: raw protobuf device monotonic seconds/nanoseconds.
- `t_sdk`: SDK-adjusted motor-status timestamp. The pinned SDK normally adds a
  first-packet offset; its optional PTP/fallback behavior depends on configuration.

These are not interchangeable. Neither device packet timestamps nor coherent
SDK status tuples establish firmware acquisition/filter timing or command
application time. Network latency is not silently compensated.

Aligned NPZ files retain `feedback_receive_time_*`, `feedback_source_index_*`,
`feedback_frame_sequence_*`, `device_monotonic_ns_*`, `sdk_timestamp_ns_*`, and
`command_association_*`, in addition to source times and command times. Missing
clock/sequence integers are `-1`. Raw/schema-2 `t_device` was ambiguously named,
so the exporter does not relabel it as a known raw device clock. Older logs remain
readable; their original timestamps remain in their raw evidence.

`command_association_* = host_receipt_only` explicitly means the latest observed
SDK-send receipt before the feedback arrived. Variable feedback delay can make
that association differ from the command active at acquisition. It is diagnostic
context, not an application acknowledgement. `quality.json` reports per-arm
arrival intervals, held grid rows, available clocks and confirmation counts.
Its timing statistics describe all candidate grid rows before filtering.

Hardware exports require `--free-motion-reviewed` for training admission after
the operator reviews that the recording was contact-free. This does not invent
contact sensing or firmware saturation telemetry. The current hardware interface
cannot independently certify those unavailable quantities.

The leader simulation launcher now defaults to `--leader-mode position`; QP is an explicit opt-in.
The existing `record_next` compatibility files remain;
prefer the new `next_raw` evidence/export for training alignment. Its existing
absolute leader position mode is still simulation-only: these recording changes
do not enable uncommissioned direct MIT teleop on real hardware.

## Scope and validation

No prior recordings/checkpoints are regenerated. New and old controller regimes
should not be mixed silently. Continuous/varied collector resume checks reject
old QP metadata under the new direct mode.

Validation covers exact command-switch timing, asynchronous arm receipts, missing
torque, gaps, contact/saturation rejection, incomplete logs, immutable command
snapshots, direct-reference admission and QP-call rejection. Short dual-arm,
60-second continuous, 60-second varied and single-joint sweep simulations exercise
the actual MuJoCo MIT plant. Hardware paths are checked with passive/mocked SDK
objects; no physical robot was connected or moved.

Verified evidence (2026-12-06): the 4-second dual-arm synthetic teleop run
accepted 386/386 commands and exported 448 consecutive 100 Hz rows, with zero
dropped events, missing torques or invalid rows. Its 4,480 per-arm raw feedback
events retain exact simulation application IDs; exported `q_cmd == q_ref`.
The training loader builds 399 independent 50-row history windows from this run.

## Native POSITION replay on the HexFellow

`scripts/replay_next_position.py` reads the frozen varied-session spec. Its default
action writes a plan and a numerical summary to a new directory. `--probe` opens
only the two arm endpoints and reads SDK status. For example, run from this checkout:

```bash
.venv/bin/python scripts/replay_next_position.py \
  --spec /Users/gong208/Downloads/next_varied_v4/train/specs/episode_000.json \
  --pilot --output runs/position_pilot_plan
```

The pilot plays the first transition of left J7 relative to the measured start,
scales it to at most 0.020 rad, then reverses along the same curve. It lasts 10 s.
The other six axes of the left arm receive hold references. There is no right-arm
motion session in a pilot. This artifact is for commissioning rather than training.

Full replay uses both arms and plays a single complete trajectory. It requires a
locally verified mapping, on-site startup confirmation, the same fixed lift/tool
geometry as the reviewed plan, and measured arm angles already at the planned
initial pose (0.01 rad envelope). The initial pose is checked before acquiring
either arm. The script does not generate a move to that pose. Each execution takes
a fresh snapshot, verifies joint order and SDK bounds, and rechecks the stationary
start after acquisition. Full replay defaults to the original trajectory speed.

Live execution requires the three on-site confirmation flags. A hardware probe
that reports `calibrated=false` blocks execution before ownership is requested.
That flag is API readiness status. It does not identify a mechanical zero error.
Do not substitute the stock vendor jog or automatic calibration for this gate.

The replay runs the pinned SDK's POSITION validator with independent state for the
two arms. It records the encoded position after SDK limiting in `next_raw`, together
with SDK send times and arm feedback. A send receipt does not prove actuator
application. POSITION exports omit velocity reference, feedforward and KP/KD,
which this command does not carry. The export's `q_cmd` is the decoded wire reference.
Full successful recordings can use the existing exporter after free-motion review.

This path has been exercised against mocked dual arms and real read-only feedback.
A recorded mock stop is not evidence of hardware stop behavior. Use the read-only
result to resolve commissioning issues before enabling physical execution.
