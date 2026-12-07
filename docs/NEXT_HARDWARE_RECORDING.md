# Record a HexFellow trajectory for NEXT

This workflow records one explicitly started POSITION trajectory, retains the raw
feedback, and exports the NPZ/manifest format accepted by the existing trainer.
It does not move the robot to the initial pose or automatically start another
episode. The hardware POSITION controller and MuJoCo MIT controller are different
collection regimes; keep their datasets and results separate.

## What one sample means

One left-arm SDK status snapshot contains seven positions, seven velocities and
seven reported motor efforts. The right arm supplies a separate seven-joint
snapshot. The recorder subscribes to accepted fresh feedback updates, so receiving
two updates between command ticks records both; repeatedly reading cached state
does not create new measurements. Disk writes run on the bounded event queue.

The exporter builds a common 100 Hz timeline with 14 columns, left then right.
At each grid time it selects the latest eligible snapshot from each arm. Within
an arm, `q`, `qdot` and `tau_motor` always come from the same snapshot. It preserves
the selected frame identity, original clocks and sample age. There is no
independent matching or interpolation of each joint's torque against its position.

Equal array lengths alone do not establish timing. The SDK's seven-joint status
tuple does not prove that firmware sampled every joint and channel simultaneously.
Unknown per-joint acquisition or filter delays cannot be corrected without their
timestamps or a validated firmware timing contract. Raw device time, SDK-adjusted
time and host receive time remain separate. Current export uses **host arrival
time**, without claiming to compensate variable network delay.

Independent-arm NEXT models consume each arm's measured position/velocity history
and predict that arm's seven free-motion torques. They do not combine left and right
features, and do not use `q_cmd`. The common 14-column file keeps compatibility with
the trainer; it does not require that both arms were physically sampled at the
same instant. Consistent sampling within each arm's history still matters.

## Prepare and inspect one plan

Run from the repository root with the virtual environment active. Reuse your
existing frozen V4 specs, or make ten new frozen plans without opening hardware:

```bash
source .venv/bin/activate
python scripts/collect_next_varied.py \
  --plan-only --seed 707 --output runs/hardware_plan

python scripts/replay_next_position.py \
  --spec runs/hardware_plan/train/specs/episode_000.json \
  --output runs/hardware_plan_check_000
```

Read `plan.json`, including the first pose, joint ranges, peak speed and fixed
lift geometry. A full replay requires measured angles within 0.01 rad of the
planned start, a locally verified model/SDK mapping, stationary feedback,
calibrated API status, and the existing ownership/limit checks. Use your established
setup procedure to reach that pose before executing this script. `--speed-scale`
can be between 0.1 and 1; reducing it changes the motion distribution and duration.

Set these shell variables to your actual endpoints and checked local mapping:

```bash
HEX_LEFT_URL='YOUR_LEFT_ARM_ENDPOINT'
HEX_RIGHT_URL='YOUR_RIGHT_ARM_ENDPOINT'
HEX_MAPPING='YOUR_CHECKED_LOCAL_MAPPING.json'
```

A read-only probe checks the current state and plan without requesting control:

```bash
python scripts/replay_next_position.py \
  --spec runs/hardware_plan/train/specs/episode_000.json \
  --probe --left-url "$HEX_LEFT_URL" --right-url "$HEX_RIGHT_URL" \
  --mapping "$HEX_MAPPING" --output runs/hardware_probe_000
```

Inspect its `result.json` before motion. The probe does not record a training
episode. Existing commissioning can use `--pilot`, a ten-second left-J7 movement
of at most 0.020 rad relative to measured start. Pilot recordings are explicitly
excluded from training and cannot use `--export-split`.

## Execute and record one episode

Use the confirmation flags only after performing their on-site checks. This
example requests both arm sessions and moves the physical robot:

```bash
python scripts/replay_next_position.py \
  --spec runs/hardware_plan/train/specs/episode_000.json \
  --execute --left-url "$HEX_LEFT_URL" --right-url "$HEX_RIGHT_URL" \
  --mapping "$HEX_MAPPING" \
  --confirm-zero-checked --confirm-workspace-clear --confirm-estop-ready \
  --export-split train --output runs/hardware_raw/train/episode_000
```

Use a fresh output directory for every attempt. For the remaining seven training
episodes, change the spec and output to `episode_001` through `episode_007`.
Validation uses the two specs under `hardware_plan/validation/specs/` and separate
outputs under `hardware_raw/validation/`. Check each episode's starting pose again;
these commands intentionally do not form an automatic motion loop.

`--export-split` runs export only after successful full execution. The automatic
aligned files are available for inspection but **hardware is not admitted to
training until free-motion review**. A motion failure returns exit code 1; a
completed motion whose export fails or produces no valid episode returns 2.
`result.json` keeps `completed` for motion and a separate `export` result, so an
export error does not misreport the robot's execution outcome. Raw evidence remains.

| File under the recording directory | Contents |
| --- | --- |
| `plan.json`, `position_plan.npz` | Frozen target trajectory and numerical checks. |
| `result.json` | Replay/stop outcome and optional export outcome. |
| `next_raw/metadata.json` | Joint order, mapping/plan provenance, clocks, training eligibility and writer closure. |
| `next_raw/events.jsonl.gz` | Separate fresh arm feedback, commands, SDK-send receipts and stop/fault events. |
| `next_raw/quality.json` | Event counts, missing torque, flags and writer failures. |
| `aligned/` | Optional 100 Hz NPZ segments, quality report and unreviewed manifest. |

SDK effort remains measured telemetry, mapped to model joint axes. It is not
reconstructed from PD gains. Hardware torque sign, scale, firmware filtering and
sample timing still need a short physical validation trace; mock and MuJoCo tests
cannot establish these properties. SDK send receipts are not motor-application
acknowledgements.

## Review and export the training and validation suites

First inspect short recordings for finite measured effort, continuity, gaps and
timing. Review the actual motion as contact-free before using
`--free-motion-reviewed`. That flag records operator review; it does not invent
contact or saturation telemetry. No firmware clock correction is enabled by it.

After review, these commands combine independent raw recordings into two suites:

```bash
python scripts/export_next_recording.py \
  runs/hardware_raw/train/episode_*/next_raw \
  --output runs/hardware_dataset/train --split train --free-motion-reviewed

python scripts/export_next_recording.py \
  runs/hardware_raw/validation/episode_*/next_raw \
  --output runs/hardware_dataset/validation --split validation --free-motion-reviewed
```

Keep these globs restricted to the intended completed episodes, without repeated
takes of the same recording. Export uses a new output directory and rejects
incomplete/dropped/pilot recordings and duplicate sources. Batch export retains a
separate subdirectory and provenance for each source; histories never cross raw
recording boundaries. Validation recordings must not also appear in training.

The default 100 Hz export admits feedback age up to 25 ms and cross-arm skew up
to 10 ms. Source gaps over 25 ms split histories rather than holding across the
hole. Missing torque, invalid flags and other rejected rows also break segments;
segments shorter than 50 samples are omitted. `quality.json` reports retained
episodes and rejected rows. Ten raw minutes can therefore yield fewer than ten
usable minutes. Do not loosen thresholds solely to increase the row count.

If most rows are rejected, inspect the original per-arm timing and feedback rate
before collecting more. The current exporter conservatively requires both arms
for the shared file format, even though the models are independent. Offline
alignment cannot recover unreported sensor timing.

## Train and evaluate

```bash
python -m hexfellow_deploy.next.train_suite \
  --train runs/hardware_dataset/train \
  --val runs/hardware_dataset/validation \
  --architecture independent --epochs 50 --batch-size 128 \
  --learning-rate 0.001 --threads 4 \
  --output runs/next_hardware_v1
```

Record and review a separate hardware test set, export it with `--split test`,
then evaluate it:

```bash
python -m hexfellow_deploy.next.evaluate \
  --checkpoint runs/next_hardware_v1/best.pt \
  --data runs/hardware_dataset/test \
  --output runs/next_hardware_v1/test_evaluation
```

The existing MuJoCo seed-42 set remains useful for simulator comparisons; it
cannot validate hardware prediction accuracy. Preserve the sample preprocessing
used here when wiring the hardware inference loop.

## Code responsibilities

| Code | Responsibility |
| --- | --- |
| `robotics/hardware/hexfellow_endpoint.py` | Capture accepted SDK frames and preserve timestamp provenance. |
| `robotics/hardware/next_position.py` | Checked POSITION execution, receipts, fresh-feedback recording and stop. |
| `next/feedback.py` | Subscribe to whole-arm snapshots, map joint axes, check advancing clocks and fence recording shutdown. |
| `next/events.py` | Bounded raw event writer and causal per-recording alignment. |
| `next/export.py`, `scripts/export_next_recording.py` | Single/batch export, provenance and training-admission manifests. |
| `scripts/replay_next_position.py` | Plan/probe/execute CLI and optional post-execution export. |
| `next/evaluate.py`, `next/train_suite.py` | Load admitted aligned episodes, preserve episode boundaries, train/evaluate. |

Package paths in this table are relative to `src/hexfellow_deploy/`. See
[direct recording details](NEXT_DIRECT_RECORDING.md) for the simulation path and
the full event schema.

## Validation performed

The recording change passed 138 focused tests covering fresh SDK callbacks,
raw/SDK/host clock provenance, cached and malformed frames, delayed receipts,
clock resets, shutdown races, gap splitting, batch admission and split isolation,
plus the existing recorder, native-control and fixed-lift regression tests.

An end-to-end smoke test used four actual short MuJoCo recordings: two training
episodes (654 rows), one validation episode (336 rows), and a separate test
episode (340 rows). Export had zero invalid rows, dropped events or missing
torques. The independent-arm trainer consumed 28 position/velocity features at
100 Hz, ran one epoch, and evaluated its checkpoint on the separate test episode.
The test also confirmed that histories never cross episode boundaries and that
using validation data as test data is rejected. This checks software operation;
the smoke checkpoint is not an accuracy result. No physical robot was connected.
