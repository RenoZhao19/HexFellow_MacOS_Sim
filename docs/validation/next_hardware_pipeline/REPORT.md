# NEXT hardware pipeline: offline validation

Base: `origin/teleop`, commit `a79355942772367012d1bafc49cd064fb58855c3`.
Implementation and tests were run in a separate local checkout. No device was
connected, no physical command was sent, and no GitHub branch was pushed.

## Results

| Check | Result |
|---|---|
| Inference, worker/source, native admittance adapter, UI, existing POSITION transport/shaper, recording and standalone regressions | 237 passed, 2 skipped |
| CLI argument/route validation and real offline subprocess smoke | 26 passed |
| Integrated LSTM/sampler/worker engine/admittance/native IK test | 1 passed |
| Chromium desktop 1440x1000 and mobile 390x844 | Live values, stale/fault handling, recovery, no overflow or JavaScript errors |

Total: **264 passing tests**, with two existing optional HDF5 export tests skipped
because `h5py` was not installed. Python 3.10, Torch 2.5.1 CPU, Pinocchio 2.7,
Hex Device 1.4.10 and the repository's compiled native kernel were used.

The integrated controller test uses actual schema-3 checkpoint loading and
50-sample LSTM inference, causal sampling and native FK/IK. A deliberately
synthetic zero-output model supplies a known residual; an ideal position follower
tracks the generated reference. The test warms/calibrates, captures the held
goal, processes a two-grid catch-up, applies an equivalent +5 N x load and releases
it. It checks correct-direction displacement over 1.5 cm, the 2 cm virtual-offset
cap, exact inactive-arm reference hold, joint speed limits, and return within
1.5 mm. Both left and right adapters also pass separate native IK push/release tests.

This is evidence for software integration and reference behavior. It is **not**
learned-model accuracy, real servo tracking, force calibration, physical timing
qualification or closed-loop hardware stability evidence.

## Process and display smoke

The actual `--check` and four-second `--replay` commands ran in subprocesses with
device-SDK import and non-loopback connection guards. The replay spawned the
inference worker and loopback HTTP dashboard, accepted 400 input rows, and reached
Ready after 2.02 s using a four-row history fixture plus stationary bias capture.
The longer real model's 50-row history requires additional warm-up.

Synthetic stationary efforts of 0.2 Nm per left joint and 0.4 Nm per right joint
produced raw norms of 0.5291502622 and 1.0583005244 Nm, respectively. Both frozen
bias-corrected norms were zero. No guarded SDK import or external connection was
attempted. The smoke's 379 diagnostic rows illustrate that asynchronous diagnostic
output retains the latest processed grid per packet, not every raw SDK frame;
this log is not a training recorder.

Browser tests exercised separate arm cards, signed joint readings, true zero
values, missing/stale blanking, `phase` state transitions, fault/finished handling
and read-only HTTP behavior. Test screenshots/data were synthetic and clearly
labeled. Raw smoke/browser artifacts remain under local `runs/`; synthetic weights
are not included with the implementation.

## Faults checked

- Missing arm or effort, invalid clock/order, bad checkpoint schema/normalization.
- Causal resampling under 250 Hz feedback and a jittered 10.25 ms transport loop.
- No inference history crossing a real timing gap; no stale/future active target.
- Fixed startup bias, independent-arm inputs, correct reaction/on-robot sign.
- Solver construction before connecting, warm solve before readiness, and no
  integration at the same timestamp as goal capture.
- Every accepted sample integrated during catch-up; real completion-age bound.
- State-generation fencing across hold/resume without making old inference fresh.
- Missing worker acknowledgement causes the existing brake/release path.
- Mapping revision mismatch rejects before endpoint creation.
- Native model/profile joint limits and inactive-arm/lift locks.
- Passive mode opens no command ownership; explicit execution confirmations remain.

## Remaining physical work

Use the [run guide](../../NEXT_HARDWARE_DEMOS.md). Verify mapping and measured effort,
validate a same-mode/same-payload hardware model under untouched motion and known
pushes, then commission the small fixed-goal feedback loop. The GP80 profile has
no qualified collision protection; nominal MIT feasibility checks do not identify
the native POSITION servo. Do not infer real-world stability or force accuracy
from the offline results above.
