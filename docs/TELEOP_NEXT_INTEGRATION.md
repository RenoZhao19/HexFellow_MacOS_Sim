# Teleop + NEXT integration

This integration targets `integrate-teleop-next`, combining Reno's compliance work
at `2bd4a1d` with the `teleop` branch at `7e5f22c`. It does not authorize or perform
a merge into `main`, nor enable physical robot execution.

## Merge decisions

Keep the intentional deletions of `collect_next.py`, `collect_next_diverse.py`,
`collect_next_long.py`, and `collect_next_test.py`. Their shared episode admission
check now lives in `next/collection_audit.py`; the retained varied collector and
new joint-sweep collector both use it. No checkpoints or old datasets are changed.

The merged recorder adds diagnostic fields. Both live demos now use an explicit
measurement-field adapter, so those fields neither crash inference nor enter the
network. A recording's free-motion `valid_mask` can be false during table contact;
that flag excludes training labels, not interaction inference. Live inference
still validates finite measurements and continuous sample timing.

The CI environment now installs PyTorch, also available as the `next` optional
extra. The manual-base test double now implements the executor's joint-target
attribute. These fix two failures already present on the incoming teleop branch.

## Variable delay: what the recorder can establish

Command generation, SDK transmission, actuator application, sensor acquisition,
and feedback arrival are different events. Do not subtract a guessed constant
lag and call the samples synchronized. Command IDs in a host log identify requests;
they are not firmware acknowledgements.

The pinned `hex-device==1.4.10` returns position, velocity and effort together from
one cached motor-status tuple. Its `ts` is SDK-adjusted time: by default the SDK
adds an offset derived from its first device timestamp/host arrival pair. That
cannot identify subsequent variable network delay, and does not establish clock
drift or firmware filtering delay. PTP is a separate optional SDK configuration;
this merge does not enable it or assume it is calibrated.

The raw event recorder now retains available raw device monotonic stamps,
SDK-adjusted stamps, host callback times and frame sequences separately for each
arm. Export retains their provenance and reports arrival intervals, held samples,
ages and command-association certainty. It does **not** claim to recover unknown
actuator application times. Missing clocks remain missing.

Your independent V5 network uses measured `q` and `qdot`; `q_cmd` is not an input.
For V5, coherent measured `q/qdot/torque` and correctly timed histories matter more
than pairing each measurement with an exact command. The raw log preserves each
status tuple together; the current exporter applies causal zero-order hold onto
100 Hz using host arrival time. That is transparent resampling, not a solution to
unknown sensor latency. Legacy command-error models are more sensitive to this
uncertainty and should not treat host receipt pairing as exact.

On the robot, first collect a short no-contact timing trace and inspect its raw
clocks, frame gaps and host interval distribution. Verify with the firmware owner
what the packet timestamp and effort measurement represent. A validated device-to-
host clock mapping can align sampled telemetry; exact command application also
requires firmware application/echo evidence. Retrain/evaluate on hardware observations using the
same history preprocessing intended for deployment; simulation accuracy does not
establish that alignment or hardware torque accuracy.

See [recording details](NEXT_DIRECT_RECORDING.md) for filenames and export rules.
The legacy `next_samples.*`/H5 path remains available for compatibility, but lacks
the per-arm timing provenance of `next_raw`.

## File responsibilities

| File or directory | Role |
| --- | --- |
| `leader_tools/read_leader.py`, `arms.py`, reference/mapping tools | Read Dynamixel encoders and map leader joint angles. Physical leader input is implemented; mapping still needs on-site verification. |
| `leader_tools/run_leader_sim.py`, `scripts/leader.sh` | Launch leader-driven MuJoCo. `--live` reads actual leaders; the follower remains simulated. |
| `control/leader_position.py`, `components.py`, `backend.py` | Route direct leader references, validate runtime configuration, retain the hardware-mode restriction. Paths are under `src/hexfellow_deploy/`. |
| `scripts/collect_next_varied.py` | Existing ten 60-second episodes: eight training and two validation, now direct MIT collection. |
| `scripts/collect_next_joint_sweeps.py`, `next/collection_audit.py` | New single-joint sweep collector and shared recorded-motion admission checks. |
| `next/direct.py`, `benchmark/run.py`, `simulation.py` | Execute joint references through the actual MuJoCo actuator and record measured effort. |
| `next/recorder.py` | Save 100 Hz simulation NPZ rows, including diagnostic metadata. |
| `next/events.py`, `scripts/export_next_recording.py` | Log independent commands/receipts/feedback; export aligned episodes with provenance and rejection of gaps/invalid training segments. |
| `native.py`, `robotics/hardware/hexfellow_endpoint.py` | Obtain hardware joint state/effort and preserve its clocks; record SDK sends without asserting motor application. |
| `scripts/replay_next_position.py`, `robotics/hardware/next_position.py` | Plan, probe and explicitly gated native POSITION replay. This is not the Cartesian admittance controller. |
| `next/model.py`, `checkpoint.py`, `train_suite.py`, `evaluate.py` | Independent-arm model, shared feature/checkpoint contract, training and evaluation. V5 inputs remain q/qdot. |
| `scripts/next_push_demo.py` | Frozen estimator adapter, injected-push and actual MuJoCo table-contact experiments. |
| `next/compliance.py` | Virtual admittance dynamics, interaction gate and redundant-posture response. |
| `scripts/next_compliance_demo.py`, `next_compliance_ui.py` | MuJoCo compliance loop and browser dashboard for static, posture and line-trajectory modes. |
| `src/hexfellow_deploy/next/NEXT_COMPLIANCE.md` | Existing detailed compliance run guide. |

Paths beginning `next/`, `benchmark/`, `control/` or `robotics/` in this table are
relative to `src/hexfellow_deploy/`.

## Real robot status and missing connections

Implemented: native transport and joint feedback, raw effort logging, physical
leader reading, leader-to-simulation following, guarded POSITION trajectory
replay, and simulated NEXT-driven Cartesian compliance. The incoming branch's
record documents mocked full replay and real read-only feedback; it does not
establish successful physical closed-loop compliance or full trajectory execution.

Still required for the physical Cartesian pipeline:

1. Carry measured torque and per-arm clock/freshness provenance through
   `hardware/umi_device.py`, `interfaces/contract.py`, and the `backend.py` control
   message. Currently torque is available for recording, not in controller IPC.
2. Move/reuse the frozen estimator in a runtime module, with a hardware history
   adapter matching its training timing. The demo assumes continuous 100 Hz
   simulation rows; feeding irregular arrivals directly is not equivalent.
3. Connect the estimated residual to `next/compliance.py` and the shared Cartesian
   executor/IK target path. Define reset/hold/stop behavior on gaps, stale effort,
   bad estimates and mode changes using the existing ownership/freshness rules.
4. Verify torque signs/units, hardware-trained checkpoints, processing latency,
   leader mapping and bounded response on the physical system. Preserve the
   current on-site startup and execution gates.

The intentional simulation-only leader restrictions remain. No robot connection,
calibration promotion or physical motion is performed by this integration.

## Review on your Mac

First run `git status`. The following assumes a clean working tree and no pending
merge. An unresolved local merge must be resolved or deliberately aborted before
switching branches; do not reset away local changes.

```bash
git fetch origin &&
git switch integrate-teleop-next &&
git pull --ff-only origin integrate-teleop-next
git branch --show-current
source .venv/bin/activate
```

The last Git command must print `integrate-teleop-next`. Updating this branch does
not move `main`. If `--ff-only` refuses, inspect the local/remote commits instead
of forcing the branch.

If the environment was not already installed, run `bash scripts/setup_sim.sh`.
For training/inference and optional leader/export tools:

```bash
uv pip install --python .venv/bin/python '.[next,leader,next-export]'
```

Reuse your existing model and untouched two-minute comparison set first:

```bash
python -m hexfellow_deploy.next.evaluate \
  --checkpoint runs/next_training_independent_v5/best.pt \
  --data runs/next_test_seed42 \
  --output runs/next_test_seed42/evaluation_teleop_merge

python scripts/next_compliance_demo.py \
  --checkpoint runs/next_training_independent_v5/best.pt \
  --mode static --arm right --output runs/compliance_merge_static
```

After stopping one demo, use a new output directory for each next mode:

```bash
python scripts/next_compliance_demo.py \
  --checkpoint runs/next_training_independent_v5/best.pt \
  --mode posture --arm right --output runs/compliance_merge_posture

python scripts/next_compliance_demo.py \
  --checkpoint runs/next_training_independent_v5/best.pt \
  --mode trajectory --arm right --output runs/compliance_merge_line

python scripts/next_push_demo.py \
  --checkpoint runs/next_training_independent_v5/best.pt \
  --mode surface --surface-arm right --auto --duration 46 \
  --output runs/table_merge
```

Each interactive command runs until stopped; run them separately. The dashboard
is at http://127.0.0.1:8765. Keep prior recordings and checkpoints for comparisons.

## Integration validation

The merge was exercised with separate direct-MIT train/validation/test recordings,
raw-event export, one epoch of independent-arm training, and evaluation on the
separate test recording. The enriched NPZ format loads exactly the same q/qdot
features and torque labels as its legacy minimal equivalent.

The retained varied collector generated its ten-session plan and completed one
60-second episode with 6,001 finite samples, accepted by the shared collection
audit. The other nine episodes were not collected; all frozen spec hashes stayed
unchanged. A separate 8.58-second single-joint sweep also passed admission.

All three compliance modes, applied pushes, and table contact were run headlessly
for 14 simulated seconds each. Surface contact produced actual contact reactions
and completed without torque saturation. These used a tiny diagnostic checkpoint,
not Reno's V5 checkpoint; they establish runtime compatibility, not learned-model
accuracy or recovery quality. No GUI, full ten-minute recollection or physical
robot qualification is claimed by these checks.

Regression tests cover the extra recorder fields, contact inference versus
free-motion training admission, independent model inputs, coherent samples under
variable feedback delay, raw versus SDK clocks, older raw-log compatibility, and
existing gap/fault handling. The shared runtime smoke checks passed using both
default and spawned processes when run without competing heavy jobs. A contended
run hit a controller limit, and large combined local pytest processes were killed;
no timing, safety or solver limits were relaxed to obtain the isolated passes.
Check this branch's GitHub Actions for Linux/macOS full-suite results.

Mac CI subsequently hit the existing 20 ms compute deadline inside the simulated
motion/stop integration test on two attempts. That physics test now uses a
test-local controlled compute clock so host scheduling does not change the
simulated experiment. Separate boundary tests exercise the real deadline guard,
including exact expiry and combined feedback age/compute time. Production timing
sources, the 20 ms limit, collision/braking calculations and dispatch protections
are unchanged. The shared-runtime smoke checks still use real wall clocks;
functional test success does not qualify hardware real-time performance.
