# HexFellow_MacOS_Sim

Code for **NEXT on Hexfellow**, our EECS C106A/206A final project (UC Berkeley, Fall 2026):
reproducing FACTR 2's NEXT external-torque estimator on the Hexfellow Maver X4 two-arm
mobile manipulator, and using it for compliant control and leader-arm teleoperation.

**Project page:** <https://h-paperbox.github.io/hexfellow-factr2/>

**Team:** Reno Zhao, Jiangshan (Frank) Gong, Zihe Liu

## Final project at a glance

The Hexfellow has no force sensors, but its motors report torque. NEXT learns, from
contact-free motion only, the motor torque each arm needs to move (one LSTM per arm,
inputs q and q̇), and subtracts that prediction from the measured motor torque; what
remains is the external torque. This repository holds the robot runtime and simulator,
the recording and training pipeline, and the demos built on the estimate.

| What | Where |
| --- | --- |
| Control panel: connect to the robot, record trajectories, teleoperate, run compliance | [docs/CONTROL_PANEL.md](docs/CONTROL_PANEL.md), `scripts/panel.sh` |
| Leader-arm teleoperation of the real robot | [docs/LEADER_HARDWARE_TELEOP.md](docs/LEADER_HARDWARE_TELEOP.md) |
| Leader arms: calibration, simulation following, NEXT recording in simulation | [leader_tools/README.md](leader_tools/README.md) |
| NEXT on the real robot: plan and evidence | [docs/NEXT_FINAL_PROJECT_PLAN.md](docs/NEXT_FINAL_PROJECT_PLAN.md) |
| Torque monitor and compliance demos | [docs/NEXT_HARDWARE_DEMOS.md](docs/NEXT_HARDWARE_DEMOS.md) |
| Training-data collection in simulation | [docs/NEXT_DIRECT_RECORDING.md](docs/NEXT_DIRECT_RECORDING.md) |
| Trajectory preview (also the recording galleries of the control panel) | [docs/NEXT_TRAJECTORY_PREVIEW.md](docs/NEXT_TRAJECTORY_PREVIEW.md) |
| NEXT model, training, evaluation and compliance code | `src/hexfellow_deploy/next/` |
| Simulator and robot runtime | [Quick start](#quick-start-simulation) and the sections after it |

Related repositories:

- [philiphan0109/factr2_next](https://github.com/philiphan0109/factr2_next): official NEXT training code
- [gong208/hexfellow_FACTR2](https://github.com/gong208/hexfellow_FACTR2): origin of the leader tools; simulation check on the `bimanual-leader` branch
- [RenoZhao19/Hexfellow-Teleop-Leader-Arm-Design](https://github.com/RenoZhao19/Hexfellow-Teleop-Leader-Arm-Design): leader-arm CAD and tripod mount
- [ZiWang1105/hexfellow-deploy-106](https://github.com/ZiWang1105/hexfellow-deploy-106): the Hexfellow runtime this repository is based on

## NEXT hardware push demos

See [NEXT hardware demos](docs/NEXT_HARDWARE_DEMOS.md) for the independent-arm
torque dashboard and fixed-goal admittance through Frank's native POSITION path.
The checkpoint is replaceable; the new compliance loop is offline-tested and
still requires physical validation. Hardware connections observe by default.

## Preview NEXT collection trajectories

Use [the offline trajectory preview](docs/NEXT_TRAJECTORY_PREVIEW.md) to watch
the current direct joint plans in two camera views (`--planned`), or saved
references beside recorded simulation motion. Both provide pause, seeking,
playback speed and episode selection. The exporter opens no devices and does
not run the robot controller: `scripts/preview_next_trajectories.py`.

## Optional leader teleoperation

This checkout includes the leader tools from
[`gong208/hexfellow_FACTR2`](https://github.com/gong208/hexfellow_FACTR2)
at commit `fa20a88970b5867dfec8693fb34c7e321df7e22f`, integrated with this
repository's macOS runtime and NEXT simulation recorder.

Install the optional reader and H5 exporter dependencies with
`uv pip install --python .venv/bin/python '.[leader,next-export]'`.
See [the leader guide](leader_tools/README.md) for calibration and commands.

- Ordinary simulation and collection keep their existing QP controller and gains.
- `bash scripts/leader.sh simulate --live --arms both --leader-mode position`
  explicitly selects direct joint-position MIT targets. This follower is
  **simulation-only**; `--live` reads the physical leader's encoders.
- Encoder mapping changes reference angles, not robot geometry or measured state.
  Position mode bypasses QP trajectory generation and leader-arm predicted-effort
  admission; the shared MuJoCo actuator still integrates motion and limits torque.
  Its gain overrides and optional removal of gravity feedforward change the data
  distribution. Record the chosen mode and gains when comparing NEXT models.
- The original physics-clock `next_data.npz` recording remains available at
  100 Hz. `--record-next` additionally creates backend-clock `next_samples.*`
  logs for H5 export; these have a different command/timing convention and should
  not be silently mixed into the existing audited simulation suites.

Local calibration under `configs/local/leader_arm/` and experiment data under
`runs/` remain local. Following the leader on the real robot is a separate session:
see [docs/LEADER_HARDWARE_TELEOP.md](docs/LEADER_HARDWARE_TELEOP.md).

Deployment runtime for the **Hexfellow Maver X4** mobile manipulator (swerve base, lift,
two 7-DoF arms, GP80 grippers, ZED 2i head camera): robot model, IK, control stack and a
MuJoCo simulator with mouse-draggable IK targets. The same controller drives the
simulator and the real robot; only the device adapters differ.

This macOS adaptation is based on
[`ZiWang1105/hexfellow-deploy-106`](https://github.com/ZiWang1105/hexfellow-deploy-106)
at commit `9ba8ea5f0aa7115a9d2f9b905c8a456904f92dd9`. That handover traces to
`ZiWang1105/hexfellow-deploy` commit `ac7da9d` (2026-10-17). Source attribution,
robot assets and controller contracts remain preserved. The original, more detailed
README is in [docs/DETAILED_README.md](docs/DETAILED_README.md).

**Validation status:** the native Mac port is ready for on-device testing. Linux
headless simulation and portability tests pass; native macOS execution has not
yet been verified. The Linux graphical test rendered correctly and shut down
cleanly, but hit the existing feedback timing limit during sustained operation.
See [the validation record](docs/MACOS_VALIDATION.md) for results and limitations.

## Quick start (simulation)

**Apple Silicon Mac:** install the Xcode Command Line Tools and
[`uv`](https://docs.astral.sh/uv/getting-started/installation/), then use a native
ARM64 terminal. **Ubuntu:** install `build-essential` and `uv`. The setup script
installs Python 3.10 and the pinned simulation/native-build dependencies.

If using a source ZIP, extract it and open Terminal in the project directory
(the folder containing `README.md` and `pyproject.toml`), then start with
`./scripts/setup_sim.sh` below. GitHub's **Code → Download ZIP** normally extracts
as `HexFellow_MacOS_Sim-main`; an earlier download may have a different folder
name. To clone this repository instead:

```bash
git clone https://github.com/RenoZhao19/HexFellow_MacOS_Sim.git
cd HexFellow_MacOS_Sim
./scripts/setup_sim.sh

# Check the actual controller and simulator without opening a window.
.venv/bin/python scripts/smoke_sim.py

# Open the interactive IK window.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/hexfellow-deploy \
  --interactive-ik --no-camera \
  --output "runs/interactive_ik_$(date +%Y%m%d_%H%M%S)"
```

On macOS the command automatically uses MuJoCo's `mjpython` launcher for the
native viewer, while the control and simulator workers use spawned processes.
No Ubuntu VM or XQuartz is needed. See [the Mac guide](docs/MACOS.md) for first-time
setup, troubleshooting and the required interactive acceptance check. The simulation
commands open no hardware.

[CI](.github/workflows/simulation.yml) builds and tests on Ubuntu and an Apple
Silicon macOS runner. Check the actual workflow result for the commit you use;
adding a workflow is not evidence that its jobs or the native viewer have passed.

## 1. Robot model (URDF)

`robot_resources/urdf/`

| File | What it is |
| --- | --- |
| `maver_x4_asm_asm.urdf` | Maver X4 as delivered: base, lift, two 7-DoF arms, no grippers |
| `maver_x4_gp80.urdf` | + a GP80 gripper on each arm |
| `maver_x4_gp80_zed.urdf`, `maver_x4_gp80_zed_<N>deg.urdf` | + the ZED 2i head camera at a pitch of N deg (32/40/42/55) |
| `vendor/hexfellow_gp80/xpkg_urdf_gp80.urdf` | the vendor's GP80 description |

Meshes are in `robot_resources/urdf/meshes/`. Notes:

* The GP80 is a **single rigid body** (`robot_base`, `robot2_base`); the URDF has no finger
  joints. The grippers are driven open/closed by the gripper controller (section 3).
* The URDF has **no TCP frame**: the IK adds it at load time from `tcp_offset_m` in the robot
  model config (`src/hexfellow_deploy/robotics/control/robot_model.py`).
* The default runtime config `configs/hardware/desktop.yaml` uses
  `maver_x4_gp80_zed_40deg.urdf`.

## 2. IK

Differential IK with [Pink](https://github.com/stephane-caron/pink) on Pinocchio, solved as a
QP each control tick, with joint, velocity, acceleration, jerk, effort and self-collision
constraints. Default profile: `x7-gp80-general-trajectory-sim-v2` at 100 Hz (2.0 m/s,
4.0 rad/s target limits).

| Where | What |
| --- | --- |
| `src/hexfellow_deploy/robotics/control/ik_core.py` | the IK controller (entry point) |
| `.../control/qp_pipeline.py`, `posture.py`, `posture_policy.py` | QP tasks and posture regularisation |
| `.../control/self_collision.py`, `collision_kernel.cpp` | self-collision checks (native C++ kernel) |
| `.../control/motion_profile.py`, `target_timing.py` | target trajectories and timing |
| `configs/controller/` | controller profiles (`x7_general_trajectory_sim.yaml`, `umi_pink*.yaml`, ...) |
| `docs/GENERAL_IK.md`, `docs/IK_BENCHMARK.md` | design notes and benchmarks |

## 3. Control stack

```
policy / operator request (paired left/right TCP poses, grippers, base velocity)
  -> IK (PinkIK, above)            joint references
  -> MIT command                   position/velocity/torque + gains per joint
  -> backend process               validation, ownership, command health
  -> device adapter                MuJoCo simulator  |  Hexfellow SDK (real robot)
  <- feedback (encoders, camera)   checked for freshness, order and consistency
```

| Where | What |
| --- | --- |
| `src/hexfellow_deploy/robotics/control/` | MIT commands (`mit.py`, `mit_command.py`), limits (`command_limits.py`), following error, feedback policy, faults |
| `src/hexfellow_deploy/robotics/hardware/` | real robot: SDK endpoint (`hexfellow_endpoint.py`, `x7.py`), whole-body mapping (`whole_body.py`), realtime loop, sessions |
| `src/hexfellow_deploy/backend.py`, `native.py`, `actuation.py`, `control_topics.py` | the process/topic runtime between controller and devices |
| `src/hexfellow_deploy/sim/` | MuJoCo scene builder, sensors, simulated transport |
| `src/hexfellow_deploy/gripper_sdk.py`, `gripper_contract.py` | GP80 open/close control (`docs/GRIPPER_CONTROL.md`) |
| `configs/hardware/`, `configs/robot/`, `configs/scenes/` | runtime, robot and scene configs |
| `docs/ARCHITECTURE.md` | architecture and ownership rules |

## 4. Interactive simulator IK

A MuJoCo window with draggable red TCP targets; the arms follow through the same IK and
control path as the real robot (no policy, no API calls, no hardware):

![Interactive IK in simulation](docs/media/interactive_ik.gif)

*A scripted drag through the same request path as the mouse (red spheres: targets): both
hands up to a work pose, a 6 cm circle, a 30° rotation, both arms together and a fast 10 cm
flick. While a target moves the TCP lags it by up to ~3 cm and settles within ~3-5 mm; at
the end both targets are just beyond reach and the arms hold steadily ~28 mm short.*

To open the window:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/hexfellow-deploy \
  --interactive-ik --no-camera \
  --output "runs/interactive_ik_$(date +%Y%m%d_%H%M%S)"
```

* **Double-click** a red sphere to select the left or right TCP.
* **Ctrl + right-drag** translates it, **Ctrl + left-drag** rotates it.
* **Space** or **R**: hold and reset the handles to the measured TCP poses.
* **Q** or close the window to quit.
* A web dashboard runs at <http://127.0.0.1:8765/>.
* `runs/<name>/interactive.jsonl` records the input, `control.jsonl` the measured and reference motion.

Code: `src/hexfellow_deploy/interactive.py`.

## Real robot

The same mouse dragging on the real robot is `src/hexfellow_deploy/hardware_interactive.py`,
documented in [docs/HARDWARE_INTERACTIVE_IK.md](docs/HARDWARE_INTERACTIVE_IK.md). Hardware runs
need the optional SDK (`uv pip install --python .venv/bin/python -e '.[hardware]'`), a
machine-local deployment config and the explicit flags `--execute --confirm-onsite-ready`.
The configs in this repository are uncommissioned templates; simulation results do not
qualify hardware safety.

Leader teleoperation, the control panel and the NEXT demos drive the real arms through the
SDK's native POSITION mode instead; see [Final project at a glance](#final-project-at-a-glance).

## Tests

The optional SDK is needed for wire-format tests; these tests open no devices.
Use the native rendering backend for your OS:

```bash
uv pip install --python .venv/bin/python 'hex-device==1.4.10'
# macOS: export MUJOCO_GL=cgl
# Linux: export MUJOCO_GL=egl
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest calibration/tests -q
.venv/bin/python scripts/smoke_sim.py --start-method spawn
```

Calibration runs in a separate Python process. Headless tests establish modeled
behavior and process portability; the [manual Mac viewer check](docs/MACOS.md#interactive-acceptance-check)
is still needed to verify native window input and shutdown.

## Licenses

Source lineage and preserved license terms: [NOTICE.md](NOTICE.md), `licenses/`.
