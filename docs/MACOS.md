# Run HexFellow_MacOS_Sim on an Apple Silicon Mac

This macOS adaptation updates the existing PinkIK controller's runtime, native collision kernel and MuJoCo
simulator for native macOS. An M2 Max runs the ARM64 Python packages directly. The
interactive viewer uses MuJoCo's native `mjpython` UI launcher; no Ubuntu VM or
XQuartz is required.

This is a release candidate. See the [validation report](MACOS_VALIDATION.md)
for completed checks, the unresolved Linux viewer stale-feedback fault, and
the native M2 Max acceptance work still required.

## Install

1. Open **Terminal** normally, with “Open using Rosetta” disabled. `uname -m`
   should print `arm64`.
2. Install Apple's compiler tools if they are not already installed:

   ```bash
   xcode-select --install
   ```

   Finish the macOS installer before continuing. If the tools are already installed,
   macOS will say so.
3. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/). If
   [Homebrew](https://brew.sh) is already installed, use:

   ```bash
   brew install uv
   ```

4. Clone the repository and run setup:

   ```bash
   git clone https://github.com/RenoZhao19/HexFellow_MacOS_Sim.git
   cd HexFellow_MacOS_Sim
   ./scripts/setup_sim.sh
   ```

   If you already cloned the repository or downloaded a source ZIP, use that
   existing project folder instead. Open Terminal in the folder containing
   `README.md` and `pyproject.toml`, then run `./scripts/setup_sim.sh`.
   GitHub's **Code → Download ZIP** normally extracts as
   `HexFellow_MacOS_Sim-main`; an earlier download may have a different folder
   name. The GitHub repository name does not rename an existing local folder.

   Setup creates `.venv` with Python 3.10, installs pinned native ARM64 packages,
   and compiles `_hexfellow_collision_kernel`. It uses Eigen headers supplied by
   the Python build dependencies, so a separate Homebrew Eigen installation is
   unnecessary. Keep this checkout in place: the runtime loads its robot assets
   and configurations from the checkout.

## Check the simulator

From the project directory:

```bash
.venv/bin/python scripts/smoke_sim.py
```

This launches the real shared controller and simulated actuator backend, submits
the repository's paired-target fixture, and checks clean shutdown plus generated
and accepted actuator references. Success prints `"status": "completed_budget"`
and an output directory containing diagnostics. It opens no robot connections.

The same check can explicitly exercise macOS-style process startup on Linux:

```bash
.venv/bin/python scripts/smoke_sim.py --start-method spawn
```

## Open the interactive window

Use a locally logged-in desktop terminal:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/hexfellow-deploy \
  --interactive-ik --no-camera \
  --output "runs/interactive_ik_$(date +%Y%m%d_%H%M%S)"
```

The CLI automatically restarts under `.venv/bin/mjpython` on macOS. The viewer
runs in that parent interpreter, while the controller, physics and dashboard run
in separate spawned processes. Keep Terminal open while using the simulator.

| Input | Result |
| --- | --- |
| Double-click a red sphere | Select the corresponding hand target |
| Ctrl + right-drag | Translate the target |
| Ctrl + left-drag | Rotate the target |
| Space or R | Hold and reset targets to measured hand poses |
| Q or close the window | Stop the viewer and runtime |

A mouse with a right button is easiest. The dashboard is at
<http://127.0.0.1:8765/>. Each run writes its own directory under `runs/`.

## Interactive acceptance check

Native macOS window behavior must be checked on a Mac. Automated Linux tests,
platform mocks and headless macOS CI do not establish Cocoa window behavior.

1. Run the launch command and confirm the robot and both red targets appear.
2. Select each red sphere in turn and move it a few centimeters. Confirm the
   matching arm follows and the other target remains independently selectable.
3. Rotate a target, then press R. Confirm the handles return to measured poses.
4. Close the window. Confirm the shell prompt returns and `run.json` reports
   `viewer_closed` with no fault and `shutdown_reports_present: true`.
5. Launch again with a new output name. Confirm no leftover-process or
   shared-memory error appears.

Record macOS version, Mac chip, commit, and the run directory when reporting a
problem. The historical animation in the README is upstream evidence, not a
recording of this Mac port.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `uv: command not found` | Install uv, reopen Terminal, then rerun setup. |
| `xcrun` or compiler error | Finish `xcode-select --install`, then rerun setup. |
| Architecture is `x86_64` on an M-series Mac | Disable Rosetta for Terminal and create the environment from a native ARM64 terminal. Do not copy a Linux or Intel `.venv`. |
| `MUJOCO_GL=egl` or a PyOpenGL platform error | Run `unset MUJOCO_GL PYOPENGL_PLATFORM`, then relaunch. macOS defaults to CGL. |
| `launch_passive` asks for `mjpython` | Use the project CLI above. For an explicit launch, use `.venv/bin/mjpython -m hexfellow_deploy.cli` with the same flags. |
| `Address already in use` for the dashboard | Close the earlier run or add `--set interface.dashboard.port=8766`. |
| Output directory already exists | Use a new `--output` path; existing run evidence is never overwritten. |
| Backend/controller fault or startup timeout | Inspect `run.json`, `component_health.json`, `control_final.json` and `backend_final.json` in the run directory. Share the error before changing limits. |

## What changed and what is verified

| Area | Mac adaptation |
| --- | --- |
| Installation | Native ARM64 Python and wheels; portable Eigen/header discovery and native-library search paths |
| Process startup | Spawn-compatible supervisor, worker objects and shared-memory attachment |
| Shared memory | macOS-length IPC names and bounded semaphore acquisition |
| Scheduling diagnostics | Linux-only affinity/scheduler calls are optional on macOS |
| Interactive display | Native `mjpython` dispatcher and a foreground viewer; no X11 display requirement |
| Simulated camera/calibration | Native CGL backend on macOS; Linux retains EGL |

The GitHub workflow builds on Ubuntu and `macos-15` ARM64, runs runtime/controller
and calibration suites in separate processes, and executes default/spawn smoke
checks. Consult the workflow's actual result for the selected commit. Native Mac
UI input, camera output, performance and physical robot operation need their own
validation; this guide does not claim those checks have passed.

Some hosted macOS runners cannot provide the accelerated CGL pixel format
requested by MuJoCo 3.10 (including 4x multisampling). The macOS CI job probes
that context in a separate process. Only a confirmed `CGLChoosePixelFormat:
invalid pixel format` skips the four calibration tests that render images;
the job prints the reason. Other probe errors still fail, and a working context
runs all four tests. Linux EGL CI and local Mac runs never use this exception.
Those four skips do not verify native Mac camera rendering or the GUI.

The project keeps its existing IK, feedback validation, actuator limits and
explicit hardware authorization requirements. This port targets local simulation
and development. Physical Hexfellow deployment and ZED/RealSense device SDKs are
not validated on macOS by these changes.

References: [MuJoCo Python viewer](https://mujoco.readthedocs.io/en/3.10.0/python.html#passive-viewer),
[Python multiprocessing](https://docs.python.org/3.10/library/multiprocessing.html#contexts-and-start-methods),
[GitHub runner architectures](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).
