# Mac port validation: release candidate

This is a **release candidate for native Apple Silicon simulation and development**.
Native installation and binary imports have now passed on a macOS ARM64 CI
runner. Its initial deployment test run found two failures; the corrections
below await a new CI result. Interactive acceptance on the target M2 Max and
physical robot operation remain unqualified.

The port is based on upstream
[`ZiWang1105/hexfellow-deploy-106`](https://github.com/ZiWang1105/hexfellow-deploy-106)
commit `9ba8ea5f0aa7115a9d2f9b905c8a456904f92dd9`. Each result below identifies
its execution environment; Python 3.10 is used throughout.

## Initial native CI result and corrections

[Workflow run 45483683157](https://github.com/RenoZhao19/HexFellow_MacOS_Sim/actions/runs/45483683157)
tested commit `00477388788723eba8b4dc2aed17ad2a47bce24b` on November 24, 2026.
The Ubuntu job passed. The [macOS job](https://github.com/RenoZhao19/HexFellow_MacOS_Sim/actions/runs/45483683157/job/138763266260)
ran on macOS 15.8.2, ARM64:

| Check | Observed result |
| --- | --- |
| Native setup and collision-kernel build | Passed |
| ARM64 architecture assertion and native imports | Passed: MuJoCo 3.10.0, Pinocchio 2.7.0, HPP-FCL 2.4.4 |
| Deployment tests | **529 passed, 4 skipped, 2 failed in 127.27 s** |
| Calibration and default/spawn CLI smoke steps | Not reached because deployment tests failed |
| Native interactive viewer and target M2 Max | Not tested by this CI run |

The two failures were:

- **Reference-publication contention test:** its sleeping reader thread was not
  guaranteed to release the semaphore inside the production 100 ms reference
  lease. The correction synchronizes release with the first observed failed
  publication. It still uses a real semaphore, verifies the identical pending
  reference and timestamps, and retains the separate wedged/deadline tests.
  Feedback-contention and component-liveness tests similarly use bounded,
  explicit synchronization rather than an assumed thread wakeup time.
- **Simulated startup lift:** at its unchanged 25-second deadline the lift was
  still at approximately 0.31977 m instead of the 0.300 m target. Relative sleeps
  in the physics loop accumulated ordinary macOS wakeup overshoot, slowing
  simulated motion against the controller's wall clock. The correction uses
  absolute step deadlines and unchanged 2 ms MuJoCo steps, checks cancellation
  between catch-up steps, and faults if backlog exceeds 100 ms. New deterministic
  tests exercise coarse wakeups, excessive backlog and cancellation.

These changes do not increase the publication lease, relax feedback freshness,
change lift speed/arrival limits, skip failed tests, or alter hardware timing.
Local targeted checks and a spawned CLI smoke run passed after the corrections;
the new native CI result is **pending at the time of this commit**. Check
[Actions](https://github.com/RenoZhao19/HexFellow_MacOS_Sim/actions) for the actual
result of the correction commit. A passing unit suite will not by itself verify
headless CLI operation, a native GUI session or physical robot behavior.

## Earlier Linux development results

| Check | Result | Meaning and limitation |
| --- | --- | --- |
| Final targeted portability tests: runtime, IPC, viewer launcher, rendering selection and standalone behavior | **40 passed in 10.53 s** | Exercises spawn workers, shared memory, foreground lifecycle and platform-specific decisions on Linux; it does not run macOS Cocoa or the Mac dynamic linker. |
| Initial full deployment suite | **526 passed, 3 skipped, 3 failed** | This was not a clean full-suite pass. Failures and reruns are described below. |
| Isolated rerun of the two high-speed MIT cases and two Mac runtime tests | **4 passed in 27.21 s** | These are reruns/subsets, not four additional independent tests or a rerun of the entire suite. |
| Calibration suite, in its own Python process | **221 passed, 4 skipped** | Separate from deployment tests to avoid calibration import setup affecting runtime tests. |
| Real CLI headless simulation, default process startup | **`completed_budget`, no fault** | Controller and simulated actuator backend ran, and both shutdown reports were present. |
| Real CLI headless simulation, forced `spawn` startup | **`completed_budget`, no fault** | Exercises the process startup model used on macOS, with the actual shared controller and simulator on Linux. |
| Linux viewer with foreground execution and spawned workers | **Rendering and cleanup verified; sustained interactive control not qualified** | The controller reported `RuntimeError: Actual plant feedback is stale`. No target drags were performed; full interactive acceptance did not pass. |
| Physical Hexfellow and camera device operation | **Not qualified** | No hardware qualification is implied by simulator or wire-format tests. |

The test counts describe individual runs and overlap. They must not be summed
into a larger “tests passed” total.

## Earlier local full-suite failures and follow-up

Two failures were in the inherited
`test_integration_profile_motion_then_physical_stop` cases at 500 Hz and 600 Hz.
The loaded full-suite run exceeded their 20 ms controller deadline. Both exact
cases passed when rerun in isolation. This establishes that the failures were
not reproduced in that rerun; it does not establish reliable timing under load
or on the M2 Max. Controller deadlines and safety limits were not relaxed to
make these checks pass.

The third failure was in the spawned-worker/foreground lifecycle test while
test collection and edits overlapped. That race was corrected, and the runtime
tests and final targeted portability run passed. The original full-suite result
remains recorded as three failures. It is a historical local run, separate from
the later Ubuntu CI pass reported above.

## Earlier local headless and interactive evidence

The local `runs/ci-default/run.json` recorded 171 controller ticks and
`runs/ci-spawn/run.json` recorded 195. Both reported:

```json
{
  "status": "completed_budget",
  "fault": null,
  "backend": "simulation",
  "policy_calls": 0,
  "report_errors": [],
  "shutdown_reports_present": true,
  "native_qualified": false
}
```

The smoke wrapper also checks that actuator references were generated and
accepted. These short controller diagnostics do not demonstrate successful
grasping, sustained timing performance, or hardware behavior. The separate
offline task evaluation's `accepted` field is not the actuator-acceptance count
and is not an acceptance criterion for this smoke test.

The latest local foreground/spawn viewer run,
`runs/foreground-viewer-final/run.json`, reported:

```json
{
  "status": "error",
  "fault": "RuntimeError: Actual plant feedback is stale",
  "termination": {"reason": "viewer_closed"},
  "shutdown_reports_present": true
}
```

The robot window was visibly rendered. Pressing Q shut down cleanly: all four
child processes exited with code 0, the foreground viewer was marked stopped,
and shutdown reports were present. No leaked process or interrupt traceback was
observed in this final run. These results verify rendering and cleanup for that
Linux run, not sustained interactive control.

The faulting feedback sample was approximately 128.43 ms old, exceeding the
configured 100 ms freshness limit. Recorded lock time was about 0.252 ms while
the controller had a roughly 128 ms gap. The run recorded 1,258 compute-budget
overruns across 2,057 control ticks over approximately 31.24 seconds. Those
measurements are consistent with a host scheduling stall, but the cause has not
been established. No target drags were performed.

The stale-feedback fault means the interactive acceptance check **did not pass**.
Investigate the fault and check the full move/rotate/reset/close/relaunch sequence
on the target Mac. Do not remove the feedback freshness check to treat this run
as successful.

Run directories and temporary test logs are local development evidence and are
not included in the Git repository. Preserve the output directories from any
reproduction when reporting a problem.

## Reproduce the checks

Follow [Mac setup](MACOS.md#install), then run commands from the checkout root.
Choose the rendering backend before running tests:

```bash
# On macOS:
export MUJOCO_GL=cgl
# On Linux, use this instead:
# export MUJOCO_GL=egl

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
uv pip install --python .venv/bin/python 'hex-device==1.4.10'

# Targeted portability checks.
.venv/bin/python -m pytest -q \
  tests/test_macos_runtime.py tests/test_macos_ipc.py \
  tests/test_viewer_launcher.py tests/test_platform_rendering.py \
  tests/test_standalone.py

# Full deployment suite, then calibration in a separate process.
.venv/bin/python -m pytest tests -q
.venv/bin/python -m pytest calibration/tests -q

# Isolate the timing-sensitive cases and runtime lifecycle tests if needed.
.venv/bin/python -m pytest -q \
  tests/robotics/test_mit_feedback.py::test_integration_profile_motion_then_physical_stop \
  tests/test_macos_runtime.py

# Actual CLI controller/simulator checks; each creates a new run directory.
.venv/bin/python scripts/smoke_sim.py
.venv/bin/python scripts/smoke_sim.py --start-method spawn
```

For the native viewer:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/hexfellow-deploy \
  --interactive-ik --no-camera \
  --output "runs/interactive_ik_$(date +%Y%m%d_%H%M%S)"
```

Complete every step of the [interactive acceptance check](MACOS.md#interactive-acceptance-check)
on the M2 Max, inspect the resulting `run.json`, and record the commit, macOS
version and chip. A fault-free headless run and a visible window are separate
checks; neither replaces successful native interactive operation.

The [CI workflow](../.github/workflows/simulation.yml) targets Ubuntu and
`macos-15` ARM64. Check its actual results for the commit you use. Even
passing headless Mac CI will not replace the M2 Max GUI check or authorize
physical robot deployment.
