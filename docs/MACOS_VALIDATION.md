# Mac port validation: release candidate

This is a **release candidate for native Apple Silicon simulation and development**.
Native execution and interactive acceptance on the target M2 Max have not yet
been completed. The Linux checks below provide evidence for the port's runtime
and controller changes, but do not establish that the Mac viewer is ready for use.
Physical robot operation remains unqualified.

The port is based on upstream
[`ZiWang1105/hexfellow-deploy-106`](https://github.com/ZiWang1105/hexfellow-deploy-106)
commit `9ba8ea5f0aa7115a9d2f9b905c8a456904f92dd9`. Results below were obtained in
the Linux development environment using the repository's Python 3.10 `.venv`.

## Observed results

| Check | Result | Meaning and limitation |
| --- | --- | --- |
| Final targeted portability tests: runtime, IPC, viewer launcher, rendering selection and standalone behavior | **40 passed in 10.53 s** | Exercises spawn workers, shared memory, foreground lifecycle and platform-specific decisions on Linux; it does not run macOS Cocoa or the Mac dynamic linker. |
| Initial full deployment suite | **526 passed, 3 skipped, 3 failed** | This was not a clean full-suite pass. Failures and reruns are described below. |
| Isolated rerun of the two high-speed MIT cases and two Mac runtime tests | **4 passed in 27.21 s** | These are reruns/subsets, not four additional independent tests or a rerun of the entire suite. |
| Calibration suite, in its own Python process | **221 passed, 4 skipped** | Separate from deployment tests to avoid calibration import setup affecting runtime tests. |
| Real CLI headless simulation, default process startup | **`completed_budget`, no fault** | Controller and simulated actuator backend ran, and both shutdown reports were present. |
| Real CLI headless simulation, forced `spawn` startup | **`completed_budget`, no fault** | Exercises the process startup model used on macOS, with the actual shared controller and simulator on Linux. |
| Linux viewer with foreground execution and spawned workers | **Rendering and cleanup verified; sustained interactive control not qualified** | The controller reported `RuntimeError: Actual plant feedback is stale`. No target drags were performed; full interactive acceptance did not pass. |
| Native Apple Silicon installation, headless execution and viewer | **Not executed** | Requires an actual Mac, including the target M2 Max for interactive qualification. |
| GitHub Actions Ubuntu/macOS ARM64 workflow | **Added, not run** | A workflow file is not evidence of a successful CI result. |
| Physical Hexfellow and camera device operation | **Not qualified** | No hardware qualification is implied by simulator or wire-format tests. |

The test counts describe individual runs and overlap. They must not be summed
into a larger “tests passed” total.

## Full-suite failures and follow-up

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
remains recorded as three failures; no clean subsequent full-suite result is
claimed here.

## Headless and interactive evidence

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
`macos-15` ARM64. Its actual results must be checked after publication. Even
passing headless Mac CI will not replace the M2 Max GUI check or authorize
physical robot deployment.
