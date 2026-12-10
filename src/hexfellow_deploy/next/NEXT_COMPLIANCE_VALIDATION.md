# MuJoCo compliance validation — 2026-12-06

Implementation checked against repository main `9a52d3b0c36da0cf797e460f02d0df86d0dff95f`.
All results below use a separately trained local independent-arm q/qdot checkpoint
(`runs/compliance_smoke_training/best.pt`), not Reno's saved final checkpoint.
The small test checkpoint was trained for five epochs and selected at epoch three
(validation RMSE 0.1133 Nm). These results verify this simulation implementation;
they are not hardware performance claims or a performance prediction for other weights.

The controller used only measured encoder histories and NEXT residuals. Known
MuJoCo push torque was reserved for evaluation and plots. The mobile base was
physically welded to world. Control was 100 Hz, using the previous recorded
estimator sample. Final runner thresholds are 1.00 Nm on / 0.60 Nm off.

| Scenario | Observed right-arm behavior |
|---|---|
| 15 N fixed-goal push, abrupt release | Peak hand displacement 110.18 mm; returned within 2 mm in 0.98 s after release; final position error 0.445 mm and orientation error 0.064 degrees. |
| 8 N elbow push, posture mode | Maximum hand position error 3.054 mm; final error 0.214 mm and 0.407 degrees. Retained joint-configuration change 0.387 rad in seven-joint L2 norm. |
| 8 N push during moving trajectory | Peak tracking error 74.31 mm; returned within 2 mm in 0.27 s after the scripted force finished ramping down. Maximum error after 15.5 s was 0.794 mm through the remaining 30 s run. |
| Undisturbed trajectory baseline | Peak position error 1.275 mm. Maximum bias-corrected estimated torque norm was 0.786 Nm, motivating the final 1.00 Nm activation threshold. |

No motor saturation or unintended contact was recorded in those checks.
Reference limiting did activate during the strong fixed-goal and posture tests
(62 and 183 recorded samples, respectively). These are reference limits, not
guarantees on physical contact force. The untouched arm stayed near its normal
0.315 mm position error. The trajectory run had no feedback activation after
15.5 s. The fixed-goal abrupt-release test replaced only the scripted force's
ramp function with a step; the controller and model were unchanged.

Results are stored in the working copy under:

- `runs/compliance_abrupt_static_checked/`
- `runs/compliance_posture_checked/`
- `runs/compliance_trajectory_checked/`
- `runs/compliance_free_baseline_final/`

Each includes synchronized `compliance_data.npz`, `summary.json`, and a plot.
`compliant_tcp` is the target issued at `controller_timestamp_s`; measured pose
and nominal desired pose are recorded at `time_s`, one control cycle later.

## Automated and browser checks

64 tests passed: controller dynamics, nullspace behavior, bounds, gate hysteresis,
command ownership and expiry, Hold behavior, serialization, standalone imports,
and the existing MIT simulation checks.

The final actual browser integration checked a rendered MuJoCo frame, Run,
manual elbow push and release, Stop/Hold, displayed torque norms against state,
desktop and mobile layouts, no JavaScript errors, and clean process exit with
valid saved JSON. Evidence is under `runs/compliance_browser_checked/`.

## Limits of this evidence

Only the nominal starting configuration, one short trajectory, selected push
directions, and the stated checkpoint were evaluated. Pose hold is approximate.
The torque threshold deliberately sacrifices weak-contact sensitivity. Raw NEXT
plots remain unfiltered and are not zeroed when feedback is gated. Further
testing is needed for other poses, loads, contact directions, and real hardware.
