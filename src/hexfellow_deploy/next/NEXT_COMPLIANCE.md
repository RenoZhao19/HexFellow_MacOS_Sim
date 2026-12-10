# NEXT compliance experiments in MuJoCo

This demo uses your independent-arm NEXT checkpoint to change the robot's
motion references in response to estimated external torque. The existing
constrained IK and MIT servo execute those references. This is a simulation
exercise, not a commissioned hardware controller.

## What external-torque estimation adds

A robot does not need external-force estimation to know how to turn its motors.
Position and velocity feedback already let a controller calculate corrective
torque. Direct torque-controlled impedance can also make a robot compliant
without an external-force sensor; see [Franka's official Cartesian impedance
example](https://frankarobotics.github.io/libfranka/0.16.1/cartesian_impedance_control_8cpp-example.html).

Here, NEXT estimates which part of measured motor effort is unexplained by free
motion. The **outer admittance controller** uses that estimate to move the
commanded hand target, so the existing position controller follows the push.
The inner motor loop is PD plus gravity/feedforward compensation. We do not add
integral action: accumulating error while somebody restrains the robot can make
the release response worse.

The plotted reaction residual is `motor torque - predicted free-motion torque`.
The controller uses its negative, representing torque **on the robot**, with a
fixed startup bias correction. Both plots retain the raw residual.

## Spring, damping, and posture

The virtual hand displacement obeys

\[
M\,\delta\ddot{x}+D\,\delta\dot{x}+K\,\delta x=\hat F_{ext}.
\]

Stiffness determines how far the hand yields; damping dissipates motion.
Returning quickly with little oscillation requires sufficient damping, not
very low damping. Defaults use damping ratio 1 (critical damping for the
isolated virtual dynamics). That does not guarantee stability of the complete
robot, estimator, and delayed servo loop.

For posture changes, the goal is the original **hand pose**, not every original
joint angle. A seven-joint arm maintaining six-dimensional hand pose usually has
one redundant direction: several joints move together. A nullspace spring back
to the starting posture would undo the behavior you requested. This controller
instead damps redundant motion and retains its adapted posture preference in
**posture mode**. The fixed-goal and trajectory modes use the task component
of estimated torque and keep the startup posture preference.

## Install

Add these three files to your repository:

| File | Destination |
|---|---|
| `compliance.py` | `src/hexfellow_deploy/next/compliance.py` |
| `next_compliance_demo.py` | `scripts/next_compliance_demo.py` |
| `next_compliance_ui.py` | `scripts/next_compliance_ui.py` |

Keep the previously updated `scripts/next_push_demo.py` and independent-model
modules: the new runner imports their checkpoint/inference code. Use the
schema-3 position/velocity checkpoint; no new training is required to try this.

## Run the three demos

The checkpoint pathname below is an example. Use the **same independent-arm
`best.pt` that you currently use in the push demo** if you saved it elsewhere.
From the repository root, activate your environment:

```bash
source .venv/bin/activate
```

**1. Fixed hand goal: yield, release, return.**

```bash
python scripts/next_compliance_demo.py \
  --checkpoint runs/next_training_independent_v5/best.pt \
  --mode static --arm right \
  --output runs/compliance_static_take1
```

**2. Elbow reconfiguration while maintaining the hand pose.**

```bash
python scripts/next_compliance_demo.py \
  --checkpoint runs/next_training_independent_v5/best.pt \
  --mode posture --arm right \
  --output runs/compliance_posture_take1
```

This applies a physical simulated point force at the elbow/link. Only the
estimated torque projected into the hand Jacobian's nullspace changes the
posture reference; the hand goal stays fixed. Finite servo stiffness and
estimation error can still produce hand motion, which the display measures.

**3. Moving hand trajectory: yield, then recover toward its current goal.**

```bash
python scripts/next_compliance_demo.py \
  --checkpoint runs/next_training_independent_v5/best.pt \
  --mode trajectory --arm right \
  --output runs/compliance_trajectory_take1
```

Open the printed URL, normally `http://127.0.0.1:8765`. Leave the robot
undisturbed for the initial three simulation seconds and wait for **Ready**.
Start your screen recording, then click **Run demo**. The default run waits for
you; it does not start the sequence immediately. The automatic push is 8 N.
You can also select arm, direction, and hand/elbow location, then **Hold to push**.

**Release push / Esc** removes the disturbance. **Stop / hold** latches the
current measured hand goals and stops the trajectory; click **Run demo** to
resume. Press **Ctrl-C** in the terminal to save and exit. Every run needs a new
output folder. Change `--arm right` to `--arm left` for the other side.

For an unattended repeatable run, append `--auto --duration 24`. To compare the
same scenario without the new feedback, use a separate output folder and append
`--disable-compliance`.

## What is filtered, limited, and measured

The runner freezes a per-joint median bias from startup interval **[1, 3) s**.
Each arm's bias-corrected estimated-torque norm is filtered and opens feedback
at **1.00 Nm**, closing at **0.60 Nm**. This hysteresis suppresses weak contacts
as well as estimator errors; persistent bias can keep an already-open gate
active. These are experimental settings, not a calibrated contact detector.
Use `--gate-on` and `--gate-off` to adjust these thresholds for your checkpoint;
first check an undisturbed trajectory with `--force 0`. Raw torque comparison
plots are not gated or bias-subtracted. MuJoCo force, contact, and base truth are
used only for rendering and evaluation, never as controller inputs.

Defaults: translation 1.5 kg, 100 N/m, approximately 24.5 Ns/m damping;
rotation 0.12 kg·m², 8 Nm/rad. Reference bounds are 10 cm translation,
0.25 rad rotation, 0.20 m/s, and 0.60 rad/s. Nullspace speed is bounded at
0.25 rad/s in joint-vector norm, with each joint preference restricted to
±0.60 rad around startup and its joint limits. Equivalent-wrench input bounds
are 15 N and 2 Nm. **These are controller/reference bounds, not physical
contact-force caps.** An equivalent TCP wrench does not uniquely locate a
push elsewhere on the arm.

A run-specific profile retains existing motor gains and hard limits while
allowing the mode-specific posture preference. A MuJoCo weld physically anchors
the mobile base for this arm experiment; normal repository scenes are unchanged.

Inspect `compliance_data.npz`, `summary.json`, and `compliance_summary.png` for
goal return, retained posture, trajectory recovery, and untouched-arm response.
Assess orientation, overshoot, residual bias, and limit/saturation flags too;
a good free-motion RMSE alone does not establish good closed-loop compliance.
