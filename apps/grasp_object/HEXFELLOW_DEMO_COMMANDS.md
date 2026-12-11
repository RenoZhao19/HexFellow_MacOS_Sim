# HexFellow demo commands

Command reference for this Mac, checked December 10, 2026. From the HexFellow_MacOS_Sim repository, paste the setup block once in a zsh Terminal tab, then run one demo at a time. The NEXT simulation dashboards and control panel share port 8765 by default. Add `--port 8767` to a second launcher to use both.

```sh
setopt interactive_comments
HEX_SIM="$(git rev-parse --show-toplevel)"
PICKUP="$HEX_SIM/apps/grasp_object"
MAVER_BIN="$HEX_SIM/.venv/bin"
SIM_CKPT="$HEX_SIM/runs/next_training_independent_v5/best.pt"
HW_CKPT="$HEX_SIM/runs/next_hw_20261208_qv/best.pt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

| What you want to show | Where to go |
| --- | --- |
| Push either arm and see NEXT estimate the joint torques, or press a hand against a table | [NEXT force response](#next-force-response) |
| Hold a fixed hand pose, reconfigure the elbow, or yield while following a moving line | [NEXT compliance](#next-compliance) |
| Freeze the trajectory, return to the saved point, then grasp and lift a bottle | [Bottle pickup](#bottle-pickup) |
| Drag the hands, follow a leader, or preview a planned or recorded trajectory | [IK, leader and trajectory demos](#ik-leader-and-trajectory-demos) |
| Replay recorded torque or leader force feedback without devices | [Offline torque and force-feedback replay](#offline-torque-and-force-feedback-replay) |
| Detect a bottle on Mac, plan a physical pickup and compare compliance on/off | [Robot control panel](#robot-control-panel) |
| Start the camera service manually, inspect the physical site or probe NEXT | [Physical grasp from Terminal](#physical-grasp-from-terminal) |
| Play an existing recording or open a result plot immediately | [Saved demos](#saved-demos) |

## NEXT force response

Run from the Mac simulator checkout. The dashboard compares estimated and simulated external **joint torques in Nm**. The push control sets a Cartesian **force in N**.

```sh
cd "$HEX_SIM"

# Interactive push. Wait for Ready, select arm and axis, then hold and release the push button.
.venv/bin/python scripts/next_push_demo.py --checkpoint "$SIM_CKPT" --mode push

# Automatic sequence. Apply 5 N pushes along X, Y and Z on each arm, with releases.
.venv/bin/python scripts/next_push_demo.py --checkpoint "$SIM_CKPT" --mode push --auto --force 5 --duration 46

# Surface contact. Approach the table, press with the right hand and retract.
.venv/bin/python scripts/next_push_demo.py --checkpoint "$SIM_CKPT" --mode surface --surface-arm right --auto --duration 46
```

For an interactive surface run, omit `--auto --duration 46` and click **Run surface sequence**. Use `--surface-arm left` for the other hand. Push mode also accepts `--posture heldout` for the alternate test posture. Open the URL printed in Terminal. Ctrl-C ends an interactive run and saves the recording. Outputs include `push_data.npz`, `summary.json` and torque plots in the new run folder.

## NEXT compliance

In this checkout, the compliance script calls `append(**row)` and stops on the recorder's extra `q_ref` field. Paste this block once per Terminal tab. It copies the launcher to a temporary directory, changes that call to the estimator's existing `append_record(row)` method, and defines `next_compliance` for the commands below. The estimator and controller are loaded from the Mac simulator checkout.

```sh
NEXT_RUNNER_DIR="$(mktemp -d)"
sed 's/estimator[.]append([*][*]row)/estimator.append_record(row)/' \
  "$HEX_SIM/scripts/next_compliance_demo.py" > "$NEXT_RUNNER_DIR/next_compliance_demo.py"
next_compliance() {
  PYTHONPATH="$HEX_SIM/scripts:$HEX_SIM/src" "$HEX_SIM/.venv/bin/python" \
    "$NEXT_RUNNER_DIR/next_compliance_demo.py" --checkpoint "$SIM_CKPT" "$@"
}
```

Choose one experiment. Each opens a browser dashboard and runs 24 simulated seconds. The static, posture and trajectory modes below also completed headless checks on this Mac, each recording 2,400 samples.

```sh
cd "$HEX_SIM"

# Fixed Cartesian goal. Push the right hand, release, and watch it return.
next_compliance --mode static --arm right --auto --duration 24

# Elbow reconfiguration. Push the elbow while the controller maintains the hand goal.
next_compliance --mode posture --arm right --auto --duration 24

# Following trajectory. Push against a moving straight-line target, then recover toward its current position.
next_compliance --mode trajectory --arm right --auto --duration 24

# Comparison A. Follow the same trajectory without an applied push.
next_compliance --mode trajectory --arm right --auto --duration 24 --force 0

# Comparison B. Apply the push with the compliance response disabled. NEXT still records the estimate.
next_compliance --mode trajectory --arm right --auto --duration 24 --disable-compliance
```

For manual control, omit `--auto --duration 24`. Wait for **Ready**, then use **Run demo** or **Hold to push**. Esc releases the push. **Stop / hold** holds the measured pose. Ctrl-C saves and exits. For either NEXT simulation script, add `--headless --fast` to a timed automatic run to collect results without a window. Use `--output runs/NEW_NAME` for a new named folder or accept the timestamped default. Compliance outputs include `compliance_data.npz`, `compliance_summary.png` and `summary.json`.

## Bottle pickup

These simulations run the EE106A controller. It freezes the last planned point during a push and waits for the measured pinch point to return before advancing. The two native demos use an injected push signal and the supplied UMI driver on its software board. The table demo gets depth from the simulated head camera and uses a simulated bottle label.

```sh
cd "$PICKUP"

# Text demo with a push, yield, return, grasp and lift.
python3 -m hexfellow_demo simulate

# Text demo with an uninterrupted approach.
python3 -m hexfellow_demo simulate --no-push

# Short native MuJoCo demo. Watch the stationary-base pickup.
"$MAVER_BIN/mjpython" -m hexfellow_demo.maver_sim --view

# Long native demo. Drive to the table, park, yield during the reach, then grasp and lift.
"$MAVER_BIN/mjpython" -m hexfellow_demo.maver_sim --table --view

# Mirror the table pickup to the left arm.
"$MAVER_BIN/mjpython" -m hexfellow_demo.maver_sim --table --side left --view

# Run without a window and save a plot of measured vs planned pinch position.
"$MAVER_BIN/python" -m hexfellow_demo.maver_sim --plot "pickup_return_$(date +%Y%m%d_%H%M%S).png"

# Export a fresh MP4 of the full table pickup.
"$MAVER_BIN/mjpython" -m hexfellow_demo.maver_sim --table --video "table_pickup_$(date +%Y%m%d_%H%M%S).mp4"
```

Use `--video` on the short run too, or combine `--view --video filename.mp4` to watch the same recorded run. Omit both options for a terminal-only simulation. The viewer opens after the control loop finishes. Close the window to exit. For all pickup flags, including the gripper's local XYZ offset and driver ZIP, run `"$MAVER_BIN/python" -m hexfellow_demo.maver_sim --help`.

**Camera-only YOLO check.** For a shared-memory head RGB-D publisher, run the check on its host using a Python environment that includes both `hexfellow_deploy` (including `posix_ipc`) and `ultralytics`. Replace the run path below.

```sh
cd "$PICKUP"
python -m hexfellow_demo camera --run /path/to/active/run --weights models/yolo11n.pt --label bottle
```

## IK, leader and trajectory demos

```sh
cd "$HEX_SIM"

# Drag the red TCP targets in the MuJoCo viewer.
.venv/bin/hexfellow-deploy --interactive-ik --no-camera --output "runs/interactive_ik_$(date +%Y%m%d_%H%M%S)"

# Run the controller and simulated actuator smoke test without a window.
.venv/bin/python scripts/smoke_sim.py

# View the leader reference pose offline.
bash scripts/leader.sh preview

# Scripted leader motion with both simulated arms. No serial device is needed.
bash scripts/leader.sh simulate --demo --arms both --leader-mode position

# List the ten local trajectory episodes.
.venv/bin/python scripts/preview_next_trajectories.py --data runs/next_varied_v4 --list
```

In the IK viewer, double-click a target, then Ctrl + right-drag to translate or Ctrl + left-drag to rotate. Space resets the handles to the measured hand positions. Q exits. For the leader simulator, choose `--leader-mode qp` for constrained joint tracking or add `--headless` for a terminal run. Replace `--demo` with `--replay /path/to/leader.jsonl` to use a recorded leader input.

To preview a planned trajectory in two views, run the whole block. Change `--episodes 0` to `--all` for the full gallery. Omit `--planned` to compare saved references with the recorded simulation motion.

```sh
cd "$HEX_SIM"
GALLERY="runs/trajectory_preview_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python scripts/preview_next_trajectories.py --data runs/next_varied_v4 --planned --episodes 0 --fps 10 --output "$GALLERY" && open "$GALLERY/index.html"
```

## Offline torque and force-feedback replay

Both commands below use an existing hardware recording as input and run without connecting a robot or leader. Use the hardware-trained checkpoint here.

```sh
cd "$HEX_SIM"
EPISODE="runs/next_hardware_v4_dataset/validation/episode_0000.npz"

# Replay the arm torque dashboard, normally at http://127.0.0.1:8766/.
.venv/bin/python scripts/next_hardware_demo.py --replay "$EPISODE" --checkpoint "$HW_CKPT" --seconds 46

# Show the feedback the leader would receive for an injected 8 Nm torque on joint 2.
bash scripts/leader.sh feedback-replay --recording "$EPISODE" --checkpoint "$HW_CKPT" --push-joint 2 --push-nm 8
```

## Robot control panel

```sh
cd "$HEX_SIM"

# Offline checks for the panel environment, local joint mapping and checkpoint.
bash scripts/setup_panel.sh --check
.venv/bin/python scripts/next_hardware_demo.py --check --checkpoint "$HW_CKPT"

# Start the local panel. Leave the terminal running and open http://127.0.0.1:8765/.
bash scripts/panel.sh
```

| Existing panel demo | Where to start it |
| --- | --- |
| Passive NEXT torque monitor | **Connection** to select and check the devices, then **Compliance → Start monitor → Open the torque display**. |
| Physical joint-space yield and return | **Compliance → Start compliance**, select the yielding arm, wait for **Ready**, then **Start yielding**. This commands the arms. |
| Leader teleoperation and optional force feedback | **Teleop**, select the calibrated leader, then use the **Force feedback** control for the haptic demo. |
| Physical trajectory recording | **Trajectory**, select a completed planned gallery and episode, then use the panel's start-pose and recording workflow. The default gallery was absent at the last local check. |
| Native physical bottle pickup | **Grasp Object** (`/grasp`). Click **Start camera** for the live view. Type `bottle`, click **Detect with YOLO**, then use **Confirm target → Plan trajectory** with calibrated depth. Set **Enable compliance**, review the five on-site checks and click **Start pickup**. **Stop pickup** cancels. Support the object before clicking **Object supported**. |

**Grasp Object** starts the local camera service when requested. The panel finds the bundled app at `$PICKUP` by default. It uses its own `.vision-venv`, `models/yolo11n.pt` and measured `physical_site.local.json`. Set `grasp_site` or `grasp_weights` in `$HEX_SIM/configs/local/panel.json` to use another file. Set `grasp_uvc_calibration` to the absolute path of the measured calibration JSON to enable metric USB stereo. The default `ZED 2i` source supplies 2D preview. The physical workflow uses the calibrated `pick.label` and a parked base. [Mac camera and pickup setup](HARDWARE.md)

For a physical leader driving *simulated* follower arms, use `bash scripts/leader.sh simulate --live --arms both --leader-mode position` from the Mac checkout. The EE106A bottle pickup has its own simulation launcher above. For other physical robot CLI modes, including passive monitoring, held-posture monitoring and joint or hand admittance, use the checkout's operator instructions and site-specific mapping and endpoints. [Hardware demo commands](../../docs/NEXT_HARDWARE_DEMOS.md) · [Leader force feedback](../../docs/LEADER_FORCE_FEEDBACK.md)

## First physical bottle pickup

1. Print the [US Letter bottle target](calibration/bottle-target-letter.pdf) at **Actual Size / 100%**. Check A to B is 16 cm center to center and A to C is 14 cm. Measure the bottle diameter at the intended pinch and the height from its bottom to that pinch. Keep those two values in centimetres.
2. Park the base and lift. To reproduce the tested setup, use the same table location, the **42.2 cm lift encoder reading**, a stable **16.2 cm riser** under the bottle, and the right UMI hand on its documented bracket. Tape the sheet flat and level on the support with its center at the bottle spot and the arrow parallel to the robot's forward direction. Leave the bottle off during the capture.
3. From the center of the front-left steering pivot, measure the forward, right and up offsets to tag A's center. Repeat independently for tag D. Use signed centimetres (left, back and down are negative). Forward and right are horizontal components, and up is the difference in heights between the two centers. Record **six numbers**. The sheet locates B and C; D checks the result. Stop the panel camera if it is streaming, then take the synchronized pair with the ZED on the Mac. This capture reads the lift and takes images.

```sh
cd /Users/renofbi/Desktop/Hexfellow/HexFellow_MacOS_Sim/apps/grasp_object
survey="runs/table-survey-$(date +%Y%m%d_%H%M%S)"
../../.venv/bin/python -m hexfellow_demo.survey_pose capture "$survey" --factory ../../configs/local/SN32701991.conf --read-lift
```

4. Run the following shell block in the same terminal. Enter the signed measurements in the order requested. For the solver, use the lab's allowable localization error for this grasp and the optical depths already verified for this demo setup. Tape distance along a slanted ray and optical depth are different quantities.

```sh
printf 'Tag A in cm (forward right up): '; read -r af ar au
printf 'Tag D in cm (forward right up): '; read -r df dr du
../../.venv/bin/python -m hexfellow_demo.survey_sheet "$survey" --a-cm "$af" "$ar" "$au" --d-cm "$df" "$dr" "$du"
printf 'Allowed position error in mm: '; read -r tolerance
printf 'Verified near and far optical depths in metres: '; read -r near_z far_z
../../.venv/bin/python -m hexfellow_demo.survey_pose solve "$survey" --max-error-mm "$tolerance" --verified-depth-range-m "$near_z" "$far_z" --output "$survey/calibration.json"
```

5. Review the measured versus predicted result for D. If the solver reports a failure, recheck print scale, sheet alignment, pivot datum and the two measurements before taking a fresh capture. Once reviewed, point `grasp_uvc_calibration` in `configs/local/panel.json` at the absolute path of the new `calibration.json` and restart the panel.
6. Put the bottle on the printed center. In robot-base axes, the intended pinch is **8 cm forward, 7 cm left, and the measured pinch height up** from tag A. Detect the bottle in the calibrated view. Set `pick.grasp_offset` to the intended pinch minus the detected surface point, in base-frame metres. For this fixed setup, check that a **fresh** plan puts the jaws at that measured center and height. Detection on the new sheet and a new IK pass verify whether the recorded setup still fits.
7. Finish the site settings for the actual right hand. The template includes the UMI CAD geometry. Record the mounted board UID and shear direction, verified bottle opening/closing angles, pinch workspace, motion and force settings. Use the lab's measured values. The tested approach pitch for the recorded setup is `-50` degrees, and its pregrasp is 8 cm above the grasp. The panel's **Plan trajectory** previews the complete path. Its **Start pickup** executes the whole cycle; it has no hover-only button. Check the measured grasp XYZ, path clearance, and confirmed grip before lifting. The controller checks both pads at contact. [Site settings and driver checks](HARDWARE.md)

```sh
# From apps/grasp_object; preserve existing settings.
cp -n physical_site.example.json physical_site.local.json
../../.venv/bin/python -m hexfellow_demo.real_pick check --site physical_site.local.json
```

In **Grasp Object**, click **Detect with YOLO → Confirm target → Plan trajectory**. After a successful physical plan, select the compliance setting, complete the on-site checks, and click **Start pickup**.

## Replay the recorded bottle with the UMI gripper

Run from the repository root while the hardware is away. The input contains the recorded stereo point and arm and lift encoders. The replay checks the initial reach, searches for a reachable setup and saves its results in a new directory.

```sh
cd apps/grasp_object
../../.venv/bin/python -m hexfellow_demo.replay_reach runs/umi_v11_bottle/recording.json --output runs/umi_bottle_replay_01
```

## One-shot URDF trajectory preview

With the base parked and a bottle visible, run this from the repository root. It reads the current lift, both X7 arm encoders and a fresh stereo detection. The check uses the original 40° camera frame and the selected UMI v1.1 nominal pinch point, holds the initial wrist orientation and tests the requested waypoints offline. It writes the selected camera image, the encoder and vision inputs, a JSON trajectory and a plot in a new run directory. The result records any waypoint the solver could not reach. The arm and gripper stay stationary.

```sh
cd apps/grasp_object
env NO_PROXY='*' no_proxy='*' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ../../.venv/bin/python -m hexfellow_demo.nominal_trial --side right --label bottle
```

## Physical grasp from Terminal

Use the setup variables at the top of this file. The panel is the default way to run a grasp. For camera setup or a standalone session, these commands use the same physical adapters.

```sh
cd "$PICKUP"
# Create a local site file once, preserving an existing one. Fill the measured values before attempting pickup.
cp -n physical_site.example.json physical_site.local.json

# List external Mac cameras and their native resolutions.
.vision-venv/bin/python -m hexfellow_demo.remote_camera devices

# Inspect site settings, installed modules, arm mapping, NEXT checkpoint and USB identities.
"$HEX_SIM/.venv/bin/python" -m hexfellow_demo.real_pick check --site physical_site.local.json

# Observe real X7 encoder/effort feedback with both arms still through NEXT bias capture.
"$HEX_SIM/.venv/bin/python" -m hexfellow_demo.physical_probe --site physical_site.local.json --seconds 30
```

To manage the camera service manually, choose one command and leave its Terminal running. Use **Start camera** on the panel for a live image and **Detect with YOLO** for a labeled snapshot. Only one service can listen on the default loopback port 8769 at a time. Replace measurement and run paths with your files.

```sh
cd "$PICKUP"
# Mac USB camera and YOLO labels on a 2D image.
.vision-venv/bin/python -m hexfellow_demo.remote_camera serve --uvc-device "ZED 2i" --weights models/yolo11n.pt

# Mac stereo depth, using the installed camera's measured optics and base transform.
.vision-venv/bin/python -m hexfellow_demo.remote_camera serve --uvc-calibration /path/to/measured-stereo.json --weights models/yolo11n.pt

# An existing physical deployment's registered RGB-D topic, on the publisher host.
python -m hexfellow_demo.remote_camera serve --run /path/to/active/hardware/run --weights /path/to/yolo11n.pt

# Direct camera on a ZED SDK host, at the measured lift height.
python -m hexfellow_demo.remote_camera serve --zed-calibration /path/to/measured-head.json --weights /path/to/yolo11n.pt
```

For a service on another computer, forward its loopback port with `ssh -N -L 8769:127.0.0.1:8769 user@camera-host` on the Mac. For a metric camera-only check of a fixed-lift source, supply the actual measured height in metres with `.vision-venv/bin/python -m hexfellow_demo.remote_camera probe --label bottle --lift-m HEIGHT`. For a deployment's encoder-matched RGB-D topic, omit `--lift-m`.

For a physical run outside the panel, keep the metric camera service available and park the base at the table. Use one mode per run. After the preflight, verify the target and on-site conditions, then type `START` at the terminal. `STOP` or Ctrl-C requests a stop. Once the bottle is supported, type `SUPPORTED` when prompted.

```sh
cd "$PICKUP"
# Follow, yield after a confirmed push, return to the saved reference, then resume.
"$HEX_SIM/.venv/bin/python" -m hexfellow_demo.real_pick execute --site physical_site.local.json --compliance on

# Follow the same approach. A confirmed push stops the pickup.
"$HEX_SIM/.venv/bin/python" -m hexfellow_demo.real_pick execute --site physical_site.local.json --compliance off
```

These commands open physical devices on a configured setup. Recorded and software tests cover encoder-to-pinch FK, IK tracking, recovery, force estimation and gripper logic. Physical depth accuracy, contact thresholds and the installed tool geometry require lab measurements. [Hardware details](HARDWARE.md)

## Saved demos

Each line opens one existing result on this Mac.

```sh
open "$PICKUP/mujoco_table_pickup.mp4"
open "$PICKUP/mujoco_pickup.mp4"
open "$PICKUP/demo_return.png"
open "$HOME/Desktop/Mujoco NEXT Pipline Verified 4k.mov"
open "$HOME/Desktop/fixed cartesian compliance 2.mov"
open "$HOME/Desktop/following trajectory compliance 2.mov"
open "$HEX_SIM/runs/next_push_independent_v5/torque_magnitude.png"
open "$HEX_SIM/runs/next_table_independent_v5_take1/torque_magnitude.png"
open "$HEX_SIM/runs/compliance_static_take1/compliance_summary.png"
open "$HEX_SIM/runs/compliance_line_take1/compliance_summary.png"
```

**Keeping this file current.** When a demo changes, update its command, working directory, checkpoint or input, and saved output here. The Mac simulator checkout was at `f0d94d4` when these entries were checked. To see the installed NEXT options, run the following from that checkout.

```sh
cd "$HEX_SIM"
.venv/bin/python scripts/next_push_demo.py --help
.venv/bin/python scripts/next_compliance_demo.py --help
bash scripts/leader.sh --help
```
