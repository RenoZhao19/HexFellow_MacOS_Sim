# Physical pickup on the Maver X4

The Mac panel's fifth tab, **Grasp Object**, uses a ZED 2i, the two X7 arm encoders, the Theta lift encoder, NEXT and the USB UMI gripper. The operator parks the base at the table, checks the mounted tool, and clears the planned approach. One X7 reaches with the configured approach pitch, the second holds position, and the lift is monitored throughout. Autonomous driving to the table is available in the MuJoCo demo.

## Run from the Mac panel

1. From the HexFellow_MacOS_Sim repository root, run `bash scripts/panel.sh`. Open **Grasp Object** at `http://127.0.0.1:8765/grasp` using the port printed by the launcher.
2. Click **Start camera** to see the current left-eye view from the USB ZED 2i. Enter a model-supported class such as `bottle` and click **Detect with YOLO**. Leave **Live YOLO boxes** checked to see fresh 2D detections in the live view. The annotated snapshot remains available for confirmation. Planning and pickup pause the live view and acquire their own measurements. **Stop camera** closes the live view. An active pickup retains access to the camera until it finishes.
3. For physical planning, put the absolute path of the measured stereo JSON in `grasp_uvc_calibration` in the Mac checkout's `configs/local/panel.json`, or start a compatible metric camera service. Fill `apps/grasp_object/physical_site.local.json`. Detect the commissioned `pick.label`, click **Confirm target**, then **Plan trajectory** with the arms at rest. Compare the measured start, pregrasp, grasp and lift points in robot-base metres against the setup.
4. Choose compliance **on** or **off** for the reach. On yields along a confirmed push, returns to the paused trajectory point after release, then resumes. Off holds the current reference while confirming contact and stops the pickup if the push persists. Both modes monitor NEXT and check for contact during grasp verification, closure and lift.
5. Confirm the panel's on-site checks, including the arm zeros, clear workspace, parked base, empty jaws and available stops. Click **Start pickup** with the object and arms in their previewed positions. At the grasp point, a new depth-backed detection must match the selected target before the jaws close. Both pads must indicate a grip before lifting. Use **Stop pickup** to cancel. After the lift, physically support the object and click **Object supported** to release the session.

The native POSITION transport owns the paired X7 session, joint limits, command shaping, feedback checks and braking. The controller uses the reviewed arm mapping and the hardware-trained NEXT checkpoint in the site file. Position and speed come from encoders. A calibrated estimate of the external force at the pinch point drives the yield response. Close any other arm or gripper control session before starting. The Mac operator reference includes physical preflight, passive force measurements and terminal controls. [Demo commands](HEXFELLOW_DEMO_COMMANDS.md#physical-grasp-from-terminal)

## Automatic reach setup

**Detect with YOLO → Confirm target → Plan trajectory** uses the measured target, both X7 encoder readings, the parked Theta height and the configured pinch point. The planner checks IK and forward kinematics through pregrasp, grasp and lift. In the Mac checkout, factory stereo and the serial-matched head-camera estimate provide a kinematic preview before commissioning. After independent validation, the physical camera service supplies reviewed base coordinates to detection, planning and the final grasp check. [ZED mount verification](UVC_CAMERA.md#verify-the-robot-mounted-zed-without-table-tags)

After a failed reach, click **Find reachable setup**. The panel holds the detected bottle fixed in the robot base frame and tests alternative parked lift heights and wrist angles. A passing option gives a height and a signed pitch, in degrees about the robot base +Y axis relative to the measured starting wrist. The search checks the arm motion after the lift is parked. When raising the bottle on a stable support at the current lift height also passes, the panel shows the tested height adjustment. Detect again after physically moving the bottle. The approach to the new lift height, clearances for the tool and table, and grip suitability require review on the installed setup.

For physical pickup, park the lift at the reviewed height and survey the fixed camera there. Set the reviewed angle as `pick.approach_pitch_deg` in `physical_site.local.json`. Zero preserves the starting wrist orientation. Repeat detection and planning from the new parked pose. The controller rechecks the target, arm joints and lift height before opening the hand, then uses the same pitch schedule as the planner. The approach pauses pitch progression during a push and retains the final angle through grip and lift.

The factory-stereo preview uses the supplied UMI v1.1 hand on the selected arm. For physical planning, set `arm.tool_model` to `"umi_v1.1"` in the site file if the wrist uses the documented bracket with its GP80 adapter plate removed. The right-hand nominal pinch point is (−55.678, −0.021, 126.801) mm in `robot2_base`. The panel displays the resolved tool beside its plan. [Gripper model and mount](models/umi_v1_1/SOURCE.md)

By default the planner targets the supplier’s nominal closed-pad reference at zero shear. Set `arm.tool_opening_deg` to the expected **contact opening** for the chosen bottle to use the geometric midpoint of the pad faces at that opening. A value of 20° gives about 58 mm minimum bare-pad gap in the model. This option describes the geometry and sends no jaw command. The driver uses its separate `umi.open_deg`, `umi.grasp_deg` and measured force feedback. For a different mount or a measured tool correction, set `arm.tcp_offset_m` to the measured midpoint in the tool frame minus (0, 0, 0.130) metres. This offset takes priority over CAD. Record the USB ID on the actual installed hand and verify camera-to-base registration before a physical reach. [Camera survey](UVC_CAMERA.md#survey-the-camera-mount-with-a-ruler) · [Physical settings](physical_site.example.json)

## Depth and base-frame XYZ

The USB ZED 2i sends both camera views to macOS over UVC. The Mac can run YOLO locally on one view. A box records a region in pixels. Its area varies with physical object size, pose and distance, so the controller requires stereo depth in metres to generate a physical trajectory. The default preview can show a valid detection while depth and XYZ are unavailable. [Stereolabs guide to UVC capture on macOS](https://support.stereolabs.com/articles/7166665108-can-i-use-the-zed-without-cuda)

For Mac metric mode, match the calibration to the connected camera and its native resolution. Supply `device_name`, `device_uid`, `eye_size_wh`, raw left/right intrinsics and distortion (`K_left`, `K_right`, `D_left`, `D_right`), `R_right_from_left`, `t_right_from_left_m`, `T_base_from_left_raw`, `lift_m` and `usable_depth_range_m`. The last transform places the raw left optical frame in the robot base at the measured lift height. The service rectifies the stereo pair, checks left/right disparity agreement, deprojects valid depth from the detection and transforms that surface point into the base frame. The Mac checks the live lift height against its calibration. Verify reported XYZ against measured locations in the actual grasp region, including the chosen bottle's surface. [Stereolabs camera calibration](https://support.stereolabs.com/articles/3095519603-what-is-the-calibration-file) · [Mac stereo reader](hexfellow_demo/uvc_camera.py)

An existing physical deployment publishing registered head RGB-D can also provide frames. A ZED SDK host can supply the service using a measured fixed-lift head calibration. Both use the same local camera interface on the Mac. [Camera service options](HEXFELLOW_DEMO_COMMANDS.md#physical-grasp-from-terminal) · [ZED SDK platforms](https://www.stereolabs.com/developers/release)

## Supply the site-specific measurements

| Input | What the demo expects |
| --- | --- |
| Custom hand | The supplied UMI host driver measures the load on both fingertips and the jaw opening. The adapter issues board-space opening angles in degrees at zero shear, and reads the driver’s two-pad object-contact signal. Set the open and grasp angles for this bottle. |
| Push | `read_force()` returns `(sample_time, (fx, fy, fz))`. The vector is external force in newtons, in robot-base axes, pointing along the applied push. Tare it with the hand installed and compensate gravity and payload so a normal lift does not look like a push. Demonstrate contact at a location the sensor or estimator can observe. |
| Timestamps | Sensor callbacks return the acquisition time on the local `time.monotonic()` clock. A stored sample retains its original timestamp. |
| TCP | Select the UMI CAD model for the documented wrist bracket, or supply a measured offset for the actual mounting. The adapter rotates the resulting tool-frame offset when it computes measured positions and commanded wrist goals. |
| Limits | Configure the tested base-frame pinch workspace, admittance in m/(N·s), maximum yield speed in m/s, and maximum displacement per push in m. Exceeding the workspace or travel limit triggers a hold. |

From `apps/grasp_object`, copy `physical_site.example.json` to `physical_site.local.json`. Its `deployment_root` value of `../..` resolves to the enclosing checkout. Fill the measurements for the mounted arm, hand, camera and bottle. The native pickup checks arm and force data within a 75 ms lease, and hand and lift samples within 100 ms. Configure `umi.state_dir` for the mounted UID-to-side record and load-cell calibration. Configure the grasp and pregrasp offsets in **base axes**, relative to the detected surface point and the grasp point respectively. The original models carry the nominal tool geometry and mass. Verify custom tool dimensions, clearances, load and NEXT response on this assembly. [Site template](physical_site.example.json)

The lab config selects a candidate ZED calibration. Its calibration file marks acceptance as false. Check the measured base-frame position of a known point at the demo lift height before using a camera detection as an arm target. [ZED calibration record](../../calibration/config/camera/zed_landmark_candidate_20260930.json)

## UMI driver connection

The native pickup opens the selected hand through the extracted package, verifies the hand identity, performs the driver's empty-jaw contact check and tares the load cells. Grasp confirmation comes from the mounted hand. Its two tactile pads measure squeeze. NEXT estimates pushes on the arm. [Extracted UMI driver](vendor/umi_gripper_driver/) · [Native hand session](hexfellow_demo/physical_hand.py)

The supplied ZIP remains beside the extracted package. The native code imports the vendor's driver, configuration, load-cell and port modules. For an alternate runtime that already owns a `BridgeGrippers`, use `UmiGripper.from_bridge(bridge, side, open_deg=open_angle, grasp_deg=grasp_angle)`. With an initialized single hand, pass the driver's attached, zeroed `LoadCells` to `UmiGripper`. Both forms require `DriverConfig(grip=True)` and `gripper.grip.force = cells.grip_force`.

Call `UmiGripper.close()` to request the **grasp**. The vendor method `driver.Gripper.close()` releases motor torque and disconnects the port. While a jaw is still travelling the demo renews its command lease at the panel tick rate. A confirmed grip transitions to the driver's HOLDING state with its own grip-force loop active. An arm stop during unfinished jaw motion asks the driver to pin the current measured jaw position. An operator must explicitly unpin it before a new run.

The supplied driver releases both grippers on a gripper fault when using its pair manager. The driver also enforces a maximum contact duration. After the lift, support the object before release or expiration of that configured duration. On host or USB loss the UMI firmware may keep its last motor goal, so the lab's power cutoff must reach the hand supply as specified in the supplied driver. The arm push channel uses external force in base axes. The UMI cells measure fingertip squeeze for grasp confirmation.

## Verification and lab measurements

The connected ZED 2i delivered a live frame to the same loopback interface used by the panel. YOLO11n ran on the frame. No bottle met the 60% confidence threshold in that sample. A separate test using the model's bundled bus image produced the selected box at 94% confidence. Offline tests exercised real FK and constrained IK from recorded X7 joint angles, the read-only preview interface, push and recovery, and the UMI software board. Metric base-frame accuracy, the loaded arm's force estimate, and the physical grasp and lift still need measurement on the assembled robot.

## Camera environment

The app loads the vision interpreter and detector weights from `apps/grasp_object`. To set them up on a new Mac, run the block below from the repository root after [panel setup](../../README.md). The panel releases its camera service after the live view and any active pickup or detection have finished. A manually launched service stays under its own Terminal's control. [Ultralytics YOLO11 models](https://docs.ultralytics.com/models/yolo11/)

```sh
cd apps/grasp_object
uv venv --python ../../.venv/bin/python .vision-venv
uv pip install --python .vision-venv/bin/python ultralytics==8.4.233
mkdir -p models
curl --fail --location --output models/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
```

## Alternate deployment with the manual TCP and MIT controller

The original deployment also exposes a paired manual TCP request interface. Its custom integration shifts the active target along the measured push while the upstream IK and MIT controller track it. The public lab config marks both stock grippers absent. The custom hand driver supplies jaw commands and readings. [Manual TCP controller](../../src/hexfellow_deploy/manual_tcp.py) · [Lab deployment](https://github.com/ZiWang1105/hexfellow-deploy-106/blob/main/configs/hardware/lab_robot/desktop.yaml)

Use the deployment's topic registry from an existing initialized runtime. Configure one request publisher, the panel, with the upstream control component in manual TCP mode (`interactive_hardware=True`), `startup_carry=False`, and a fixed startup lift. The stock mouse viewer and the panel each expect ownership of the request topic. Select the panel as the sole input component for its session. The deployment's physical preflight, source matching, stop handling and operator E-stop procedure still apply. [Hardware operator mode](../../docs/HARDWARE_INTERACTIVE_IK.md)

The panel worker uses the current run's `topics` and `backend_metadata` together with the callbacks and settings above.

```python
from pathlib import Path

from hexfellow_deploy.robot.assembly import load_assembly
from hexfellow_deploy.robot.kinematics import Kinematics
from hexfellow_demo.controller import PickController
from hexfellow_demo.hardware import MaverSettings, MaverX4Arm
from hexfellow_demo.perception import DeployYoloCamera
from hexfellow_demo.runner import run_pick
from hexfellow_demo.umi_gripper import UmiGripper

robot = backend_metadata["robot"]
kinematics = Kinematics(Path(robot["urdf"]), load_assembly(robot["assembly"]))
hand = UmiGripper(umi_driver, umi_loadcells, open_deg=open_angle, grasp_deg=grasp_angle)
arm = MaverX4Arm(topics, kinematics, hand, read_force,
                 MaverSettings(**site_arm_settings))
controller = PickController(arm, pick_config)
with DeployYoloCamera(topics["images"], weights_path) as camera:
    arm.enable()
    try:
        result = run_pick(controller, camera, cancel=panel_stop_event, on_state=enqueue_state)
    finally:
        arm.stop()
```

Choose the pick configuration and model class for the object on the table. The camera uses the deployment's registered head RGB-D stream. Configure `side` as `left` or `right` and set `grasp_offset` in the pick configuration from observed surface to the intended pinch point. Numeric arm settings are commissioning inputs.

A successful Start waits for acknowledgement of `interactive_enable`. Each target has a 200 ms lease and contains the granted session ID. The hardware adapter verifies fresh encoder, force, hand, and owner status while the demo runs. Finishing, cancelling or faulting requests an acknowledged upstream HOLD. If publication or acknowledgement fails, the caller receives an error and target renewal ends. The owner also checks lease expiry independently. Keep the deployment and hand controller running while they are holding the lifted object.
