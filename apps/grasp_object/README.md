# HexFellow compliant bottle pickup

This demo moves one Maver X4 arm toward a bottle and shows what happens if someone pushes the arm during the approach. The controller freezes the last commanded trajectory point, yields along the push, and waits for release. It then returns smoothly from the measured pinch position to the saved point. The approach clock resumes only after encoder feedback puts the pinch point within the position tolerance. A second push during the return preserves the same saved point.

At the bottle, a new YOLO detection must match the requested class and original 3-D position. The UMI hand then closes and the controller lifts only after the gripper reports contact. The demonstration assumes a clear route and a stationary bottle. A missing or displaced target times out into a hold.

## Use Grasp Object on the Mac

```sh
# From the HexFellow_MacOS_Sim repository root
bash scripts/panel.sh
```

Open the local panel and select its fifth tab, **Grasp Object** (`/grasp`). The panel loads this app from `apps/grasp_object` by default. On a new Mac, set up the panel and the app’s camera environment. [Panel setup](../../README.md) · [Camera setup](HARDWARE.md#camera-environment)

Connect the USB ZED 2i and click **Start camera** to see its live left-eye view. Enter `bottle` to see live boxes for that class. **Detect with YOLO** takes a separate snapshot for confirming the target. Both use the same camera service. With factory stereo calibration, the snapshot shows the accepted surface point. The original 40° URDF and stationary lift encoder place it in robot-base XYZ. **Confirm and plan** previews the reach from the current arm encoders with the stock URDF tool. Blue shows the requested path and orange shows where the model reached.

If the model stops before the grasp, click **Find reachable setup** to check other parked lift heights and wrist angles for the same bottle. [Automatic reach setup](HARDWARE.md#automatic-reach-setup)

For a physical pickup, park the Maver at the table, load the measured site and camera settings, and detect the commissioned object. Use **Confirm target → Plan trajectory** to see the X7/Theta encoder-derived start and the pregrasp, grasp and lift waypoints. **Enable compliance** yields and returns on a confirmed push. With the box cleared, the same push stops the pickup. After verifying the preview and confirming the on-site checks, click **Start pickup**. Support the bottle before clicking **Object supported**. The full drive-to-table sequence is available in MuJoCo below. [Hardware setup and depth](HARDWARE.md) · [All demo commands](HEXFELLOW_DEMO_COMMANDS.md)

## Run the demo

From the repository root, enter the app directory. Python 3.10+ runs the lightweight simulation. The repository’s panel interpreter provides the dependencies for the native tests.

```sh
cd apps/grasp_object
python3 -m hexfellow_demo
python3 -m hexfellow_demo simulate --no-push
../../.venv/bin/python -m unittest discover -s tests -v
```

The first command injects a 10 N lateral push. Its trace prints the saved point, displacement at release, recovery error, verification, grasp, and lift.

For the seven-joint arm model, run from `apps/grasp_object` using the repository’s simulation environment.

```sh
../../.venv/bin/python -m hexfellow_demo.maver_sim --side right --plot pickup_return.png
```

To watch the pickup in a MuJoCo window on this Mac, run the following from this directory. The viewer replays the joint positions recorded during that run after the simulated control loop finishes. Close the viewer to return to Terminal.

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ../../.venv/bin/mjpython -m hexfellow_demo.maver_sim --view
```

Use `--video pickup_replay.mp4` to save a recording. The default right-hand pinch center starts at (0.48268, −0.35869, 0.84972) m in the robot base frame. The bottle grasp target is (0.49468, −0.35869, 0.83772) m. The controller prints the saved point for each push and the measured final position.

The native demo runs the Maver X4 URDF, paired constrained IK, and MIT servo in MuJoCo. The saved plot compares the measured pinch point with the planned reference. Y shows the sideways yield and return. Z shows when the approach resumes and the bottle lifts. [Mac simulation setup](../../docs/MACOS.md)

Both native demos inject an 8 N push signal and run the supplied UMI host driver against its software board, with simulated encoders and fingertip load cells. The short demo represents the bottle between the pads using the board's object model. The example pinch center is 20 mm along the nominal TCP's local Z axis. The URDF supplies the stock tool geometry and inertia, and the viewer draws a schematic UMI hand. Both demos load `vendor/umi_gripper_driver.zip`.

### Drive to a table and pick up the bottle

From this directory on the lab Mac, run:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ../../.venv/bin/mjpython -m hexfellow_demo.maver_sim --table --view
```

Add `--video table_replay.mp4` to save the same run. Use `--side left` to mirror the task. The Maver drives straight toward a fixed parking pose with its arms held. The arm starts after the simulated base settles within 2 cm of the parking pose and its speed drops below 2 mm/s.

The bottle stands on a 0.72 m table. The simulated head camera gets an ideal cap-pixel detection from the scene, measures depth with a ray through that pixel, and estimates the bottle neck in the robot base frame. The demo repeats this measurement before closing the hand. YOLO inference is available separately in the RGB-D adapter below.

During the reach, the injected push displaces the pinch point and the controller returns it to the saved trajectory point. Once the UMI software board reports contact, the arm adds the bottle's known 85 g mass to its gravity compensation. Springs and dampers with force and torque limits model the grip. MuJoCo integrates the bottle's motion under gravity and tabletop contact. The run checks that the bottle stays on the table during the drive, rises at least 59 mm during the 65 mm lift, and finishes clear of the tabletop.

## Use YOLO and measured depth

The live adapter reads the deployment's existing head-camera RGB-D packet. YOLO supplies the class and bounding box. The adapter takes the median of valid depths in the center of the box, deprojects it using the frame's intrinsics, then transforms it to robot-base coordinates using the camera pose matched to that frame's encoders. Verification requires one matching detection near the saved target. Use an opaque bottle with a visible grasp region in the head camera. Set `grasp_offset` from that visible surface to the pinch center for the chosen wrist orientation. [Head camera publisher](../../src/hexfellow_deploy/camera.py) · [Ultralytics detection API](https://docs.ultralytics.com/modes/predict/)

For a camera-only check, use a deployment environment with `ultralytics` and detection weights that include the `bottle` class. With a real-time deployment publishing head images, substitute its run directory and your local weights file:

```sh
python -m hexfellow_demo camera --run /path/to/running-deployment --weights /path/to/yolo11n.pt
```

The command prints the confidence, optical depth and robot-base location of one detection. It expects the deployment's default 640 × 360 head topic. Match `--width`, `--height` and `--max-encoder-skew-s` to the publisher when they differ. A deployment already providing `topics["images"]` can pass that topic directly to `DeployYoloCamera`. The Mac panel can also use its local USB stereo source.

## Alternate MIT deployment integration

The original deployment's leased manual TCP adapter calls `run_pick(controller, camera, cancel=stop_event, on_state=enqueue_state)`. It accepts an initialized UMI hand, registered RGB-D stream and calibrated external-force signal. The native Mac tab uses the guarded POSITION transport and the extracted UMI package alongside the original driver ZIP. [Manual TCP integration](HARDWARE.md#alternate-deployment-with-the-manual-tcp-and-mit-controller) · [Lab configuration](https://github.com/ZiWang1105/hexfellow-deploy-106/blob/main/configs/hardware/lab_robot/desktop.yaml)

Tune `Config` in metres, seconds, and newtons. Simulation defaults confirm a push above or at 6 N for 80 ms, wait for force at or below 3 N for 250 ms, and require the measured pinch point to remain within 2 mm for 100 ms before continuing. Confirm a measured custom pinch offset, camera-to-base calibration, bottle-specific opening, workspace, and push thresholds on the actual setup before enabling the panel action.
