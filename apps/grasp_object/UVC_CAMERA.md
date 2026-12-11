# ZED 2i on the Mac

For a live **2D** labeled box, plug the ZED 2i into the Mac over USB 3. Set up the app's [camera environment](HARDWARE.md#camera-environment). Run the commands below from `apps/grasp_object`. The Mac capture helper uses AVFoundation on macOS 14+ and compiles with Xcode Command Line Tools. A calibration file and robot connection are optional for this preview.

```sh
.vision-venv/bin/python -m hexfellow_demo.remote_camera devices
.vision-venv/bin/python -m hexfellow_demo.remote_camera serve --uvc-device 'ZED 2i' --weights models/yolo11n.pt
```

The 2D preview requests 1280 × 720 per eye, falling back to 672 × 376 when HD is unavailable. To choose a native mode manually, pass its **full packed image** size, for example `--uvc-size 2560 720`. YOLO uses the left half and displays matching boxes at confidence 0.25 or higher. Green marks the selected detection and orange marks other matches. The calibrated source defaults to 0.60 and uses the exact image dimensions in the calibration. When multiple ZED cameras have the same name, use the camera's exact ID from the first command. Grant camera permission to the terminal when macOS asks. The local service listens on port 8769. A panel can call `RemoteCamera().preview_2d("bottle")` for the visual detection and matching annotated JPEG. Use **Start camera** on the Grasp Object tab to see the current left-eye image. With **Live YOLO boxes** on, each displayed frame is checked for the object typed in the tab. Turning the checkbox off shows the raw image. **Detect with YOLO** acquires a fresh snapshot for confirmation. Live frames never change the confirmed target. The panel pauses the live view during snapshot acquisition, planning and pickup so these operations have priority on the camera. This mode supplies images for display. Metric pickup uses calibrated stereo as described below.

## Measure distance before surveying the camera mount

Set `grasp_uvc_factory_calibration` in `configs/local/panel.json` to the path of the mounted ZED's factory `SN….conf`. Paths can be absolute or relative to `apps/grasp_object`. With the local panel restarted, open **Grasp Object**, enter `bottle` and click **Detect with YOLO**. The snapshot reports **Lens distance** from the left camera to the visible object surface and **Optical depth** along the camera axis, both in metres. The left-eye overlay continues between snapshots. The camera needs a textured region visible in both eyes for a depth reading.

With `grasp_head_calibration` set, the panel uses the archived ZED 2i lift-to-camera estimate for the serial in the matching factory file. It reads the stationary lift around the capture to estimate base X/Y/Z. The preview assumes that the factory OpenCV rectified-left axes align with the upstream SDK rectified-left axes. Without a head profile, older configurations use the URDF camera mount. **Confirm and plan** uses that saved point and the current arm encoders for a model preview. Keep the base, lift and target fixed between detection and planning.

For physical pickup, once the camera mount has been surveyed, set `grasp_uvc_calibration` to the full measured stereo-and-base JSON below. This setting takes precedence. Planning for physical pickup requires a confirmed robot-base target, the stationary lift encoder and the measured physical site settings.

## Calibrated stereo for a real XYZ target

Use `--uvc-calibration /path/to/measured-stereo.json` in place of `--uvc-device ... --uvc-size ...`. Calibrate the actual ZED at the selected native resolution using both **raw** left and right images. Write one JSON object with these fields. Keep camera identification and all measurements from the same rig.

| Field | JSON type and convention |
| --- | --- |
| `device_uid`, `device_name` | Strings from the `devices` command identifying this physical camera. |
| `eye_size_wh` | Two integers `[width, height]` for **one** eye. For packed 1344 × 376, use `[672, 376]`. |
| `K_left`, `K_right` | 3 × 3 OpenCV pinhole camera matrices in pixels for the raw per-eye resolution. |
| `D_left`, `D_right` | Flat lists of 4, 5 or 8 OpenCV distortion coefficients, in OpenCV pinhole order. |
| `R_right_from_left`, `t_right_from_left_m` | 3 × 3 rotation and 3-element translation from stereo calibration. A raw left-eye point transforms to the raw right eye as `p_R = R p_L + t`. Translation is in metres. The ZED 2i's nominal horizontal baseline is 0.12 m and its left-to-right transform has negative X translation. |
| `T_base_from_left_raw` | Measured rigid 4 × 4 transform from the **raw left optical frame** to robot base at the chosen lift height. Optical axes are X right, Y down, Z forward. Translation is in metres and the last row is `[0,0,0,1]`. |
| `lift_m` | Actual stationary lift encoder height in metres when measuring the extrinsic. |
| `usable_depth_range_m` | `[near, far]` in metres, the range where the team verified depth and bottle XYZ against measured points. |

The service rectifies both images, matches horizontal disparity in both directions and computes metric optical depth. It rejects weak image texture, inconsistent matches and points outside the specified range. An opaque bottle with detail across the grasp region helps stereo matching. For a stationary camera-only check, run `.vision-venv/bin/python -m hexfellow_demo.remote_camera probe --label bottle --lift-m MEASURED_HEIGHT`. For robot control the client checks the actual lift encoder around each capture. Validate several measured bottle positions before using a target on the arm. [OpenCV stereo calibration](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [ZED 2i USB support](https://support.stereolabs.com/articles/7166665108-can-i-use-the-zed-without-cuda)


## Verify the robot-mounted ZED without table tags

The supplied head calibration for serial 32701991 maps the SDK rectified left optical frame into the moving lift frame. The preview composes the live lift FK, the supplied mount pose and the native-mode factory rectification. At the capture height it freezes this complete transform with the confirmed target. The historical fit is provisional. The physical pickup accepts a locally reviewed UVC profile at its checked lift height. [Upstream calibration and results](https://github.com/ZiWang1105/hexfellow-deploy-106/blob/main/calibration/config/camera/camera_parameters_20261008.json#L157-L252)

From `apps/grasp_object`, stop the panel live camera if running. Park the arm and lift so that points of known geometry on the installed robot are visible in both eyes. The capture reads synchronized arm and lift encoders and saves the raw stereo pair. Close any other program commanding the arms during capture.

```sh
../../.venv/bin/python -m hexfellow_demo.arm_landmark_capture capture runs/head-check-01
../../.venv/bin/python -m hexfellow_demo.arm_landmark_capture pick runs/head-check-01 --references /path/to/identified-landmarks.json
```

The reference file contains a documented source, `physically_identified: true` and a `landmarks` array with a feature name (`name`), URDF link (`frame`) and identified point in local metres (`xyz_m`) for each physical feature. The picker uses FK to obtain base XYZ. Click the same features in both raw images. For a diagnostic overlay check, `--feature-ids 7 8 9 10` selects the archived elbow and wrist screw estimates; their original CAD matches were approximate.

Check the unchanged transform on references spread across the intended grasp area, including an independent check. For one independently located feature checked in several poses, take separate stationary captures at the same lift and pass the capture folders together. Supply the position tolerance for the actual grasp and the independently verified optical depth range. The command writes a new calibration only when the geometric checks pass.

```sh
../../.venv/bin/python -m hexfellow_demo.head_mount verify runs/head-check-01 --factory ../../configs/local/SN32701991.conf --max-error-mm TOLERANCE --verified-depth-range-m NEAR FAR --output ../../configs/local/zed-head-verified.json
```

Review the per-point errors and choose the output with `grasp_uvc_calibration` in `configs/local/panel.json`. Restart the panel and detect again. The camera service identifies the exact calibration it loaded. Physical detection, planning, and pickup require matching calibration and current lift feedback. Moving the parked base to another table at the same lift height uses the same profile and a fresh detection. A large validation error calls for checking the reference points and calibrating the installed mount. If the candidate fails, capture four or more independently identified landmarks in one new stereo pair. For features named A, B, C and D, add `--fit A --fit B --fit C` to the marker-free pick command above and leave D as an independent check. Run the `survey_pose solve` command below with that capture folder to fit the installed mount. Keep the grasp tolerance fixed.

## Survey the camera mount with a ruler

Keep the base, lift and table fixed. Place four labeled crosses around the bottle area. Put A, B and C far apart so they form a triangle. Use D to check the fit. An additional check mark at grasp height tests the space above the tabletop. The marks can be on ordinary paper. The measurements below establish where the surface sits relative to the robot.

Measure each cross center in robot-base coordinates. Positive X is forward, positive Y is toward the robot’s left, and positive Z is up. The center of the rectangle formed by the four steering pivots defines X=Y=0. The model’s base origin is 162.5 mm below the pivot plane. As an alternative datum, the front-left steering pivot is at (212, 140, 162.5) mm in this frame. Measure offsets **along the base axes** from this datum and add them to those coordinates. Use the actual steering pivot centers on the chassis. [Maver URDF](../../robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf)

From `apps/grasp_object`, take a synchronized pair with the project interpreter. The capture reads the stationary lift encoder and writes the pair to a new directory in `runs`. It sends no motion commands.

```sh
../../.venv/bin/python -m hexfellow_demo.survey_pose capture runs/table-survey --factory ../../configs/local/SN32701991.conf --read-lift
```

Use the `pick` command below with your measured coordinates **in metres**. Click the center of each named cross in both images. Use D as a separate surveyed check. Enter a site-specific error tolerance for the grasp and the optical depth interval actually verified on this rig. The solver prints the position error for each mark before saving the reviewed candidate to a new file. To use it in the panel, set `grasp_uvc_calibration` to that file once its results have been checked in the intended workspace.

```text
../../.venv/bin/python -m hexfellow_demo.survey_pose pick runs/table-survey --fit A AX AY AZ --fit B BX BY BZ --fit C CX CY CZ --check D DX DY DZ
../../.venv/bin/python -m hexfellow_demo.survey_pose solve runs/table-survey --max-error-mm TOLERANCE --verified-depth-range-m NEAR FAR --output ../../configs/local/zed-base-survey.json
```
