# ZED 2i on the Mac

For a live **2D** labeled box, plug the ZED 2i into the Mac over USB 3. Set up the app's [camera environment](HARDWARE.md#camera-environment). Run the commands below from `apps/grasp_object`. The Mac capture helper uses AVFoundation on macOS 14+ and compiles with Xcode Command Line Tools. A calibration file and robot connection are optional for this preview.

```sh
.vision-venv/bin/python -m hexfellow_demo.remote_camera devices
.vision-venv/bin/python -m hexfellow_demo.remote_camera serve --uvc-device 'ZED 2i' --uvc-size 1344 376 --weights models/yolo11n.pt
```

The size is the **full packed image**. The detector uses the left half. When multiple ZED cameras have the same name, use the camera's exact ID from the first command. Grant camera permission to the terminal when macOS asks. The local service listens on port 8769. A panel can call `RemoteCamera().preview_2d("bottle")` for the visual detection and matching annotated JPEG. Use **Start camera** on the Grasp Object tab to see the current left-eye image. The live feed and the labeled detection snapshot share the camera. This mode supplies images for display. Metric pickup uses calibrated stereo as described below.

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
