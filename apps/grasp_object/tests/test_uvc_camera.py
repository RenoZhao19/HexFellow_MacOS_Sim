import importlib.util
import io
import socket
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hexfellow_demo.remote_camera import RemoteCamera, _Handler
from hexfellow_demo.uvc_camera import (CalibratedStereo, FactoryRangeCamera, MacUsbCamera, StereoGeometry,
                                       UsbImageCamera, factory_stereo_parameters, _surface_distance)


@unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
                     "OpenCV and NumPy run in the vision environment")
class UsbStereoTests(unittest.TestCase):
    def setUp(self):
        self.params = dict(eye_size_wh=[320, 96], device_uid="fixture-identity", device_name="ZED 2i",
                           lift_m=.25, K_left=[[120, 0, 160], [0, 120, 48], [0, 0, 1]],
                           K_right=[[120, 0, 160], [0, 120, 48], [0, 0, 1]], D_left=[0]*5, D_right=[0]*5,
                           R_right_from_left=[[1,0,0],[0,1,0],[0,0,1]], t_right_from_left_m=[-.12, 0, 0],
                           T_base_from_left_raw=[[1,0,0,.5],[0,1,0,.2],[0,0,1,.1],[0,0,0,1]],
                           usable_depth_range_m=[.45,2.])

    def packed(self):
        import numpy as np
        rng = np.random.default_rng(12)
        left = rng.integers(0, 256, (96, 320, 4), dtype=np.uint8)
        right = np.zeros_like(left)
        right[:, :-16] = left[:, 16:]
        return np.concatenate((left, right), axis=1)

    def test_known_disparity_and_unobservable_depth(self):
        import numpy as np
        stereo = CalibratedStereo(self.params)
        frame = self.packed()
        color, depth = stereo.register(frame)
        self.assertEqual(color.shape, (96, 320, 3))
        patch = depth[25:70, 90:240]
        self.assertGreater(np.count_nonzero(patch) / patch.size, .98)
        # Focal length 120 px, baseline .12 m and 16 px disparity => .90 m.
        self.assertAlmostEqual(float(np.median(patch)), .9, places=4)
        self.assertFalse(stereo.register(np.zeros_like(frame))[1].any())
        with self.assertRaisesRegex(ValueError, "geometry"):
            stereo.register(frame[:, :-1])

    def test_bad_calibration_fails_before_capture(self):
        for key, value in (("device_uid", ""), ("t_right_from_left_m", [.12,0,0]),
                           ("t_right_from_left_m", [-120,0,0]), ("usable_depth_range_m", [3., .3])):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                CalibratedStereo(dict(self.params, **{key: value}))

    def detector(self, camera):
        result = Mock()
        b = result.boxes.cpu.return_value
        b.xyxy.tolist.return_value = [[120., 20., 220., 80.]]
        b.cls.tolist.return_value = [0]
        b.conf.tolist.return_value = [.9]
        result.names = {0: "bottle"}
        camera._model = Mock()
        camera._model.predict.return_value = [result]
        return camera

    def test_metric_preview_matches_box_depth_and_transform(self):
        import cv2
        import numpy as np
        cam = self.detector(MacUsbCamera(Mock(), CalibratedStereo(self.params), "fixture", .6))
        with patch("hexfellow_demo.uvc_camera._next_frame", return_value=(9., self.packed())):
            obs, jpeg = cam.preview("bottle")
        self.assertEqual(obs.captured_at, 9.)
        self.assertAlmostEqual(obs.depth_m, .9, places=4)
        self.assertAlmostEqual(obs.position[2], 1., places=4)
        self.assertEqual(cam.preview_detection["box_xyxy"], [120.,20.,220.,80.])
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        blue, green, red = image[55,120]
        self.assertGreater(int(green)-int(red), 40)
        self.assertGreater(int(green)-int(blue), 40)
        self.assertEqual(cam._model.predict.call_count, 1)

    def test_uncalibrated_preview_service_transfers_box_and_jpeg_without_metric_observation(self):
        cam = self.detector(UsbImageCamera(Mock(), (320,96), "fixture", .6))
        client, peer = socket.socketpair()
        with client, peer, patch("hexfellow_demo.uvc_camera._next_frame",
                                 return_value=(time.monotonic(), self.packed())):
            server = SimpleNamespace(camera=cam, lift_m=None)
            thread = threading.Thread(target=_Handler, args=(peer, None, server))
            thread.start()
            try:
                with patch("socket.create_connection", return_value=client):
                    obs, visual, jpeg = RemoteCamera().preview_details("bottle")
                self.assertIsNone(obs)
                self.assertEqual(visual, dict(label="bottle", confidence=.9, box_xyxy=[120.,20.,220.,80.], match_count=1))
                self.assertTrue(jpeg.startswith(b"\xff\xd8"))
            finally:
                thread.join(2)
        with self.assertRaisesRegex(RuntimeError, "2D USB preview only"):
            cam.observe("bottle")

    def test_visual_detection_uses_hd_detail_and_keeps_both_bottles(self):
        import numpy as np
        for width, height, imgsz in ((1280, 720, 960), (672, 376, 640)):
            with self.subTest(width=width):
                cam = self.detector(UsbImageCamera(Mock(), (width, height), "fixture", .6))
                result = cam._model.predict.return_value[0]
                boxes = result.boxes.cpu.return_value
                bounds = [[100, 100, 140, 200], [300, 120, 335, 205]]
                boxes.xyxy.tolist.return_value = bounds
                boxes.cls.tolist.return_value = [0, 0]
                boxes.conf.tolist.return_value = [.7, .9]
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                with patch.object(cam, "_left_frame", return_value=(9., frame)), \
                        patch("hexfellow_demo.uvc_camera._encode_preview", return_value=b"preview") as encode:
                    obs, _ = cam.preview("bottle")
                self.assertIsNone(obs)
                self.assertEqual(cam._model.predict.call_args.kwargs,
                                 dict(conf=.6, imgsz=imgsz, verbose=False))
                self.assertEqual([entry[0] for entry in encode.call_args.args[2]], bounds)
                self.assertEqual(cam.preview_detection["box_xyxy"], bounds[1])
                self.assertEqual(cam.preview_detection["match_count"], 2)

    def test_factory_calibration_uses_full_distortion_and_native_mode(self):
        eye = """fx=540
fy=541
cx=630
cy=350
k1=.001
k2=.002
p1=.01
p2=.02
k3=.003
"""
        text = "[LEFT_CAM_HD]\n" + eye + "[RIGHT_CAM_HD]\n" + eye
        text += "[LEFT_DISTO]\n" + eye + "k4=.004\nk5=.005\nk6=.006\n"
        text += "[STEREO]\nBaseline=119.7\nTY=.1\nTZ=-.2\nRX_HD=.001\nCV_HD=.002\nRZ_HD=.003\n"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "SN123.conf"
            path.write_text(text)
            params = factory_stereo_parameters(path)
            with self.assertRaisesRegex(ValueError, "VGA"):
                factory_stereo_parameters(path, (672, 376))
            self.assertEqual(params["D_left"], [.001, .002, .01, .02, .003, .004, .005, .006])
            self.assertEqual(params["D_right"], [.001, .002, .01, .02, .003])
            self.assertEqual(params["K_left"][0], [540, 0, 630])
            self.assertAlmostEqual(params["t_right_from_left_m"][0], -.1197)
            self.assertEqual(params["t_right_from_left_m"][1:], [.0001, -.0002])
            self.assertNotIn("T_base_from_left_raw", params)
            self.assertNotIn("lift_m", params)
            self.assertGreater(StereoGeometry(params, (.35, 5.)).focal_baseline, 0)

    def test_factory_snapshot_emits_camera_distances_only(self):
        import numpy as np
        geometry = StereoGeometry(self.params, (.45, 2.))
        cam = self.detector(FactoryRangeCamera(Mock(), geometry, "fixture", .25))
        b = cam._model.predict.return_value[0].boxes.cpu.return_value
        b.xyxy.tolist.return_value = [[215., 15., 275., 80.]]
        with patch("hexfellow_demo.uvc_camera._next_frame", return_value=(7., self.packed())):
            obs, jpeg = cam.preview("bottle")
            self.assertIsNone(obs)
            self.assertTrue(jpeg.startswith(b"\xff\xd8"))
            self.assertAlmostEqual(cam.preview_detection["depth_m"], .90, places=4)
            self.assertGreater(cam.preview_detection["range_m"], 1.06)
            u, v = cam.preview_detection["pixel_rectified_uv"]
            z = geometry.register(self.packed())[1][v, u]
            k = np.asarray(geometry.intrinsics)
            rectified = np.linalg.solve(k, [u, v, 1]) * z
            np.testing.assert_allclose(cam.preview_detection["raw_left_xyz_m"],
                                       geometry.raw_from_rectified[:3, :3] @ rectified, atol=1e-6)
            self.assertEqual(cam.preview_detection["capture_monotonic_s"], 7.)
            self.assertNotIn("position", cam.preview_detection)
            self.assertEqual(cam.preview_capture_s, 7.)
            with self.assertRaisesRegex(RuntimeError, "camera-to-base"):
                cam.observe("bottle")
            with patch.object(geometry, "register", side_effect=AssertionError("display frame computed depth")):
                self.assertEqual(cam.live_frame("bottle")[0], 7.)
        with patch("hexfellow_demo.uvc_camera._next_frame", return_value=(8., np.zeros_like(self.packed()))):
            self.assertIsNone(cam.preview("bottle")[0])
            self.assertNotIn("range_m", cam.preview_detection)
            self.assertNotIn("depth_m", cam.preview_detection)
            self.assertNotIn("raw_left_xyz_m", cam.preview_detection)

    def test_range_withholds_sparse_or_conflicting_surfaces(self):
        import numpy as np
        depth = np.zeros((100, 100), dtype=float)
        box = (0, 0, 100, 100)
        k = [[150,0,50],[0,150,50],[0,0,1]]
        depth[45:48, 45:48] = .7
        self.assertIsNone(_surface_distance(depth, k, box))
        depth[:,:50] = .7
        depth[:,50:] = 1.1
        self.assertIsNone(_surface_distance(depth, k, box))

    def test_no_new_camera_frame(self):
        class Capture:
            stdin = io.BytesIO()
            stdout = object()
        cam = self.detector(UsbImageCamera(Capture(), (320,96), "fixture", .6))
        with patch("hexfellow_demo.uvc_camera._read_bytes", return_value=b"\0\0\0\0"):
            self.assertEqual(cam.preview("bottle"), (None, b""))
        self.assertIsNone(cam.preview_detection)
        cam._model.predict.assert_not_called()
