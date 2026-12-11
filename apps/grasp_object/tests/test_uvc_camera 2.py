import importlib.util
import io
import socket
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hexfellow_demo.remote_camera import RemoteCamera, _Handler
from hexfellow_demo.uvc_camera import CalibratedStereo, MacUsbCamera, UsbImageCamera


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
                self.assertEqual(visual, dict(label="bottle", confidence=.9, box_xyxy=[120.,20.,220.,80.]))
                self.assertTrue(jpeg.startswith(b"\xff\xd8"))
            finally:
                thread.join(2)
        with self.assertRaisesRegex(RuntimeError, "2D USB preview only"):
            cam.observe("bottle")

    def test_no_new_camera_frame(self):
        class Capture:
            stdin = io.BytesIO()
            stdout = object()
        cam = self.detector(UsbImageCamera(Capture(), (320,96), "fixture", .6))
        with patch("hexfellow_demo.uvc_camera._read_bytes", return_value=b"\0\0\0\0"):
            self.assertEqual(cam.preview("bottle"), (None, b""))
        self.assertIsNone(cam.preview_detection)
        cam._model.predict.assert_not_called()
