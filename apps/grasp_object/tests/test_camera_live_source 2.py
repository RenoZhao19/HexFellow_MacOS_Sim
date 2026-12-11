"""Fresh left-eye frames for the panel, using in-memory camera sources."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hexfellow_demo.perception import DeployYoloCamera
from hexfellow_demo.uvc_camera import CalibratedStereo, MacUsbCamera, UsbImageCamera
from hexfellow_demo.zed_camera import FixedLiftZedCamera


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "requires vision dependencies")
class LiveSourceTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.width, self.height = 80, 32
        self.packed = np.zeros((self.height, 2*self.width, 4), np.uint8)
        self.packed[:, :self.width] = (8, 60, 210, 255)
        self.packed[:, self.width:] = (200, 120, 20, 255)
        self.rgb = self.packed[:, :self.width, 2::-1].copy()

    def assert_left_image(self, sample, stamp):
        import cv2
        import numpy as np
        captured, data = sample
        self.assertAlmostEqual(captured, stamp)
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (self.height, self.width, 3))
        np.testing.assert_allclose(image.mean(axis=(0, 1)), [8, 60, 210], atol=3)

    def test_uncalibrated_usb_shares_capture_and_preserves_detection(self):
        capture = Mock()
        camera = UsbImageCamera(capture, (self.width, self.height), "fixture.pt", .6)
        camera.preview_detection = saved = {"label": "bottle"}
        camera.preview_capture_s = 4.
        camera._model = Mock()
        with patch("hexfellow_demo.uvc_camera._next_frame",
                   side_effect=[(5., self.packed), (6., None)]) as read:
            self.assert_left_image(camera.live_frame(), 5.)
            self.assertIsNone(camera.live_frame())
            read.assert_called_with(capture, camera.eye_size)
        self.assertIs(camera.preview_detection, saved)
        self.assertEqual(camera.preview_capture_s, 4.)
        camera._model.predict.assert_not_called()

    def test_calibrated_usb_uses_left_rectification_without_depth_matching(self):
        import cv2
        import numpy as np
        # A mirror remap makes it possible to verify the calibrated left geometry.
        x, y = np.meshgrid(np.arange(self.width-1, -1, -1), np.arange(self.height))
        stereo = object.__new__(CalibratedStereo)
        stereo.size = self.width, self.height
        stereo.left_maps = cv2.convertMaps(x.astype(np.float32), y.astype(np.float32), cv2.CV_16SC2)
        self.packed[:, :self.width//2] = (100, 80, 20, 255)
        camera = MacUsbCamera(Mock(), stereo, "fixture.pt", .6)
        with patch("hexfellow_demo.uvc_camera._next_frame", return_value=(7., self.packed)), \
             patch.object(stereo, "register", side_effect=AssertionError("unneeded stereo matching")):
            stamp, jpeg = camera.live_frame()
        self.assertEqual(stamp, 7.)
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (self.height, self.width, 3))
        np.testing.assert_allclose(image[15, 5], (8, 60, 210), atol=4)
        np.testing.assert_allclose(image[15, -5], (100, 80, 20), atol=4)

    def test_topic_view_and_observation_have_independent_cursors(self):
        packet = dict(rgb=self.rgb, depth_m=None, intrinsics=None, robot_fk={"camera_T_base_from_optical": None},
                      published_s=15.02, measured={"timestamp_s": 15.})
        images = Mock()
        images.get.return_value = packet
        camera = DeployYoloCamera(images, "fixture.pt", max_encoder_skew_s=.01)
        camera._model = Mock()
        with patch("time.monotonic", return_value=15.04), patch.object(camera, "_observe_rgbd") as detect:
            self.assert_left_image(camera.live_frame(), 14.99)
            self.assertIsNone(camera.live_frame())
            detect.assert_not_called()
            self.assertIs(camera.observe("bottle"), detect.return_value)
            self.assertIsNone(camera.observe("bottle"))
        packet["published_s"] = 17.
        with patch("time.monotonic", return_value=17.):
            self.assertIsNone(camera.live_frame())

    def test_sdk_uses_rectified_rgb_and_acquisition_timestamp(self):
        info = dict(error=None, received_s=10.02)
        frame = SimpleNamespace(received_s=10.02, rgb=self.rgb,
                                intrinsics=dict(frame="rectified_left_optical", width=self.width, height=self.height))
        stream = Mock()
        stream.health.return_value = info
        stream.snapshot.return_value = info, frame
        source = FixedLiftZedCamera(stream, None, "fixture.pt", .6)
        with patch("time.monotonic", side_effect=[10., 10.03, 11., 12.]):
            self.assert_left_image(source.live_frame(), 10.02)
            self.assertIsNone(source.live_frame())


if __name__ == "__main__":
    unittest.main()
