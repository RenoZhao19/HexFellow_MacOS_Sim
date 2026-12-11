"""USB preview mode negotiation and camera transport bounds without any camera I/O."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hexfellow_demo.perception import _encode_preview
from hexfellow_demo.remote_camera import MAX_JPEG_BYTES, main
from hexfellow_demo.uvc_camera import _preview_format


class PreviewModeTests(unittest.TestCase):
    def test_hd_preferred_then_vga_and_explicit_size_honored(self):
        both = "ZED 2i\tprimary\t1344x376, 2560x720, 3840x1080"
        vga_only = "ZED 2i\tprimary\t1344x376"
        for rows, requested, eye in (([both], None, (1280, 720)), ([vga_only], None, (672, 376)),
                                     ([both], (3840, 1080), (1920, 1080))):
            with self.subTest(requested=requested, eye=eye):
                self.assertEqual(_preview_format(rows, "ZED 2i", requested), ("primary", "ZED 2i", eye))
        with self.assertRaisesRegex(ValueError, "--uvc-size"):
            _preview_format([vga_only], "primary", (2560, 720))
        two_devices = [both, "ZED 2i\tsecondary\t2560x720"]
        with self.assertRaisesRegex(ValueError, "unique ID"):
            _preview_format(two_devices, "ZED 2i", None)
        self.assertEqual(_preview_format(two_devices, "secondary", None)[0], "secondary")

    def test_2d_and_metric_cli_defaults_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as temp:
            weights = Path(temp) / "model.pt"
            weights.touch()
            common = ["serve", "--weights", str(weights)]
            for option, expected_2d, expected_metric in (([], .25, .6), (["--confidence", "0.48"], .48, .48)):
                with self.subTest(option=option), patch("hexfellow_demo.remote_camera.serve"):
                    with patch("hexfellow_demo.uvc_camera.usb_preview_camera") as preview:
                        main(common + ["--uvc-device", "ZED 2i"] + option)
                        preview.assert_called_once_with("ZED 2i", None, str(weights), expected_2d)
                    with patch("hexfellow_demo.remote_camera.HeadCalibration.load") as read, \
                            patch("hexfellow_demo.remote_camera.fixed_lift_camera") as metric:
                        main(common + ["--zed-calibration", "fixture.json"] + option)
                        metric.assert_called_once_with(read.return_value, str(weights), expected_metric)

    def test_factory_usb_selects_requested_device_and_reports_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            weights = Path(temp) / "model.pt"
            weights.touch()
            conf = Path(temp) / "SN123.conf"
            with patch("hexfellow_demo.remote_camera.serve") as serve, \
                    patch("hexfellow_demo.uvc_camera.factory_usb_camera") as factory:
                main(["serve", "--weights", str(weights), "--uvc-device", "ZED 2i",
                      "--uvc-factory-calibration", str(conf)])
                factory.assert_called_once_with("ZED 2i", conf, str(weights), .25)
                self.assertEqual(serve.call_args.kwargs["factory_calibration"], conf.name)

    @unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "requires vision dependencies")
    def test_hd_preview_keeps_source_size_and_obeys_rpc_limit(self):
        import cv2
        import numpy as np
        hd = np.zeros((720, 1280, 3), dtype=np.uint8)
        for frame in (hd, hd[:100, :200]):
            jpeg = _encode_preview(frame)
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, frame.shape)
        noisy = np.random.default_rng(3).integers(0, 256, (1280, 1280, 3), dtype=np.uint8)
        jpeg = _encode_preview(noisy)
        self.assertLessEqual(len(jpeg), MAX_JPEG_BYTES)
        self.assertIsNotNone(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
