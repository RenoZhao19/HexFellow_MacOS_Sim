import unittest
from unittest.mock import MagicMock, Mock, patch

from hexfellow_demo.perception import DeployYoloCamera, Observation, _check_transform, _sample_surface, _select


class PerceptionTests(unittest.TestCase):
    def test_depth_requires_majority_on_one_surface(self):
        box = (6, 6, 66, 66)
        self.assertEqual(_sample_surface(box, 80, 80, lambda x, y: 0 if x == 26 else .5),
                         (36, 36, .5))
        self.assertIsNone(_sample_surface(box, 80, 80, lambda x, y: .5 if x < 36 else 1.0))
        self.assertIsNone(_sample_surface(box, 80, 80, lambda x, y: float("nan")))

    def test_verification_requires_one_nearby_candidate(self):
        first = Observation("bottle", (0, 0, .5), .5, .8, 1.)
        moved = Observation("bottle", (.2, 0, .5), .5, .99, 2.)
        neighbor = Observation("bottle", (.01, 0, .5), .5, .85, 2.)
        self.assertEqual(_select([first, moved], "bottle", None, .035), moved)
        self.assertEqual(_select([first, moved], "bottle", first.position, .035), first)
        self.assertIsNone(_select([moved], "bottle", first.position, .035))
        self.assertIsNone(_select([first, neighbor], "bottle", first.position, .035))

    def test_bad_calibration_rejected(self):
        for x_scale in (-1, 1.1, float("nan")):
            with self.subTest(x_scale=x_scale), self.assertRaises(ValueError):
                _check_transform([[x_scale, 0, 0, 0], [0, 1, 0, 0],
                                  [0, 0, 1, 0], [0, 0, 0, 1]])

    def test_aligned_rgbd_and_per_frame_lift_transform(self):
        images = Mock()
        camera = DeployYoloCamera(images, "demo.pt")
        rgb, depth = MagicMock(), MagicMock()
        rgb.shape, depth.shape = (60, 80, 3), (60, 80)
        depth.__getitem__.return_value = .7
        transform = [[0, -1, 0, .1], [1, 0, 0, .2], [0, 0, 1, -.3], [0, 0, 0, 1]]
        packet = dict(rgb=rgb, depth_m=depth, published_s=7.02, measured={"timestamp_s": 7.0},
                      intrinsics=[[70., 0., 20.], [0., 70., 40.], [0., 0., 1.]],
                      robot_fk={"camera_T_base_from_optical": transform})
        images.get.return_value = packet
        result = Mock()
        result.names = {0: "cup", 1: "bottle"}
        boxes = result.boxes.cpu.return_value
        boxes.xyxy.tolist.return_value = [[0, 0, 60, 50], [10, 5, 70, 55]]
        boxes.cls.tolist.return_value = [0, 1]
        boxes.conf.tolist.return_value = [.99, .8]
        camera._model = Mock()
        camera._model.predict.return_value = [result]

        with patch("hexfellow_demo.perception.time.monotonic", return_value=7.05):
            obs = camera.observe("bottle")
            self.assertIsNone(camera.observe("bottle"))  # Re-reading SHM cannot refresh the frame.
            self.assertEqual((obs.label, obs.depth_m, obs.confidence), ("bottle", .7, .8))
            self.assertAlmostEqual(obs.captured_at, 6.92)
            for value, expected in zip(obs.position, (.2, .4, .4)):
                self.assertAlmostEqual(value, expected)
            rgb.__getitem__.assert_called_once_with((slice(None), slice(None), slice(None, None, -1)))
            packet["published_s"] += .01
            packet["measured"]["timestamp_s"] += .01
            transform[2][3] += .1
            self.assertAlmostEqual(camera.observe("bottle").position[2], .5)
        with patch("hexfellow_demo.perception.time.monotonic", return_value=10.):
            packet["published_s"] = 9.99
            self.assertIsNone(camera.observe("bottle"))
        self.assertEqual(camera._model.predict.call_count, 2)


if __name__ == "__main__":
    unittest.main()
