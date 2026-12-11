from contextlib import closing
from pathlib import Path
import json
import socket
import threading
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hexfellow_demo.perception import Observation
from hexfellow_demo.remote_camera import FRAME, MAX_JPEG_BYTES, RemoteCamera, _Handler, _encode, _read
from hexfellow_demo.zed_camera import FixedLiftZedCamera, HeadCalibration


class RemoteCameraTests(unittest.TestCase):
    def test_live_frame_round_trip_uses_only_image_source(self):
        jpeg = b"\xff\xd8left-eye-payload\xff\xd9"
        source = Mock()
        source.live_frame.side_effect = [(time.monotonic(), jpeg), None,
                                         (time.monotonic() - 5., jpeg),
                                         (time.monotonic() + 5., jpeg)]
        service = SimpleNamespace(camera=source, lift_m=.3)
        lift = Mock(side_effect=AssertionError("Live view read the lift"))
        camera = RemoteCamera(read_lift=lift)
        for expected in (jpeg, b"", b"", ValueError):
            client, peer = socket.socketpair()
            with closing(peer), closing(client), patch("socket.create_connection", return_value=client):
                worker = threading.Thread(target=_Handler, args=(peer, None, service))
                worker.start()
                try:
                    if expected is ValueError:
                        with self.assertRaisesRegex(RuntimeError, "Invalid live camera capture time"):
                            camera.live_frame()
                    else:
                        self.assertEqual(camera.live_frame(), expected)
                finally:
                    worker.join(2.)
        source.observe.assert_not_called()
        source.preview.assert_not_called()
        lift.assert_not_called()

    def test_live_yolo_rpc_uses_only_labeled_image_and_validates_label(self):
        jpeg = b"\xff\xd8overlay\xff\xd9"
        source = Mock()
        source.live_frame.return_value = (time.monotonic(), jpeg)
        service = SimpleNamespace(camera=source, lift_m=.3)
        lift = Mock(side_effect=AssertionError("Live overlay read the lift"))
        camera = RemoteCamera(read_lift=lift)
        client, peer = socket.socketpair()
        with closing(peer), closing(client), patch("socket.create_connection", return_value=client):
            worker = threading.Thread(target=_Handler, args=(peer, None, service))
            worker.start()
            try:
                self.assertEqual(camera.live_frame("bottle"), jpeg)
            finally:
                worker.join(2.)
        source.live_frame.assert_called_once_with("bottle")
        source.observe.assert_not_called()
        source.preview.assert_not_called()
        lift.assert_not_called()
        with patch("socket.create_connection") as connect:
            for invalid in ("", "  ", "a" * 129, "bad\nlabel", 2):
                with self.subTest(label=invalid), self.assertRaisesRegex(ValueError, "label"):
                    camera.live_frame(invalid)
            connect.assert_not_called()

    def test_live_frame_rejects_late_and_invalid_wire_images(self):
        jpeg = b"\xff\xd8image\xff\xd9"

        def receive(payload, duration=.1, requested_label=None, **fields):
            response = dict(version=1, operation="live_frame", jpeg_bytes=len(payload), age_at_request_s=.01)
            response.update(fields)
            client, peer = socket.socketpair()
            with closing(peer), closing(client), patch("socket.create_connection", return_value=client), \
                 patch("time.monotonic", side_effect=[10., 10. + duration]):
                peer.sendall(_encode(response) + payload)
                peer.shutdown(socket.SHUT_WR)
                return RemoteCamera().live_frame(requested_label)

        self.assertEqual(receive(jpeg, duration=1.01), b"")
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            receive(jpeg, requested_label="bottle")
        self.assertEqual(receive(jpeg, duration=1.01, label="bottle", requested_label="bottle"), b"")
        with self.assertRaisesRegex(ValueError, "response"):
            receive(jpeg, operation="detect")
        with self.assertRaisesRegex(ValueError, "length"):
            receive(b"", jpeg_bytes=MAX_JPEG_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            receive(jpeg, jpeg_bytes=len(jpeg) + 2)
        with self.assertRaisesRegex(ValueError, "JPEG"):
            receive(b"invalid")
        with self.assertRaisesRegex(ValueError, "capture time"):
            receive(jpeg, age_at_request_s=-1)
        with patch("socket.create_connection", side_effect=TimeoutError()):
            self.assertEqual(RemoteCamera().live_frame(), b"")

    def test_round_trip_transfers_base_point_and_verification_request(self):
        def detect(label, reference, radius):
            self.assertEqual(reference, [.5, 0., .7])
            self.assertEqual(radius, .02)
            return Observation(label, (.505, 0., .7), .6, .8, time.monotonic() - .09)

        # Both ends use the same socket protocol as the SSH-forwarded TCP connection.
        client, peer = socket.socketpair()
        with closing(peer), closing(client):
            service = SimpleNamespace(camera=SimpleNamespace(observe=detect), lift_m=.3)
            thread = threading.Thread(target=_Handler, args=(peer, None, service))
            thread.start()
            try:
                reader = Mock(side_effect=lambda: (time.monotonic(), .3005))
                with patch("socket.create_connection", return_value=client):
                    camera = RemoteCamera().with_lift_reader(reader)
                    observation = camera.observe("bottle", (.5, 0., .7), .02)
                self.assertEqual(observation.position, (.505, 0., .7))
                self.assertGreaterEqual(time.monotonic() - observation.captured_at, .085)
                self.assertEqual(reader.call_count, 2)
            finally:
                thread.join(2)

    def request(self, update=None, *, lift_reader=None, duration=.05, ref=None):
        reply = dict(version=1, frame=FRAME, fixed_lift_m=None, detection=dict(label="bottle",
                     position_m=[.5, .3, .7], depth_m=.6, confidence=.8, age_at_request_s=.1))
        if update:
            update(reply)
        client, peer = socket.socketpair()
        with closing(peer), closing(client):
            peer.sendall(_encode(reply))
            camera = RemoteCamera(read_lift=lift_reader)
            with patch("socket.create_connection", return_value=client), \
                 patch("time.monotonic", side_effect=[1., 1.+duration] if lift_reader is None else
                       [1., 1., 1.+duration, 1.+duration]):
                return camera.observe("bottle", ref)

    def test_reviewed_camera_profile_binds_every_target_and_survives_lift_binding(self):
        expected = "ab" * 32
        read_lift = lambda: (time.monotonic(), .3)
        camera = RemoteCamera(expected_profile_sha256=expected).with_lift_reader(read_lift)
        reply = dict(version=1, frame=FRAME, fixed_lift_m=.3, detection=dict(label="bottle",
                     position_m=[.5, .3, .7], depth_m=.6, confidence=.8, age_at_request_s=0.))
        for digest in (expected, "cd" * 32, None):
            with self.subTest(digest=digest):
                client, peer = socket.socketpair()
                with closing(peer), closing(client), patch("socket.create_connection", return_value=client):
                    peer.sendall(_encode(dict(reply, profile_sha256=digest)))
                    if digest == expected:
                        self.assertEqual(camera.observe("bottle").position, (.5, .3, .7))
                    else:
                        with self.assertRaisesRegex(RuntimeError, "different physical calibration"):
                            camera.observe("bottle")

    def test_factory_preview_rejects_stale_service_and_invalid_range(self):
        jpeg = b"\xff\xd8stereo\xff\xd9"
        visual = dict(label="bottle", box_xyxy=[1, 2, 3, 4], confidence=.8, depth_m=.75, range_m=.86)
        reply = dict(version=1, frame=FRAME, fixed_lift_m=None, detection=None,
                     preview_age_at_request_s=0., visual=visual, factory_calibration="SN123.conf")
        client = RemoteCamera(expected_factory_calibration="SN123.conf")
        with patch.object(RemoteCamera, "_exchange", return_value=(reply, jpeg)):
            self.assertEqual(client.preview_details("bottle"), (None, visual, jpeg))
            x1, y1, x2, y2 = visual["box_xyxy"]
            visual.update(raw_left_xyz_m=[.1, .2, .5],
                          pixel_rectified_uv=[int((x1+x2)/2), int((y1+y2)/2)], capture_monotonic_s=1.)
            self.assertEqual(client.preview_details("bottle"), (None, visual, jpeg))
            visual["raw_left_xyz_m"] = [.1, .2, -1]
            with self.assertRaisesRegex(ValueError, "surface point"):
                client.preview_details("bottle")
            del visual["raw_left_xyz_m"]
            del reply["factory_calibration"]
            with self.assertRaisesRegex(RuntimeError, "Restart the camera service"):
                client.preview_details("bottle")
            reply["factory_calibration"] = "SN123.conf"
            reply["detection"] = {}
            with self.assertRaisesRegex(ValueError, "robot-base"):
                client.preview_details("bottle")
            reply["detection"] = None
            for invalid in (.2, None, float("nan")):
                visual["range_m"] = invalid
                with self.assertRaisesRegex(ValueError, "range"):
                    client.preview_details("bottle")

    def test_stale_late_missing_wrong_frame_and_moved_target(self):
        self.assertAlmostEqual(self.request().captured_at, .9)
        self.assertIsNone(self.request(duration=1.01))
        self.assertIsNone(self.request(lambda msg: msg.update(detection=None)))
        self.assertIsNone(self.request(ref=(.5, .4, .7)))
        with self.assertRaisesRegex(ValueError, "frame"):
            self.request(lambda msg: msg.update(frame="optical"))
        with self.assertRaisesRegex(ValueError, "Invalid depth"):
            self.request(lambda msg: msg["detection"].update(age_at_request_s=-1))

    def test_rejects_missing_stale_or_moved_lift_at_fixed_calibration(self):
        def fixed(msg):
            msg["fixed_lift_m"] = .3
        with self.assertRaisesRegex(RuntimeError, "requires a measured lift"):
            self.request(fixed)
        with self.assertRaisesRegex(RuntimeError, "calibrated ZED height"):
            self.request(fixed, lift_reader=Mock(side_effect=[(1., .30), (1.05, .31)]))
        with self.assertRaisesRegex(RuntimeError, "stale lift"):
            self.request(fixed, lift_reader=lambda: (.1, .3))

    def test_bad_wire_messages_and_timeout(self):
        from io import BytesIO
        for message in (b'{', b'[]\n', b'a' * 4200):
            with self.assertRaises(ValueError):
                _read(BytesIO(message))
        with patch("socket.create_connection", side_effect=TimeoutError()):
            self.assertIsNone(RemoteCamera().observe("bottle"))


class ZedCaptureTests(unittest.TestCase):
    def test_waits_for_new_exposure_then_uses_calibrated_transform(self):
        matrix = [[1, 0, 0, .3], [0, 1, 0, .1], [0, 0, 1, .4], [0, 0, 0, 1]]
        stream = Mock()
        stream.health.side_effect = [dict(received_s=9., error=None), dict(received_s=10.02, error=None)]
        rgb = SimpleNamespace(shape=(30, 60, 3))
        frame = SimpleNamespace(received_s=10.02, rgb=rgb, depth_m=object(),
                    intrinsics=dict(frame="rectified_left_optical", width=60, height=30, fx=40., fy=40., cx=30., cy=15.))
        stream.snapshot.return_value = (dict(error=None), frame)
        camera = FixedLiftZedCamera(stream, HeadCalibration(123, .3, matrix), "demo.pt", .6)
        with patch("time.monotonic", side_effect=[10., 10.01, 10.03]), patch("time.sleep"), \
             patch.object(camera, "_observe_rgbd") as detect:
            self.assertIs(camera.observe("bottle"), detect.return_value)
        detect.assert_called_once_with(rgb, frame.depth_m, [[40., 0., 30.], [0., 40., 15.], [0., 0., 1.]],
                                       matrix, 10.02, "bottle", None, .035)

    def test_calibration_requires_serial_and_rigid_forwards_transform(self):
        with TemporaryDirectory() as path:
            file = Path(path) / "head.json"
            spec = dict(serial=123, lift_m=.3, T_base_from_rectified_left=
                        [[1, 0, 0, .3], [0, 1, 0, .1], [0, 0, 1, .4], [0, 0, 0, 1]])
            file.write_text(json.dumps(spec))
            self.assertEqual(HeadCalibration.load(file).lift_m, .3)
            spec["T_base_from_rectified_left"][0][0] = -1.
            file.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):
                HeadCalibration.load(file)
