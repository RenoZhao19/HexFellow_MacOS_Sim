"""Live camera lifecycle and frame sharing with all device I/O replaced."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

from hexfellow_demo.panel_grasp import GraspPanel, LocalVision


class PanelLiveViewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "site.json").write_text('{"camera":{"port":8769}}')
        self.panel = GraspPanel(root, {"grasp_site": "site.json"}, lambda: True)
        self.view = self.panel.live_view
        self.camera = Mock()
        open_patch = patch.object(self.panel.vision, "_camera", return_value=self.camera)
        self.open_camera = open_patch.start()
        self.addCleanup(open_patch.stop)
        stop_patch = patch.object(self.panel.vision, "close")
        self.stop_camera = stop_patch.start()
        self.addCleanup(stop_patch.stop)
        for name in ("run_position_pick", "stationary_lift", "physical_hand"):
            guard = patch("hexfellow_demo.panel_grasp." + name, side_effect=AssertionError("Unexpected robot I/O"))
            device = guard.start()
            self.addCleanup(guard.stop)
            self.addCleanup(device.assert_not_called)
        self.addCleanup(self.panel.close)

    def wait_for(self, condition):
        deadline = monotonic() + 2.
        while not condition():
            if monotonic() >= deadline:
                self.fail("Timed out waiting for live camera state")
            sleep(.005)

    def start_view(self):
        self.panel.submit("camera-start", {}, {})
        self.wait_for(lambda: not self.view.status()["camera_starting"])
        self.assertTrue(self.view.status()["camera_enabled"])

    def test_stopping_live_view_during_detection_keeps_detector_session(self):
        entered, finish = Event(), Event()

        def detect(label):
            entered.set()
            if not finish.wait(2):
                raise RuntimeError("Test detection timed out")
            return None, {"label": label, "confidence": .84}, b"annotated"

        self.camera.preview_details.side_effect = detect
        self.camera.live_frame.return_value = b"left eye"
        self.start_view()
        self.start_view()
        self.open_camera.assert_called_once()
        self.assertEqual(self.view.frame(), b"left eye")
        self.assertFalse(self.panel.busy())
        self.assertIsNone(self.panel.status()["observation"])
        self.panel.submit("detect", {"label": "bottle"}, {})
        try:
            self.assertTrue(entered.wait(1))
            self.panel.submit("camera-stop", {}, {})
            self.assertEqual(self.view.frame(), b"")
            self.assertFalse(self.panel.cancel.is_set())
            self.wait_for(lambda: self.panel.vision.users == 1)
            self.stop_camera.assert_not_called()
        finally:
            finish.set()
        self.panel.worker.join(2)
        status = self.panel.status()
        self.assertEqual(status["phase"], "detected", status)
        self.assertFalse(status["camera_enabled"])
        self.assertEqual(status["observation"]["label"], "bottle")
        self.stop_camera.assert_called_once()

    def test_overlay_cache_distinguishes_labels_and_does_not_set_a_target(self):
        self.start_view()
        self.camera.live_frame.side_effect = [b"bottle", b"cup", b"raw"]
        self.assertEqual(self.view.frame("bottle"), b"bottle")
        self.assertEqual(self.view.frame("bottle"), b"bottle")
        self.assertEqual(self.view.frame("cup"), b"cup")
        self.assertEqual(self.view.frame(), b"raw")
        self.assertEqual(self.camera.live_frame.call_count, 3)
        self.assertIsNone(self.panel.status()["observation"])
        self.assertFalse(self.panel.status()["can_plan"])

    def test_task_waits_for_active_overlay_and_discards_its_late_frame(self):
        reading, finish_read = Event(), Event()
        task_started, finish_task = Event(), Event()
        def read(label):
            reading.set()
            finish_read.wait(2.)
            return b"old frame"
        def detect(label):
            task_started.set()
            finish_task.wait(2.)
            return None, {"label": label, "confidence": .8}, b"snapshot"
        self.camera.live_frame.side_effect = read
        self.camera.preview_details.side_effect = detect
        self.start_view()
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.view.frame, "bottle")
            try:
                self.assertTrue(reading.wait(1))
                self.panel.submit("detect", {"label": "bottle"}, {})
                self.wait_for(lambda: self.view.paused)
                self.assertFalse(task_started.is_set())
                finish_read.set()
                self.assertEqual(pending.result(timeout=1.), b"")
                self.assertTrue(task_started.wait(1))
                self.assertEqual(self.view.frame("bottle"), b"")
                self.assertEqual(self.view.frame(), b"")
                self.assertEqual(self.camera.live_frame.call_count, 1)
            finally:
                finish_read.set()
                finish_task.set()
        self.panel.worker.join(2.)
        self.assertFalse(self.view.paused)
        self.camera.live_frame.side_effect = None
        self.camera.live_frame.return_value = b"resumed"
        self.assertEqual(self.view.frame("cup"), b"resumed")
        self.assertEqual(self.panel.status()["observation"]["label"], "bottle")

    def test_stop_and_restart_ignore_late_startup_failure(self):
        entered, finish = Event(), Event()

        def slow_start(port, cancel):
            if self.open_camera.call_count == 1:
                entered.set()
                if not finish.wait(2):
                    raise RuntimeError("Test startup timed out")
                self.assertTrue(cancel.is_set())
                raise RuntimeError("Camera startup cancelled")
            return self.camera

        self.open_camera.side_effect = slow_start
        self.camera.live_frame.return_value = b"new session"
        self.panel.submit("camera-start", {}, {})
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(self.view.status()["camera_starting"])
            self.panel.submit("camera-stop", {}, {})
            self.panel.submit("camera-start", {}, {})
        finally:
            finish.set()
        self.wait_for(lambda: not self.view.status()["camera_starting"])
        self.assertEqual(self.view.status()["camera_error"], "")
        self.assertEqual(self.view.frame(), b"new session")

    def test_stop_discards_in_flight_frame(self):
        entered, finish = Event(), Event()

        def read():
            entered.set()
            if not finish.wait(2):
                raise RuntimeError("Test frame timed out")
            return b"old session"

        self.camera.live_frame.side_effect = read
        self.start_view()
        with ThreadPoolExecutor(1) as readers:
            pending = readers.submit(self.view.frame)
            try:
                self.assertTrue(entered.wait(1))
                self.panel.submit("camera-stop", {}, {})
                self.assertFalse(self.view.status()["camera_enabled"])
            finally:
                finish.set()
            self.assertEqual(pending.result(timeout=1), b"")
        self.assertEqual(self.view.frame(), b"")

    def test_viewers_share_fresh_frame_and_recover_after_loss(self):
        self.camera.live_frame.side_effect = [b"first", b"", OSError("USB disconnected"), b"current"]
        self.start_view()
        with patch("hexfellow_demo.panel_grasp.monotonic", return_value=10.) as clock:
            with ThreadPoolExecutor(2) as viewers:
                reads = [viewers.submit(self.view.frame) for _ in range(2)]
                self.assertEqual([read.result(timeout=1) for read in reads], [b"first", b"first"])
            self.camera.live_frame.assert_called_once()
            clock.return_value = 11.
            self.assertEqual(self.view.frame(), b"")
            clock.return_value = 12.
            with self.assertRaisesRegex(RuntimeError, "USB disconnected"):
                self.view.frame()
            self.assertIn("USB disconnected", self.panel.status()["camera_error"])
            self.assertEqual(self.view.frame(), b"current")
            self.assertEqual(self.panel.status()["camera_error"], "")


class LocalVisionTests(unittest.TestCase):
    def test_cancelled_live_start_preserves_another_users_service(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for file in (root / ".vision-venv/bin/python", root / "models/yolo11n.pt"):
                file.parent.mkdir(parents=True)
                file.touch()
            vision = LocalVision(root, {})
            process = Mock()
            process.poll.return_value = None
            vision.process = process
            cancelled = Event()

            def unavailable(port):
                cancelled.set()
                return False

            with vision.session():
                with self.assertRaises(RuntimeError), vision.session(), patch.object(vision, "ready", unavailable):
                    vision.camera(8769, cancelled)
                process.send_signal.assert_not_called()
            process.send_signal.assert_called_once_with(signal.SIGINT)

    def test_external_service_remains_owned_by_its_launcher(self):
        vision = LocalVision(Path("."), {})
        with patch.object(vision, "ready", return_value=True), patch("subprocess.Popen") as launch:
            with vision.session():
                self.assertEqual(vision.camera(8769, Event()).port, 8769)
            launch.assert_not_called()
            self.assertIsNone(vision.process)
