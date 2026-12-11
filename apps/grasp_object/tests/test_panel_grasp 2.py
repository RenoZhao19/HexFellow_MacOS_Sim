"""Exercise the panel's real worker and state transitions with camera and robot I/O replaced."""
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hexfellow_demo.controller import Config, State
from hexfellow_demo.hardware import PinchWorkspace
from hexfellow_demo.panel_grasp import GraspPanel
from hexfellow_demo.perception import Observation
from hexfellow_demo.physical_site import PhysicalSite, PlanningSite


URLS = {"left": "left-test", "right": "right-test", "lift": "lift-test"}
READY = dict(zero_checked=True, workspace_clear=True, estop_ready=True, jaws_empty=True, base_parked=True)
DETECTED = (.45, -.1, .6)
TARGET = (.451, -.102, .598)
START = (.32, -.15, .63)
VISUAL = dict(label="bottle", confidence=.94, box_xyxy=[10, 20, 40, 65])


class GraspPanelTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "site.json").write_text('{"camera":{"port":8769}}')
        self.present = Event()
        self.present.set()
        self.panel = GraspPanel(self.root, {"grasp_site": "site.json"}, self.present.is_set)
        self.addCleanup(self.close)

        workspace = PinchWorkspace("right", (0., 0., 0.), (-1., -1., 0.), (1., 1., 2.))
        self.site = PlanningSite(workspace, Config(vision_timeout_s=.12), self.root / "mapping",
                                 URLS["left"], URLS["right"], URLS["lift"])
        self.load_plan = self.stub("load_plan_site", return_value=self.site)
        self.load_full = self.stub("load_site", return_value=PhysicalSite(
            workspace, self.site.pick, object(), object(), self.site.mapping, self.root / "model", 8769,
            self.site.left_url, self.site.right_url, self.site.theta_url))

        self.camera = Mock()
        self.camera.with_lift_reader.return_value = self.camera
        camera_patch = patch.object(self.panel.vision, "camera", return_value=self.camera)
        self.vision = camera_patch.start()
        self.addCleanup(camera_patch.stop)
        self.camera.preview_details.return_value = (Observation("bottle", DETECTED, .5, .94, monotonic()),
                                                   VISUAL, b"image bytes")
        self.camera.observe.side_effect = lambda label, *args: Observation(label, TARGET, .5, .95, monotonic())
        self.plan = dict(label="bottle", frame="maver_base", target_m=list(TARGET),
                         waypoints=[dict(name="start", xyz_m=list(START)), dict(name="grasp", xyz_m=list(TARGET))])
        self.preview = self.stub("preview_pick", return_value=self.plan)
        self.arm = self.stub("run_position_pick", side_effect=AssertionError("Unexpected arm session"))
        self.hand_context = self.stub("physical_hand", side_effect=AssertionError("Unexpected hand session"))
        self.stub("mounted_hand", return_value=SimpleNamespace(uid="test-uid"))
        self.lift = self.stub("stationary_lift", return_value=nullcontext(SimpleNamespace(read=Mock())))

    def close(self):
        # Ensure even a failed assertion unblocks the fixture's fake transport.
        self.panel.stop()
        self.panel.finish.set()
        self.panel.close()

    def stub(self, name, **kwargs):
        p = patch("hexfellow_demo.panel_grasp." + name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def submit(self, action, body=None, urls=None):
        self.panel.submit(action, body or {}, URLS if urls is None else urls)

    def finished(self, phase):
        self.panel.worker.join(3)
        self.assertFalse(self.panel.busy(), "Worker did not finish")
        status = self.panel.status()
        self.assertEqual(status["phase"], phase, status)
        return status

    def detect(self):
        self.submit("detect", {"label": "bottle"})
        return self.finished("detected")

    def planned(self):
        self.detect()
        self.submit("confirm")
        self.submit("plan")
        return self.finished("planned")

    def test_idle_actions_open_no_devices_and_validate_input(self):
        self.assertEqual(self.panel.status()["phase"], "idle")
        for action in ("confirm", "plan", "start", "supported"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.submit(action, READY)
        for invalid in ("", "a\nb", 3, "x" * 101):
            with self.subTest(label=invalid), self.assertRaises(ValueError):
                self.submit("detect", {"label": invalid})
        with self.assertRaises(ValueError):
            self.submit("configure", {"compliance": "false"})
        self.submit("configure", {"compliance": False})
        self.assertFalse(self.panel.status()["compliance"])
        self.vision.assert_not_called()
        self.arm.assert_not_called()
        self.hand_context.assert_not_called()

    def test_image_only_confirmation_cannot_plan_or_start(self):
        self.camera.preview_details.return_value = (None, VISUAL, b"image bytes")
        status = self.detect()
        self.assertTrue(status["can_confirm"])
        self.assertEqual(status["preview_image"], "data:image/jpeg;base64,aW1hZ2UgYnl0ZXM=")
        self.assertEqual(status["observation"], dict(VISUAL, position=None, depth_m=None))
        self.submit("confirm")
        status = self.panel.status()
        self.assertIn("2D", status["message"])
        self.assertFalse(status["can_plan"])
        for action in ("plan", "start"):
            with self.assertRaises(ValueError):
                self.submit(action, READY)
        self.lift.assert_not_called()
        self.preview.assert_not_called()
        self.hand_context.assert_not_called()

    def test_read_only_preview_binds_confirmed_xyz_and_new_detection_discards_plan(self):
        status = self.planned()
        self.assertTrue(status["can_start"])
        self.assertEqual(status["observation"]["position"], DETECTED)
        self.preview.assert_called_once_with(self.site, self.camera, reference=DETECTED, cancel=self.panel.cancel)
        self.assertEqual(status["plan"]["waypoints"][0]["xyz"], list(START))
        self.submit("configure", {"compliance": False})
        self.assertTrue(self.panel.status()["can_start"])
        self.camera.preview_details.side_effect = RuntimeError("camera disconnected")
        self.submit("detect", {"label": "cup"})
        error = self.finished("error")
        self.assertEqual(error["error"], "camera disconnected")
        self.assertIsNone(error["plan"])
        self.assertIsNone(error["preview_image"])
        self.assertIsNone(error["observation"])
        self.assertFalse(error["can_start"])
        self.arm.assert_not_called()
        self.hand_context.assert_not_called()

    def test_cancellation_and_lost_heartbeat_do_not_publish_actionable_detection(self):
        for reason in ("stop", "heartbeat"):
            with self.subTest(reason=reason):
                entered = Event()
                self.present.set()

                def blocked_frame(label):
                    entered.set()
                    if not self.panel.cancel.wait(2):
                        raise TimeoutError("fixture camera was never cancelled")
                    return None, VISUAL, b"late frame"

                self.camera.preview_details.side_effect = blocked_frame
                self.submit("detect", {"label": "bottle"})
                self.assertTrue(entered.wait(1))
                with self.assertRaisesRegex(ValueError, "in progress"):
                    self.submit("detect", {"label": "cup"})
                if reason == "stop":
                    self.submit("stop")
                else:
                    self.present.clear()
                stopped = self.finished("stopped")
                self.assertFalse(stopped["can_confirm"])
                self.assertFalse(stopped["can_plan"])
                self.assertFalse(stopped["can_start"])

    def test_all_five_confirmations_must_be_literal_true(self):
        self.planned()
        for key in READY:
            for invalid in (None, False, 1):
                with self.subTest(key=key, invalid=invalid), self.assertRaisesRegex(ValueError, "Confirm"):
                    self.submit("start", dict(READY, **{key: invalid}))
        self.assertTrue(self.panel.status()["can_start"])
        self.load_full.assert_not_called()
        self.hand_context.assert_not_called()

    def test_expired_operator_heartbeat_rejects_start_before_creating_a_worker(self):
        self.planned()
        self.present.clear()
        preview_worker = self.panel.worker
        with self.assertRaises(ValueError):
            self.submit("start", READY)
        self.assertIs(self.panel.worker, preview_worker)
        self.load_full.assert_not_called()
        self.hand_context.assert_not_called()

    def native_fakes(self):
        try:
            import hexfellow_deploy.next.live
        except ImportError:
            self.skipTest("requires the Mac deployment runtime")
        for target, value in (
            ("hexfellow_deploy.next.live.LiveTorqueEstimator", Mock()),
            ("hexfellow_deploy.robotics.hardware.whole_body.RobotMapping.load",
             SimpleNamespace(effective_review={"mapping_checked": True})),
            ("vendor.umi_gripper_driver.port.find_port", "fixture-tty"),
        ):
            p = patch(target, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def test_changed_geometry_and_endpoints_refused_before_hand_startup(self):
        self.native_fakes()
        self.planned()
        self.submit("start", READY, dict(URLS, left="other"))
        self.assertIn("endpoints", self.finished("error")["error"])
        self.planned()
        self.load_plan.return_value = replace(self.site, pick=replace(self.site.pick, lift_height_m=.05))
        self.submit("start", READY)
        self.assertIn("changed", self.finished("error")["error"])
        self.hand_context.assert_not_called()
        self.arm.assert_not_called()

    def test_real_preflight_rechecks_selected_object_before_hand_startup(self):
        self.native_fakes()
        self.planned()
        self.camera.observe.side_effect = lambda label, *args: Observation(label, (.1, .1, .2), .5, .95, monotonic())
        self.submit("start", READY)
        self.assertIn("fresh depth-backed", self.finished("error")["error"])
        self.assertEqual(self.camera.observe.call_args.args[1], list(TARGET))
        self.hand_context.assert_not_called()
        self.arm.assert_not_called()

    def fake_hand(self):
        hand = SimpleNamespace(closure_requested=False, driver=SimpleNamespace(state="ACTIVE"))
        released = Event()

        @contextmanager
        def opened(*args, **kwargs):
            self.assertIs(kwargs["jaws_empty"], True)
            self.assertIs(kwargs["cancel"], self.panel.cancel)
            try:
                yield hand
            finally:
                released.set()
        self.hand_context.side_effect = opened
        return hand, released

    def wait_for_support(self):
        deadline = monotonic() + 2
        while not self.panel.status()["can_support"] and monotonic() < deadline:
            sleep(.005)
        status = self.panel.status()
        self.assertEqual(status["phase"], "holding", status)
        self.assertTrue(status["can_support"])

    def test_execution_uses_preview_start_target_and_compliance_then_waits_for_support(self):
        self.native_fakes()
        self.planned()
        self.submit("configure", {"compliance": False})
        hand, released = self.fake_hand()

        def pickup(**kwargs):
            self.assertEqual(kwargs["camera"].position, list(TARGET))
            self.assertEqual(kwargs["expected_start_m"], list(START))
            self.assertFalse(kwargs["pick_config"].enable_compliance)
            hand.closure_requested = True
            kwargs["on_state"](State.DONE)
            if not kwargs["finish"].wait(2):
                raise TimeoutError("fixture did not receive support")
            return {"completed": True}

        self.arm.side_effect = pickup
        self.submit("start", READY)
        self.wait_for_support()
        self.assertFalse(released.is_set())
        self.assertFalse(self.panel.status()["can_start"])
        self.submit("supported")
        self.finished("done")
        self.assertTrue(released.is_set())
        self.assertEqual(len(list(self.root.glob("runs/panel_pick_*/pickup_result.json"))), 1)

    def test_heartbeat_loss_after_grasp_stops_arm_and_preserves_hand_until_supported(self):
        self.native_fakes()
        self.planned()
        hand, released = self.fake_hand()
        closed = Event()

        def pickup(**kwargs):
            hand.closure_requested = True
            kwargs["on_state"](State.GRASP)
            closed.set()
            if not kwargs["cancel"].wait(2):
                raise TimeoutError("fixture did not receive stop")
            raise RuntimeError("Arm session stopped")

        self.arm.side_effect = pickup
        self.submit("start", READY)
        self.assertTrue(closed.wait(2))
        with self.assertRaisesRegex(ValueError, "support"):
            self.submit("supported")
        self.present.clear()
        self.wait_for_support()
        self.assertFalse(released.is_set())
        self.present.set()
        self.submit("supported")
        self.assertTrue(self.finished("stopped")["error"])
        self.assertTrue(released.is_set())
