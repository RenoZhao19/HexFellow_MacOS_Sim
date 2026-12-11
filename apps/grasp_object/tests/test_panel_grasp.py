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
        self.plan = dict(label="bottle", frame="maver_base", target_m=list(TARGET), verification={"passed": True},
                         waypoints=[dict(name="start", xyz_m=list(START)), dict(name="grasp", xyz_m=list(TARGET))])
        self.preview = self.stub("preview_pick", return_value=self.plan)
        self.recheck = self.stub("verify_plan_start", return_value=None)
        self.arm = self.stub("run_position_pick", side_effect=AssertionError("Unexpected arm session"))
        self.hand_context = self.stub("physical_hand", side_effect=AssertionError("Unexpected hand session"))
        self.stub("mounted_hand", return_value=SimpleNamespace(uid="test-uid"))
        self.lift = self.stub("stationary_lift", return_value=nullcontext(SimpleNamespace(read=Mock())))
        self.mount = self.stub("nominal_mount_observer", side_effect=RuntimeError("No Theta feedback"))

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

    def test_idle_panel_lists_missing_physical_setup_before_detection(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        self.panel.site_path.unlink()
        messages = self.panel.status()["pickup_setup"]
        self.assertEqual(len(messages), 2)
        self.assertIn("ZED", messages[0])
        self.assertIn(self.panel.site_path.name, messages[1])
        self.panel.vision.config["grasp_uvc_calibration"] = "verified.json"
        self.assertEqual(self.panel.status()["pickup_setup"], messages[1:])
        self.vision.assert_not_called()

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

    def test_factory_plan_uses_confirmed_stereo_point_and_never_enables_start(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        visual = dict(VISUAL, depth_m=.75, range_m=.86, raw_left_xyz_m=[.01,.42,.75])
        self.camera.preview_details.return_value = (None, visual, b"image")
        snapshot = self.detect()["observation"]
        with self.assertRaisesRegex(ValueError, "Cannot plan"):
            self.submit("plan")
        self.submit("confirm")
        self.assertTrue(self.panel.status()["can_plan"])
        self.assertEqual(self.panel.status()["plan_mode"], "urdf_preview")

        def result(passed):
            return dict(waypoints=[dict(name="start", xyz_m=list(START)), dict(name="grasp", xyz_m=list(TARGET))],
                        samples=[dict(actual_xyz_m=list(START)), dict(actual_xyz_m=list(TARGET))],
                        verification=dict(passed=passed, stopped_at=None if passed else "pregrasp",
                                          reason="" if passed else "Outside model reach"))

        with patch("hexfellow_demo.nominal_panel.build_panel_preview", side_effect=[result(False), result(True)]) as offline:
            for passed in (False, True):
                self.submit("plan")
                state = self.finished("previewed")
                self.assertTrue(state["can_plan"])
                self.assertFalse(state["can_start"])
                self.assertEqual(state["plan"]["kind"], "urdf_preview")
                self.assertEqual(state["plan"]["verification"]["passed"], passed)
                self.assertEqual(state["plan"]["model_trace_m"], [list(START), list(TARGET)])
                self.assertEqual(state["plan"]["waypoints"][1]["xyz"], list(TARGET))
                self.assertNotIn("samples", state["plan"])
                offline.assert_called_with(self.root, snapshot, self.panel.cancel, urls=URLS, site_path=self.panel.site_path, head_profile=None)
                with self.assertRaisesRegex(ValueError, "Cannot start"):
                    self.submit("start", READY)
        self.vision.assert_called_once()
        self.camera.preview_details.assert_called_once()
        self.preview.assert_not_called()
        self.load_plan.assert_not_called()
        self.arm.assert_not_called()
        self.hand_context.assert_not_called()
        again = self.detect()
        self.assertIsNone(again["plan"])
        self.assertFalse(again["can_plan"])

    def test_setup_search_uses_frozen_plan_and_keeps_arm_disabled(self):
        from dataclasses import asdict
        self.panel.update(phase="previewed", plan=dict(
            verification={"passed":False}, selected_tool="nominal GP80 assembly TCP", tcp_offset_m=[0,0,0],
            pick_config=asdict(Config()), encoder_monotonic_s=10.))
        with patch("hexfellow_demo.reach_setup.find_reach_setup", return_value={"status":"candidate","candidate":{}}):
            with self.assertRaisesRegex(ValueError, "current failed reach"):
                self.submit("find-setup", {"plan_stamp":9.})
            self.submit("find-setup", {"plan_stamp":10.})
            s = self.finished("previewed")
        self.assertEqual(s["plan"]["setup_search"]["status"], "candidate")
        self.assertFalse(s["can_start"])
        self.arm.assert_not_called()
        self.vision.assert_not_called()

    def test_confirm_and_plan_is_bound_to_the_displayed_capture(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        data = dict(VISUAL, depth_m=.5, range_m=.5, raw_left_xyz_m=[0.,0.,.5], capture_monotonic_s=123.)
        self.camera.preview_details.return_value = None, data, b"image"
        snapshot = self.detect()["observation"]
        self.assertEqual(self.panel.status()["plan_mode"], "urdf_preview")
        for wrong in (None, 122, True, float("nan")):
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                self.submit("confirm", dict(plan_preview=True, capture_monotonic_s=wrong))
            self.assertEqual(self.panel.status()["phase"], "detected")
        plan = dict(waypoints=[dict(name="start", xyz_m=list(START))], samples=[],
                    verification=dict(passed=True))
        with patch("hexfellow_demo.nominal_panel.build_panel_preview", return_value=plan) as offline:
            self.submit("confirm", dict(plan_preview=True, capture_monotonic_s=123.))
            self.assertFalse(self.finished("previewed")["can_start"])
            offline.assert_called_once_with(self.root, snapshot, self.panel.cancel, urls=URLS, site_path=self.panel.site_path, head_profile=None)
        self.camera.preview_details.assert_called_once()
        self.arm.assert_not_called()

    def test_candidate_binds_the_bracketed_target_and_fails_closed_without_geometry(self):
        import numpy as np

        self.panel.vision.config.update(grasp_uvc_factory_calibration="SN123.conf",
                                       grasp_head_calibration="head.json")
        visual = dict(VISUAL, depth_m=.5, range_m=.51, raw_left_xyz_m=[0., .1, .5],
                      capture_monotonic_s=20., eye_size_wh=[1280, 720])
        self.camera.preview_details.return_value = None, visual, b"image"
        matrix = np.eye(4)
        matrix[:3, 3] = [1., 2., 3.]
        metadata = dict(camera_mount_profile_sha256="a"*64, factory_sha256="b"*64, camera_serial="123")
        def read(size=None):
            if size is None:
                return 19.9, .112, None
            self.assertEqual(size, (1280, 720))
            return 20.1, .112, matrix, metadata
        self.mount.side_effect = None
        self.mount.return_value = nullcontext(read)
        state = self.detect()
        observation = state["observation"]
        self.mount.assert_called_once_with(self.root, lift_url=URLS["lift"], head_profile="head.json", factory_path="SN123.conf")
        self.assertEqual(observation["nominal_lift_url"], URLS["lift"])
        self.assertEqual(observation["nominal_base_xyz_m"], [1., 2.1, 3.5])
        self.assertEqual(observation["T_base_from_raw_left"], matrix.tolist())
        self.assertEqual(observation["camera_mount_source"], "head_landmark_candidate")
        self.assertEqual(observation["camera_mount_profile_sha256"], "a"*64)
        self.assertEqual(state["plan_mode"], "urdf_preview")
        self.assertFalse(state["can_start"])
        self.submit("confirm")
        self.assertTrue(self.panel.status()["can_plan"])
        del visual["eye_size_wh"]
        state = self.detect()
        self.assertIsNone(state["plan_mode"])
        self.assertIn("resolution", state["observation"]["nominal_position_error"])
        self.submit("confirm")
        self.assertFalse(self.panel.status()["can_plan"])

    def test_camera_profile_change_blocks_plan_and_start(self):
        from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
        self.panel.vision.config["grasp_uvc_calibration"] = "profile.json"
        self.stub("panel_files", return_value=(None, None, self.site.mapping, None))
        self.camera.expected_profile_sha256 = "a"*64
        with patch.object(RobotMapping, "load"):
            self.detect()
            self.submit("confirm")
            self.camera.expected_profile_sha256 = "b"*64
            self.submit("plan")
            self.assertIn("calibration changed", self.finished("error")["error"])
            self.preview.assert_not_called()
            self.detect()
            self.submit("confirm")
            self.submit("plan")
            self.assertEqual(self.finished("planned")["plan"]["camera_profile_sha256"], "b"*64)
        self.native_fakes()
        self.camera.expected_profile_sha256 = "c"*64
        self.submit("start", READY)
        self.assertIn("calibration changed", self.finished("error")["error"])
        self.hand_context.assert_not_called()
        self.arm.assert_not_called()

    def test_detect_and_confirm_show_base_xyz_when_lift_brackets_capture(self):
        import numpy as np

        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        visual = dict(VISUAL, depth_m=.5, range_m=.51, raw_left_xyz_m=[0., .1, .5], capture_monotonic_s=20.)
        self.camera.preview_details.return_value = None, visual, b"image"
        transform = np.eye(4)
        transform[:3, 3] = [1., 2., 3.]
        read = Mock(side_effect=[(19.9, .112, transform), (20.1, .112, transform)])
        self.mount.side_effect = None
        self.mount.return_value = nullcontext(read)
        detected = self.detect()
        self.submit("confirm")
        confirmed = self.panel.status()
        for state in (detected, confirmed):
            self.assertEqual(state["observation"]["nominal_base_xyz_m"], [1., 2.1, 3.5])
            self.assertEqual(state["observation"]["nominal_lift_m"], .112)
            self.assertIsNone(state["observation"]["position"])
            self.assertFalse(state["can_start"])
        self.assertTrue(confirmed["can_plan"])

        # A new detection without timely lift samples must drop the old coordinates.
        read.side_effect = [(19.8, .112, transform), (19.9, .112, transform)]
        fresh = self.detect()["observation"]
        self.assertIsNone(fresh.get("nominal_base_xyz_m"))
        self.assertIsNone(fresh.get("nominal_lift_m"))
        self.assertIn("bracket", fresh["nominal_position_error"])
        self.assertEqual(fresh["range_m"], .51)
        self.arm.assert_not_called()

    def test_factory_detection_without_confirmed_lift_preserves_stereo_and_opens_no_endpoints(self):
        self.panel.vision.config.update(grasp_uvc_factory_calibration="SN123.conf", grasp_head_calibration="head.json")
        visual = dict(VISUAL, depth_m=.5, range_m=.51, raw_left_xyz_m=[0., .1, .5])
        self.camera.preview_details.return_value = None, visual, b"image"
        self.submit("detect", {"label": "bottle"}, urls={"left": "x7-left", "right": "x7-right"})
        observation = self.finished("detected")["observation"]
        self.assertEqual(observation["raw_left_xyz_m"], visual["raw_left_xyz_m"])
        self.assertIn("confirm the Lift", observation["nominal_position_error"])
        self.mount.assert_not_called()

    def test_missing_mount_feedback_keeps_detected_stereo_point(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        visual = dict(VISUAL, depth_m=.5, range_m=.5, raw_left_xyz_m=[0., 0., .5], capture_monotonic_s=20.)
        self.camera.preview_details.return_value = None, visual, b"image"
        state = self.detect()
        self.assertIsNone(state["observation"].get("nominal_base_xyz_m"))
        self.assertEqual(state["observation"]["nominal_position_error"], "No Theta feedback")
        self.assertEqual(state["observation"]["raw_left_xyz_m"], [0., 0., .5])
        self.assertIn("No Theta feedback", state["message"])
        self.submit("confirm")
        self.assertTrue(self.panel.status()["can_plan"])
        self.assertFalse(self.panel.status()["can_start"])

    def test_cancelling_a_nominal_preview_drops_the_result(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        self.camera.preview_details.return_value = (None, dict(VISUAL, depth_m=.5, range_m=.5,
                                                              raw_left_xyz_m=[0.,0.,.5]), b"image")
        self.detect()
        self.submit("confirm")
        entered = Event()

        def cancel_preview(root, observation, cancel, *, urls, site_path, head_profile=None):
            entered.set()
            if not cancel.wait(2):
                raise RuntimeError("test did not cancel the plan")
            return {}

        with patch("hexfellow_demo.nominal_panel.build_panel_preview", side_effect=cancel_preview):
            self.submit("plan")
            self.assertTrue(entered.wait(1))
            self.submit("stop")
            state = self.finished("stopped")
            self.assertFalse(state["can_start"])
            self.assertIsNone(state["plan"])

    def test_factory_snapshot_without_surface_point_needs_new_detection(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        self.camera.preview_details.return_value = (None, dict(VISUAL, depth_m=.75, range_m=.86), b"image")
        info = self.detect()["observation"]
        self.assertEqual((info["depth_m"], info["range_m"], info["position"]), (.75, .86, None))
        self.submit("confirm")
        self.assertIn("detect again", self.panel.status()["message"])
        self.assertFalse(self.panel.status()["can_plan"])
        self.lift.assert_not_called()
        self.arm.assert_not_called()
        self.camera.preview_details.return_value = (None, VISUAL, b"new image")
        fresh = self.detect()
        self.assertIsNone(fresh["observation"].get("range_m"))
        self.assertIn("unavailable", fresh["message"])

    def test_stereo_detection_retries_a_box_without_depth_before_confirmation(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        surface = dict(VISUAL, box_xyxy=[20, 20, 50, 65], raw_left_xyz_m=[0., .1, .5],
                       depth_m=.5, range_m=.51, capture_monotonic_s=20.)
        self.camera.preview_details.side_effect = [(None, VISUAL, b"first"), (None, surface, b"second")]
        detected = self.detect()
        self.assertEqual(detected["observation"]["box_xyxy"], surface["box_xyxy"])
        self.assertEqual(detected["observation"]["capture_monotonic_s"], 20.)
        self.assertEqual(detected["preview_image"], "data:image/jpeg;base64,c2Vjb25k")
        self.submit("confirm")
        self.assertTrue(self.panel.status()["can_plan"])
        self.assertFalse(self.panel.status()["can_start"])

    def test_stereo_retry_preserves_the_image_of_the_last_matching_box(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        now = [100.]

        def capture(label):
            if now[0] == 100.:
                now[0] += .01
                return None, VISUAL, b"first"
            now[0] += 2.
            return None, None, b"empty"

        self.camera.preview_details.side_effect = capture
        with patch("hexfellow_demo.panel_grasp.monotonic", side_effect=lambda: now[0]):
            detected = self.detect()
        self.assertEqual(self.camera.preview_details.call_count, 2)
        self.assertEqual(detected["observation"]["box_xyxy"], VISUAL["box_xyxy"])
        self.assertEqual(detected["preview_image"], "data:image/jpeg;base64,Zmlyc3Q=")
        self.assertIsNone(detected["plan_mode"])

    def test_calibrated_camera_retries_until_it_has_a_base_point(self):
        try:
            from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
        except ImportError:
            self.skipTest("requires the Mac deployment runtime")
        self.panel.vision.config["grasp_uvc_calibration"] = "measured.json"
        self.stub("panel_files", return_value=(None, None, self.site.mapping, None))
        measured = Observation("bottle", DETECTED, .5, .94, monotonic())
        self.camera.preview_details.side_effect = [(None, VISUAL, b"first"), (measured, VISUAL, b"second")]
        with patch.object(RobotMapping, "load"):
            detected = self.detect()
        self.assertEqual(detected["observation"]["position"], DETECTED)
        self.assertEqual(detected["plan_mode"], "measured")
        self.assertEqual(detected["preview_image"], "data:image/jpeg;base64,c2Vjb25k")

    def test_stereo_retry_reports_camera_failure(self):
        self.panel.vision.config["grasp_uvc_factory_calibration"] = "SN123.conf"
        self.camera.preview_details.side_effect = [(None, VISUAL, b"first"), RuntimeError("camera lost")]
        self.submit("detect", {"label": "bottle"})
        state = self.finished("error")
        self.assertIn("camera lost", state["error"])
        self.assertIsNone(state["observation"])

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

    def test_changed_start_refused_before_hand_or_arm_startup(self):
        self.native_fakes()
        self.planned()
        self.recheck.side_effect = RuntimeError("Arms or lift moved away from the planned start")
        self.submit("start", READY)
        self.assertIn("planned start", self.finished("error")["error"])
        _, camera, plan = self.recheck.call_args.args
        self.assertEqual(camera.position, list(TARGET))
        self.assertIs(plan, self.plan)
        self.hand_context.assert_not_called()
        self.arm.assert_not_called()

    def test_failed_measured_ik_preserves_result_and_blocks_start(self):
        self.plan["verification"] = {"passed": False, "stopped_at": "pregrasp", "reason": "outside reach"}
        self.detect()
        self.submit("confirm")
        self.submit("plan")
        status = self.finished("unreachable")
        self.assertFalse(status["can_start"])
        self.assertTrue(status["can_plan"])
        self.assertIn("outside reach", status["message"])
        self.assertIs(status["plan"], self.plan)
        with self.assertRaisesRegex(ValueError, "Cannot start"):
            self.submit("start", READY)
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
