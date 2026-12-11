from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from hexfellow_demo.nominal_panel import build_panel_preview, nominal_snapshot_position, preview_settings


URLS = {"left": "left-check", "right": "right-check", "lift": "lift-check"}


class FrozenPreviewTests(unittest.TestCase):
    def test_saved_point_is_preserved_and_legacy_snapshot_cannot_plan(self):
        stop = Event()
        with patch("hexfellow_demo.nominal_panel._stationary_snapshot") as encoders:
            with self.assertRaisesRegex(ValueError, "Detect again"):
                build_panel_preview(Path("."), dict(label="bottle", range_m=.8, depth_m=.75), stop, urls=URLS)
            encoders.assert_not_called()
            obs = dict(label="bottle", raw_left_xyz_m=[.15,.28,.71],
                       pixel_rectified_uv=[733,420], capture_monotonic_s=1.)
            with TemporaryDirectory() as tmp, patch("hexfellow_demo.nominal_preview.build_preview", return_value={}) as solve:
                root = Path(tmp)
                (root/"configs/local").mkdir(parents=True)
                (root/"configs/local/panel.json").write_text("{}")
                encoders.return_value = list(range(14)), .42, 2.
                plan = build_panel_preview(root, obs, stop, urls=URLS)
                inputs = solve.call_args.kwargs
                self.assertEqual(inputs["raw_left_xyz_m"], obs["raw_left_xyz_m"])
                self.assertEqual(inputs["config"].speed_m_s, .025)
                self.assertEqual(inputs["left_q_rad"] + inputs["right_q_rad"], list(range(14)))
                self.assertEqual(plan["start_q_rad"], list(range(14)))
                self.assertEqual(plan["pick_config"], asdict(inputs["config"]))
                from hexfellow_demo.umi_tool import resolve_arm_tool
                offset, name = resolve_arm_tool({"side": "right", "tool_model": "umi_v1.1"})
                self.assertEqual(inputs["tcp_offset_m"], offset)
                self.assertEqual(inputs["selected_tool"], name)
                self.assertEqual(plan["target_snapshot"]["pixel_rectified_uv"], obs["pixel_rectified_uv"])
                self.assertEqual(plan["target_snapshot"]["camera_request_monotonic_s"], 1.)
                self.assertEqual(plan["encoder_monotonic_s"], 2.)
                encoders.assert_called_once_with(root, stop, URLS)
                with self.assertRaisesRegex(ValueError, "confirmed lift changed"):
                    build_panel_preview(root, dict(obs, nominal_lift_url="old-lift"), stop, urls=URLS)
                with self.assertRaisesRegex(ValueError, "Lift height changed"):
                    build_panel_preview(root, dict(obs, nominal_lift_m=.1), stop, urls=URLS)
                self.assertEqual(solve.call_count, 1)
                stop.set()
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    build_panel_preview(root, obs, stop, urls=URLS)
                self.assertEqual(encoders.call_count, 2)

    def test_candidate_observer_uses_active_eye_mode_and_measured_lift(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock
        import numpy as np
        from hexfellow_demo.nominal_panel import nominal_mount_observer
        from hexfellow_demo.head_mount import Candidate
        from hexfellow_deploy.robot.upstream import PROJECT_ROOT

        app = PROJECT_ROOT / "apps/grasp_object"
        profile = "../../calibration/config/camera/camera_parameters_20261008.json"
        factory = "../../configs/local/SN32701991.conf"
        if not (app/factory).is_file() or not (PROJECT_ROOT/"configs/local/panel.json").is_file():
            self.skipTest("Mac site-specific ZED optics and connection record are required")
        urdf = PROJECT_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
        expected = Candidate.load(app/profile, app/factory, (1280,720))
        lift = SimpleNamespace(read=Mock(side_effect=[(1.,.42),(2.,.42)]))
        with patch("hexfellow_demo.position_pick.stationary_lift", return_value=nullcontext(lift)) as open_lift:
            with nominal_mount_observer(app, lift_url=URLS["lift"], head_profile=profile, factory_path=factory) as sample:
                self.assertEqual(sample(), (1., .42, None))
                stamp, height, matrix, info = sample((1280,720))
        self.assertEqual(open_lift.call_args.args[0], URLS["lift"])
        self.assertEqual((stamp, height), (2., .42))
        np.testing.assert_allclose(matrix, expected.base_from_raw(urdf, .42))
        self.assertEqual(info["camera_serial"], "32701991")
        self.assertEqual(info["camera_mount_profile_sha256"], expected.profile_sha256)

    def test_candidate_preview_uses_frozen_matrix_or_requires_new_detection(self):
        matrix = [[1.,0.,0.,.4],[0.,1.,0.,.3],[0.,0.,1.,.2],[0.,0.,0.,1.]]
        obs = dict(label="bottle", raw_left_xyz_m=[.15,.28,.71], nominal_lift_m=.42,
                   camera_mount_source="head_landmark_candidate", camera_mount_profile="head.json",
                   T_base_from_raw_left=matrix, eye_size_wh=[1280,720])
        with TemporaryDirectory() as folder, patch("hexfellow_demo.nominal_panel._stationary_snapshot",
                return_value=(list(range(14)), .42, 2.)), patch(
                "hexfellow_demo.nominal_preview.build_preview", return_value={}) as solve:
            root = Path(folder)
            (root/"configs/local").mkdir(parents=True)
            (root/"configs/local/panel.json").write_text("{}")
            plan = build_panel_preview(root, obs, Event(), urls=URLS, head_profile="head.json")
            self.assertEqual(solve.call_args.kwargs["base_from_raw_left"], matrix)
            self.assertEqual(plan["target_snapshot"]["eye_size_wh"], [1280,720])
            self.assertEqual(plan["target_snapshot"]["camera_mount_profile"], "head.json")
            with self.assertRaisesRegex(ValueError, "Detect again"):
                build_panel_preview(root, obs, Event(), urls=URLS, head_profile="other.json")
            del obs["T_base_from_raw_left"]
            with self.assertRaisesRegex(ValueError, "Detect again"):
                build_panel_preview(root, obs, Event(), urls=URLS, head_profile="head.json")
            self.assertEqual(solve.call_count, 1)

    def test_partial_site_supplies_installed_tool_and_matching_class_settings(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "site.json"
            path.write_text(json.dumps({"arm":{"side":"left", "tcp_offset_m":[.02,.01,-.04]},
                                         "pick":{"label":"bottle", "grasp_offset":[0,.015,.01],
                                                 "approach_pitch_deg":-35,"speed_m_s":None}}))
            config, side, offset, workspace, _ = preview_settings(path, "bottle")
            self.assertEqual(side, "left")
            self.assertEqual(offset, (.02,.01,-.04))
            self.assertEqual(config.grasp_offset, [0,.015,.01])
            self.assertEqual(config.approach_pitch_deg, -35)
            self.assertIsNone(workspace)
            self.assertEqual(preview_settings(path, "cup")[0].approach_pitch_deg, 0)

    def test_detection_base_xyz_uses_only_bracketing_stationary_mount_samples(self):
        import numpy as np
        pose = np.array([[0,0,1,.1],[-1,0,0,.05],[0,-1,0,1.4],[0,0,0,1.]])
        obs = dict(raw_left_xyz_m=[.2,.3,.8], capture_monotonic_s=2.)
        before, after = (1.9,.42,pose), (2.1,.42,pose)
        np.testing.assert_allclose(nominal_snapshot_position(obs,before,after), [.9,-.15,1.1])
        for end in ((1.99,.42,pose),(2.1,.44,pose)):
            with self.assertRaisesRegex(ValueError, "bracket"):
                nominal_snapshot_position(obs,before,end)
