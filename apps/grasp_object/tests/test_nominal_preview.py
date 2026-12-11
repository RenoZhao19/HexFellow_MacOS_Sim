from importlib.util import find_spec
import unittest

import numpy as np

from hexfellow_demo.nominal_preview import build_preview


@unittest.skipUnless(find_spec("hexfellow_deploy"), "requires the local deployment runtime")
class NominalPreviewTests(unittest.TestCase):
    def test_raw_urdf_transform_and_reachable_fixed_lift_trajectory(self):
        # Offline reference posture and synthetic raw observation near its right TCP.
        right = np.array([-1.247497, .504388, -.512491, 1.362925, 1.932356, .602077, -.196507])
        left = right * [-1, 1, -1, 1, -1, 1, -1]
        plan = build_preview(raw_left_xyz_m=[.427446, .196116, .577054], lift_m=.422,
                             left_q_rad=left, right_q_rad=right, tcp_offset_m=[0., 0., 0.])
        np.testing.assert_allclose(plan["camera_base_xyz_m"], [.15880973, .06, 1.45971669], atol=1e-7)
        self.assertTrue(plan["verification"]["passed"], plan["verification"]["reason"])
        self.assertEqual([p["name"] for p in plan["waypoints"]], ["start", "pregrasp", "grasp", "lift"])
        self.assertLess(np.linalg.norm(np.asarray(plan["samples"][-1]["actual_xyz_m"]) -
                                       plan["waypoints"][-1]["xyz_m"]), .002)
        bound = plan["reach_bound"]
        self.assertAlmostEqual(bound["max_any_rotation_m"], .82346519, places=7)
        self.assertAlmostEqual(bound["max_shoulder_to_wrist_m"], .64534658, places=7)
        for w in plan["waypoints"]:
            required = bound["required_shoulder_to_wrist_by_goal_m"][w["name"]]
            self.assertLessEqual(required, bound["max_shoulder_to_wrist_m"])
        for sample in plan["samples"]:
            np.testing.assert_allclose(sample["left_q_rad"], left, atol=1e-8, rtol=0)

    def test_snapshot_transform_replaces_urdf_pose_in_both_plan_and_replay(self):
        from unittest.mock import patch
        from hexfellow_demo.replay_reach import replay

        matrix = np.eye(4)
        matrix[:3, 3] = [.4, .2, .6]
        args = dict(raw_left_xyz_m=[.04, .2, .9], lift_m=.30, left_q_rad=[0]*7,
                    right_q_rad=[123]*7, camera_mount_source="head_landmark_candidate")
        with patch("hexfellow_demo.nominal_preview.urdf_camera_pose", side_effect=AssertionError("stale mount")):
            with self.assertRaisesRegex(ValueError, "captured camera transform"):
                build_preview(**args)
            plan = build_preview(**args, base_from_raw_left=matrix.tolist())
            np.testing.assert_allclose(plan["target_base_xyz_m"], [.44, .4, 1.5])
            plan["start_q_rad"] = [0]*7 + [123]*7
            plan.pop("samples")  # The panel exports the two measured arm poses in start_q_rad.
            with patch("hexfellow_demo.replay_reach.find_reach_setup", return_value={"candidate": None}):
                report, chosen, _ = replay(plan)
            np.testing.assert_allclose(chosen["target_base_xyz_m"], plan["target_base_xyz_m"])
            self.assertEqual(report["camera_mount_source"], args["camera_mount_source"])

    def test_default_uses_umi_cad_for_the_selected_arm(self):
        from hexfellow_demo.umi_tool import resolve_arm_tool
        plan = build_preview(raw_left_xyz_m=[.04, .2, .9], lift_m=.30,
                             left_q_rad=[0]*7, right_q_rad=[123]*7)
        offset, label = resolve_arm_tool({"side": "right", "tool_model": "umi_v1.1"})
        self.assertEqual(plan["selected_tool"], label)
        np.testing.assert_allclose(plan["tcp_offset_m"], offset)
        self.assertGreater(np.linalg.norm(offset), .001)
        self.assertEqual(plan["verification"]["stopped_at"], "start")

    def test_invalid_encoder_start_still_marks_requested_geometry_unverified(self):
        plan = build_preview(raw_left_xyz_m=[.04, .2, .9], lift_m=.30,
                             left_q_rad=[0]*7, right_q_rad=[123]*7, tcp_offset_m=[0, 0, .02])
        self.assertFalse(plan["verification"]["passed"])
        self.assertEqual(plan["verification"]["stopped_at"], "start")
        self.assertAlmostEqual(plan["reach_bound"]["max_any_rotation_m"], .84346519, places=7)
        self.assertEqual(len(plan["samples"]), 1)
        self.assertEqual(len(plan["waypoints"]), 4)
