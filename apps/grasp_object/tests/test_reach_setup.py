from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("hexfellow_deploy"), "requires deployment geometry")
class ReachSetupTests(unittest.TestCase):
    def setUp(self):
        from hexfellow_demo import reach_setup
        self.module = reach_setup
        self.plan = dict(verification={"passed": False}, target_base_xyz_m=[.577, -.076, .664],
                         start_q_rad=[.1] * 7 + [-.1] * 7, lift_m=.422, side="right")
        from hexfellow_demo.controller import Config
        self.config = Config(speed_m_s=.025)
        mock = patch.object(reach_setup, "build_base_preview")
        self.planner = mock.start()
        self.addCleanup(mock.stop)

    @staticmethod
    def trial(passed):
        return dict(verification=dict(passed=passed), selected_tool="specified pinch offset", collision_check=False)

    def test_verified_candidates_preserve_physical_geometry_and_stop_on_first_pass(self):
        self.planner.side_effect = [self.trial(False), self.trial(True), self.trial(True)]
        offset = (.003, -.014, .04)
        check_point = lambda p: None
        result = self.module.find_reach_setup(
            self.plan, config=self.config, tcp_offset_m=offset, check_point=check_point,
            candidates=[(.422, 0.), (.3, -45.), (.3, -45.), (.28, -50.), (.27, -50.)])
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["candidate"]["lift_m"], .28)
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(self.planner.call_count, 3)
        alternate = result["raised_target"]
        self.assertAlmostEqual(alternate["raise_m"], .142)
        np.testing.assert_allclose(alternate["target_base_xyz_m"], [.577, -.076, .806])
        self.assertEqual(self.planner.call_args.kwargs["lift_m"], self.plan["lift_m"])
        np.testing.assert_allclose(self.planner.call_args.kwargs["target_base_xyz_m"], alternate["target_base_xyz_m"])
        args = self.planner.call_args_list[1].kwargs
        np.testing.assert_allclose(args["target_base_xyz_m"], self.plan["target_base_xyz_m"])
        np.testing.assert_allclose(args["right_q_rad"], [-.1]*7)
        self.assertEqual(args["tcp_offset_m"], offset)
        self.assertIs(args["check_point"], check_point)
        self.assertEqual(args["config"].approach_pitch_deg, -50.)
        self.assertEqual(self.config.approach_pitch_deg, 0.)

    def test_saved_offset_and_tool_label_survive_replanning(self):
        from dataclasses import asdict
        self.planner.return_value = self.trial(True)
        for label, offset in [("nominal GP80 assembly TCP", [0, 0, 0]),
                              ("mounted UMI CAD", [.01, .02, -.015])]:
            self.plan.update(selected_tool=label, tcp_offset_m=offset, pick_config=asdict(self.config))
            self.module.find_reach_setup(self.plan, candidates=[(.28, -50.)])
            self.assertEqual(self.planner.call_args.kwargs["selected_tool"], label)
            self.assertEqual(self.planner.call_args.kwargs["tcp_offset_m"], offset)

    def test_unsuitable_raised_target_is_omitted(self):
        self.planner.side_effect = [self.trial(True), self.trial(False)]
        result = self.module.find_reach_setup(self.plan, config=self.config, candidates=[(.28, -50.)])
        self.assertEqual(result["status"], "candidate")
        self.assertNotIn("raised_target", result)
        self.assertEqual(self.planner.call_count, 2)
        self.planner.reset_mock(side_effect=True)
        self.planner.return_value = self.trial(True)
        def within_workspace(point):
            if point[2] > .8:
                raise ValueError("Outside workspace")
        result = self.module.find_reach_setup(self.plan, config=self.config, candidates=[(.28, -50.)],
                                              check_point=within_workspace)
        self.assertEqual(result["status"], "candidate")
        self.assertNotIn("raised_target", result)
        self.planner.assert_called_once()

    def test_none_and_bounded_failure(self):
        self.planner.return_value = self.trial(False)
        result = self.module.find_reach_setup(self.plan, config=self.config,
                                              candidates=[(.22 + i*.01, -35.) for i in range(10)])
        self.assertEqual(result["status"], "none")
        self.assertIsNone(result["candidate"])
        self.assertEqual(self.planner.call_count, self.module.MAX_ATTEMPTS)

    def test_cancel_and_already_reachable_skip_solver(self):
        with self.assertRaises(InterruptedError):
            self.module.find_reach_setup(self.plan, config=self.config, cancelled=lambda:True,
                                         candidates=[(.28,-50.)])
        self.plan["verification"]["passed"] = True
        self.assertEqual(self.module.find_reach_setup(self.plan)["status"], "already_reachable")
        self.planner.assert_not_called()

    def test_corrected_target_includes_lower_lift_and_steeper_pitch_within_budget(self):
        self.plan.update(reach_bound={"shoulder_base_m":[.0694, -.1853, 1.3109],
                                    "max_any_rotation_m":.831952},
                         wrist_quaternion_xyzw=[.99584, -.04385, -.05027, -.06202])
        target = [.52307, -.039928, .63419]
        candidates = list(self.module._setup_candidates(self.plan, target, self.config))
        self.assertTrue(any(abs(height - .26) < 1e-6 and pitch == -50.
                            for height, pitch in candidates[:self.module.MAX_ATTEMPTS]))

    def test_initializer_proposes_reachable_scenario_without_using_raw_camera_point(self):
        self.plan.update(reach_bound={"shoulder_base_m":[.0694,-.1853,1.3109], "max_any_rotation_m":.82347},
                         wrist_quaternion_xyzw=[.99584,-.04385,-.05027,-.06202])
        height, pitch = next(self.module._setup_candidates(
            self.plan, self.plan["target_base_xyz_m"], self.config))
        self.assertAlmostEqual(height, .28)
        self.assertEqual(pitch, -50.)
