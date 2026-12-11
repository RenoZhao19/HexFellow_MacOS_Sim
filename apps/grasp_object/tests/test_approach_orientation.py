import unittest
from dataclasses import replace
from math import radians
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hexfellow_demo.approach_orientation import angular_error_deg, pitch_delta, set_pinch_goal
from hexfellow_demo.controller import Config, PickController, State
from hexfellow_demo.simulation import SimArm, SimCamera


class ApproachOrientationTest(unittest.TestCase):
    def test_native_target_rotates_tool_offset_about_base_y(self):
        # Wrist starts rolled 90 degrees about X, so base Y differs from local Y.
        wrist = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        native = SimpleNamespace(translation=np.array([.5, -.2, .7]), rotation=wrist)
        tool_offset = np.array([.033, -.019, .12])
        start = native.translation + wrist @ tool_offset
        desired = np.array([.4, 0., .65])
        delta = pitch_delta(-60., .5)
        goal = SimpleNamespace()
        set_pinch_goal(goal, native, start, desired, delta)
        np.testing.assert_allclose(goal.translation + goal.rotation @ tool_offset, desired, atol=1e-12)
        np.testing.assert_allclose(goal.rotation[:, 0], [3**.5 / 2, 0, .5], atol=1e-12)
        self.assertAlmostEqual(angular_error_deg(wrist, goal.rotation), 30)
        set_pinch_goal(goal, native, start, desired, pitch_delta(0., 1.))
        np.testing.assert_allclose(goal.rotation, native.rotation)
        np.testing.assert_allclose(goal.translation, native.translation + desired - start)

    def test_time_scaling_respects_angular_rate_even_at_zero_length(self):
        cfg = Config(approach_pitch_deg=-50.)
        for distance in [0., .0001, .5]:
            seg = cfg.approach_segment((0., 0., 0.), (distance, 0., 0.))
            duration = seg.duration
            self.assertGreaterEqual(duration, 1.875*radians(50)/.15)
            previous = seg.fraction
            for _ in range(1000):
                seg.advance(duration/1000.)
                self.assertLessEqual(abs(seg.fraction-previous)*radians(50)/(duration/1000.), .15 + 1e-8)
                previous = seg.fraction
            self.assertAlmostEqual(seg.fraction, 1.)

    def test_invalid_angles_and_missing_measured_wrist(self):
        for angle in (91., -91., float('nan'), float('inf'), '12', True, None):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                Config(approach_pitch_deg=angle)
        arm = SimArm()
        ctrl = PickController(arm, Config(approach_pitch_deg=-30.))
        self.assertEqual(ctrl.step(0.), State.FAULT)
        self.assertIn('measured wrist orientation', ctrl.error)

    def test_fixed_wrist_with_explicit_misalignment_holds_and_faults(self):
        arm = SimArm()
        cam = SimCamera(arm)
        ctrl = PickController(arm)
        hardware_read = arm.read
        with patch.object(arm, 'read', side_effect=lambda: replace(hardware_read(), orientation_ready=False)):
            for _ in range(2000):
                arm.advance(.02)
                obs = cam.observe('bottle', ctrl.target) if ctrl.state is State.ACQUIRE else None
                if ctrl.step(arm.time_s, obs) is State.FAULT:
                    break
        self.assertEqual(ctrl.state, State.FAULT)
        self.assertIn('Wrist orientation', ctrl.error)

    def test_yield_and_rejoin_freeze_pitch_then_grasp_requires_aligned_wrist(self):
        arm = SimArm()
        cam = SimCamera(arm)
        ctrl = PickController(arm, Config(approach_pitch_deg=-35.))
        hardware_read = arm.read
        wrist_ready = True
        def sample(push_n=0.):
            arm.advance(.02, push_n)
            obs = cam.observe('bottle', ctrl.target) if ctrl.state in (State.ACQUIRE, State.VERIFY) else None
            return ctrl.step(arm.time_s, obs)

        with patch.object(arm, 'read', side_effect=lambda: replace(hardware_read(), orientation_ready=wrist_ready)):
            for _ in range(55):
                sample()
            self.assertEqual(ctrl.state, State.FOLLOW)
            fraction = ctrl.approach_fraction
            self.assertGreater(fraction, 0.)
            self.assertLess(fraction, 1.)
            for _ in range(30):
                sample(10.)
                self.assertEqual(ctrl.approach_fraction, fraction)
            self.assertEqual(ctrl.state, State.YIELD)
            for _ in range(500):
                sample()
                self.assertEqual(ctrl.approach_fraction, fraction)
                if ctrl.state is State.FOLLOW:
                    break
            self.assertEqual(ctrl.state, State.FOLLOW)
            for _ in range(1500):
                if sample() is State.VERIFY:
                    break
            self.assertEqual(ctrl.state, State.VERIFY)
            self.assertEqual(ctrl.approach_fraction, 1.)
            wrist_ready = False
            with patch.object(arm, 'close_gripper') as close:
                self.assertEqual(sample(), State.FAULT)
                close.assert_not_called()
            self.assertIn('Wrist orientation', ctrl.error)
