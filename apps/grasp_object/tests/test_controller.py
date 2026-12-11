import unittest
from dataclasses import replace
from math import dist
from unittest.mock import patch

from hexfellow_demo.controller import Config, PickController, State
from hexfellow_demo.simulation import SimArm, SimCamera


class PickupTest(unittest.TestCase):
    def setUp(self):
        self.arm = SimArm()
        self.camera = SimCamera(self.arm)
        self.config = Config()
        self.controller = PickController(self.arm, self.config)
        self.history = []

    def tick(self, push_n=0.0):
        self.arm.advance(0.02, push_n)
        state = self.controller.state
        observation = None
        if state in (State.ACQUIRE, State.VERIFY):
            observation = self.camera.observe("bottle", self.controller.target)
        result = self.controller.step(self.arm.time_s, observation)
        self.history.append(result)
        return result

    def run_to(self, state, push_n=0.0):
        for _ in range(2000):
            if self.tick(push_n) == state:
                return
            if self.controller.state in (State.FAULT, State.DONE, State.STOPPED):
                break
        self.fail(f"Expected {state}, reached {self.controller.state}")

    def push_during_approach(self):
        self.run_to(State.FOLLOW)
        for _ in range(25):
            self.assertEqual(self.tick(), State.FOLLOW)
        self.run_to(State.YIELD, push_n=10.0)
        paused = self.controller.reference
        for _ in range(40):
            self.assertEqual(self.tick(push_n=10.0), State.YIELD)
            self.assertEqual(self.controller.reference, paused)
        self.assertGreater(dist(self.arm.position, paused), 0.045)
        return paused

    def test_release_returns_to_paused_point_before_pickup_resumes(self):
        original_z = self.arm.bottle_position[2]
        paused = self.push_during_approach()
        self.run_to(State.REJOIN)
        for _ in range(500):
            if self.tick() == State.FOLLOW:
                break
            self.assertEqual(self.controller.state, State.REJOIN)
            self.assertEqual(self.controller.reference, paused)
        self.assertEqual(self.controller.state, State.FOLLOW)
        self.assertLessEqual(dist(self.arm.position, paused), self.config.position_tol_m)
        self.run_to(State.DONE)
        self.assertIn(State.VERIFY, self.history)
        self.assertIn(State.GRASP, self.history)
        self.assertTrue(self.arm.read().grasped)
        self.assertGreaterEqual(
            self.arm.bottle_position[2],
            original_z + self.config.lift_height_m - self.config.position_tol_m,
        )

    def test_second_push_during_rejoin_preserves_original_pause_point(self):
        paused = self.push_during_approach()
        self.run_to(State.REJOIN)
        self.run_to(State.YIELD, push_n=10.0)
        self.assertEqual(self.controller.reference, paused)
        self.run_to(State.REJOIN)
        self.run_to(State.FOLLOW)
        self.assertLessEqual(dist(self.arm.position, paused), self.config.position_tol_m)
        self.run_to(State.DONE)

    def test_one_short_force_spike_does_not_interrupt_pickup(self):
        self.run_to(State.FOLLOW)
        self.tick(push_n=12.0)
        self.run_to(State.DONE)
        self.assertNotIn(State.YIELD, self.history)
        self.assertTrue(self.arm.read().grasped)

    def test_compliance_off_holds_through_debounce_then_latches_stop(self):
        self.controller = PickController(self.arm, replace(self.config, enable_compliance=False))
        self.run_to(State.FOLLOW)
        for _ in range(15):
            self.tick()
        paused = self.controller.reference
        self.assertEqual(self.tick(push_n=12.), State.FOLLOW)
        self.assertEqual(self.controller.reference, paused)
        self.run_to(State.STOPPED, push_n=12.)
        self.assertEqual(self.controller.reference, paused)
        self.assertNotIn(State.YIELD, self.history)
        self.assertNotIn(State.GRASP, self.history)
        self.check_terminal_hold(State.STOPPED)

    def test_compliance_off_handles_spike_and_protects_grasp(self):
        self.controller = PickController(self.arm, replace(self.config, enable_compliance=False))
        self.run_to(State.FOLLOW)
        self.tick(push_n=12.)
        self.run_to(State.VERIFY)
        with patch.object(self.arm, "close_gripper") as close:
            self.assertEqual(self.tick(push_n=12.), State.FAULT)
            close.assert_not_called()

    def test_compliance_off_completes_undisturbed_pick(self):
        self.controller = PickController(self.arm, replace(self.config, enable_compliance=False))
        self.run_to(State.DONE)
        self.assertTrue(self.arm.read().grasped)
        self.assertNotIn(State.YIELD, self.history)

    def test_moved_bottle_prevents_grasp(self):
        self.run_to(State.FOLLOW)
        x, y, z = self.arm.bottle_position
        self.arm.bottle_position = (x, y + 0.08, z)
        self.run_to(State.FAULT)
        self.assertNotIn(State.GRASP, self.history)
        self.assertNotIn(State.LIFT, self.history)
        self.assertFalse(self.arm.read().grasped)

    def test_approved_surface_requires_fresh_confirmation_and_keeps_exact_plan(self):
        expected = self.arm.bottle_position
        x, y, z = expected
        self.controller = PickController(self.arm, self.config, expected_target_m=expected)
        self.arm.advance(.02)
        with patch.object(self.arm, "open_gripper") as open_hand:
            frame = self.camera.observe("bottle")
            old = replace(frame, captured_at=self.arm.time_s - .01)
            self.assertEqual(self.controller.step(self.arm.time_s, old), State.ACQUIRE)
            mismatch = replace(frame, position=(x, y + 2*self.config.target_tol_m, z))
            self.assertEqual(self.controller.step(self.arm.time_s, mismatch), State.ACQUIRE)
            self.assertIsNone(self.controller.target)
            open_hand.assert_not_called()

            nearby = replace(frame, position=(x, y + self.config.target_tol_m/2, z))
            self.assertEqual(self.controller.step(self.arm.time_s, nearby), State.FOLLOW)
            self.assertEqual(self.controller.target, expected)
            open_hand.assert_called_once()
        self.run_to(State.VERIFY)
        self.assertEqual(self.controller.reference, self.config.approach_points(expected)[1])
        self.run_to(State.DONE)

    def test_verify_requires_a_frame_captured_after_arrival(self):
        self.run_to(State.VERIFY)
        # This frame is inside the age limit but predates arrival at the grasp point.
        obs = replace(self.camera.observe("bottle"), captured_at=self.arm.time_s - 0.01)
        self.arm.advance(0.02)
        self.assertEqual(self.controller.step(self.arm.time_s, obs), State.VERIFY)
        self.assertFalse(self.arm.read().grasped)
        self.assertEqual(self.tick(), State.GRASP)

    def test_unconfirmed_grasp_times_out_before_lift(self):
        self.run_to(State.VERIFY)
        with patch.object(self.arm, "close_gripper") as close:
            self.run_to(State.FAULT)
            close.assert_called_once()
        self.assertIn(State.GRASP, self.history)
        self.assertNotIn(State.LIFT, self.history)

    def test_object_lost_while_lifting_faults_immediately(self):
        self.run_to(State.LIFT)
        self.arm.open_gripper()
        self.assertEqual(self.tick(), State.FAULT)

    def check_terminal_hold(self, terminal):
        held = self.arm.position
        with patch.object(self.arm, "move") as move:
            for _ in range(20):
                self.assertEqual(self.tick(), terminal)
            move.assert_not_called()
        self.assertEqual(self.arm.position, held)

    def test_operator_stop_holds_pose_and_retains_grip(self):
        self.run_to(State.LIFT)
        for _ in range(10):
            self.assertEqual(self.tick(), State.LIFT)
        self.assertEqual(self.controller.stop(), State.STOPPED)
        self.check_terminal_hold(State.STOPPED)
        self.assertTrue(self.arm.read().grasped)

    def test_late_tick_latches_fault_and_holds(self):
        self.run_to(State.FOLLOW)
        self.arm.advance(self.config.max_tick_gap_s + 0.05)
        self.assertEqual(self.controller.step(self.arm.time_s), State.FAULT)
        self.check_terminal_hold(State.FAULT)


if __name__ == "__main__":
    unittest.main()
