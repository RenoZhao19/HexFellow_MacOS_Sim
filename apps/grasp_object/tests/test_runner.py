import time
import unittest
from dataclasses import replace
from threading import Event

from hexfellow_demo.controller import Config, PickController, State
from hexfellow_demo.runner import run_pick
from hexfellow_demo.simulation import SimArm, SimCamera


class RunnerTests(unittest.TestCase):
    def test_waiting_for_vision_keeps_arm_feedback_active(self):
        arm = SimArm()
        cancel = Event()
        calls = []
        original_read = arm.read

        def read():
            calls.append(time.monotonic())
            if len(calls) >= 3:
                cancel.set()
            return original_read()

        class SlowCamera:
            def observe(self, *args):
                if not cancel.wait(1):
                    raise RuntimeError("Control stopped while waiting for camera")
                return None

        arm.read = read
        controller = PickController(arm)
        self.assertEqual(run_pick(controller, SlowCamera(), cancel=cancel), State.STOPPED)
        self.assertGreaterEqual(len(calls), 3)

    def test_runner_drives_acquisition_and_verification(self):
        # A stationary test double follows each reference within one tick.
        class Arm(SimArm):
            def move(self, position):
                super().move(position)
                self.position = position

        class Camera(SimCamera):
            def observe(self, *args):
                return replace(super().observe(*args), captured_at=time.monotonic())

        arm = Arm(position=(0.34, 0.04, 0.12))
        ctrl = PickController(arm, Config(pregrasp_offset=(0, 0, 0), lift_height_m=0.001))
        transitions = []
        self.assertEqual(run_pick(ctrl, Camera(arm), on_state=transitions.append), State.DONE)
        self.assertEqual(transitions, [State.ACQUIRE, State.FOLLOW, State.VERIFY,
                                      State.GRASP, State.LIFT, State.DONE])
