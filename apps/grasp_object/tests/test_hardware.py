"""Drive the panel bridge against the deployment's message shapes without any device."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hexfellow_demo.hardware import MaverSettings, MaverX4Arm


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.clock = patch("hexfellow_demo.hardware.monotonic", side_effect=lambda: self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.status = dict(phase="running", manual_tcp=dict(enabled=False), request_id=None)
        self.requests = []
        self.events = []
        self.pose = dict(position_m=[0.5, 0, 0.9], quaternion_xyzw=[0, 0, 1, 0])
        self.poses = {"left": self.pose, "right": dict(position_m=[0.4, -0.2, 1.0],
                                                       quaternion_xyzw=[1, 0, 0, 0])}
        self.force = (0, 20, 0)
        self.force_time_bias = 0
        topics = dict(status=SimpleNamespace(get=lambda **kw: dict(self.status, published_s=self.now)),
                      request=SimpleNamespace(put=self.publish),
                      feedback=SimpleNamespace(get=lambda **kw: {"measured": {
                          "timestamp_s": self.now, "joint_positions": {}}}))
        kin = SimpleNamespace(update=lambda q: None, packet=lambda: {"tcp_poses": self.poses})
        hand = SimpleNamespace(open=lambda: self.events.append("open"),
                               close=lambda: self.events.append("close"),
                               grasp_feedback=lambda: (self.now, False))
        cfg = MaverSettings("left", (0.02, 0, 0), (0, -1, 0), (1, 1, 2), 0.01, 0.05, 0.04)
        self.arm = MaverX4Arm(topics, kin, hand, lambda: (self.now + self.force_time_bias, self.force), cfg)

    def publish(self, request, **kw):
        self.requests.append(request)
        self.status["request_id"] = request["id"]
        if request["operation"] == "interactive_enable":
            self.status["manual_tcp"] = dict(enabled=True, session=request["id"])
        elif request["operation"] == "hold":
            self.status["manual_tcp"] = dict(enabled=False, session=None)
        return True

    def test_compliance_uses_force_direction_and_preserves_other_arm(self):
        self.arm.enable()
        fb = self.arm.read()
        self.assertEqual(fb.position, (0.48, 0, 0.9))
        self.assertEqual(fb.push_n, 20)
        self.arm.yield_arm()
        self.now += 0.04
        self.arm.read()
        self.arm.yield_arm()
        request = self.requests[-1]
        self.assertAlmostEqual(request["expires_s"] - self.now, 0.2)
        self.assertEqual(request["session"], self.requests[0]["id"])
        self.assertEqual(request["action"]["left"]["position_m"][0], 0.5)
        self.assertAlmostEqual(request["action"]["left"]["position_m"][1], 0.002)
        self.assertEqual(request["action"]["right"]["position_m"], self.poses["right"]["position_m"])
        self.arm.move(fb.position)
        self.assertEqual(self.requests[-1]["action"]["left"]["position_m"], self.pose["position_m"])
        self.arm.open_gripper()
        self.arm.close_gripper()
        self.arm.stop()
        self.assertEqual(self.requests[-1]["operation"], "hold")
        self.assertEqual(self.events, ["open", "close"])

    def test_stale_force_and_expired_lease_preclude_motion(self):
        self.force_time_bias = -1
        with self.assertRaisesRegex(RuntimeError, "force"):
            self.arm.enable()
        self.assertFalse(self.requests)
        self.force_time_bias = 0
        self.arm.enable()
        self.status["manual_tcp"]["enabled"] = False
        with self.assertRaisesRegex(RuntimeError, "session"):
            self.arm.read()
        self.assertEqual(len(self.requests), 1)

    def test_workspace_checked_before_publication(self):
        self.arm.enable()
        with self.assertRaisesRegex(ValueError, "workspace"):
            self.arm.move((10, 0, 0.9))
        self.assertEqual(len(self.requests), 1)
