from contextlib import nullcontext
from importlib.util import find_spec
from math import dist
from dataclasses import replace
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hexfellow_demo.controller import Config
from hexfellow_demo.hardware import MaverSettings
from hexfellow_demo.perception import Observation
from hexfellow_demo.physical_plan import preview_pick, verify_plan_start


@unittest.skipUnless(find_spec("hexfellow_deploy"), "requires the Mac deployment runtime")
class PreviewTests(unittest.TestCase):
    def setUp(self):
        if find_spec("hexfellow_deploy.next") is None:
            self.skipTest("requires the Mac deployment runtime")
        import qpsolvers
        import numpy as np
        from hexfellow_deploy.robot.assembly import JOINTS, load_assembly
        from hexfellow_deploy.robot.kinematics import Kinematics
        from hexfellow_deploy.robot.upstream import PROJECT_ROOT

        # Actual recorded X7 startup posture, replayed through the shadow callbacks.
        self.joints = np.array([1.2686912, .5277568, .4968753, 1.3556715, 1.2075593, -.6001889, -.1968957,
                                -1.2644988, .5272725, -.5007876, 1.3572991, -1.2096397, -.6001505, .1946717])
        self.height = .3
        self.settings = MaverSettings("right", (0., 0., .03), (-1.,-1.,0.), (1.,1.,2.), .002,.03,.04)
        self.site = SimpleNamespace(pick=Config(pregrasp_offset=(0., 0., .04)), settings=self.settings,
                                    mapping="reviewed", left_url="L", right_url="R", theta_url="lift")
        fk = Kinematics(PROJECT_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                        load_assembly(PROJECT_ROOT / "configs/robot/maver_gp80.yaml"))
        fk.update(dict(zip(JOINTS, [self.height, *self.joints])))
        pose = fk.pose("right")
        self.start = tuple(pose.translation + pose.rotation @ self.settings.tcp_offset_m)
        self.target = tuple(np.array(self.start) + (.01, .02, 0.))
        self.camera = SimpleNamespace(observe=lambda label, ref, tol: Observation(label, self.target, .5, .9, monotonic()))
        self.calibrated = True
        self.lift = SimpleNamespace(read=lambda: (monotonic(), self.height))
        mapping = SimpleNamespace(effective_review={"mapping_checked": True}, sha256="sha")
        self.addCleanup(patch.stopall)
        patch("hexfellow_deploy.robotics.hardware.whole_body.RobotMapping.load", return_value=mapping).start()
        patch("hexfellow_demo.physical_plan.stationary_lift", return_value=nullcontext(self.lift)).start()
        patch("hexfellow_deploy.robotics.hardware.position_stream.run_stream_hardware", self.shadow).start()

    def shadow(self, config, source):
        self.assertIs(config.execute, False)
        self.assertIs(config.pilot, False)
        self.assertIs(config.observe_motion, False)
        self.assertEqual(config.arms, ("left", "right"))
        for _ in range(20):
            if "finish" in config.poll():
                break
            frames = {}
            for side, q in zip(("left", "right"), (self.joints[:7], self.joints[7:])):
                frames[side] = dict(q=q, row=dict(calibrated=self.calibrated, received=monotonic(), session_holder=0))
            source.on_feedback(frames, now=monotonic(), reference=None, state="shadow")
            sleep(.002)
        return {"completed": True}

    def test_measured_pinch_and_controller_waypoints(self):
        plan = preview_pick(self.site, self.camera, reference=self.target)
        points = plan["waypoints"]
        self.assertEqual(plan["frame"], "maver_base")
        self.assertEqual([p["name"] for p in points], ["start", "pregrasp", "grasp", "lift"])
        expected = (self.start, *self.site.pick.approach_points(self.target))
        self.assertTrue(all(dist(p["xyz_m"], v) < 1e-9 for p, v in zip(points, expected)))
        self.assertAlmostEqual(points[1]["duration_s"],
                               1.875 * dist(expected[0], expected[1]) / self.site.pick.speed_m_s)

    def test_verified_path_uses_real_tcp_and_physical_pick_settings(self):
        import numpy as np
        self.site.pick = replace(self.site.pick, pregrasp_offset=(0., 0., .003), lift_height_m=.003,
                                 grasp_offset=(.001, 0., 0.), speed_m_s=.018, approach_pitch_deg=5.)
        self.target = tuple(np.asarray(self.start) + (.004, 0., -.002))
        plan = preview_pick(self.site, self.camera)
        self.assertTrue(plan["verification"]["passed"], plan["verification"])
        self.assertFalse(plan["collision_check"])
        self.assertAlmostEqual(np.linalg.norm(plan["wrist_quaternion_xyzw"]), 1.)
        self.assertEqual(plan["approach_pitch_deg"], self.site.pick.approach_pitch_deg)
        self.assertEqual(plan["start_q_rad"], self.joints.tolist())
        self.assertEqual(plan["lift_m"], self.height)
        self.assertAlmostEqual(plan["waypoints"][1]["duration_s"], self.site.pick.approach_segment(
            tuple(plan["waypoints"][0]["xyz_m"]), tuple(plan["waypoints"][1]["xyz_m"])).duration)
        self.assertEqual(plan["mapping_sha256"], "sha")
        for point, check in zip(plan["waypoints"][1:], plan["verification"]["waypoint_checks"], strict=True):
            self.assertTrue(check["reached"], point["name"])
        self.assertLess(dist(plan["model_trace_m"][-1], plan["waypoints"][-1]["xyz_m"]), .002)
        verify_plan_start(self.site, self.camera, plan)
        self.joints[0] += .01  # Inactive arm moved; the right pinch did not change.
        with self.assertRaisesRegex(RuntimeError, "planned start"):
            verify_plan_start(self.site, self.camera, plan)
        self.joints[0] -= .01
        self.height += .01
        with self.assertRaisesRegex(RuntimeError, "planned start"):
            verify_plan_start(self.site, self.camera, plan)
        self.height -= .01
        plan["mapping_sha256"] = "another-mapping"
        with self.assertRaisesRegex(RuntimeError, "mapping changed"):
            verify_plan_start(self.site, self.camera, plan)

    def test_rejects_another_object_outside_selection_radius(self):
        with self.assertRaisesRegex(RuntimeError, "fresh depth-backed bottle"):
            preview_pick(self.site, self.camera, reference=(0., 0., 0.))

    def test_rejects_unreviewable_start_or_outside_workspace(self):
        self.calibrated = False
        with self.assertRaisesRegex(RuntimeError, "calibrated"):
            preview_pick(self.site, self.camera)
        self.calibrated = True
        self.target = (0., 0., 1.99)
        with self.assertRaisesRegex(ValueError, "outside configured workspace"):
            preview_pick(self.site, self.camera)

    def test_preview_start_checked_before_arm_takeover(self):
        from hexfellow_deploy.robot.assembly import JOINTS, load_assembly
        from hexfellow_deploy.robot.kinematics import Kinematics
        from hexfellow_deploy.robot.upstream import PROJECT_ROOT
        from hexfellow_demo.position_pick import PositionArm
        fk = Kinematics(PROJECT_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                        load_assembly(PROJECT_ROOT / "configs/robot/maver_gp80.yaml"))
        arm = PositionArm(self.settings, None, fk, None, expected_start_m=self.start)
        with self.assertRaisesRegex(RuntimeError, "Arm moved"):
            arm.measure(JOINTS, self.joints, self.height + .01)
        arm.measure(JOINTS, self.joints, self.height)
        arm.measure(JOINTS, self.joints, self.height + .01)
