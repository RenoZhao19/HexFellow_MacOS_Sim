"""Check the registered pinch points on the two supplied MuJoCo hand models."""
from importlib.util import find_spec
import unittest

from hexfellow_demo.umi_tool import ASSETS, cad_offset, resolve_arm_tool


class ToolSelectionTests(unittest.TestCase):
    def test_measured_offset_wins_and_physical_cad_selection_is_explicit(self):
        measured = (.01, -.03, .02)
        offset, _ = resolve_arm_tool({"tool_model": "umi_v1.1", "tcp_offset_m": measured})
        self.assertEqual(offset, measured)
        self.assertIsNone(resolve_arm_tool({})[0])
        with self.assertRaises(ValueError):
            resolve_arm_tool({"tool_opening_deg": 20})
        for opening in (-.01, 46, True, float("nan")):
            with self.subTest(opening=opening), self.assertRaises(ValueError):
                cad_offset("right", opening)


@unittest.skipUnless(find_spec("mujoco") and find_spec("hexfellow_deploy"),
                     "requires MuJoCo and the local Maver deployment")
class MuJoCoHandGeometryTests(unittest.TestCase):
    def test_servo_opening_and_registered_pinch_point_on_both_hands(self):
        import mujoco
        import numpy as np

        for side, filename, mirror in [
            ("right", "umi_gripper_right.xml", 1),
            ("left", "umi_gripper.xml", -1),
        ]:
            with self.subTest(side=side):
                model = mujoco.MjModel.from_xml_path(str(ASSETS / filename))
                data = mujoco.MjData(model)
                # Avoid gravity sag in this comparison to the zero-shear CAD configuration.
                model.opt.gravity[:] = 0
                target = np.deg2rad([-25.60, 25.60])  # zero shear, 20° opening
                for fraction in np.linspace(0., 1., 100):
                    for servo, angle in zip(("left_servo", "right_servo"), target):
                        data.actuator(servo).ctrl[:] = fraction * angle
                    mujoco.mj_step(model, data, nstep=10)
                mujoco.mj_step(model, data, nstep=1200)
                mujoco.mj_forward(model, data)
                q = [data.joint(name).qpos[0] for name in ("revolute_2", "revolute_3")]
                np.testing.assert_allclose(q, target, atol=1e-4, rtol=0)
                gap = mujoco.mj_geomDistance(model, data, model.geom("l_pad").id,
                                             model.geom("r_pad").id, .3, None)
                self.assertAlmostEqual(gap, .057990, delta=.0002)
                center = data.site("tcp_fixed").xpos
                np.testing.assert_allclose(data.site("tcp").xpos, center, atol=2e-5, rtol=0)
                # Source README mount axes and the stock URDF wrist/GP80 TCP translation.
                x, y, z = center
                expected = np.array([z-.052-.02348191, -x, .071-y-.042-.130])
                np.testing.assert_allclose(cad_offset(side), expected, atol=1e-8, rtol=0)
                # Independent contact-face centroid from the two triangular pad hulls at 20°.
                reference = (-.05564, mirror * -.000202, -.000123)
                np.testing.assert_allclose(cad_offset(side, 20.), reference, atol=5e-6, rtol=0)
