"""Regression checks for the estimated push used by the physical pickup."""
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    from hexfellow_deploy.robot.joints import LEFT, RIGHT
except ImportError:  # The text simulation intentionally has no native dependencies.
    np = None


@unittest.skipIf(np is None, "requires the HexFellow deployment environment")
class NextForceTests(unittest.TestCase):
    def setUp(self):
        from hexfellow_demo.next_force import ForceLimits, NextPushForce

        self.stamp = 4.
        self.now = 4.02
        jac = np.zeros((6, 7))
        jac[0, 0] = jac[1, 1] = jac[2, 2] = .4
        jac[5, 3] = 1.
        self.jac = jac
        self.joints = {}
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        kin = SimpleNamespace(update=self.joints.update, jacobian=lambda side: jac,
                              pose=lambda side: SimpleNamespace(rotation=rotation))
        self.bias = np.arange(14) * .13
        self.state = dict(ready=True, mode="monitor", q=np.arange(14), bias_nm=self.bias,
                          feedback_times={"left": 4., "right": self.stamp}, time_s=4.01,
                          right=dict(residual=self.bias[7:].copy()))
        self.push = NextPushForce(lambda: self.state, kin, "right", [.15, 0., 0.],
                                  ForceLimits(.1, .5, 12.), clock=lambda: self.now)

    def test_physical_residual_sign_tool_rotation_and_lever_arm(self):
        # Base +Y offset rotates about J4 (+Z), producing -X linear velocity at pinch.
        # A base force (5,-2,1) corresponds to joint torque (2,-.8,.4,-.75,...).
        self.state["right"]["residual"] -= np.array([2., -.8, .4, -.75, 0., 0., 0.])
        stamp, force = self.push()
        self.assertEqual(stamp, self.stamp)
        np.testing.assert_allclose(force, [5., -2., 1.], atol=1e-12)
        self.assertEqual(self.joints, dict(zip(LEFT + RIGHT, range(14))))

    def test_reading_twice_does_not_renew_acquisition_time(self):
        self.assertEqual(self.push(), (4., (0., 0., 0.)))
        self.now = 4.08
        self.assertEqual(self.push()[0], 4.)
        self.now = 4.101
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            self.push()

    def test_unobservable_or_off_model_contact_or_excess_force_is_a_fault(self):
        self.jac[2] = 0
        with self.assertRaisesRegex(RuntimeError, "observable"):
            self.push()
        self.jac[2, 2] = .4
        self.state["right"]["residual"][6] += 2.
        with self.assertRaisesRegex(RuntimeError, "inconsistent"):
            self.push()
        self.state["right"]["residual"][6] -= 2.
        self.state["right"]["residual"][2] -= .4 * 15.
        with self.assertRaisesRegex(RuntimeError, "range"):
            self.push()

    def test_warming_and_old_motor_frame_rejected(self):
        self.state["ready"] = False
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.push()
        self.state["ready"] = True
        self.state["feedback_times"]["right"] -= .03
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            self.push()

    def test_fault_if_residual_missing_or_nan(self):
        self.state["right"]["residual"] = None
        with self.assertRaisesRegex(ValueError, "residual"):
            self.push()
        self.state["right"]["residual"] = np.full(7, np.nan)
        with self.assertRaisesRegex(ValueError, "residual"):
            self.push()

    def test_read_only_estimate_can_commission_limits_without_enabling_pickup(self):
        self.push.limits = None
        reading = self.push.measure()
        self.assertEqual(reading.force_base_n, (0., 0., 0.))
        self.assertAlmostEqual(reading.min_singular_m, .4)
        self.assertEqual(reading.unexplained_torque_nm, 0.)
        with self.assertRaisesRegex(RuntimeError, "requires commissioned"):
            self.push()
