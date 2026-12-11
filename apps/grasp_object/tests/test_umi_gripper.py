"""UMI adapter behavior with a driver double; these tests never open the board transport."""
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from hexfellow_demo.umi_gripper import UmiGripper


class UmiTest(unittest.TestCase):
    def setUp(self):
        self.now = 1.0
        for name, fn in (("monotonic", lambda: self.now),
                         ("monotonic_ns", lambda: round(self.now * 1e9))):
            p = patch("hexfellow_demo.umi_gripper." + name, side_effect=fn)
            p.start()
            self.addCleanup(p.stop)
        self.contact = False
        self.angle = 18.0
        self.events = []
        self.cells = NS(uid="test", calibrated=True, lock=threading.Lock(),
                        last_force=(int(self.now*1e9), 0., 0.),
                        grip_force=lambda now_ns: (1., 1.) if self.contact else (0., 0.))
        self.jaw = NS(state="ARMED", uid="test", grip=NS(enabled=True, last_t=self.now),
                      cfg=NS(command_lease_s=0.1), hold=lambda: self.events.append("hold"),
                      hold_here=lambda: self.events.append("hold_here"),
                      set_target=lambda a, s: self.events.append((a,s)),
                      observation=lambda t: NS(age_s=0.001, fresh=True, grip=(self.angle, 0)))
        self.jaw.status = lambda: dict(state=self.jaw.state, fault=None, pinned=False,
                                       grip=dict(contact=self.contact, force_ok=True))
        self.hand = UmiGripper(self.jaw, self.cells, open_deg=20., grasp_deg=12.)

    def advance(self, seconds):
        self.now += seconds
        self.cells.last_force = (round(self.now*1e9), 1., 1.)
        self.jaw.grip.last_t = self.now

    def test_contact_retained_only_after_measured_grasp(self):
        self.hand.open()
        self.angle = 20.
        self.advance(0.02)
        self.assertFalse(self.hand.grasp_feedback()[1])
        self.hand.close()
        self.advance(0.02)
        self.assertFalse(self.hand.grasp_feedback()[1])
        self.assertEqual(self.events[-1], (12., 0.))
        self.advance(0.02)
        self.contact = True
        timestamp, held = self.hand.grasp_feedback()
        self.assertTrue(held)
        self.assertLess(timestamp, self.now)
        self.hand.stop_motion()
        self.assertEqual(self.events[-2:], ["hold", "hold"])
        self.contact = False
        self.hand.stop_motion()
        self.assertEqual(self.events[-1], "hold_here")

    def test_interrupted_close_pins_and_stale_pending_lease_cannot_renew(self):
        self.hand.close()
        self.advance(0.11)
        with self.assertRaisesRegex(RuntimeError, "lease"):
            self.hand.grasp_feedback()
        self.hand.stop_motion()
        self.assertEqual(self.events, [(12., 0.), "hold_here"])

    def test_stale_force_blocks_close_and_board_fault_precludes_renewal(self):
        self.cells.last_force = (1, 0., 0.)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.hand.close()
        self.assertFalse(self.events)
        self.advance(0.02)
        self.hand.close()
        self.jaw.state = "FAULT"
        with self.assertRaisesRegex(RuntimeError, "FAULT"):
            self.hand.grasp_feedback()
        self.hand.stop_motion()
        self.assertEqual(self.events, [(12., 0.)])
