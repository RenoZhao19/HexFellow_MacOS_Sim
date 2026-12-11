"""Parked POSITION pickup tests. No SDK endpoints are opened."""
import importlib.util
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hexfellow_demo.controller import Config, State
from hexfellow_demo.hardware import MaverSettings
from hexfellow_demo.perception import Observation
from hexfellow_demo.position_pick import FixedLift, PickupSource, PositionArm


class LiftTests(unittest.TestCase):
    def test_delayed_periodic_reports_need_a_fresh_pair_then_latch_runtime_timeout(self):
        device = Mock()
        mapping = SimpleNamespace(lift_position=lambda pos, limits: pos)
        # One discovery frame. Later the periodic reports arrive 20 ms apart.
        available = Mock(side_effect=(True, False, True, True))
        lift = FixedLift(device, mapping, .002, startup_frame_available=available)
        ready_before_probe = []
        def probe():
            ready_before_probe.append(lift.ready.is_set())
            if len(ready_before_probe) == 4:
                raise RuntimeError("timed out waiting for fresh Theta telemetry")
            return {"position_m": .3, "position_range_m": [0, 1]}
        device.probe.side_effect = probe
        with patch.object(lift.stop, "wait"), patch("hexfellow_demo.position_pick.monotonic",
                                                    side_effect=(0., .4, .42)):
            lift.collect()
        self.assertEqual(ready_before_probe, [False, False, False, True])
        self.assertEqual(lift.sample, (.4, .3))
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            lift.read()

    def test_first_two_reports_already_detect_lift_motion(self):
        device = Mock()
        device.probe.side_effect = ({"position_m": x, "position_range_m": [0, 1]} for x in (.3, .31))
        lift = FixedLift(device, SimpleNamespace(lift_position=lambda pos, limits: pos), .002)
        lift.collect()
        with self.assertRaisesRegex(RuntimeError, "moved"):
            lift.read()

    def test_encoder_failure_or_motion_latches(self):
        mapping = SimpleNamespace(lift_position=lambda pos, limits: pos)
        samples = iter((.3, .3, .33))
        device = SimpleNamespace(probe=lambda: {"position_m": next(samples), "position_range_m": [0, 1]},
                                 _require_healthy=lambda state: None)
        lift = FixedLift(device, mapping, .002)
        lift.collect()
        with self.assertRaisesRegex(RuntimeError, "moved"):
            lift.read()

    def test_stale_cached_lift_is_rejected(self):
        lift = FixedLift(None, None, .002)
        lift.sample = (monotonic() - 2., .3)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            lift.read()


def has_position_runtime():
    try:
        return importlib.util.find_spec("hexfellow_deploy.next.hardware_cartesian") is not None
    except ModuleNotFoundError:
        return False


@unittest.skipUnless(has_position_runtime(), "requires the Mac simulator checkout")
class PositionTests(unittest.TestCase):
    def test_recorded_startup_posture_pick_through_real_ik(self):
        import qpsolvers  # native dependency import order from the deployment
        import numpy as np
        from hexfellow_deploy.next.hardware_cartesian import FixedGoalAdmittance
        from hexfellow_deploy.robot.assembly import JOINTS, load_assembly
        from hexfellow_deploy.robot.kinematics import Kinematics
        from hexfellow_deploy.robot.upstream import PROJECT_ROOT
        from hexfellow_deploy.robotics.hardware.position_stream import TargetSample

        # A measured posture from the hardware NEXT validation recording. All
        # feedback after this row is a test follower that tracks issued angles.
        q = np.array([1.2686912, .5277568, .4968753, 1.3556715, 1.2075593, -.6001889, -.1968957,
                      -1.2644988, .5272725, -.5007876, 1.3572991, -1.2096397, -.6001505, .1946717])
        other_arm = q[:7].copy()
        v = np.zeros(14)
        height = .3
        from tempfile import TemporaryDirectory
        profile = TemporaryDirectory()
        self.addCleanup(profile.cleanup)
        solver = FixedGoalAdmittance(height, "right", profile_directory=profile.name)
        fk = Kinematics(PROJECT_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                        load_assembly(PROJECT_ROOT / "configs/robot/maver_gp80.yaml"))
        contact = Event()
        hand = SimpleNamespace(grasp_feedback=lambda: (monotonic(), contact.is_set()),
                               open=contact.clear, close=contact.set, stop_motion=lambda: None)
        force = [0., 0., 0.]
        settings = MaverSettings("right", (0., 0., .02), (-1., -1., 0.), (1., 1., 2.), .002, .03, .04)
        arm = PositionArm(settings, hand, fk, lambda: (monotonic(), force))
        arm.measure(JOINTS, q, height)
        target = tuple(np.array(arm._tcp) + (.004, 0., -.002))
        camera = SimpleNamespace(observe=lambda label, ref, tol: Observation(label, target, .6, .95, monotonic()))
        lift = SimpleNamespace(read=lambda: (monotonic(), height))
        monitor = SimpleNamespace(on_session_start=lambda *a: None, on_feedback=lambda *a, **kw: None,
                                  latest=lambda: TargetSample(monotonic(), q.copy()),
                                  snapshot=lambda: {"ready": True})
        cfg = Config(speed_m_s=.018, lift_height_m=.004, pregrasp_offset=(0, 0, .003),
                     approach_pitch_deg=5.)
        states = []
        with ThreadPoolExecutor(1) as vision:
            source = PickupSource(arm, cfg, camera, lift, monitor, solver, vision, states.append, JOINTS)
            bounds = {"low": np.full(7, -3.1), "high": np.full(7, 3.1)}
            source.on_session_start({"left": bounds, "right": bounds}, None)
            source.worker.start()
            try:
                deadline = monotonic() + 10.
                began_follow = None
                held_sample = None
                while monotonic() < deadline:
                    now = monotonic()
                    frames = {s: {"row": {"received": now}, "q": q[k].copy(), "qdot": v[k].copy()}
                              for s, k in (("left", slice(0, 7)), ("right", slice(7, 14)))}
                    if began_follow is not None:
                        force[1] = 8. if .08 < now - began_follow < .42 else 0.
                    before = monotonic()
                    source.on_feedback(frames, now=now, reference=q.copy(), state="follow")
                    sample = source.latest()
                    if State.FOLLOW in states and began_follow is None:
                        began_follow = now
                    v = (sample.positions - q) / .01
                    q = sample.positions.copy()
                    self.assertTrue(np.array_equal(q[:7], other_arm))
                    if source.done:
                        if held_sample is not None:
                            if np.array_equal(held_sample, q):
                                break
                        held_sample = q.copy()
                    sleep(max(0., before + .01 - monotonic()))
                self.assertTrue(source.done, states)
                self.assertIs(arm.read().orientation_ready, True)
                self.assertEqual(states[-1], State.DONE)
                self.assertEqual([s for s in states if s in (State.YIELD, State.REJOIN)], [State.YIELD, State.REJOIN])
                self.assertLess(np.linalg.norm(np.array(arm._tcp) - target - (0., 0., .004)), cfg.position_tol_m)
            finally:
                source.close()

    def test_waiting_for_readiness_has_a_deadline(self):
        import numpy as np
        monitor = SimpleNamespace(on_feedback=lambda *a, **kw: None, latest=lambda: None, snapshot=lambda: {})
        lift = SimpleNamespace(read=lambda: (monotonic(), .3))
        s = PickupSource(None, Config(), None, lift, monitor, None, None, None, None)
        s.session_started = monotonic() - 16
        frames = {side: {"row": {"received": monotonic()}} for side in ("left", "right")}
        with self.assertRaisesRegex(RuntimeError, "Timed out"):
            s.on_feedback(frames, now=monotonic(), reference=np.zeros(14), state="align")
