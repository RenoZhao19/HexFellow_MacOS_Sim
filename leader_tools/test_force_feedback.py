"""Leader force feedback with fake servos, a fake estimator and a fake reader. No port is opened."""
import contextlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
import unittest.mock

import numpy as np

import feedback_check
from force_feedback import Controls, FeedbackLaw, FeedbackSettings, FeedbackSource, READY_TIMEOUT_S
from leader_feedback import (BUS_WATCHDOG, CURRENT_MODE, CurrentWriter, GOAL_CURRENT, MODELS, OPERATING_MODE,
                             SETTLE_S, TORQUE_ENABLE, WATCHDOG_UNITS, torque_to_units)
from leader_source import TORQUE_PARTS, serve
from panel_teleop import PanelConsole, feedback_line
from run_leader_hardware import build_parser, describe_feedback, main
from test_leader_source import FakeReader, write_mappings

XM, XC = 1030, 1220


class FakePacket:
    """Control tables of a few servos; records every write and sync write."""

    def __init__(self, servos, fail=None):
        # servos: {id: dict(model, firmware, mode, torque, limit)}
        self.table = {i: {0: s['model'], 6: s.get('firmware', 45), 11: s.get('mode', 3), 64: s.get('torque', 0),
                          38: s.get('limit', 1193 if s['model'] == XM else 910), 98: 0, 102: 0}
                      for i, s in servos.items()}
        self.writes, self.syncs, self.fail = [], [], fail or (lambda motor, address, value: False)

    def _read(self, port, motor, address):
        return self.table[motor][address], 0, 0
    read1ByteTxRx = read2ByteTxRx = _read

    def _write(self, port, motor, address, value):
        if self.fail(motor, address, value):
            return -3001, 0
        if address == OPERATING_MODE and self.table[motor][TORQUE_ENABLE]:
            return 0, 0x07  # EEPROM is locked while the torque is on
        self.table[motor][address] = value
        self.writes.append((motor, address, value))
        return 0, 0
    write1ByteTxRx = write2ByteTxRx = _write

    def syncWriteTxOnly(self, port, address, length, param, param_length):
        values = {}
        for k in range(0, len(param), 1+length):
            raw = param[k+1] | param[k+2] << 8
            values[param[k]] = raw-(1 << 16) if raw & 0x8000 else raw
        self.syncs.append(values)
        for motor, value in values.items():
            self.table[motor][address] = value
        return 0

    def getTxRxResult(self, result):
        return f'result {result}'

    def getRxPacketError(self, error):
        return f'error {error}'


LEFT = {i: dict(model=XM if i <= 2 else XC) for i in range(1, 8)}
SIGNS = [1, 1, -1, 1, -1, -1, 1]
CAPS = [.6, .6, .25, .25, .15, .15, .15]


class CurrentWriterTests(unittest.TestCase):
    def test_setup_switches_to_current_mode_and_close_restores_everything(self):
        packet = FakePacket({**LEFT, 7: dict(model=XC, firmware=30, mode=4)})
        writer = CurrentWriter(None, packet, range(1, 8), SIGNS, CAPS)
        for motor in range(1, 8):
            self.assertEqual(packet.table[motor][OPERATING_MODE], CURRENT_MODE)
            self.assertEqual(packet.table[motor][TORQUE_ENABLE], 1)
            self.assertEqual(packet.table[motor][GOAL_CURRENT], 0)
        # Goal current is zero before the torque goes on, and the mode changes before both.
        order = [address for motor, address, _ in packet.writes if motor == 1]
        self.assertEqual(order, [OPERATING_MODE, GOAL_CURRENT, TORQUE_ENABLE, BUS_WATCHDOG, BUS_WATCHDOG])
        self.assertEqual(packet.table[1][BUS_WATCHDOG], WATCHDOG_UNITS)
        self.assertEqual(packet.table[7][BUS_WATCHDOG], 0)  # firmware 30 has no watchdog
        writer.write([.3]*7)
        self.assertEqual(writer.close(), [])
        self.assertEqual(packet.syncs[-1], dict.fromkeys(range(1, 8), 0))
        for motor in range(1, 8):
            self.assertEqual(packet.table[motor][TORQUE_ENABLE], 0)
            self.assertEqual(packet.table[motor][BUS_WATCHDOG], 0)
        self.assertEqual([packet.table[m][OPERATING_MODE] for m in range(1, 8)], [3]*6+[4])

    def test_torque_becomes_signed_clipped_register_units(self):
        packet = FakePacket(LEFT)
        writer = CurrentWriter(None, packet, range(1, 8), SIGNS, CAPS)
        units = writer.write([.3, -2., .1, 0., .1, np.nan, -.05])
        xm, xc = MODELS[XM], MODELS[XC]
        expected = [round(.3/xm.nm_per_a/xm.unit_a), -round(.6/xm.nm_per_a/xm.unit_a), -round(.1/xc.nm_per_a/xc.unit_a),
                    0, -round(.1/xc.nm_per_a/xc.unit_a), 0, -round(.05/xc.nm_per_a/xc.unit_a)]
        self.assertEqual(units.tolist(), expected)
        self.assertEqual(packet.syncs[-1], dict(zip(range(1, 8), expected)))
        # 0.3 Nm on an XM430 is about 0.23 A.
        self.assertAlmostEqual(units[0]*xm.unit_a, .23, delta=.01)
        writer.close()

    def test_a_servo_with_its_torque_on_is_left_alone(self):
        packet = FakePacket({**LEFT, 4: dict(model=XC, torque=1)})
        with self.assertRaisesRegex(RuntimeError, 'ID 4 has its torque on'):
            CurrentWriter(None, packet, range(1, 8), SIGNS, CAPS)
        self.assertEqual(packet.writes, [])

    def test_unknown_servos_and_caps_above_the_ceiling_are_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'model number 1060'):
            CurrentWriter(None, FakePacket({**LEFT, 2: dict(model=1060)}), range(1, 8), SIGNS, CAPS)
        with self.assertRaisesRegex(ValueError, 'ceiling'):
            CurrentWriter(None, FakePacket(LEFT), range(1, 8), SIGNS, [.6, .6, .5, .25, .15, .15, .15])
        with self.assertRaisesRegex(RuntimeError, 'Current Limit'):
            CurrentWriter(None, FakePacket({**LEFT, 1: dict(model=XM, limit=50)}), range(1, 8), SIGNS, CAPS)

    def test_a_failed_setup_releases_what_it_changed(self):
        packet = FakePacket(LEFT, fail=lambda motor, address, value: motor == 5 and address == TORQUE_ENABLE and value == 1)
        with self.assertRaisesRegex(RuntimeError, 'ID 5 torque enable'):
            CurrentWriter(None, packet, range(1, 8), SIGNS, CAPS)
        for motor in range(1, 8):
            self.assertEqual(packet.table[motor][TORQUE_ENABLE], 0)
            self.assertEqual(packet.table[motor][OPERATING_MODE], 3)

    def test_the_bus_is_left_quiet_after_every_goal_current_write(self):
        # On the leader, a request sent right behind the SYNC_WRITE gets no reply.
        packet, pauses = FakePacket(LEFT), []
        writer = CurrentWriter(None, packet, range(1, 8), SIGNS, CAPS, sleep=pauses.append)
        writer.write([.1]*7)
        writer.write([0.]*7)
        self.assertEqual(pauses, [SETTLE_S]*2)
        self.assertEqual(writer.close(), [])
        self.assertEqual(pauses, [SETTLE_S]*3)  # the zero current of the release, before the torque-off

    def test_a_release_step_whose_reply_is_lost_is_repeated(self):
        lost = []

        def fail(motor, address, value):
            # The first torque-off to ID 1 gets no reply, as on the bus before the pause was added.
            if (motor, address, value) == (1, TORQUE_ENABLE, 0) and not lost:
                lost.append(motor)
                return True
            return False
        packet = FakePacket(LEFT, fail=fail)
        writer = CurrentWriter(None, packet, range(1, 8), SIGNS, CAPS, sleep=lambda seconds: None)
        self.assertEqual(writer.close(), [])
        self.assertEqual(lost, [1])
        for motor in range(1, 8):
            self.assertEqual(packet.table[motor][TORQUE_ENABLE], 0)
            self.assertEqual(packet.table[motor][OPERATING_MODE], 3)

    def test_a_release_step_that_keeps_failing_is_reported(self):
        packet = FakePacket(LEFT, fail=lambda motor, address, value: (motor, address, value) == (3, TORQUE_ENABLE, 0))
        writer = CurrentWriter(None, packet, range(1, 8), SIGNS, CAPS, sleep=lambda seconds: None)
        problems = writer.close()
        self.assertEqual(len(problems), 2)  # the torque stays on, so the mode cannot be restored either
        self.assertIn('ID 3 torque off', problems[0])
        self.assertIn('ID 3 operating mode', problems[1])

    def test_units_helper_ignores_nonfinite_values(self):
        servos = [MODELS[XM]]*2
        self.assertEqual(torque_to_units([np.inf, np.nan], [1, -1], servos, [1., 1.]).tolist(), [0, 0])


class FakeWriter:
    """Stands in for CurrentWriter inside serve(); records into a shared list."""
    def __init__(self, reader, motors, signs, caps, log):
        self.motors, self.signs, self.caps, self.log = motors, signs, caps, log
        log.append(('open', list(motors), list(signs)))

    def write(self, torque):
        self.log.append(('write', np.asarray(torque).tolist()))

    def close(self):
        self.log.append(('close',))
        return []


class ServeTests(unittest.TestCase):
    def run_serve(self, command, seconds=.15, log=None):
        folder = Path(tempfile.mkdtemp())
        mappings = write_mappings(folder)
        events = []
        shared = mp.Array('d', [0., 0., 0.]+[float('nan')]*14)
        torque = mp.Array('d', [-np.inf]+[0.]*14)
        stop = threading.Event()
        receiver, sender = mp.Pipe(duplex=False)

        def tick():
            while not stop.is_set():
                if command is not None:
                    with torque.get_lock():
                        torque[:] = [time.monotonic(), *command]
                time.sleep(.005)
        feeder = threading.Thread(target=tick)
        feeder.start()
        thread = threading.Thread(target=serve, args=(
            shared, stop, sender, ('left', 'right'), mappings, dict(left='p', right='p'), FakeReader, torque,
            dict(max_nm=CAPS, log=log), lambda reader, motors, signs, caps: FakeWriter(reader, motors, signs, caps, events)))
        thread.start()
        time.sleep(seconds)
        stop.set()
        thread.join(2)
        feeder.join(2)
        self.assertFalse(receiver.poll(), 'serve reported a failure')
        return events

    def test_each_read_is_followed_by_the_newest_torque_in_bus_order(self):
        command = np.arange(1, 15)/100
        events = self.run_serve(command.tolist())
        self.assertEqual(events[0], ('open', list(range(1, 8))+list(range(11, 18)),
                                     [1, 1, -1, 1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1]))
        writes = [e[1] for e in events if e[0] == 'write']
        self.assertGreater(len(writes), 5)
        np.testing.assert_allclose(writes[-1], command)
        self.assertEqual(events[-1], ('close',))

    def test_a_stale_command_is_sent_as_zero_and_the_log_has_what_was_sent(self):
        log = Path(tempfile.mkdtemp())/'leader_feedback.csv'
        events = self.run_serve(None, log=log)
        self.assertTrue(all(np.all(np.asarray(e[1]) == 0) for e in events if e[0] == 'write'))
        rows = log.read_text().splitlines()
        self.assertEqual(rows[0].split(',')[:2], ['time_s', 'q_l1'])
        self.assertEqual(len(rows[0].split(',')), 29)
        self.assertGreater(len(rows), 5)
        # Each row keeps its own time, at any size of the host clock.
        times = [float(row.split(',')[0]) for row in rows[1:]]
        self.assertEqual(len(set(times)), len(times))
        self.assertLess(abs(time.monotonic()-times[-1]), 60.)


class LawTests(unittest.TestCase):
    def setUp(self):
        self.law = FeedbackLaw(FeedbackSettings(filter_hz=50., ramp_s=.1))

    def settle(self, external, qdot=np.zeros(14), active=True, gain=.1, steps=60):
        for _ in range(steps):
            out = self.law.step(external, qdot, active, gain, .01)
        return out

    def test_deadband_gain_and_cap(self):
        external = np.zeros(14)
        external[[0, 1, 2, 4, 7]] = [5., -2.5, 2.5, 20., -13.]
        torque = self.settle(external)['torque']
        np.testing.assert_allclose(torque[[0, 1, 2]], [.2, 0., .05], atol=1e-3)
        self.assertAlmostEqual(torque[4], .15)   # 0.1 x 19.7 Nm, capped at 0.15
        self.assertAlmostEqual(torque[7], -.6)   # right J1, capped at 0.6

    def test_the_deadband_widens_with_joint_speed(self):
        external, qdot = np.zeros(14), np.zeros(14)
        external[0], qdot[0] = 5., .4
        self.assertAlmostEqual(self.settle(external, qdot)['torque'][0], 0., places=6)  # band 3 + 5 x 0.4 = 5

    def test_it_fades_in_and_drops_quickly_when_not_following(self):
        external = np.zeros(14)
        external[0] = 13.
        first = self.law.step(external, np.zeros(14), True, .1, .01)['torque'][0]
        self.assertLess(first, .1)
        self.assertAlmostEqual(self.settle(external)['torque'][0], .6)
        self.assertAlmostEqual(self.settle(external, active=False, steps=10)['torque'][0], 0.)

    def test_a_nonfinite_estimate_gives_zero(self):
        self.settle(np.full(14, 10.))
        self.assertTrue(np.all(self.law.step(np.full(14, np.nan), np.zeros(14), True, .1, .01)['torque'] == 0))

    def test_settings_are_checked(self):
        for values in (dict(gain=.8), dict(max_nm=(2., 0, 0, 0, 0, 0, 0)), dict(deadband_nm=(1.,)*6)):
            with self.assertRaises(ValueError):
                FeedbackSettings(**values)


class FakeLeader:
    from hexfellow_deploy.robotics.hardware.position_stream import TargetSample as sample_type

    def __init__(self):
        self.commands, self.fault, self.started, self.closed = [], None, False, False

    def start(self):
        self.started = True

    def latest(self):
        return self.sample_type(time.monotonic(), np.zeros(14))

    def command_torque(self, torque, now):
        self.commands.append(np.array(torque))

    def close(self):
        self.closed = True


class FakeEstimator:
    def __init__(self):
        self.status, self.calls, self.closed = {}, [], False

    def start(self):
        pass

    def on_session_start(self, acquired, mapping):
        self.calls.append('session')

    def on_frame(self, side, row):
        self.calls.append('frame')

    def on_feedback(self, frames, *, now, reference, state):
        self.calls.append(state)

    def snapshot(self):
        return dict(self.status)

    def close(self):
        self.closed = True

    def ready(self, external, clock, qdot=None):
        residual = -np.asarray(external, dtype=float)
        self.status = dict(ready=True, phase='following', time_s=clock(), bias_nm=np.zeros(14),
                           qdot=np.zeros(14) if qdot is None else qdot,
                           left=dict(residual=residual[:7]), right=dict(residual=residual[7:]))


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.leader, self.estimator = Clock(), FakeLeader(), FakeEstimator()
        self.controls = Controls(gain=.1)
        self.source = FeedbackSource(self.leader, self.estimator, FeedbackSettings(ramp_s=.01), self.controls, self.clock)
        self.source.start()

    def tick(self, state='follow', n=1):
        for _ in range(n):
            self.clock.now += .01
            self.source.on_feedback({}, now=self.clock(), reference=None, state=state)
            sample = self.source.latest()
        return sample

    def test_following_waits_for_the_estimator(self):
        self.assertIsNone(self.tick('align', 5))
        self.assertTrue(all(np.all(c == 0) for c in self.leader.commands))
        self.assertEqual(self.source.view['phase'], 'warming')
        self.estimator.ready(np.zeros(14), self.clock)
        self.assertIsNotNone(self.tick('align'))
        self.assertEqual(self.source.view['phase'], 'ready')

    def test_the_leader_is_pushed_only_while_following(self):
        external = np.zeros(14)
        external[1] = -8.
        self.estimator.ready(external, self.clock)
        self.tick('align', 20)
        self.assertEqual(self.leader.commands[-1][1], 0.)
        self.estimator.ready(external, lambda: self.clock()+.01)
        self.tick('follow')
        for _ in range(60):
            self.estimator.ready(external, lambda: self.clock()+.01)
            self.tick('follow')
        self.assertAlmostEqual(self.leader.commands[-1][1], -.5, places=2)  # 0.1 x (8 - 3)
        self.assertEqual(self.source.view['phase'], 'active')
        self.controls.set(enabled=False)
        for _ in range(20):
            self.estimator.ready(external, lambda: self.clock()+.01)
            self.tick('follow')
        self.assertEqual(self.leader.commands[-1][1], 0.)
        self.assertEqual(self.source.view['phase'], 'paused')

    def test_a_stale_estimate_is_not_passed_on(self):
        external = np.zeros(14)
        external[0] = 10.
        self.estimator.ready(external, self.clock)
        self.tick('follow', 30)
        self.assertEqual(self.leader.commands[-1][0], 0.)

    def test_a_fault_after_ready_turns_feedback_off_and_teleop_continues(self):
        self.estimator.ready(np.zeros(14), self.clock)
        self.tick('follow')
        self.estimator.status = dict(phase='fault', reason='worker stopped', ready=False)
        sample = self.tick('follow', 15)
        self.assertIsNotNone(sample)
        self.assertIsNone(sample.fault)
        self.assertEqual(self.source.view['phase'], 'off')
        self.assertIn('worker stopped', self.source.view['reason'])

    def test_no_estimate_in_time_ends_the_session(self):
        self.clock.now += READY_TIMEOUT_S+1
        sample = self.tick('align')
        self.assertIn('not ready', sample.fault)
        self.estimator.status = dict(phase='fault', reason='model broken')
        self.assertIn('model broken', self.tick('align').fault)

    def test_hooks_reach_the_estimator_and_close_closes_both(self):
        self.source.on_session_start({}, None)
        self.source.on_frame('left', {})
        self.source.close()
        self.assertEqual(self.estimator.calls[:2], ['session', 'frame'])
        self.assertTrue(self.leader.closed and self.estimator.closed)

    def test_the_estimator_is_always_told_it_only_observes(self):
        for state in ('hold', 'align', 'follow', 'finishing'):
            self.tick(state)
        self.assertEqual(set(self.estimator.calls), {'shadow'})

    def test_a_gap_pauses_feedback_while_the_history_refills_and_keeps_the_bias(self):
        external = np.zeros(14)
        external[1] = -8.
        for _ in range(30):
            self.estimator.ready(external, lambda: self.clock()+.01)
            self.tick('follow')
        self.assertLess(self.leader.commands[-1][1], -.4)
        for _ in range(20):  # history refilling: warming, bias still there
            self.estimator.status = dict(ready=False, phase='warming', time_s=self.clock()+.01, bias_nm=np.zeros(14),
                                         history_fill=10, history_required=50)
            sample = self.tick('follow')
        self.assertIsNone(sample.fault)
        self.assertEqual(self.leader.commands[-1][1], 0.)
        self.assertEqual((self.source.view['phase'], self.source.view['gaps']), ('refilling', 1))
        for _ in range(60):
            self.estimator.ready(external, lambda: self.clock()+.01)
            self.tick('follow')
        self.assertAlmostEqual(self.leader.commands[-1][1], -.5, places=2)
        self.assertEqual((self.source.view['phase'], self.source.view['gaps']), ('active', 1))

    def test_without_the_bias_the_raw_residual_is_passed_on(self):
        source = FeedbackSource(self.leader, self.estimator, FeedbackSettings(subtract_bias=False), clock=self.clock)
        self.estimator.ready(np.zeros(14), self.clock)
        self.estimator.status['bias_nm'] = np.full(14, 2.)
        np.testing.assert_allclose(source._external(self.estimator.snapshot(), self.clock()), 0.)
        np.testing.assert_allclose(self.source._external(self.estimator.snapshot(), self.clock()), 2.)


class ConsoleTests(unittest.TestCase):
    def test_panel_commands_switch_feedback_and_change_its_gain(self):
        console = PanelConsole(io.StringIO(), io.StringIO())
        console.command('feedback-gain 0.2')
        console.command('feedback-off')
        self.assertEqual((console.feedback.enabled, console.feedback.gain), (False, .2))
        console.command('feedback-gain 9')   # outside the limits: ignored
        console.command('feedback-gain x')
        console.command('feedback-on')
        self.assertEqual((console.feedback.enabled, console.feedback.gain), (True, .2))

    def test_status_line_carries_the_feedback_view(self):
        console = PanelConsole(io.StringIO(), io.StringIO())
        view = dict(phase='active', reason=None, enabled=True, gain=.1, max_nm=list(CAPS), level=1.,
                    external_nm=np.r_[5., np.zeros(13)], band_nm=np.full(14, 3.), leader_nm=np.r_[.2, np.nan, np.zeros(12)])
        console.feedback_view = lambda: view
        line = json.loads(console.line(dict(state='follow', offsets_rad=None, tolerance_rad=None)))
        self.assertEqual(line['feedback']['leader_nm'][:2], [.2, None])
        self.assertIn('leader +0.20 Nm on LJ1', describe_feedback(view))
        self.assertIsNone(feedback_line(None))

    def test_keys_switch_feedback_and_step_the_gain(self):
        console = PanelConsole(io.StringIO(), io.StringIO())
        console.feedback.set(gain=.1)
        for key in 'f++-+':
            console.press(key)
        self.assertEqual((console.feedback.enabled, console.feedback.gain), (False, .15))


class LauncherTests(unittest.TestCase):
    def refused(self, *argv):
        with self.assertRaises(SystemExit), unittest.mock.patch('sys.stderr', io.StringIO()) as error:
            main(['--robot-mapping', 'm.json', '--left-url', 'l', '--right-url', 'r', *argv])
        return error.getvalue()

    def test_a_feedback_session_writes_its_result_with_the_last_view(self):
        # The view holds arrays; result.json must still be written, or the panel reports that
        # the control process died without confirming the brake.
        view = dict(phase='active', reason=None, gain=.1, external_nm=np.arange(14.), leader_nm=np.zeros(14),
                    level=np.float64(1.))

        class Source:
            def __init__(self, *args, **kwargs):
                self.view = view

            def start(self):
                return self

            def close(self):
                pass

            def metadata(self):
                return dict(settings={}, estimator={})
        nothing = lambda *args, **kwargs: None
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch('force_feedback.FeedbackSource', Source), \
                unittest.mock.patch('leader_source.LeaderSource', nothing), \
                unittest.mock.patch('hexfellow_deploy.next.hardware_runtime.PositionStreamSource', nothing), \
                unittest.mock.patch('hexfellow_deploy.robotics.hardware.whole_body.RobotMapping.load',
                                    lambda path: SimpleNamespace(sha256='revision')), \
                unittest.mock.patch('hexfellow_deploy.robotics.hardware.position_stream.run_stream_hardware',
                                    lambda config, source: dict(completed=True, mode='execute')), \
                contextlib.redirect_stdout(io.StringIO()):
            output = Path(folder)/'run'
            (Path(folder)/'best.pt').touch()
            code = main(['--robot-mapping', 'm.json', '--left-url', 'l', '--right-url', 'r', '--arms', 'both',
                         '--execute', '--confirm-zero-checked', '--confirm-workspace-clear', '--confirm-estop-ready',
                         '--feedback', '--checkpoint', str(Path(folder)/'best.pt'), '--output', str(output)],
                        console=SimpleNamespace(
                            feedback=Controls(), cancel=threading.Event(), poll=nothing, report=nothing,
                            cancelled=nothing, start=nothing, close=nothing))
            result = json.loads((output/'result.json').read_text())
        self.assertEqual(code, 0)
        self.assertTrue(result['completed'])
        self.assertEqual(result['force_feedback']['last']['external_nm'], list(range(14)))
        self.assertEqual(result['force_feedback']['last']['level'], 1.)

    def test_feedback_needs_execution_both_arms_and_a_model(self):
        confirmations = ['--confirm-zero-checked', '--confirm-workspace-clear', '--confirm-estop-ready']
        self.assertIn('--arms both', self.refused('--feedback', '--arms', 'both'))
        self.assertIn('--arms both', self.refused('--feedback', '--execute', *confirmations))
        self.assertIn('--checkpoint', self.refused('--feedback', '--execute', '--arms', 'both', *confirmations))
        model = Path(tempfile.mkdtemp())/'best.pt'
        model.write_bytes(b'x')
        self.assertIn('gain', self.refused('--feedback', '--execute', '--arms', 'both', *confirmations,
                                           '--checkpoint', str(model), '--feedback-gain', '.9'))
        parsed = build_parser().parse_args(['--robot-mapping', 'm', '--feedback'])
        self.assertEqual(list(parsed.feedback_max_nm), CAPS)


class CheckTests(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(feedback_check.verdict(.1, 4.)[0], 'OK')
        self.assertEqual(feedback_check.verdict(-.1, -4.)[0], 'OK')
        self.assertEqual(feedback_check.verdict(.1, -4.)[0], 'WRONG DIRECTION')
        self.assertEqual(feedback_check.verdict(.1, .3)[0], 'NOT CHECKED')

    def test_the_check_pushes_one_joint_and_releases(self):
        folder = Path(tempfile.mkdtemp())
        mapping = write_mappings(folder)['left']
        sent, released = [], []

        class Writer:
            servos = [MODELS[XC]]

            def write(self, torque):
                sent.append(np.array(torque))

            def close(self):
                released.append(True)
                return []
        clock = Clock()

        def sleep(seconds):
            clock.now += .05
        code = feedback_check.main(['--side', 'left', '--joint', '3', '--nm', '-0.1', '--mapping', str(mapping)],
                                   open_reader=lambda: FakeReader('p', list(range(1, 8))),
                                   open_writer=lambda reader: Writer(), clock=clock, sleep=sleep)
        self.assertEqual(code, 1)  # the fake joint never moves: not checked
        self.assertTrue(released)
        pushed = np.array(sent)
        self.assertTrue(np.all(pushed[:, [0, 1, 3, 4, 5, 6]] == 0))
        self.assertAlmostEqual(pushed[:, 2].min(), -.1)
        self.assertEqual(pushed[-1, 2], 0.)

    def test_ramp(self):
        self.assertEqual(feedback_check.profile(0., 2., .1), 0.)
        self.assertAlmostEqual(feedback_check.profile(.15, 2., .1), .05)
        self.assertAlmostEqual(feedback_check.profile(1., 2., .1), .1)
        self.assertEqual(feedback_check.profile(2., 2., .1), 0.)


import unittest.mock  # noqa: E402

if __name__ == '__main__':
    unittest.main()
