"""Launcher checks with the robot session and the leader reader replaced. Nothing is opened."""
import contextlib
import io
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import run_leader_hardware
from run_leader_hardware import Console, align_tolerance, describe, main

SESSION = 'hexfellow_deploy.robotics.hardware.position_stream.run_stream_hardware'
CONFIRMED = ['--confirm-zero-checked', '--confirm-workspace-clear', '--confirm-estop-ready']


class FakeSource:
    instances = []

    def __init__(self, arms, mappings, ports):
        self.arms, self.ports = arms, ports
        self.started = self.closed = False
        type(self).instances.append(self)

    def start(self):
        self.started = True

    def close(self):
        self.closed = True


class LauncherTests(unittest.TestCase):
    def launch(self, arguments, result=None, error=None, **options):
        FakeSource.instances = []
        seen = {}

        def session(config, source):
            seen.update(config=config, source=source)
            if error:
                raise error
            return result or dict(completed=True, mode='read_only', samples=3, aligned_samples=1)
        handler = signal.getsignal(signal.SIGINT)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'run'
            text = io.StringIO()
            with patch(SESSION, session), patch('leader_source.LeaderSource', FakeSource), \
                    contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
                try:
                    code = main(['--robot-mapping', 'robot.json', '--output', str(output), *arguments], **options)
                except SystemExit as exit_:
                    code = exit_.code
            files = {path.name: json.loads(path.read_text()) for path in output.glob('*.json')} if output.exists() else {}
        self.assertIs(signal.getsignal(signal.SIGINT), handler)
        return code, seen, files, text.getvalue()

    def test_default_is_a_read_only_shadow(self):
        code, seen, files, text = self.launch(['--arms', 'both', '--left-url', 'ws://l', '--right-url', 'ws://r'])
        self.assertEqual(code, 0)
        config = seen['config']
        self.assertFalse(config.execute)
        self.assertEqual(config.arms, ('left', 'right'))
        self.assertIsNone(config.max_seconds)
        np.testing.assert_allclose(np.degrees(config.align_tolerance_rad), [5, 5, 5, 5, 5, 25, 5]*2)
        self.assertFalse(files['invocation.json']['hardware_execution'])
        self.assertFalse(files['invocation.json']['recording'])
        self.assertTrue(files['result.json']['completed'])
        self.assertIn('nothing is sent to the robot', text)
        source = FakeSource.instances[0]
        self.assertTrue(source.started and source.closed)
        self.assertEqual(source.ports, dict(left='/dev/cu.usbserial-FTAAMPJG', right='/dev/cu.usbserial-FTAAMPJG'))

    def test_motion_needs_every_confirmation(self):
        for missing in CONFIRMED:
            arguments = ['--execute', '--left-url', 'ws://l']+[flag for flag in CONFIRMED if flag != missing]
            code, seen, files, text = self.launch(arguments)
            self.assertEqual(code, 2)
            self.assertIn('on-site', text)
            self.assertEqual((seen, files, FakeSource.instances), ({}, {}, []))

    def test_invalid_requests_open_nothing(self):
        for arguments, message in (
                (['--arms', 'both', '--left-url', 'ws://l'], 'right arm endpoint URL'),
                (['--pilot', '--arms', 'both', '--left-url', 'ws://l', '--right-url', 'ws://r'], '--pilot is limited'),
                (['--left-url', 'ws://l', '--max-speed', '1.1'], 'max_speed_rad_s'),
                (['--left-url', 'ws://l', '--max-accel', '9'], 'max_accel_rad_s2'),
                (['--left-url', 'ws://l', '--align-j6-deg', '40'], '--align-j6-deg'),
                (['--left-url', 'ws://l', '--align-j7-deg', '40'], '--align-j7-deg'),
                (['--left-url', 'ws://l', '--align-j7-deg', '0'], '--align-j7-deg'),
                (['--left-url', 'ws://l', '--record', 'x'], '--record needs'),
                (['--execute', '--left-url', 'ws://l', '--record', 'x', *CONFIRMED], '--record needs'),
                (['--left-url', 'ws://l', '--seconds', '0'], '--seconds must be positive')):
            code, seen, files, text = self.launch(arguments)
            self.assertEqual(code, 2, arguments)
            self.assertIn(message, text)
            self.assertEqual((seen, FakeSource.instances), ({}, []))

    def test_wrist_start_windows_are_separate(self):
        _, seen, files, _ = self.launch(['--left-url', 'ws://l', '--align-j6-deg', '20', '--align-j7-deg', '12'])
        np.testing.assert_allclose(np.degrees(seen['config'].align_tolerance_rad), [5, 5, 5, 5, 5, 20, 12]*2)
        self.assertEqual(files['invocation.json']['align_j7_deg'], 12.)

    def test_confirmed_execute_passes_limits_and_a_time_limit(self):
        result = dict(completed=True, mode='follow', duration_s=3., max_tracking_error_rad=dict(left=np.float64(.02)))
        code, seen, files, text = self.launch(
            ['--execute', '--left-url', 'ws://l', '--max-speed', '0.2', *CONFIRMED], result)
        self.assertEqual(code, 0)
        config = seen['config']
        self.assertTrue(config.execute and not config.pilot)
        self.assertEqual(config.arms, ('left',))
        self.assertEqual(config.max_seconds, 120.)
        self.assertEqual(config.settings.max_speed_rad_s, .2)
        self.assertEqual(files['invocation.json']['controller_mode'], 'native_position')
        self.assertEqual(files['result.json']['max_tracking_error_rad'], dict(left=.02))
        self.assertIn('Esc or Ctrl-C: brake now', text)

    def test_panel_sessions_have_no_time_limit_and_may_record(self):
        arguments = ['--execute', '--arms', 'both', '--left-url', 'ws://l', '--right-url', 'ws://r', *CONFIRMED]
        _, seen, files, text = self.launch(arguments+['--record', 'takes'], default_seconds=None)
        self.assertIsNone(seen['config'].max_seconds)
        self.assertEqual(seen['config'].record_dir, Path('takes').resolve())
        self.assertEqual(files['invocation.json']['recording'], str(Path('takes').resolve()))
        self.assertIn('R: start or stop recording', text)
        _, seen, _, text = self.launch(arguments)
        self.assertEqual((seen['config'].max_seconds, seen['config'].record_dir), (120., None))
        self.assertNotIn('R: start', text)

    def test_failed_session_is_reported_and_the_leader_closed(self):
        code, seen, files, _ = self.launch(['--left-url', 'ws://l'], error=RuntimeError('left: motor health is not normal'))
        self.assertEqual(code, 1)
        self.assertIn('motor health', files['result.json']['failure'])
        self.assertTrue(FakeSource.instances[0].closed)
        code, _, files, _ = self.launch(['--left-url', 'ws://l'],
                                        dict(completed=False, failure='left: excessive POSITION tracking error',
                                             stop_errors=[], mode='follow'))
        self.assertEqual(code, 1)


class ConsoleTests(unittest.TestCase):
    def test_keys_become_events_and_escape_cancels(self):
        console = Console(io.StringIO())
        for key in ('\r', ' ', 'x', 'q'):
            console.press(key)
        self.assertEqual(console.poll(), ['resume', 'hold', 'finish'])
        self.assertEqual(console.poll(), [])
        self.assertFalse(console.cancelled())
        console.press('\x1b')
        self.assertTrue(console.cancelled())

    def test_r_starts_and_stops_a_take(self):
        console = Console(io.StringIO())
        console.press('r')
        console.status = dict(recording=dict(phase='recording'))
        console.press('R')
        self.assertEqual(console.poll(), ['record-start', 'record-stop'])

    def test_terminal_keys_are_read_without_enter_and_settings_restored(self):
        import os
        import pty
        import termios
        import time
        master, slave = pty.openpty()
        try:
            with os.fdopen(slave, 'r', closefd=False) as terminal:
                before = termios.tcgetattr(slave)
                console = Console(terminal)
                console.start()
                time.sleep(.1)
                line_mode = termios.ICANON | termios.ECHO
                self.assertEqual(termios.tcgetattr(slave)[3] & line_mode, 0)
                os.write(master, b'\r q')
                deadline = time.monotonic()+2
                events = []
                while len(events) < 3 and time.monotonic() < deadline:
                    events += console.poll()
                    time.sleep(.01)
                self.assertEqual(events, ['resume', 'hold', 'finish'])
                # An arrow key starts with Esc and cancels: the safe direction.
                os.write(master, b'\x1b[A')
                while not console.cancelled() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(console.cancelled())
                console.close()
                # macOS also sets its internal PENDIN flag; compare what the console changed.
                self.assertEqual(termios.tcgetattr(slave)[3] & line_mode, before[3] & line_mode)
                self.assertEqual(before[3] & line_mode, line_mode)
        finally:
            os.close(master)
            os.close(slave)

    def test_status_lines(self):
        # J6 is 20 degrees off, inside its own wider window.
        offsets = np.radians(np.r_[0., 0., 10., 0., 0., 20., -6., np.full(7, np.nan)])
        window = align_tolerance(25.)
        line = describe(dict(state='align', reason='match the leader to the robot', offsets_rad=offsets, tolerance_rad=window,
                             tracking_error_rad=dict(left=.012), limited=[], leashed=[]))
        self.assertEqual(line, 'ALIGN | match the leader to the robot | leader minus robot (deg): LJ3 +10, LJ7 -6 | '
                               'tracking L 0.012 rad')
        line = describe(dict(state='follow', reason=None, offsets_rad=np.radians(np.r_[np.full(7, 2.), np.full(7, -3.)]),
                             tracking_error_rad=dict(left=.02, right=.031), limited=['RJ6'], leashed=['LJ2']))
        self.assertEqual(line, 'FOLLOW | leader ahead by up to 3.0 deg | tracking L 0.020 R 0.031 rad | '
                               'at joint limit: RJ6 | robot behind: LJ2')
        self.assertEqual(describe(dict(state='hold', offsets_rad=None, recording=dict(
            phase='recording', take='take_002', seconds=3.4, error=None))), 'HOLD | recording take_002 3 s')
        self.assertEqual(describe(dict(state='hold', reason='stale leader sample', offsets_rad=None)),
                         'HOLD | stale leader sample')

    def test_console_prints_the_latest_status_without_a_terminal(self):
        console = Console(io.StringIO())
        console.report(dict(state='shadow', reason='aligned', offsets_rad=np.zeros(14), tolerance_rad=align_tolerance(25.)))
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            console.start()
            import time
            time.sleep(.2)
            console.close()
        self.assertEqual(text.getvalue(), 'SHADOW | aligned | leader minus robot (deg): all within the start window\n')
        self.assertTrue(hasattr(run_leader_hardware, 'build_parser'))


if __name__ == '__main__':
    unittest.main()
