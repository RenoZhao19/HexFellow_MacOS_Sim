"""Panel control of a teleoperation session. No device or serial port is opened."""
import io
import json
import time
import unittest

import numpy as np

from joint_motion import JointMotion
from panel_teleop import FINISH_TIMEOUT_S, PanelConsole
from run_leader_hardware import align_tolerance

LIMITS = dict(speed=.5, accel=2., stop_accel=3., brake_speed=.6)
LEFT_ONLY = np.r_[np.zeros(7), np.full(7, np.nan)]


class Pipe(io.StringIO):
    """A commands pipe that stays silent and open."""

    def __iter__(self):
        time.sleep(10)
        return iter(())


class MotionTests(unittest.TestCase):
    def ramp(self, accel, start=0., seconds=.5):
        motion = JointMotion()
        for i in range(int(seconds*100)):
            v = LEFT_ONLY.copy()
            v[2] = start+accel*i*.01
            motion.update(i*.01, v, v, LIMITS)
        return motion.take()

    def test_acceleration_is_the_slope_of_the_measured_speed(self):
        row = self.ramp(.6)
        self.assertAlmostEqual(row['accel'][2], .6, delta=.01)
        self.assertAlmostEqual(row['speed'][2], .294, delta=.001)
        self.assertEqual((row['speed_level'][2], row['accel_level'][2]), ('ok', 'ok'))
        self.assertIsNone(row['speed'][9])
        self.assertIsNone(row['speed_level'][9])
        json.dumps(row, allow_nan=False)

    def test_levels_near_and_at_the_limits(self):
        self.assertEqual(self.ramp(1.7, seconds=.25)['accel_level'][2], 'near')
        self.assertEqual(self.ramp(2.2, seconds=.2)['accel_level'][2], 'over')
        # Slowing down may use the higher stop limit: 2.2 of 3.0.
        self.assertEqual(self.ramp(-2.2, start=.5, seconds=.2)['accel_level'][2], 'ok')
        self.assertEqual(self.ramp(0., start=.42)['speed_level'][2], 'near')
        fast = self.ramp(0., start=.55)
        self.assertEqual((fast['speed_level'][2], fast['brake_near'][2]), ('over', True))

    def test_a_short_peak_survives_until_it_is_taken_and_stays_in_the_session_peak(self):
        motion = JointMotion()
        for i, speed in enumerate((0., -.45, 0., 0.)):
            v = LEFT_ONLY.copy()
            v[0] = speed
            motion.update(i*.01, v, LEFT_ONLY, LIMITS)
        row = motion.take()
        self.assertEqual((row['speed'][0], row['speed_level'][0]), (-.45, 'near'))
        motion.update(.05, LEFT_ONLY, LEFT_ONLY, LIMITS)
        row = motion.take()
        self.assertEqual((row['speed'][0], row['peak_speed'][0]), (0., .45))


class PanelConsoleTests(unittest.TestCase):
    def console(self, text=''):
        self.now = 10.
        return PanelConsole(io.StringIO(text), io.StringIO(), clock=lambda: self.now)

    def test_starting_arms_and_commands_become_events(self):
        console = self.console('alive\nhold\nresume\nnonsense\nrecord-start\nrecord-stop\nfinish\n')
        console.listen()
        self.assertEqual(console.poll(), ['resume', 'hold', 'resume', 'record-start', 'record-stop', 'finish'])
        self.assertFalse(console.cancelled())
        console.command('cancel')
        self.assertTrue(console.cancelled())

    def test_a_closed_or_silent_panel_finishes_then_brakes(self):
        for closed in (True, False):
            console = self.console()
            console.poll()
            if closed:
                console.listen()
            else:
                self.now += 1.4
                console.supervise()
                self.assertEqual(console.poll(), [])
                self.now += .2
            console.supervise()
            self.assertEqual(console.poll(), ['finish'])
            self.now += FINISH_TIMEOUT_S-.1
            console.supervise()
            self.assertFalse(console.cancelled())
            self.now += .2
            console.supervise()
            self.assertTrue(console.cancelled())
            self.assertEqual(console.poll(), [])

    def test_status_lines_are_valid_json(self):
        output = io.StringIO()
        console = PanelConsole(Pipe(), output)
        console.start()
        console.report(dict(state='follow', reason=None, elapsed_s=1., offsets_rad=LEFT_ONLY, limited=['LJ6'],
                            tolerance_rad=align_tolerance(25.), tracking_error_rad=dict(left=np.float64(.01)),
                            leashed=[], time_s=1., speed_rad_s=LEFT_ONLY, reference_speed_rad_s=LEFT_ONLY, limits=LIMITS,
                            recording=dict(phase='recording', take='take_001', seconds=2.)))
        time.sleep(.2)
        console.close()
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 1)  # one line per new status
        row = json.loads(lines[0], parse_constant=self.fail)
        self.assertEqual((row['event'], row['state'], row['limited']), ('status', 'follow', ['LJ6']))
        self.assertIsNone(row['offsets_deg'][8])
        self.assertEqual(row['recording']['take'], 'take_001')
        self.assertEqual(row['motion']['limits'], LIMITS)

    def test_a_broken_output_pipe_counts_as_a_lost_panel(self):
        class Broken(io.StringIO):
            def write(self, text):
                raise BrokenPipeError
        console = PanelConsole(Pipe(), Broken())
        console.poll()
        console.start()
        console.report(dict(state='hold'))
        time.sleep(.3)
        console.close()
        self.assertEqual(console.poll(), ['finish'])


if __name__ == '__main__':
    unittest.main()
