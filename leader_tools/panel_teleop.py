#!/usr/bin/env python3
"""run_leader_hardware for the control panel: commands on stdin, JSON status on stdout.

Takes the same arguments and runs the same session. Starting it arms following, so
the robot follows as soon as the leader matches it. Commands are the lines
``resume``, ``hold``, ``finish``, ``cancel``, ``record-start``, ``record-stop``,
``feedback-on``, ``feedback-off``, ``feedback-gain <leader Nm per robot Nm>`` and the
panel's ``alive``. There is no time limit unless --seconds sets one: if the panel goes
quiet or closes the pipe, the session finishes; if it cannot, it brakes.
"""
import json
import sys
import threading
import time

import numpy as np

from joint_motion import JointMotion, numbers
from run_leader_hardware import Console, main

EVENTS = ('resume', 'hold', 'finish', 'record-start', 'record-stop')
ALIVE_TIMEOUT_S = 1.5
FINISH_TIMEOUT_S = 2.
PERIOD_S = .05


def feedback_line(view):
    """The force feedback view, JSON-ready: arrays become lists, non-finite values None."""
    if not view:
        return None
    return {key: numbers(value) if isinstance(value, np.ndarray) else value for key, value in view.items()}


class PanelConsole(Console):
    def __init__(self, commands=None, output=None, clock=time.monotonic):
        super().__init__(commands or sys.stdin)
        self.output, self.clock = output or sys.stdout, clock
        self.motion = JointMotion()
        self.alive_at = clock()
        self.gone = threading.Event()
        self.lost_at = None
        self.events.put('resume')

    def start(self):
        self.alive_at = self.clock()
        threading.Thread(target=self.listen, name='panel-commands', daemon=True).start()
        super().start()

    def listen(self):
        try:
            for line in self.stream:
                self.command(line.strip())
        except (OSError, ValueError):
            pass
        self.gone.set()

    def command(self, name):
        self.alive_at = self.clock()
        if name == 'cancel':
            self.cancel.set()
        elif name in EVENTS:
            self.events.put(name)
        elif name in ('feedback-on', 'feedback-off'):
            self.feedback.set(enabled=name == 'feedback-on')
        elif name.startswith('feedback-gain '):
            try:
                self.feedback.set(gain=float(name.split()[1]))
            except (IndexError, ValueError):
                pass  # the panel checks the value before sending it

    def supervise(self):
        """Finish once the panel is gone, and brake if that does not end the session."""
        now = self.clock()
        if self.lost_at is None and (self.gone.is_set() or now-self.alive_at > ALIVE_TIMEOUT_S):
            self.lost_at = now
            self.events.put('finish')
        elif self.lost_at is not None and now-self.lost_at > FINISH_TIMEOUT_S:
            self.cancel.set()

    def report(self, status):
        # Control loop: no formatting or I/O here.
        if 'speed_rad_s' in status:
            self.motion.update(status['time_s'], status['speed_rad_s'], status['reference_speed_rad_s'],
                               status['limits'])
        self.status = status

    def line(self, status):
        degrees = lambda values: None if values is None else numbers(np.degrees(values))
        return json.dumps(dict(
            event='status', state=status['state'], reason=status.get('reason'), elapsed_s=status.get('elapsed_s'),
            offsets_deg=degrees(status.get('offsets_rad')), tolerance_deg=degrees(status.get('tolerance_rad')),
            tracking_error_rad=status.get('tracking_error_rad'), limited=status.get('limited'),
            leashed=status.get('leashed'), recording=status.get('recording'), motion=self.motion.take(),
            feedback=feedback_line(self.feedback_view()), panel_lost=self.lost_at is not None), default=float)

    def _run(self):
        shown = None
        while not self.closed.wait(PERIOD_S):
            self.supervise()
            status = self.status
            if status is None or status is shown:
                continue
            shown = status
            try:
                self.output.write(self.line(status)+'\n')
                self.output.flush()
            except (OSError, ValueError):
                self.gone.set()


if __name__ == '__main__':
    sys.exit(main(console=PanelConsole(), default_seconds=None))
