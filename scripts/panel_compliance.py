#!/usr/bin/env python3
"""next_hardware_demo for the control panel: commands on stdin, JSON status on stdout.

Takes the same arguments and runs the same session. Commands are the lines
``resume`` (the terminal's Enter: start holding and yielding once the estimator is
ready), ``hold``, ``finish``, ``cancel`` and the panel's ``alive``. If the panel goes
quiet or closes the pipe, the session finishes; if it cannot, it brakes.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'leader_tools'))

from next_hardware_demo import main
from panel_teleop import PanelConsole

SIDES = {'left': slice(0, 7), 'right': slice(7, 14)}


def arm_status(state, side):
    """What the page shows of one arm: torque on the robot from outside, Nm, and the yielding reference."""
    arm, bias = state.get(side) or {}, state.get('bias_nm')
    residual = arm.get('residual')
    external = None
    if residual is not None and bias is not None:
        external = [-(r-b) for r, b in zip(residual, bias[SIDES[side]])]
    return dict(external_nm=external, filtered_nm=arm.get('filtered_torque_nm'), deadband_nm=arm.get('deadband_nm'),
                offset_rad=arm.get('offset'), beyond_nm=arm.get('torque_beyond_deadband_nm'),
                yielding=bool(arm.get('gate_active')), limited=bool(arm.get('limited')))


class ComplianceConsole(PanelConsole):
    def __init__(self, commands=None, output=None, **options):
        super().__init__(commands, output, **options)
        # Unlike teleoperation, nothing is armed before the operator asks for it.
        self.poll()
        self.published = {}

    def publish(self, state):
        # Control loop: no formatting or I/O here.
        self.published = state

    def line(self, status):
        state = self.published
        return json.dumps(dict(
            event='status', state=status['state'], phase=state.get('phase'), ready=bool(state.get('ready')),
            reason=state.get('reason'), hold_reason=status.get('reason') if status['state'] == 'hold' else None,
            elapsed_s=status.get('elapsed_s'),
            mode=state.get('mode'), execute=state.get('execute'), dashboard=state.get('dashboard'),
            tracking_error_rad=status.get('tracking_error_rad'), limited=status.get('limited'),
            leashed=status.get('leashed'), motion=self.motion.take(),
            arms={side: arm_status(state, side) for side in SIDES},
            panel_lost=self.lost_at is not None), default=float)


if __name__ == '__main__':
    sys.exit(main(console=ComplianceConsole()))
