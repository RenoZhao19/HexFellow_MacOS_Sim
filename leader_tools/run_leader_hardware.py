#!/usr/bin/env python3
"""Follow the leader arms with the real HexFellow arms in native SDK POSITION mode.

Read-only shadow by default: the robot is only observed. Motion needs --execute
and the three on-site confirmations. With --record, R starts and stops NEXT takes.
The leader servos are only read, unless --feedback asks for force feedback: then
they also receive the outside torque NEXT estimates on the robot (force_feedback.py).
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import select
import signal
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

from arms import parse_arms
from force_feedback import Controls, FeedbackSettings, GAIN_LIMIT
from paths import DEFAULT_MAPPING, DEFAULT_MAPPINGS, RUNS

KEYS = {' ': 'hold', '\r': 'resume', '\n': 'resume', 'q': 'finish', 'Q': 'finish'}
FEEDBACK_DEFAULTS = FeedbackSettings()
ALIGN_DEG = 5.
# J6 cannot be posed accurately on this leader, so it may start further off.
ALIGN_J6_DEG = 25.


def describe_feedback(view):
    """Force feedback in a few words, for the status line."""
    if not view:
        return None
    text = f'feedback {view["phase"]}, gain {view["gain"]:.3f}'
    leader = view.get('leader_nm')
    if view['phase'] == 'active' and leader is not None:
        k = int(np.argmax(np.nan_to_num(np.abs(np.asarray(leader, dtype=float)))))
        text += f', leader {leader[k]:+.2f} Nm on {"LR"[k//7]}J{k%7+1}'
    elif view.get('reason'):
        text += f' ({view["reason"]})'
    return text


def describe(status, feedback=None):
    """One status line from the control loop's latest report."""
    text = [status['state'].upper()]
    if status.get('reason'):
        text.append(str(status['reason']))
    offsets = status.get('offsets_rad')
    if offsets is not None:
        degrees = np.degrees(offsets)
        labels = [f'{side}J{i}' for side in 'LR' for i in range(1, 8)]
        if status['state'] == 'follow':
            text.append(f'leader ahead by up to {np.nanmax(abs(degrees)):.1f} deg')
        else:
            window = np.degrees(status['tolerance_rad'])
            outside = [f'{label} {delta:+.0f}' for label, delta, limit in zip(labels, degrees, window)
                       if abs(delta) > limit]
            text.append('leader minus robot (deg): '+(', '.join(outside) or 'all within the start window'))
    if status.get('tracking_error_rad'):
        text.append('tracking '+' '.join(f'{side[0].upper()} {error:.3f}'
                                         for side, error in status['tracking_error_rad'].items())+' rad')
    if status.get('limited'):
        text.append('at joint limit: '+', '.join(status['limited']))
    if status.get('leashed'):
        text.append('robot behind: '+', '.join(status['leashed']))
    recording = status.get('recording')
    if recording and recording['phase'] != 'idle':
        seconds = '' if recording['seconds'] is None else f' {recording["seconds"]:.0f} s'
        text.append(f'{recording["phase"]} {recording["take"]}{seconds}')
    elif recording and recording['error']:
        text.append(f'recording failed: {recording["error"]}')
    if describe_feedback(feedback):
        text.append(describe_feedback(feedback))
    return ' | '.join(text)


class Console:
    """Keyboard events and a status line once a second, outside the control loop."""

    def __init__(self, stream=sys.stdin):
        self.stream = stream
        self.events = queue.SimpleQueue()
        self.cancel = threading.Event()
        self.closed = threading.Event()
        self.status = None
        # Force feedback switch and gain; the source reads them every tick.
        self.feedback = Controls()
        self.feedback_view = lambda: None
        self.thread = threading.Thread(target=self._run, name='leader-console', daemon=True)

    def poll(self):
        events = []
        while not self.events.empty():
            events.append(self.events.get())
        return events

    def report(self, status):
        self.status = status

    def cancelled(self):
        return self.cancel.is_set()

    def press(self, key):
        if key == '\x1b':
            self.cancel.set()
        elif key in KEYS:
            self.events.put(KEYS[key])
        elif key in 'rR':
            recording = (self.status or {}).get('recording') or {}
            self.events.put('record-stop' if recording.get('phase') in ('starting', 'recording') else 'record-start')
        elif key in 'fF':
            self.feedback.set(enabled=not self.feedback.enabled)
        elif key in '+=-_':
            step = .025 if key in '+=' else -.025
            self.feedback.set(gain=min(GAIN_LIMIT, max(0., round(self.feedback.gain+step, 3))))

    def start(self):
        self.thread.start()

    def close(self):
        self.closed.set()
        if self.thread.is_alive():
            self.thread.join(1.)

    def _run(self):
        keyboard = self.stream.isatty()
        saved = None
        if keyboard:
            import termios
            import tty
            saved = termios.tcgetattr(self.stream.fileno())
            # Single keys without Enter; Ctrl-C still raises SIGINT.
            tty.setcbreak(self.stream.fileno())
        try:
            next_print = 0.
            while not self.closed.is_set():
                if keyboard:
                    if select.select([self.stream], [], [], .05)[0]:
                        # Unbuffered: every pending key is handled now, not on the next press.
                        for key in os.read(self.stream.fileno(), 64).decode(errors='ignore'):
                            self.press(key)
                else:
                    time.sleep(.05)
                status = self.status
                if status is not None and time.monotonic() >= next_print:
                    print(describe(status, self.feedback_view()), flush=True)
                    next_print = time.monotonic()+1.
        finally:
            if saved is not None:
                import termios
                termios.tcsetattr(self.stream.fileno(), termios.TCSADRAIN, saved)


def align_tolerance(j6_deg, j7_deg=ALIGN_DEG):
    """Start window of the 14 joints in radians; J6 and J7 of each arm have their own."""
    degrees = np.full(14, ALIGN_DEG)
    degrees[[5, 12]] = j6_deg
    degrees[[6, 13]] = j7_deg
    return np.radians(degrees)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', choices=('left', 'right', 'both'), default='left',
                        help='Robot arm(s) that follow their leader (default: %(default)s)')
    parser.add_argument('--execute', action='store_true',
                        help='Request the arm API sessions and move the robot (default: read-only shadow)')
    parser.add_argument('--pilot', action='store_true',
                        help='Only left J7 follows, within 0.020 rad of its starting angle')
    parser.add_argument('--left-url', help='Left arm endpoint URL')
    parser.add_argument('--right-url', help='Right arm endpoint URL')
    parser.add_argument('--robot-mapping', type=Path, required=True,
                        help='Model to SDK joint mapping; whole-arm motion needs a locally verified one')
    parser.add_argument('--confirm-zero-checked', action='store_true')
    parser.add_argument('--confirm-workspace-clear', action='store_true')
    parser.add_argument('--confirm-estop-ready', action='store_true')
    parser.add_argument('--max-speed', type=float, default=.30,
                        help='Reference speed limit in rad/s, at most 1 (default: %(default)s)')
    parser.add_argument('--max-accel', type=float, default=.5,
                        help='Reference acceleration limit in rad/s^2, at most 4 (default: %(default)s)')
    parser.add_argument('--align-j6-deg', type=float, default=ALIGN_J6_DEG,
                        help='Leader/robot J6 offset at which following may start, at most 30; '
                             f'J1 to J5 use {ALIGN_DEG:g} (default: %(default)s)')
    parser.add_argument('--align-j7-deg', type=float, default=ALIGN_DEG,
                        help='The same for J7, at most 30 (default: %(default)s)')
    parser.add_argument('--seconds', type=float,
                        help='Session length; it then stops and releases (default: 120 with --execute)')
    parser.add_argument('--record', type=Path, metavar='FOLDER',
                        help='Allow NEXT takes, saved in this new folder; needs --execute and both arms')
    parser.add_argument('--port', default='/dev/cu.usbserial-FTAAMPJG',
                        help='Serial port of the left leader, and of both when they share one bus')
    parser.add_argument('--right-port', help='Right leader serial port if it has its own U2D2 (default: --port)')
    parser.add_argument('--mapping', type=Path, default=DEFAULT_MAPPING, help='Left leader mapping')
    parser.add_argument('--right-mapping', type=Path, default=DEFAULT_MAPPINGS['right'], help='Right leader mapping')
    parser.add_argument('--output', type=Path)
    feedback = parser.add_argument_group('force feedback (needs --execute and --arms both)')
    feedback.add_argument('--feedback', action='store_true',
                          help='Push the leader with the outside torque NEXT estimates on the robot. '
                               'The leader servos switch to current control for the session')
    feedback.add_argument('--checkpoint', type=Path, help='NEXT model (best.pt) for --feedback')
    feedback.add_argument('--feedback-gain', type=float, default=FEEDBACK_DEFAULTS.gain,
                          help='Leader Nm per robot Nm, at most 0.5 (default: %(default)s); keys + and - change it, F switches feedback off and on')
    feedback.add_argument('--feedback-max-nm', type=float, nargs=7, metavar='NM', default=FEEDBACK_DEFAULTS.max_nm,
                          help='Largest leader torque, J1..J7 (default: %(default)s); at most 1.0 on the '
                               'XM430 joints and 0.35 on the XC330 joints')
    feedback.add_argument('--feedback-deadband', type=float, nargs=7, metavar='NM', default=FEEDBACK_DEFAULTS.deadband_nm,
                          help='Estimated robot torque that is not passed on, J1..J7 (default: %(default)s)')
    feedback.add_argument('--feedback-speed-deadband', type=float, nargs=7, metavar='NM_S_RAD',
                          default=FEEDBACK_DEFAULTS.speed_deadband,
                          help='How much the deadband widens per rad/s of robot joint speed (default: %(default)s)')
    feedback.add_argument('--feedback-no-bias', action='store_true',
                          help='Pass on the raw residual instead of subtracting the bias taken at the start')
    return parser


def result_value(value):
    """For result.json: arrays as lists, numpy numbers as numbers.

    The last force feedback view holds 14-value arrays. Written as numbers they stopped
    the file from being written at all, and the panel then reported that the control
    process had died without confirming the brake (every feedback session, 2026-12-10).
    """
    return value.tolist() if isinstance(value, np.ndarray) else float(value)


def main(argv=None, console=None, default_seconds=120.):
    parser = build_parser()
    args = parser.parse_args(argv)
    arms = parse_arms(args.arms)
    if args.pilot and arms != ('left',):
        parser.error('--pilot is limited to --arms left')
    if args.execute and not all((args.confirm_zero_checked, args.confirm_workspace_clear, args.confirm_estop_ready)):
        parser.error('--execute requires the on-site zero/mapping, workspace and base E-stop confirmations')
    urls = {'left': args.left_url, 'right': args.right_url}
    for side in arms:
        if not urls[side]:
            parser.error(f'Supply the actual {side} arm endpoint URL (--{side}-url)')
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive')
    if args.record and not (args.execute and len(arms) == 2):
        parser.error('--record needs --execute and --arms both')
    for name in ('align_j6_deg', 'align_j7_deg'):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= 30:
            parser.error(f'--{name.replace("_", "-")} must be within (0, 30]')
    if args.execute and args.seconds is None:
        args.seconds = default_seconds
    feedback = None
    if args.feedback:
        if not (args.execute and len(arms) == 2) or args.pilot:
            parser.error('--feedback needs --execute and --arms both: the estimator measures both arms')
        if args.checkpoint is None or not args.checkpoint.is_file():
            parser.error('--feedback needs --checkpoint, an existing NEXT model file')
        try:
            feedback = FeedbackSettings(gain=args.feedback_gain, deadband_nm=args.feedback_deadband,
                                        speed_deadband=args.feedback_speed_deadband, max_nm=args.feedback_max_nm,
                                        subtract_bias=not args.feedback_no_bias)
        except ValueError as error:
            parser.error(str(error))

    from hexfellow_deploy.robotics.hardware.position_stream import run_stream_hardware
    from hexfellow_deploy.robotics.hardware.reference_shaper import ShaperSettings
    from leader_source import LeaderSource, side_ports
    settings = ShaperSettings(max_speed_rad_s=args.max_speed, max_accel_rad_s2=args.max_accel)
    try:
        settings.validate()
    except ValueError as error:
        parser.error(str(error))

    label = ('pilot' if args.pilot else 'both' if len(arms) == 2 else arms[0])
    mode = 'execute' if args.execute else 'shadow'
    output = (args.output or RUNS/f'hardware_{mode}_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    mappings = {'left': args.mapping.resolve(), 'right': args.right_mapping.resolve()}
    (output/'invocation.json').write_text(json.dumps(dict(
        mode=mode, arms=list(arms), pilot=args.pilot, hardware_execution=args.execute,
        recording=str(args.record.resolve()) if args.record else False,
        controller_mode='native_position', robot_mapping=str(args.robot_mapping.resolve()),
        leader_mappings={side: str(mappings[side]) for side in arms}, max_speed_rad_s=args.max_speed,
        max_accel_rad_s2=args.max_accel, align_deg=ALIGN_DEG, align_j6_deg=args.align_j6_deg,
        align_j7_deg=args.align_j7_deg, seconds=args.seconds,
        force_feedback=None if feedback is None else dict(asdict(feedback), checkpoint=str(args.checkpoint.resolve()),
                                                          leader_log=str(output/'leader_feedback.csv'))), indent=2)+'\n')

    console = console or Console()
    # Ctrl-C must not interrupt the brake and release; it only requests them.
    previous_handler = signal.signal(signal.SIGINT, lambda *_: console.cancel.set())
    config = SimpleNamespace(
        arms=arms, pilot=args.pilot, execute=args.execute, mapping=args.robot_mapping,
        left_url=args.left_url, right_url=args.right_url, confirm_zero_checked=args.confirm_zero_checked,
        confirm_workspace_clear=args.confirm_workspace_clear, confirm_estop_ready=args.confirm_estop_ready,
        settings=settings, align_tolerance_rad=align_tolerance(args.align_j6_deg, args.align_j7_deg), max_seconds=args.seconds,
        record_dir=args.record.resolve() if args.record else None, poll=console.poll, report=console.report,
        cancelled=console.cancelled)
    if feedback is None:
        source = LeaderSource(arms, mappings, side_ports(args.port, args.right_port))
    else:
        from force_feedback import FeedbackSource
        from hexfellow_deploy.next.hardware_runtime import PositionStreamSource
        from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
        robot_mapping = RobotMapping.load(args.robot_mapping)
        config.expected_mapping_sha256 = robot_mapping.sha256
        console.feedback.set(enabled=True, gain=feedback.gain)
        source = FeedbackSource(
            LeaderSource(arms, mappings, side_ports(args.port, args.right_port),
                         feedback=dict(max_nm=feedback.max_nm, log=output/'leader_feedback.csv')),
            PositionStreamSource(args.checkpoint, robot_mapping, output, mode='monitor', arm='right'),
            feedback, controls=console.feedback)
        console.feedback_view = lambda: source.view
    names = ' + '.join(side.upper() for side in arms)
    try:
        source.start()
        if args.execute:
            scope = 'left J7 only, within 0.020 rad' if args.pilot else f'{names} arm, J1..J7'
            print(f'EXECUTE | native POSITION | {scope}\n'
                  f'Enter: arm; following starts once the leader matches the robot within {ALIGN_DEG:g} deg '
                  f'(J6: {args.align_j6_deg:g} deg, J7: {args.align_j7_deg:g} deg)\n'
                  +('R: start or stop recording a take\n' if args.record else '')
                  +(f'Force feedback, gain {feedback.gain:g}: F switches it off and on, + and - change the gain. '
                    'Keep both arms still for about 3 s while the estimator starts\n' if feedback else '')
                  +'Space: hold | Q: stop and release | Esc or Ctrl-C: brake now', flush=True)
        else:
            print(f'SHADOW | {names} leader against the measured robot | nothing is sent to the robot\n'
                  'Q, Esc or Ctrl-C: quit', flush=True)
        console.start()
        result = run_stream_hardware(config, source)
    except Exception as error:
        result = dict(completed=False, failure=f'{type(error).__name__}: {error}', mode=mode, arms=list(arms))
    finally:
        console.close()
        source.close()
        signal.signal(signal.SIGINT, previous_handler)
    if feedback is not None:
        result['force_feedback'] = dict(source.metadata(), last=source.view)
    (output/'result.json').write_text(json.dumps(result, indent=2, default=result_value)+'\n')
    summary = {key: result.get(key) for key in ('completed', 'mode', 'failure', 'stop_errors', 'duration_s',
                                                'max_tracking_error_rad', 'aligned_samples', 'samples')
               if result.get(key) is not None}
    print(json.dumps(summary, default=float), flush=True)
    print(f'Run output: {output}', flush=True)
    return 0 if result['completed'] else 1


if __name__ == '__main__':
    sys.exit(main())
