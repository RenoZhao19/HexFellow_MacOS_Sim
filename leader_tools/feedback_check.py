#!/usr/bin/env python3
"""Check the direction of leader force feedback on one joint. No robot is involved.

Pushes one leader joint with a small torque for a few seconds and prints how its
mapped angle (the angle the preview shows and the robot follows) moves. A positive
torque must raise the mapped angle. Do this for every joint of each arm before the
first teleop session with --feedback, and after any change to a mapping's signs.

Hold the arm so the tested joint can turn a little in both directions without
falling under gravity: J1 and the wrist joints are easy; for J2-J4, support the arm
near the tested joint and feel which way it pushes. Keep a hand on the arm. The
servos are switched to current control for the check and restored afterwards.

    bash scripts/leader.sh feedback-check --side left --joint 1 --nm 0.1
    bash scripts/leader.sh feedback-check --side left --joint 1 --nm -0.1
"""
import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np

from arms import SIDES
from leader_feedback import CurrentWriter
from paths import DEFAULT_MAPPINGS, require_captured_reference

RAMP_S = .3
PERIOD_S = .02
# A joint that turns less than this was held or stuck: the check says nothing.
MOVED_DEG = 1.


def profile(elapsed, seconds, nm):
    """Torque that ramps in, holds, and ramps out."""
    if elapsed <= 0 or elapsed >= seconds:
        return 0.
    return nm*min(1., elapsed/RAMP_S, (seconds-elapsed)/RAMP_S)


def verdict(nm, moved_deg):
    if abs(moved_deg) < MOVED_DEG:
        return ('NOT CHECKED', f'the joint turned only {moved_deg:+.1f} deg: let it turn more freely, or use a '
                'slightly larger torque, and repeat')
    if math.copysign(1, moved_deg) == math.copysign(1, nm):
        return ('OK', f'the joint turned {moved_deg:+.1f} deg, with the torque')
    return ('WRONG DIRECTION', f'the joint turned {moved_deg:+.1f} deg, against the torque. Do not use --feedback '
            'until this is understood: check the servo Drive Mode and the mapping signs')


def main(argv=None, open_reader=None, open_writer=None, clock=time.monotonic, sleep=time.sleep):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--side', choices=SIDES, default='left')
    parser.add_argument('--joint', type=int, choices=range(1, 8), required=True, metavar='1..7')
    parser.add_argument('--nm', type=float, default=.1, help='Torque in model coordinates, Nm; the sign sets the '
                        'direction (default: %(default)s, at most 0.3 in size)')
    parser.add_argument('--seconds', type=float, default=2., help='Length of the push, at most 5 s (default: %(default)s)')
    parser.add_argument('--port', default='/dev/cu.usbserial-FTAAMPJG')
    parser.add_argument('--mapping', type=Path, help='Leader mapping (default: the local one of --side)')
    args = parser.parse_args(argv)
    if not (math.isfinite(args.nm) and 0 < abs(args.nm) <= .3):
        parser.error('--nm must be nonzero and at most 0.3 in size')
    if not (math.isfinite(args.seconds) and 2*RAMP_S < args.seconds <= 5):
        parser.error('--seconds must be within (0.6, 5]')

    from preview_leader import ContinuousEncoderMapping, load_mapping, positions
    config, baseline = load_mapping((args.mapping or DEFAULT_MAPPINGS[args.side]).resolve(), args.side)
    require_captured_reference(config)
    ids, joint = tuple(config['ids']), args.joint-1
    caps = np.zeros(7)
    caps[joint] = abs(args.nm)
    if open_reader is None:
        from read_leader import Reader
        open_reader = lambda: Reader(args.port, 1_000_000, positions_only=True, ids=ids)
    if open_writer is None:
        open_writer = lambda reader: CurrentWriter(reader.port, reader.packet, ids, config['signs'], caps)
    encoder = ContinuousEncoderMapping(config, baseline)
    reader = writer = None
    try:
        reader = open_reader()
        writer = open_writer(reader)
        names = ', '.join(sorted({servo.name for servo in writer.servos})) if writer.servos else '?'
        print(f'{args.side} J{args.joint}: {args.nm:+.2f} Nm for {args.seconds:g} s ({names}); '
              f'a positive torque should raise the mapped angle', flush=True)
        start = clock()
        first = encoder.update(positions(reader.sample(), ids))[joint]
        shown = -1
        while (elapsed := clock()-start) < args.seconds:
            torque = np.zeros(7)
            torque[joint] = profile(elapsed, args.seconds, args.nm)
            writer.write(torque)
            angle = encoder.update(positions(reader.sample(), ids))[joint]
            if int(elapsed/.25) != shown:
                shown = int(elapsed/.25)
                print(f'{elapsed:4.2f} s  torque {torque[joint]:+.3f} Nm  J{args.joint} {angle:7.2f} deg '
                      f'({angle-first:+.2f})', flush=True)
            sleep(PERIOD_S)
        writer.write(np.zeros(7))
        moved = encoder.update(positions(reader.sample(), ids))[joint]-first
        word, text = verdict(args.nm, moved)
        print(f'{word}: {text}', flush=True)
        return 0 if word == 'OK' else 1
    except KeyboardInterrupt:
        print('Stopped.', flush=True)
        return 130
    except Exception as error:
        print(f'ERROR: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return 1
    finally:
        if writer is not None:
            problems = writer.close()
            if problems:
                print('Release incomplete; turn the torque off in DYNAMIXEL Wizard: '+'; '.join(problems),
                      file=sys.stderr, flush=True)
        if reader is not None:
            reader.close()


if __name__ == '__main__':
    sys.exit(main())
