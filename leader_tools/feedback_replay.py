#!/usr/bin/env python3
"""What the leader would feel: replay a recording through the real estimator and feedback.

Before teleoperating with --feedback, run the model on a free-motion recording to see
how often the leader would be pushed with nothing touching the robot, and inject a
known push to see that it comes through on the right joint with the right sign.
Opens no device. Runs in real time (the estimator worker drops late packets).

The robot is first held still for 3 s at the recording's first sample, as a session
starts in HOLD; then the recording is replayed as if following. With --push-nm, that
torque is added to the measured motor torque of --push-joint (1-14: left J1..J7, right
J1..J7) from --push-at for 5 s; the outside torque is then about minus that.

    bash scripts/leader.sh feedback-replay --recording runs/.../episode_0000.npz \\
        --checkpoint checkpoints/<model>/best.pt --push-joint 2 --push-nm 8

The recording must be in the model's own coordinates, as for next_hardware_demo.py --replay.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from force_feedback import Controls, FeedbackSettings, FeedbackSource

HOLD_S = 3.
PUSH_S = 5.
SIDES = {'left': slice(0, 7), 'right': slice(7, 14)}


class ModelCoordinates:
    sha256 = 'replay-model-coordinates'

    def arm_effort(self, side, values):
        return np.array(values, dtype=float)


class Leader:
    """Stands in for the leader: records the torque it would have sent."""
    fault = None

    def __init__(self):
        from hexfellow_deploy.robotics.hardware.position_stream import TargetSample
        self.sample_type = TargetSample

    def start(self):
        pass

    def latest(self):
        return self.sample_type(time.monotonic(), np.zeros(14))

    def command_torque(self, torque, now):
        pass

    def close(self):
        pass


def summary(log, push):
    """Leader torque with nothing touching the robot, and during the injected push."""
    leader = np.array([row['leader_nm'] for row in log], dtype=float)
    external = np.array([row['external_nm'] if row['external_nm'] is not None else [np.nan]*14 for row in log],
                        dtype=float)
    t = np.array([np.nan if row['t'] is None else row['t'] for row in log])
    pushed = np.zeros(len(t), bool) if push is None else (t >= push[0]-1) & (t < push[0]+PUSH_S+1)
    free = (t >= 2) & ~pushed
    out = dict(free_seconds=float(free.sum()/100),
               free_share_above_nm={str(x): float(np.mean(np.any(np.abs(leader[free]) > x, 1))) for x in (.02, .05, .1)},
               free_largest_leader_nm=np.round(np.max(np.abs(leader[free]), 0), 3).tolist() if free.any() else None,
               free_external_rms_nm=np.round(np.sqrt(np.nanmean(external[free]**2, 0)), 2).tolist() if free.any() else None)
    if push is not None:
        inside = (t >= push[0]+1) & (t < push[0]+PUSH_S)
        j = push[1]
        out.update(push_joint=j+1, push_external_nm=float(np.nanmedian(external[inside, j])),
                   push_leader_nm=float(np.median(leader[inside, j])),
                   push_other_joints_max_nm=float(np.max(np.abs(np.delete(leader[inside], j, 1)))))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--recording', type=Path, required=True, help='NPZ with time_s, joint_names, q, qdot, tau_motor')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--gain', type=float, default=FeedbackSettings.gain)
    parser.add_argument('--deadband', type=float, nargs=7, default=FeedbackSettings.deadband_nm)
    parser.add_argument('--speed-deadband', type=float, nargs=7, default=FeedbackSettings.speed_deadband)
    parser.add_argument('--max-nm', type=float, nargs=7, default=FeedbackSettings.max_nm)
    parser.add_argument('--no-bias', action='store_true', help='Do not subtract the bias taken at the start')
    parser.add_argument('--gap-at', type=float, nargs='*', default=[], metavar='S',
                        help='Recording seconds at which 50 ms of robot feedback goes missing, to check the recovery')
    parser.add_argument('--push-joint', type=int, choices=range(1, 15), metavar='1..14')
    parser.add_argument('--push-nm', type=float, default=8.)
    parser.add_argument('--push-at', type=float, help='Recording second at which the push starts (default: the middle)')
    parser.add_argument('--seconds', type=float, help='Replay at most this much of the recording')
    parser.add_argument('--output', type=Path, help='New folder (default: runs/leader_arm/feedback_replay_<time>)')
    args = parser.parse_args(argv)
    settings = FeedbackSettings(gain=args.gain, deadband_nm=args.deadband, speed_deadband=args.speed_deadband,
                                max_nm=args.max_nm, subtract_bias=not args.no_bias)
    from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES
    from hexfellow_deploy.next.hardware_runtime import PositionStreamSource
    with np.load(args.recording, allow_pickle=False) as data:
        if data['joint_names'].astype(str).tolist() != HEXFELLOW_JOINT_NAMES:
            parser.error('The recording must list the 14 model joints in order')
        t, q, qdot, tau = (np.array(data[key], dtype=float) for key in ('time_s', 'q', 'qdot', 'tau_motor'))
    t = t-t[0]
    if args.seconds:
        keep = t < args.seconds
        t, q, qdot, tau = t[keep], q[keep], qdot[keep], tau[keep]
    push = None
    if args.push_joint:
        start = args.push_at if args.push_at is not None else max(0., t[-1]/2-PUSH_S/2)
        push = (start, args.push_joint-1, args.push_nm)
    from paths import RUNS
    output = (args.output or RUNS/f'feedback_replay_{time.strftime("%Y%m%d_%H%M%S")}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    mapping = ModelCoordinates()
    source = FeedbackSource(Leader(), PositionStreamSource(args.checkpoint, mapping, output, mode='monitor', arm='right'),
                            settings, Controls(gain=args.gain))
    log = []
    try:
        source.start()
        source.on_session_start({side: dict(low=np.full(7, -math.pi), high=np.full(7, math.pi)) for side in SIDES},
                                mapping)
        rows = [(0, None)]*int(HOLD_S*100)+[(i, t[i]) for i in range(len(t))]
        began = time.monotonic()
        print(f'Replaying {len(t)/100:.0f} s after a {HOLD_S:g} s hold, in real time', flush=True)
        for k, (i, at) in enumerate(rows):
            while time.monotonic() < began+k*.01:
                time.sleep(.0005)
            now = time.monotonic()
            measured = tau[i].copy()
            if push is not None and at is not None and push[0] <= at < push[0]+PUSH_S:
                measured[push[1]] += push[2]
            velocity = qdot[i] if at is not None else np.zeros(14)
            frames = {side: dict(q=q[i, sl], qdot=velocity[sl],
                                 row=dict(received=now, timestamp=now, effort_sdk_nm=measured[sl]))
                      for side, sl in SIDES.items()}
            if at is None or not any(gap <= at < gap+.05 for gap in args.gap_at):
                source.on_feedback(frames, now=now, reference=q[i], state='hold' if at is None else 'follow')
            sample = source.latest()
            if sample is not None and sample.fault:
                raise RuntimeError(sample.fault)
            view = source.view
            log.append(dict(t=at, phase=view['phase'],
                            external_nm=None if view['external_nm'] is None else np.round(view['external_nm'], 4).tolist(),
                            leader_nm=np.round(view['leader_nm'], 4).tolist()))
    finally:
        source.close()
    result = dict(summary(log, push), recording=str(args.recording.resolve()), checkpoint=str(args.checkpoint.resolve()),
                  settings=dict(gain=settings.gain, deadband_nm=settings.deadband_nm,
                                speed_deadband=settings.speed_deadband, max_nm=settings.max_nm,
                                subtract_bias=settings.subtract_bias),
                  gaps=source.view.get('gaps'), phases={phase: sum(row['phase'] == phase for row in log)
                                                       for phase in sorted({row['phase'] for row in log})},
                  ready_after_s=next((k/100 for k, row in enumerate(log) if row['phase'] != 'warming'), None))
    (output/'leader_replay.json').write_text(json.dumps(dict(result, log=log)))
    print(json.dumps(result, indent=2))
    print(f'Saved: {output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
