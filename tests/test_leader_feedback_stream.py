"""Force feedback inside a mocked streaming POSITION session. No device, port or model is opened."""
from pathlib import Path
import sys

import numpy as np

from hexfellow_deploy.robotics.hardware.position_stream import TargetSample

from test_position_stream import Rig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'leader_tools'))
from force_feedback import Controls, FeedbackSettings, FeedbackSource  # noqa: E402

READY_AT = 1.  # session seconds after which the estimator has its history and bias


class RigLeader:
    sample_type = TargetSample

    def __init__(self, rig):
        self.rig, self.fault, self.commands = rig, None, []

    def start(self):
        pass

    def latest(self):
        return self.rig.latest()

    def command_torque(self, torque, now):
        self.commands.append((now-1., self.source.state, np.array(torque)))

    def close(self):
        pass


class Estimator:
    """Ready after READY_AT; while the robot follows, the table pushes left J2 with 10 Nm."""

    def __init__(self, rig):
        self.rig, self.sessions, self.told = rig, 0, set()

    def start(self):
        pass

    def on_session_start(self, acquired, mapping):
        assert set(acquired) == {'left', 'right'}
        self.sessions += 1

    def on_frame(self, side, row):
        pass

    def on_feedback(self, frames, *, now, reference, state):
        assert set(frames) == {'left', 'right'}
        self.told.add(state)

    def snapshot(self):
        if self.rig.now-1. < READY_AT:
            return dict(ready=False, phase='warming')
        residual = np.zeros(14)
        if self.source.state == 'follow':
            residual[1] = 10.
        return dict(ready=True, phase='following', time_s=self.rig.now, bias_nm=np.zeros(14), qdot=np.zeros(14),
                    left=dict(residual=residual[:7]), right=dict(residual=residual[7:]))

    def close(self):
        pass


def test_following_waits_for_the_estimator_and_the_leader_feels_only_what_follows(monkeypatch):
    rig = Rig(monkeypatch)
    rig.events = [(0., 'resume'), (3., 'finish')]
    leader, estimator = RigLeader(rig), Estimator(rig)
    source = FeedbackSource(leader, estimator, FeedbackSettings(gain=.1, ramp_s=.2), Controls(gain=.1), rig.clock)
    leader.source = estimator.source = source
    source.start()
    result = stream(rig, source)
    assert result['completed'], result['failure']
    assert estimator.sessions == 1
    assert estimator.told == {'shadow'}  # the estimator only observes
    follow = next(row['time_s'] for row in result['transitions'] if row['state'] == 'follow')
    # Aligned from the first tick; following waits for the estimator, then the 0.3 s dwell.
    assert READY_AT+.3 <= follow < READY_AT+.4
    pushed = [(t, state, torque) for t, state, torque in leader.commands if np.any(torque != 0)]
    assert pushed and all(t >= follow for t, _, _ in pushed)
    during = [torque for t, state, torque in leader.commands if follow+.5 < t < 2.9]
    # The leader's J2 is pushed the way the robot's is: -(10 - 3 Nm deadband) x 0.1, capped at 0.6.
    assert np.allclose([torque[1] for torque in during], -.6, atol=1e-6)
    assert all(np.count_nonzero(torque) == 1 for torque in during)
    source.close()
    assert np.all(leader.commands[-1][2] == 0)
    rig.assert_released()


def stream(rig, source):
    from hexfellow_deploy.robotics.hardware.position_stream import stream as run
    from test_position_stream import COMMANDS
    return run(rig.arms, rig.mapping, source, rig.config(), COMMANDS, clock=rig.clock, sleep=rig.sleep)
