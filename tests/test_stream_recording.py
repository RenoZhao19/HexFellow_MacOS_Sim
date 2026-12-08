"""NEXT takes inside mocked streaming sessions. No device, serial port or socket is opened."""
import json

import numpy as np
import pytest

from hexfellow_deploy.next.events import EpisodeLog, export_training, read_events
from hexfellow_deploy.robotics.hardware.next_position import PARTS, sdk_positions
from hexfellow_deploy.robotics.hardware.position_stream import stream
from hexfellow_deploy.robotics.hardware.stream_recording import TakeRecorder
from test_position_stream import COMMANDS, Rig

FRAME_S = .004


def thread_log(*args, **kwargs):
    return EpisodeLog(*args, **dict(kwargs, writer_process=False))


class RecordedRig(Rig):
    """The mocked arms, also reporting a telemetry frame every 4 ms."""

    def __init__(self, monkeypatch, folder, open_log=thread_log):
        super().__init__(monkeypatch)
        self.recording = TakeRecorder(folder, self.mapping, open_log=open_log)
        self.next_frame = self.now
        swing = np.r_[0., 0., 0., .25, 0., 0., .1, 0., 0., 0., -.25, 0., 0., -.1]
        self.leader = lambda t: self.start()+swing*np.sin(.8*max(0., t-.6))**2

    def row(self, side, at):
        state = self.state[side]
        return dict(received=at, timestamp=dict(s=int(at), ns=round(at % 1*1e9)), effort_sdk_nm=[.5]*7,
                    pos=sdk_positions(self.mapping, side, state['q']),
                    vel=sdk_positions(self.mapping, side, state['v']+self.mapping.data['arms'][side]['offsets_rad']))

    def read(self, side):
        row = super().read(side)
        row.update(self.row(side, self.next_frame-FRAME_S))  # the newest frame, as the tap returns
        return row

    def sleep(self, seconds):
        super().sleep(seconds)
        while self.next_frame < self.now:
            for side in self.sides:
                self.recording.push(side, self.row(side, self.next_frame))
            self.next_frame += FRAME_S

    def poll(self):
        # Simulated time outruns the real writer; wait for it where the loop would just tick.
        if self.recording.phase == 'starting':
            self.recording.take.ready.wait(5)
        elif self.recording.phase == 'saving':
            self.recording.worker.join(5)
        return super().poll()

    def run(self, **extra):
        result = stream(self.arms, self.mapping, self, self.config(recording=self.recording, **extra), COMMANDS,
                        clock=self.clock, sleep=self.sleep)
        return result, self.recording.close()


def test_takes_are_independent_of_the_session_and_export(monkeypatch, tmp_path):
    rig = RecordedRig(monkeypatch, tmp_path)
    rig.events = [(.05, 'resume'), (1., 'record-start'), (1.5, 'record-start'), (3., 'record-stop'),
                  (3.2, 'hold'), (3.3, 'record-stop'), (4., 'resume'), (4.5, 'record-start'), (5.5, 'record-stop'),
                  (6.5, 'finish')]
    result, takes = rig.run()
    assert result['completed'], result
    rig.assert_released()
    assert [take['name'] for take in takes] == ['take_001', 'take_002']
    assert [take['duration_s'] for take in takes] == pytest.approx([2., 1.], abs=.05)
    assert all(take['eligible'] for take in takes)
    phases = [row['recording']['phase'] for row in rig.reports]
    assert phases[0] == phases[-1] == 'idle' and {'starting', 'recording', 'saving'} & set(phases)

    for take, split in zip(takes, ('train', 'train')):
        quality = export_training(tmp_path/take['name'], split)
        assert quality['time_basis'] == 'device_monotonic' and len(quality['episodes']) == 1
        # Nothing but the first few rows, before the take's first send receipt, is lost.
        assert quality['invalid_rows'] <= 3
        with np.load(tmp_path/take['name']/'training/episode_0000.npz') as data:
            assert len(data['time_s']) == pytest.approx(take['duration_s']*100, abs=5)
            np.testing.assert_allclose(np.diff(data['time_s']), .01, atol=1e-9)
            assert data['q_cmd_leashed'].shape == data['q'].shape and not data['q_cmd_leashed'].any()
            # The command is what went over the wire to each arm.
            for side in rig.sides:
                wire = np.array(rig.wire[side])
                nearest = np.abs(data['q_cmd'][:, None, PARTS[side]]-wire[None]).max(2).min(1)
                assert nearest.max() < 2e-6
            assert np.isfinite(data['tau_motor']).all() and abs(data['tau_motor']).max() == pytest.approx(.5)
            # The second take records an arm on hold.
            assert (np.ptp(data['q'], axis=0).max() > .05) == (take is takes[0])

    from hexfellow_deploy.next.train_suite import load_split
    episodes, records, names, audit = load_split(tmp_path, 'train')
    assert len(episodes) == audit['accepted_episodes'] == 2 and len(names) == 14
    with pytest.raises(ValueError, match='No exported validation'):
        load_split(tmp_path, 'validation')


def test_a_take_contains_only_its_own_commands(monkeypatch, tmp_path):
    rig = RecordedRig(monkeypatch, tmp_path)
    rig.events = [(.05, 'resume'), (1., 'record-start'), (1.5, 'hold'), (2., 'record-stop'), (3., 'finish')]
    _, (take,) = rig.run()
    rows = list(read_events(tmp_path/'take_001/next_raw'))
    commands = [row['command_id'] for row in rows if row['kind'] == 'command']
    assert commands == list(range(commands[0], commands[0]+take['commands']))
    for side in rig.sides:
        receipts = [row for row in rows if row['kind'] == 'sdk_accepted' and row['arm'] == side]
        assert {row['command_id'] for row in receipts} == set(commands)
        frames = np.array([row['t_receive'] for row in rows if row['kind'] == 'feedback' and row['arm'] == side])
        assert np.all((frames >= 2.-.02) & (frames <= 3.+.02))
        assert take['feedback_frames'][side] == len(frames) >= 250
    # Holding does not end the take.
    assert {row['state'] for row in rows if row['kind'] == 'command'} == {'follow', 'hold'}
    assert [row['kind'] for row in rows if row['kind'] in ('stop', 'fault')] == ['stop']


def test_stopping_teleop_keeps_the_open_take(monkeypatch, tmp_path):
    rig = RecordedRig(monkeypatch, tmp_path)
    rig.events = [(.05, 'resume'), (1., 'record-start'), (3., 'finish')]
    result, (take,) = rig.run()
    assert result['completed'] and take['eligible']
    assert take['duration_s'] == pytest.approx(2., abs=.05)
    assert export_training(tmp_path/'take_001', 'validation')['episodes']
    manifest = json.loads((tmp_path/'take_001/training/manifest.json').read_text())
    assert manifest['split_role'] == 'validation' and manifest['free_motion_reviewed']


def test_braking_spoils_only_the_open_take(monkeypatch, tmp_path):
    rig = RecordedRig(monkeypatch, tmp_path)
    rig.events = [(.05, 'resume'), (1., 'record-start'), (2., 'record-stop'), (2.5, 'record-start')]
    config = rig.config(recording=rig.recording)
    config.cancelled = lambda: rig.now > 4.5
    result = stream(rig.arms, rig.mapping, rig, config, COMMANDS, clock=rig.clock, sleep=rig.sleep)
    takes = rig.recording.close()
    assert not result['completed'] and 'cancelled' in result['failure']
    rig.assert_released()
    assert [take['eligible'] for take in takes] == [True, False]
    assert 'cancelled' in takes[1]['reason']
    assert export_training(tmp_path/'take_001', 'train')['episodes']
    with pytest.raises(ValueError, match='not admitted'):
        export_training(tmp_path/'take_002', 'train')


def test_a_late_host_keeps_the_frames_before_the_fault(monkeypatch, tmp_path):
    rig = RecordedRig(monkeypatch, tmp_path)
    rig.events = [(.05, 'resume'), (1., 'record-start')]
    rig.stall = (500, .2)
    result, (take,) = rig.run()
    assert result['host_timing'] and take['eligible'] and take['recorded_until_fault']
    quality = export_training(tmp_path/'take_001', 'train')
    assert quality['recorded_until_fault'] and quality['episodes']


class BrokenLog(EpisodeLog):
    def event(self, kind, **values):
        if kind == 'command' and values['command_id'] > 150:
            raise RuntimeError('queue overflow')
        super().event(kind, **values)


@pytest.mark.parametrize('broken', ['open', 'write'])
def test_a_recording_failure_never_stops_the_robot(monkeypatch, tmp_path, broken):
    def open_log(*args, **kwargs):
        if broken == 'open':
            raise OSError('disk full')
        return BrokenLog(*args, **dict(kwargs, writer_process=False))
    rig = RecordedRig(monkeypatch, tmp_path, open_log)
    rig.events = [(.05, 'resume'), (1., 'record-start'), (4., 'finish')]
    result, takes = rig.run()
    assert result['completed'], result
    assert result['duration_s'] > 3.
    assert result['followed_frames'] > 250
    error = next(row['recording']['error'] for row in rig.reports if row['recording']['error'])
    assert ('disk full' if broken == 'open' else 'queue overflow') in error
    assert not any(take['eligible'] for take in takes) and len(takes) == (broken == 'write')


def test_a_take_abandoned_while_starting_is_empty(monkeypatch, tmp_path):
    rig = RecordedRig(monkeypatch, tmp_path)
    rig.recording.start()
    rig.recording.stop(1.)
    assert rig.recording.close() == []
    assert json.loads((tmp_path/'take_001/take.json').read_text())['empty']


def test_the_real_writer_process_closes_cleanly(monkeypatch, tmp_path):
    rig = RecordedRig(monkeypatch, tmp_path, EpisodeLog)
    rig.events = [(.05, 'resume'), (1., 'record-start'), (2., 'record-stop'), (3., 'finish')]
    _, (take,) = rig.run()
    assert take['eligible'], take
    assert export_training(tmp_path/'take_001', 'train')['episodes']
