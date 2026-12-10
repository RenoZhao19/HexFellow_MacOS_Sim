"""NEXT recording during a streaming POSITION session, started and stopped on its own.

Each take is one EpisodeLog in its own directory: the targets sent to the arms, their
SDK send receipts and every telemetry frame. A recording problem ends the take and
never the session, and a session fault never spoils a take that was already saved.
"""
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from hexfellow_deploy.next.events import EpisodeLog, plain
from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.scheduling import runtime_state

from .next_position import FeedbackRecorder

OPEN_TIMEOUT_S = 20.


class Take:
    def __init__(self, directory, mapping, metadata, open_log):
        self.directory, self.mapping, self.metadata, self.open_log = directory, mapping, metadata, open_log
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.log = self.recorder = self.error = None
        self.recording = False
        self.first_sequence = self.started_at = self.start_s = self.end_s = None
        self.failure, self.completed, self.until_fault = None, False, False
        self.commands = 0
        self.frames, self.received = dict(left=0, right=0), {}

    def prepare(self):
        """Start the writer process. Too slow for a control tick."""
        try:
            self.log = self.open_log(self.directory/'next_raw', JOINTS[1:], backend='hardware', writer_process=True,
                                     metadata=dict(self.metadata, python_scheduling=runtime_state()))
            self.recorder = FeedbackRecorder(self.mapping, self.log)
        except Exception as error:
            self.error = f'{type(error).__name__}: {error}'
        finally:
            self.ready.set()

    def begin(self, sequence, now):
        self.first_sequence, self.start_s = sequence, now
        self.started_at = datetime.now().isoformat(timespec='seconds')
        self.recorder.start()
        self.recording = True

    def write(self, kind, **values):
        with self.lock:
            # Checked under the lock, so nothing reaches the log once it is being closed.
            if not self.recording:
                return
            try:
                self.log.event(kind, **values)
            except Exception as error:
                self.error = self.error or f'{type(error).__name__}: {error}'

    def problem(self):
        return self.error or (self.recorder and self.recorder.error)

    def end(self, now, *, fault=None, host_timing=False, stop_errors=()):
        """Close the take at ``now``; a ``fault`` is a session that braked during it."""
        if not self.recording:
            return
        failed = bool(fault or stop_errors)
        self.write('fault' if failed else 'stop', time_s=now, reason=fault, host_timing=host_timing,
                   stop_errors=list(stop_errors))
        with self.lock:
            self.recording = False
        self.recorder.stop()
        self.end_s = now
        self.failure = fault or '; '.join(stop_errors) or None
        self.completed = not failed
        # As in the replay: frames before a fault are usable only if the host merely ran late.
        self.until_fault = bool(fault and host_timing and not stop_errors)

    def save(self):
        """Write what was accepted, then the summary. Returns the summary."""
        self.ready.wait(OPEN_TIMEOUT_S)
        error = self.problem()
        if self.log is not None:
            error = self.recorder.close() or error
            self.log.update_metadata(training_eligible=not error and (self.completed or self.until_fault),
                                     recorded_until_fault=not error and self.until_fault,
                                     failure=error or self.failure)
            try:
                self.log.close()
            except Exception as problem:
                error = error or str(problem)
        eligible = not error and (self.completed or self.until_fault)
        row = dict(name=self.directory.name, started_at=self.started_at, eligible=eligible,
                   empty=self.start_s is None, reason=error or self.failure, recorded_until_fault=self.until_fault,
                   duration_s=None if self.start_s is None else self.end_s-self.start_s,
                   commands=self.commands, feedback_frames=dict(self.frames))
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory/'take.json').write_text(json.dumps(plain(row), indent=2)+'\n')
        except OSError as problem:
            row.update(eligible=False, reason=row['reason'] or str(problem))
        return row


class TakeRecorder:
    """Takes of one session. ``start``, ``stop`` and ``tick`` belong to the control loop."""

    def __init__(self, directory, mapping, *, metadata=None, open_log=EpisodeLog):
        self.directory, self.mapping, self.open_log = Path(directory), mapping, open_log
        self.metadata = dict(
            controller_mode='native_position', training_eligible=False, commissioning_pilot=False, qp_enabled=False,
            collection='leader_teleop', mapping_sha256=mapping.sha256,
            torque_source='SDK feedback effort, mapped to model joint axes',
            reference_source='post-validation POSITION wire target decoded from encoder counts',
            feedback_time_basis='device monotonic stamp with the SDK fixed offset; host monotonic receive retained',
            feedback_sampling='device_frames', **(metadata or {}))
        self.phase, self.take, self.count = 'idle', None, 0
        self.saved, self.error = [], None
        self.worker = None

    # Operator requests; a request that does not apply is ignored.
    def start(self):
        if self.phase != 'idle':
            return
        self.count += 1
        self.error = None
        self.take = Take(self.directory/f'take_{self.count:03d}', self.mapping, self.metadata, self.open_log)
        self.phase = 'starting'
        threading.Thread(target=self.take.prepare, name='next-take-open', daemon=True).start()

    def stop(self, now, **fault):
        if self.phase not in ('starting', 'recording'):
            return
        take = self.take
        take.end(now, **fault)
        self.phase = 'saving'
        self.worker = threading.Thread(target=self._save, args=(take,), name='next-take-save', daemon=True)
        self.worker.start()

    def _save(self, take):
        row = take.save()
        if not row['empty'] or row['reason']:
            self.error = row['reason']
        if not row['empty']:
            self.saved.append(row)
        self.phase = 'idle'

    def tick(self, sequence, now):
        """Before the frame ``sequence`` is submitted: begin a prepared take, end a broken one."""
        if self.phase == 'starting' and self.take.ready.is_set():
            if self.take.error:
                self.stop(now)
            else:
                self.take.begin(sequence, now)
                self.phase = 'recording'
        elif self.phase == 'recording' and self.take.problem():
            self.stop(now)

    # Evidence. Called from the control loop and the SDK threads; never raises.
    def command(self, sequence, *, generated, submit_by_arm, due, reference, leader, leashed, state):
        if self.phase != 'recording':
            return
        self.take.commands += 1
        self.take.write('command', command_id=sequence, t_generated=generated, t_submit=min(submit_by_arm.values()),
                        t_submit_by_arm=submit_by_arm, t_scheduled=due, q_target_available=True,
                        q_target=reference, q_ref=reference, leader_q=leader, leashed=leashed, state=state)

    def applied(self, sequence, time_s, *, arm, confirmed, **details):
        take = self.take
        if self.phase == 'recording' and sequence >= take.first_sequence:
            take.write('sdk_accepted', command_id=int(sequence), arm=arm, time_s=float(time_s), **details)

    def push(self, side, row):
        take = self.take
        if self.phase != 'recording' or row is None:
            return
        take.recorder.push(side, row)
        if take.received.get(side) != row['received']:
            take.received[side] = row['received']
            take.frames[side] += 1

    def status(self, now):
        active = self.phase == 'recording'
        return dict(phase=self.phase, take=f'take_{self.count:03d}' if self.count else None, error=self.error,
                    seconds=now-self.take.start_s if active else None, saved=len(self.saved),
                    commands=self.take.commands if active else 0, frames=dict(self.take.frames) if active else {})

    def close(self, now=None, **fault):
        """End an open take and wait until everything is written."""
        self.stop(time.monotonic() if now is None else now, **fault)
        if self.worker is not None:
            self.worker.join(2*OPEN_TIMEOUT_S)
        return list(self.saved)
