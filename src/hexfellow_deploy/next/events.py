"""Append-only command/feedback evidence. Never participates in control.

Hardware timestamps are host receive/SDK-send clocks unless explicitly stated.
SDK acceptance is NOT proof of motor application. No PD-computed torque labels.
"""
import hashlib
import gzip
import json
from pathlib import Path
import queue
import threading

import numpy as np


def has_robot_contact(contacts, robot_geoms):
    """Ignore background object/support contacts in free-motion admission."""
    return any(c.dist < 0 and c.geom1 >= 0 and c.geom2 >= 0 and
               (robot_geoms[c.geom1] or robot_geoms[c.geom2]) for c in contacts)


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


class EpisodeLog:
    def __init__(self, directory, joint_names, *, backend, metadata=None, capacity=16384):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.metadata = dict(schema_version=2, backend=backend, joint_names=list(joint_names),
            units=dict(q='rad', qdot='rad/s', tau='Nm', kp='Nm/rad', kd='Nm*s/rad'),
            clock='simulation' if backend == 'simulation' else 'host_monotonic',
            application_confirmation=backend == 'simulation', **(metadata or {}))
        package = Path(__file__).resolve().parents[1]
        self.metadata['source_sha256'] = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), package/'simulation.py', package/'native.py',
                      package/'next/direct.py', package/'robotics/control/mit_command.py') if p.exists()}
        self.queue = queue.Queue(maxsize=capacity)
        self.dropped, self.written, self.error, self.closed = 0, 0, None, False
        self._last_feedback = {}
        self.counts = {}
        self.missing_torque_rows = self.flagged_rows = 0
        self._stream = gzip.open(self.directory/'events.jsonl.gz', 'xt', encoding='utf8')
        self._write_metadata()
        self.worker = threading.Thread(target=self._write, name='next-evidence-writer', daemon=True)
        self.worker.start()

    def _write_metadata(self):
        (self.directory/'metadata.json').write_text(json.dumps(plain(self.metadata), indent=2, allow_nan=False)+'\n')

    def update_metadata(self, **values):
        self.metadata.update(values)
        self._write_metadata()

    def event(self, kind, **values):
        if self.closed or self.error:
            raise RuntimeError(self.error or 'NEXT event log is closed')
        row = plain(dict(kind=kind, **values))  # freeze arrays before enqueue
        try:
            self.queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1
            raise RuntimeError('NEXT evidence queue overflow; collection must stop')

    def command(self, sequence, mit, submitted_s, q_target=None):
        self.event('command', command_id=int(sequence), t_generated=float(mit.timestamp_s),
            t_submit=float(submitted_s), q_target_available=q_target is not None,
            q_target=mit.position if q_target is None else q_target,
            q_ref=mit.position, qdot_ref=mit.velocity, tau_ff=mit.torque_ff, kp=mit.kp, kd=mit.kd)

    def applied(self, sequence, time_s, *, arm='both', confirmed=True, **details):
        self.event('applied' if confirmed else 'sdk_accepted', command_id=int(sequence), arm=arm,
                   time_s=float(time_s), **details)

    def feedback(self, *, arm, sample_time, receive_time, q, qdot, tau_motor,
                 command_id=None, raw_effort=None, device_time=None, flags=None):
        # Each arm advances independently; a stale right arm must not hide a new left sample.
        if self._last_feedback.get(arm) == sample_time:
            return
        if arm in self._last_feedback and sample_time < self._last_feedback[arm]:
            self.event('clock_reset', arm=arm, time_s=receive_time)
            raise ValueError('Feedback clock moved backwards; start a new episode')
        self._last_feedback[arm] = sample_time
        self.event('feedback', arm=arm, time_s=float(sample_time), t_receive=float(receive_time),
            t_device=device_time, q=q, qdot=qdot, tau_motor=tau_motor, raw_effort=raw_effort,
            command_id=command_id, flags=flags or {})

    def _write(self):
        try:
            while True:
                row = self.queue.get()
                if row is None:
                    break
                self._stream.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
                self.written += 1
                self.counts[row['kind']] = self.counts.get(row['kind'], 0)+1
                if row['kind'] == 'feedback':
                    self.missing_torque_rows += row.get('tau_motor') is None
                    self.flagged_rows += any(row.get('flags', {}).values())
                if self.written % 256 == 0:
                    self._stream.flush()
        except Exception as error:
            self.error = f'{type(error).__name__}: {error}'
        finally:
            self._stream.close()

    def close(self):
        if self.closed:
            return
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                continue
        self.worker.join(10.)
        self.closed = True
        self.metadata.update(closed=not self.worker.is_alive(), rows=self.written,
                             dropped_rows=self.dropped, writer_error=self.error)
        self._write_metadata()
        (self.directory/'quality.json').write_text(json.dumps(dict(
            counts=self.counts, missing_torque_rows=self.missing_torque_rows,
            flagged_rows=self.flagged_rows, dropped_rows=self.dropped,
            writer_error=self.error, closed=self.metadata['closed']), indent=2)+'\n')
        if self.worker.is_alive() or self.error:
            raise RuntimeError(self.error or 'NEXT evidence writer did not close')


def read_events(directory):
    with gzip.open(Path(directory)/'events.jsonl.gz', 'rt', encoding='utf8') as stream:
        for line in stream:
            yield json.loads(line)


def export_episode(directory, output, *, hz=100., max_age_s=.025, max_skew_s=.01, min_samples=50):
    """Causal per-arm pairing; split at gaps/faults, never fabricate application ACKs.

    Commands are selected at each feedback's time, not the later export grid.
    Exact simulator command IDs take precedence. Hardware pairs by each arm's
    SDK-send receipt and explicitly retains its timing uncertainty.
    """
    directory, output = Path(directory), Path(output)
    if not np.isfinite([hz, max_age_s, max_skew_s]).all() or hz <= 0 or min(max_age_s, max_skew_s) < 0 or min_samples < 1:
        raise ValueError('Invalid export timing or length')
    metadata = json.loads((directory/'metadata.json').read_text())
    if not metadata.get('closed') or metadata.get('dropped_rows') or metadata.get('writer_error'):
        raise ValueError('Incomplete/dropped recording cannot be exported for training')
    commands, feedback, receipts, boundaries = {}, {'left': [], 'right': []}, {'left': [], 'right': []}, []
    for row in read_events(directory):
        kind = row['kind']
        if kind == 'command':
            if row['command_id'] in commands:
                raise ValueError('Duplicate command ID')
            commands[row['command_id']] = row
        elif kind == 'feedback':
            feedback[row['arm']].append(row)
        elif kind in ('applied', 'sdk_accepted'):
            for side in receipts if row['arm'] == 'both' else [row['arm']]:
                receipts[side].append((row['time_s'], row['command_id'], kind, row.get('wire_q_ref')))
        elif kind in ('fault', 'stop', 'mode_change', 'clock_reset'):
            boundaries.append(float(row['time_s']))
    if any(not rows for rows in feedback.values()):
        raise ValueError('Both arms need feedback')
    times = {side: np.array([r['time_s'] for r in rows]) for side, rows in feedback.items()}
    if any(not np.isfinite(t).all() or np.any(np.diff(t) <= 0) for t in times.values()):
        raise ValueError('Feedback clocks must increase strictly')
    start = np.ceil(max(t[0] for t in times.values())*hz-1e-7)/hz
    end = min(t[-1] for t in times.values())
    grid = start+np.arange(max(0, int(np.floor((end-start)*hz+1e-7))+1))/hz
    if metadata.get('training_eligible') is False:
        raise ValueError('This recording was not admitted for training (pilot or incomplete run)')
    position_only = metadata.get('controller_mode') == 'native_position'
    fields = ('q', 'qdot', 'tau_motor', 'q_ref', 'q_target')
    if not position_only:
        fields += ('qdot_ref', 'tau_ff', 'kp', 'kd')
    arrays = {key: np.full((len(grid), 14), np.nan) for key in fields}
    arrays.update(time_s=grid, valid_mask=np.ones(len(grid), dtype=bool))
    for side, part in [('left', slice(0, 7)), ('right', slice(7, 14))]:
        rt = sorted(receipts[side], key=lambda row: row[0])
        stamp = np.array([r[0] for r in rt])
        by_id = {r[1]: r for r in rt}
        indices = np.searchsorted(times[side], grid+1e-10, side='right')-1
        selected_times = times[side][indices]
        arrays['feedback_time_'+side] = selected_times
        arrays['feedback_age_'+side] = grid-selected_times
        ids = np.full(len(grid), -1, dtype=np.int64)
        for field in ('command_generated_time_', 'command_submit_time_', 'command_accept_time_'):
            arrays[field+side] = np.full(len(grid), np.nan)
        arrays['q_target_available_'+side] = np.zeros(len(grid), dtype=bool)
        exact = np.zeros(len(grid), dtype=bool)
        for i, index in enumerate(indices):
            row = feedback[side][index]
            cid = row.get('command_id')
            at = np.searchsorted(stamp, row['time_s']+1e-10, side='right')-1
            receipt = rt[at] if at >= 0 else None
            if cid is not None:
                receipt = by_id.get(cid)
                if receipt is not None and receipt[0] > row['time_s']+1e-10:
                    receipt = None
            else:
                cid = receipt[1] if receipt is not None else None
            cmd = commands.get(cid)
            if cmd is None or receipt is None or receipt[1] != cid:
                arrays['valid_mask'][i] = False
                continue
            ids[i], exact[i] = cid, receipt[2] == 'applied'
            arrays['command_generated_time_'+side][i] = cmd['t_generated']
            arrays['command_submit_time_'+side][i] = cmd['t_submit']
            arrays['command_accept_time_'+side][i] = receipt[0]
            arrays['q_target_available_'+side][i] = cmd.get('q_target_available', False)
            for key in ('q', 'qdot', 'tau_motor'):
                value = row[key]
                arrays[key][i, part] = np.nan if value is None else value
            for key in fields[3:]:
                arrays[key][i, part] = cmd[key][part]
            if position_only:
                # POSITION SDK can slew-limit the requested reference before
                # serialization. Pair feedback to the actual transmitted target.
                if receipt[3] is None:
                    arrays['valid_mask'][i] = False
                else:
                    arrays['q_ref'][i, part] = receipt[3]
            if any(row.get('flags', {}).get(k) for k in ('fault', 'contact', 'saturated', 'invalid', 'position_limit', 'velocity_limit')):
                arrays['valid_mask'][i] = False
        arrays['command_id_'+side], arrays['application_confirmed_'+side] = ids, exact
        arrays['valid_mask'] &= (indices >= 0) & (grid-selected_times <= max_age_s+1e-10)
    arrays['valid_mask'] &= abs(arrays['feedback_time_left']-arrays['feedback_time_right']) <= max_skew_s+1e-10
    arrays['valid_mask'] &= np.isfinite(np.concatenate([arrays[k] for k in fields], axis=1)).all(axis=1)
    # Mode changes/stops/faults prevent histories spanning the event. Stop/fault
    # feedback after the event is not resumed implicitly within this episode.
    if boundaries:
        arrays['valid_mask'] &= grid < min(boundaries)
    arrays['q_cmd'] = arrays['q_ref'].copy()
    output.mkdir(parents=True, exist_ok=False)
    edges = np.flatnonzero(np.diff(np.r_[False, arrays['valid_mask'], False])).reshape(-1, 2)
    episodes = []
    for begin, finish in edges:
        if finish-begin < min_samples:
            continue
        path = output/f'episode_{len(episodes):04d}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, joint_names=np.array(metadata['joint_names']),
                                **{k: v[begin:finish] for k, v in arrays.items()})
        episodes.append(dict(path=path.name, samples=int(finish-begin)))
    quality = dict(schema_version=2, hz=hz, max_age_s=max_age_s, max_skew_s=max_skew_s,
        rows=len(grid), invalid_rows=int((~arrays['valid_mask']).sum()), episodes=episodes,
        alignment='per-arm causal zero-order hold; hardware SDK receipt is not motor application',
        source=str(directory.resolve()), metadata=metadata)
    (output/'quality.json').write_text(json.dumps(quality, indent=2)+'\n')
    return quality
