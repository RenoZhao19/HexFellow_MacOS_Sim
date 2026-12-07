"""Record complete arm snapshots at SDK ingress, independently of command ticks.

This records host arrival time and preserves device clocks as evidence. It does
not infer sensor acquisition time, motor application time, or per-joint delays.
"""
from functools import partial
import threading

from .events import _stamp_ns


class ArmFeedbackCapture:
    """A small callback adapter; EpisodeLog owns the asynchronous disk writer."""

    def __init__(self, log, mapping, taps):
        self.log, self.mapping = log, mapping
        self.taps = dict(taps)
        self.lock = threading.Lock()
        self.active_from = None
        self.closed = False
        self.error = None
        self.counts = {side: 0 for side in taps}
        self.last = {}
        self.callbacks = {side: partial(self._receive, side) for side in taps}
        if any(getattr(tap, 'on_feedback', None) is not None for tap in taps.values()):
            raise ValueError('An arm feedback recorder is already attached')
        for side, tap in self.taps.items():
            tap.on_feedback = self.callbacks[side]

    def start(self, time_s):
        with self.lock:
            if self.closed:
                raise RuntimeError('Feedback capture is closed')
            self.active_from = float(time_s)

    def _receive(self, side, row):
        # Closing takes this lock before closing the event stream. A callback
        # already fetched by a tap therefore cannot enqueue after close returns.
        with self.lock:
            if self.closed or self.active_from is None or row['received'] < self.active_from:
                return
            if self.error:
                raise RuntimeError(self.error)
            try:
                received = float(row['received'])
                sequence = row['sequence']
                device_ns = _stamp_ns(row.get('raw_timestamp'), 'seconds', 'nanoseconds')
                previous = self.last.get(side)
                if previous is not None:
                    if sequence <= previous[0] or received <= previous[1]:
                        raise ValueError(f'{side}: feedback identity or receive time did not advance')
                    if device_ns >= 0 and previous[2] >= 0 and device_ns <= previous[2]:
                        raise ValueError(f'{side}: raw device clock did not advance; start a new episode')
                q, qdot = self.mapping.arm_state(side, row['pos'], row['vel'])
                effort = row.get('effort_sdk_nm')
                tau = None if effort is None else self.mapping.arm_effort(side, effort)
                self.log.feedback(arm=side, sample_time=received, receive_time=received,
                    q=q, qdot=qdot, tau_motor=tau, raw_effort=effort,
                    device_time=row.get('raw_timestamp'),
                    sdk_time=row.get('status_sdk_timestamp', row.get('timestamp')),
                    frame_sequence=sequence,
                    flags=dict(missing_torque=effort is None,
                        motor_fault=any(s != 'normal' for s in (row.get('motor_states') or []))))
                self.last[side] = (sequence, received, device_ns)
                self.counts[side] += 1
            except Exception as error:
                self.error = f'NEXT feedback capture: {error}'
                try:
                    self.log.event('fault', time_s=row['received'], reason=self.error, arm=side)
                except Exception:
                    pass  # Preserve the original failure, including queue overflow.
                raise

    def check(self):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)

    def close(self):
        with self.lock:
            self.closed = True
            for side, tap in self.taps.items():
                if getattr(tap, 'on_feedback', None) is self.callbacks[side]:
                    tap.on_feedback = None
            return dict(feedback_capture='accepted_sdk_frames',
                        feedback_capture_counts=dict(self.counts), feedback_capture_error=self.error)
