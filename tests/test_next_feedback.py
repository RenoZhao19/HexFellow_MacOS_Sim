"""Fresh SDK frames remain coherent and cannot race a recording's shutdown."""
import threading
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hexfellow_deploy.next.events import EpisodeLog, read_events
from hexfellow_deploy.next.feedback import ArmFeedbackCapture
from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.robotics.hardware.hexfellow_endpoint import TelemetryTap, install_ingress_clock


class Mapping:
    """Nontrivial axes make accidental raw/model mixing visible."""
    def arm_state(self, side, q, qdot):
        sign = 1 if side == 'left' else -1
        return sign*np.asarray(q)[::-1]+.1, sign*np.asarray(qdot)[::-1]

    def arm_effort(self, side, torque):
        return (1 if side == 'left' else -1)*np.asarray(torque)[::-1]


def frame(seq, received, *, device_ns=None, torque=True):
    base = np.arange(7.)+seq
    return dict(sequence=seq, received=received, pos=base, vel=base+10,
                effort_sdk_nm=base+20 if torque else None,
                raw_timestamp=None if device_ns is None else dict(seconds=3, nanoseconds=device_ns),
                timestamp=dict(s=20, ns=seq), status_sdk_timestamp=dict(s=20, ns=seq),
                motor_states=['normal']*7, initialized=True, calibrated=True,
                parking_stop=None, mine=1, session_holder=1)


def setup_capture(tmp_path):
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    taps = {side: SimpleNamespace(on_feedback=None) for side in ('left', 'right')}
    capture = ArmFeedbackCapture(log, Mapping(), taps)
    return log, taps, capture


def test_capture_keeps_every_arriving_frame_and_each_arm_packet_together(tmp_path):
    log, taps, capture = setup_capture(tmp_path)
    # Readiness feedback before the recording boundary is not a training sample.
    taps['left'].on_feedback(frame(1, 10.))
    capture.start(10.001)
    expected = []
    for seq, side, stamp in [(2, 'left', 10.004), (1, 'right', 10.005),
                              (3, 'left', 10.008), (2, 'right', 10.009),
                              (4, 'left', 10.012)]:
        row = frame(seq, stamp, device_ns=seq*4_000_000)
        expected.append((seq, side, stamp))
        taps[side].on_feedback(row)
        # Reusing SDK arrays after publication must not rewrite earlier rows.
        row['pos'][:] = -999
        row['vel'][:] = -999
        row['effort_sdk_nm'][:] = -999
    capture.check()
    capture.close()
    log.close()
    rows = [r for r in read_events(log.directory) if r['kind'] == 'feedback']
    assert [(r['frame_sequence'], r['arm'], r['time_s']) for r in rows] == expected
    for row in rows:
        seq, side = row['frame_sequence'], row['arm']
        sign = 1 if side == 'left' else -1
        np.testing.assert_allclose(row['q'], sign*(np.arange(7.)+seq)[::-1]+.1)
        np.testing.assert_array_equal(row['qdot'], sign*(np.arange(7.)+seq+10)[::-1])
        np.testing.assert_array_equal(row['tau_motor'], sign*(np.arange(7.)+seq+20)[::-1])
        assert row['t_device'] == dict(seconds=3, nanoseconds=seq*4_000_000)
        assert row['t_sdk'] == dict(s=20, ns=seq)
        assert row['command_id'] is None


def test_missing_effort_and_device_clock_are_preserved_as_unknown(tmp_path):
    log, taps, capture = setup_capture(tmp_path)
    capture.start(1.)
    taps['left'].on_feedback(frame(1, 1.004, torque=False))
    capture.close()
    log.close()
    row = next(r for r in read_events(log.directory) if r['kind'] == 'feedback')
    assert row['tau_motor'] is row['raw_effort'] is row['t_device'] is None


def test_device_clock_regression_latches_failure_even_when_host_time_advances(tmp_path):
    log, taps, capture = setup_capture(tmp_path)
    capture.start(1.)
    taps['left'].on_feedback(frame(1, 1.004, device_ns=20_000_000))
    with pytest.raises((ValueError, RuntimeError)):
        taps['left'].on_feedback(frame(2, 1.008, device_ns=10_000_000))
    with pytest.raises((ValueError, RuntimeError)):
        capture.check()
    capture.close()
    log.close()
    rows = list(read_events(log.directory))
    assert sum(r['kind'] == 'feedback' for r in rows) == 1
    assert any(r['kind'] in ('fault', 'clock_reset') for r in rows)


def test_writer_enqueue_failure_is_not_silently_lost(tmp_path, monkeypatch):
    log, taps, capture = setup_capture(tmp_path)
    capture.start(1.)
    def overflow(**_):
        raise RuntimeError('NEXT evidence queue overflow; collection must stop')
    monkeypatch.setattr(log, 'feedback', overflow)
    with pytest.raises(RuntimeError, match='overflow'):
        taps['left'].on_feedback(frame(1, 1.004))
    with pytest.raises(RuntimeError, match='overflow'):
        capture.check()
    capture.close()
    log.close()


def test_close_waits_for_inflight_callback_and_fences_late_frames(tmp_path, monkeypatch):
    log, taps, capture = setup_capture(tmp_path)
    capture.start(1.)
    callback = taps['left'].on_feedback
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    original = log.feedback
    errors = []
    def blocked(**values):
        entered.set()
        assert release.wait(2.)
        original(**values)
    monkeypatch.setattr(log, 'feedback', blocked)
    def produce():
        try:
            callback(frame(1, 1.004))
        except Exception as error:
            errors.append(error)
    producer = threading.Thread(target=produce)
    def close():
        capture.close()
        closed.set()
    closer = threading.Thread(target=close)
    producer.start()
    assert entered.wait(2.)
    closer.start()
    assert not closed.wait(.02)
    release.set()
    producer.join(2.)
    closer.join(2.)
    assert closed.is_set() and not errors
    log.close()
    # A tap may already have fetched the callback before it was detached.
    callback(frame(2, 1.008))
    capture.close()
    assert len([r for r in read_events(log.directory) if r['kind'] == 'feedback']) == 1
    assert taps['left'].on_feedback is taps['right'].on_feedback is None


class FakeArm:
    _api_control_initialized = True
    _calibrated = True

    def _update(self, message, timestamp):
        self.status = message
        return True

    def get_simple_motor_status(self, pop=False):
        assert pop is False
        return self.status

    def get_parking_stop_detail(self):
        return None

    def get_motor_states(self):
        return ['normal']*7

    def get_session_holder(self):
        return 1

    def get_my_session_id(self):
        return 1

    def get_joint_names(self):
        return [f'j{i}' for i in range(7)]

    def get_joint_limits(self):
        return [[-3., 3.]]*7

    def get_arm_series(self):
        return 'fake'


def test_tap_notifies_only_fresh_frames_and_rejects_changed_duplicate_effort():
    arm = FakeArm()
    tap = TelemetryTap('left', arm, clock=lambda: 20.)
    received = []
    tap.on_feedback = received.append
    message = dict(pos=np.zeros(7), vel=np.zeros(7), eff=np.ones(7), ts=dict(s=20, ns=1))
    stamp = SimpleNamespace(to_dict=lambda: dict(s=20, ns=1))
    arm._update(message, stamp)
    for _ in range(5):
        tap.read()
    arm._update(message, stamp)
    assert len(received) == 1
    assert tap.duplicates == 1
    message['eff'][:] = 2.
    arm._update(message, stamp)
    assert len(received) == 1
    with pytest.raises(RuntimeError, match='changed raw feedback'):
        tap.read()


def test_tap_rejects_accepted_message_when_sdk_motor_cache_did_not_advance():
    # Pinned SDK may accept an arm message while rejecting its motor array's
    # count. The getter then still contains the previous message's motor data.
    arm = FakeArm()
    tap = TelemetryTap('left', arm, clock=lambda: 20.)
    received = []
    tap.on_feedback = received.append
    cached = dict(pos=np.zeros(7), vel=np.zeros(7), eff=np.ones(7), ts=dict(s=20, ns=1))
    arm._update(cached, SimpleNamespace(to_dict=lambda: dict(s=20, ns=1)))
    assert len(received) == 1
    arm._update(cached, SimpleNamespace(to_dict=lambda: dict(s=20, ns=2)))
    assert len(received) == 1
    with pytest.raises(RuntimeError):
        tap.read()


def test_sdk_ingress_to_tap_to_log_preserves_device_clock_before_sdk_adjustment(tmp_path):
    pb = pytest.importorskip('hex_device.generated.public_api_up_pb2')
    message = pb.APIUp()
    message.time_stamp.monotonic_time_stamp.seconds = 3
    message.time_stamp.monotonic_time_stamp.nanoseconds = 400
    arm = FakeArm()
    status = dict(pos=np.arange(7.), vel=np.arange(7.)+10, eff=np.arange(7.)+20,
                  ts=dict(s=20, ns=400))
    api = SimpleNamespace(_process_api_up=lambda _: arm._update(
        status, SimpleNamespace(to_dict=lambda: dict(s=20, ns=400))))
    ingress = install_ingress_clock(api)
    tap = TelemetryTap('left', arm, ingress=ingress, clock=lambda: 25.)
    log = EpisodeLog(tmp_path/'raw', JOINTS[1:], backend='hardware')
    capture = ArmFeedbackCapture(log, Mapping(), {'left': tap})
    capture.start(24.)
    api._process_api_up(message)
    capture.check()
    capture.close()
    log.close()
    row = next(r for r in read_events(log.directory) if r['kind'] == 'feedback')
    assert row['t_device'] == dict(seconds=3, nanoseconds=400)
    assert row['t_sdk'] == dict(s=20, ns=400)
    assert row['t_receive'] == row['time_s'] == 25.
    np.testing.assert_array_equal(row['tau_motor'], (np.arange(7.)+20)[::-1])


@pytest.mark.parametrize('close_mode', ['ok', 'stop_failure', 'close_exception', 'capture_failure'])
def test_native_driver_records_frames_without_snapshot_polling_and_fences_close(tmp_path, monkeypatch,
                                                                             close_mode):
    from hexfellow_deploy import native

    now = [100.]
    monkeypatch.setattr(native.time, 'monotonic', lambda: now[0])
    taps = {side: SimpleNamespace(on_feedback=None) for side in ('left', 'right')}
    late_callbacks = {}
    def stop_endpoint():
        assert all(tap.on_feedback is None for tap in taps.values())
        # An SDK thread could have fetched its callback immediately before close.
        for callback in late_callbacks.values():
            callback(frame(99, 100.03))
        if close_mode == 'close_exception':
            raise RuntimeError('transport close failed')
        return ['release not confirmed'] if close_mode == 'stop_failure' else []
    endpoint = SimpleNamespace(taps=taps, close=stop_endpoint)
    monkeypatch.setattr(native, 'StreamEndpoint', lambda *args, **kwargs: endpoint)
    mapping = Mapping()
    mapping.data = {}
    driver = native.NativeDriver(mapping, SimpleNamespace(sha256='test-profile'), {'robot': {}},
                                 timeout_s=.05, record_directory=tmp_path/'raw')
    late_callbacks.update({side: tap.on_feedback for side, tap in taps.items()})
    for seq in (1, 2):
        for side, tap in taps.items():
            tap.on_feedback(frame(seq, 100.+.004*seq, device_ns=seq*4_000_000))
    if close_mode == 'capture_failure':
        with pytest.raises(ValueError, match='raw device clock'):
            taps['left'].on_feedback(frame(3, 100.012, device_ns=0))
    now[0] = 100.02
    if close_mode in ('stop_failure', 'close_exception'):
        with pytest.raises(RuntimeError, match='Native close'):
            driver.close()
    else:
        driver.close()
    metadata = json.loads((tmp_path/'raw/metadata.json').read_text())
    rows = list(read_events(tmp_path/'raw'))
    assert metadata['closed']
    assert metadata['feedback_capture_counts'] == dict(left=2, right=2)
    assert sum(r['kind'] == 'feedback' for r in rows) == 4
    assert rows[-1]['kind'] == ('stop' if close_mode == 'ok' else 'fault')
    if close_mode != 'ok':
        assert metadata['training_eligible'] is False
