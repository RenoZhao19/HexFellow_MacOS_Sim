"""Operator checks run by the control panel in a process of their own.

``probe`` identifies the configured endpoints without sending a control message.
``release`` lets one arm go limp for the mechanical zero check, through the gated
zero-torque session of manual_release: no calibration, no gripper command, no
rearm. ``calibrate`` is the only command here that lets the controller calibrate, see
arm_calibration. ``clear-stop`` clears one arm's communication timeout without taking
control of it, see arm_clear_stop. Each event is one JSON line on stdout. The panel renews these
sessions with ``alive`` lines on stdin; a ``stop`` line, silence or a closed pipe ends
them, braking an arm that was taken.
"""

import argparse
import asyncio
import json
import signal
import sys
import threading
import time

import numpy as np

from .x7 import HardwareSafetyError

ALIVE_TIMEOUT_S = 1.
# The release session reads its clock just before this one and rejects a heartbeat
# from the future, or one older than 0.25 s.
HEARTBEAT_LAG_S = .1
SAMPLE_PERIOD_S = .1


class Events:
    """JSON lines that never raise: a lost reader must not interrupt braking."""

    def __init__(self, stream, lost):
        self.stream, self.lost = stream, lost
        self.lock = threading.Lock()

    def __call__(self, event, **details):
        try:
            text = json.dumps(dict(event=event, **details), default=lambda value: np.asarray(value).tolist())
            with self.lock:
                self.stream.write(text+'\n')
                self.stream.flush()
        except (OSError, TypeError, ValueError):
            self.lost.set()


class Operator:
    """Whether the panel still wants the arm released."""

    def __init__(self, stream, clock=time.monotonic):
        self.clock = clock
        self.stopped = threading.Event()
        self.alive_at = clock()
        self.stream = stream

    def listen(self):
        try:
            for line in self.stream:
                if line.strip() == 'alive':
                    self.alive_at = self.clock()
                elif line.strip() == 'stop':
                    break
        except (OSError, ValueError):
            pass
        self.stopped.set()

    def heartbeat(self):
        """Current while the panel is talking; otherwise the last time it did."""
        now, last = self.clock(), self.alive_at
        return now-HEARTBEAT_LAG_S if now-last <= ALIVE_TIMEOUT_S else min(last, now-ALIVE_TIMEOUT_S)


def _first_frame(tap, stopped=lambda: False, timeout_s=5.):
    deadline = time.monotonic()+timeout_s
    while tap.value is None:
        if stopped() or time.monotonic() > deadline:
            raise HardwareSafetyError('no arm feedback')
        time.sleep(.01)
    return tap.read()


def probe_arm(side, url, timeout_s=5.):
    """Identity and current state of one arm. The gate stays read-only throughout."""
    from .direct_quest import DirectDownlinkGate, gated_api_type
    from .hexfellow_endpoint import TelemetryTap, passive_api_close
    from .sdk_transport import immediate_api_type
    from .x7_sdk_smoke import _device_identity, _load_vendor_sdk, _wait_for_x7

    sdk, _, robot_type = _load_vendor_sdk()
    base = gated_api_type(immediate_api_type(sdk), DirectDownlinkGate(side))

    class ReadOnlyApi(base):
        async def _device_periodic_runner(self, device_id):
            return  # Periodic tasks only send commands.

    api = ReadOnlyApi(ws_url=url, control_hz=250, enable_kcp=False, local_port=0)
    try:
        device = _wait_for_x7(api, robot_type, timeout_s, clock=time.monotonic, sleep=time.sleep)
        _device_identity(device)
        row = _first_frame(TelemetryTap(side, device))
        return dict(position_rad=row['pos'], calibrated=row['calibrated'], parking_stop=row['parking_stop'],
                    session_holder=row['session_holder'], motor_states=row['motor_states'])
    finally:
        passive_api_close(api)


def probe_lift(url, timeout_s=5.):
    from .hexfellow_control_console import EndpointSpec, ThetaConsoleDevice, _load_vendor_sdk, _wait_for_device
    from .hexfellow_endpoint import passive_api_close
    from .readonly_sdk import readonly_api_type

    sdk, command_type, types = _load_vendor_sdk()
    spec = EndpointSpec('theta', 'Theta', url, 'RtTheta2', 50)
    api = readonly_api_type(sdk)(ws_url=url, control_hz=spec.control_hz, enable_kcp=False, local_port=0)
    try:
        device = _wait_for_device(api, types[spec.expected_robot_type], timeout_s, endpoint_name='theta')
        row = ThetaConsoleDevice(spec, device, command_type, 5.).probe()
        return {key: row[key] for key in ('position_m', 'position_range_m', 'calibrated', 'parking_stop', 'state')}
    finally:
        passive_api_close(api)


def probe(urls, emit):
    for name, url in urls.items():
        try:
            details = probe_lift(url) if name == 'lift' else probe_arm(name, url)
        except Exception as error:
            emit('endpoint', name=name, ok=False, error=f'{type(error).__name__}: {error}')
        else:
            emit('endpoint', name=name, ok=True, **details)


def identify(urls, emit):
    """What each controller is. They all listen on the same ports, so ask the devices."""
    for url in urls:
        role = None
        for name, attempt in (('arms', lambda: probe_arm('right', url, 2.)), ('lift', lambda: probe_lift(url, 2.))):
            try:
                attempt()
            except Exception:
                continue
            role = name
            break
        emit('controller', url=url, role=role)


def release(side, url, operator, emit):
    """Zero torque on one arm until the operator stops; returns after a confirmed brake."""
    from .manual_release import ZeroTorqueGate, release_session
    return hold(side, url, operator, emit, ZeroTorqueGate, release_session)


def calibrate(side, url, operator, emit):
    """Let one uncalibrated arm calibrate; returns after a confirmed brake."""
    from .arm_calibration import CalibrationGate, calibration_session
    return hold(side, url, operator, emit, CalibrationGate, calibration_session)


def hold(side, url, operator, emit, gate_type, session):
    from .hexfellow_endpoint import TelemetryTap, passive_api_close
    from .manual_release import release_api_type
    from .x7_sdk_smoke import _load_vendor_sdk, _wait_for_x7

    gate = gate_type(operator.heartbeat, operator.stopped.is_set)
    last_sample = 0.

    def record(event, **details):
        nonlocal last_sample
        if event == 'sample':
            now = time.monotonic()
            if now-last_sample < SAMPLE_PERIOD_S:
                return
            last_sample = now
            emit('sample', position_rad=details['sdk_positions'])
            return
        details.pop('feedback_snapshot', None)
        emit(event, **details)

    api = error = None
    try:
        sdk, command_type, robot_type = _load_vendor_sdk()
        # Ordered WebSocket delivery: no KCP retransmission of superseded zero commands.
        api = release_api_type(sdk, gate)(ws_url=url, control_hz=250, enable_kcp=False, local_port=0)
        device = _wait_for_x7(api, robot_type, 5., clock=time.monotonic, sleep=time.sleep)
        tap = TelemetryTap(side, device)
        _first_frame(tap, operator.stopped.is_set)
        error = session(device, tap, gate, command_type, operator.stopped.is_set, operator.heartbeat, record)
    except Exception as failure:
        error = str(failure)
        record('fault', error=error)
    finally:
        gate.stop()
        if api is not None:
            try:
                passive_api_close(api)
            except Exception as failure:
                record('fault', error=f'close: {failure}')
    emit('done', error=error, acquired=gate.counts['initialize'] > 0)
    return error


def clear_stop(side, url, operator, emit):
    """Clear one arm's communication timeout. The arm is never acquired."""
    from .arm_clear_stop import SEND_TIMEOUT_S, ClearStopGate, clear_session, clear_stop_api_type
    from .hexfellow_endpoint import TelemetryTap, passive_api_close
    from .x7_sdk_smoke import _load_vendor_sdk, _wait_for_x7

    gate = ClearStopGate()
    api = error = None
    try:
        sdk, _, robot_type = _load_vendor_sdk()
        api = clear_stop_api_type(sdk, gate)(ws_url=url, control_hz=250, enable_kcp=False, local_port=0)
        device = _wait_for_x7(api, robot_type, 5., clock=time.monotonic, sleep=time.sleep)
        tap = TelemetryTap(side, device)
        _first_frame(tap, operator.stopped.is_set)

        def send():
            # The SDK's own clear waits for its periodic task, which does not run here.
            asyncio.run_coroutine_threadsafe(
                api._send_down_message(device._construct_clear_parking_stop_message()),
                api._HexDeviceApi__loop).result(SEND_TIMEOUT_S)
        error = clear_session(device, tap, gate, send, operator.stopped.is_set, operator.heartbeat, emit)
    except Exception as failure:
        error = str(failure) or type(failure).__name__
        emit('fault', error=error)
    finally:
        gate.close()
        if api is not None:
            try:
                passive_api_close(api)
            except Exception as failure:
                emit('fault', error=f'close: {failure}')
    emit('done', error=error, sent=gate.sent)
    return error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('probe')
    for name in ('left', 'right', 'lift'):
        check.add_argument(f'--{name}')
    kinds = commands.add_parser('identify')
    kinds.add_argument('urls', nargs='+')
    for name in ('release', 'calibrate', 'clear-stop'):
        live = commands.add_parser(name)
        live.add_argument('--side', choices=('left', 'right'), required=True)
        live.add_argument('--url', required=True)
        live.add_argument('--confirm-supported', action='store_true',
                          help='The arm is held by a person and the E-stop is within reach')
    args = parser.parse_args(argv)
    if args.command == 'probe':
        urls = {name: getattr(args, name) for name in ('right', 'left', 'lift') if getattr(args, name)}
        probe(urls, Events(sys.stdout, threading.Event()))
        return 0
    if args.command == 'identify':
        identify(args.urls, Events(sys.stdout, threading.Event()))
        return 0
    if not args.confirm_supported:
        parser.error(f'{args.command} requires --confirm-supported')
    # Only the panel's pipe ends a session; every way out goes through the brake.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    operator = Operator(sys.stdin)
    for name in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(name, lambda *_: operator.stopped.set())
    threading.Thread(target=operator.listen, name='panel-commands', daemon=True).start()
    run = {'release': release, 'calibrate': calibrate, 'clear-stop': clear_stop}[args.command]
    return 1 if run(args.side, args.url, operator, Events(sys.stdout, operator.stopped)) else 0


if __name__ == '__main__':
    sys.exit(main())
