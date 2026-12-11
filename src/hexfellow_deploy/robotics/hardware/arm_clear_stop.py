"""Operator-requested clearing of one arm's API communication timeout.

The vendor SDK clears this stop by itself and takes control again. Every other session
here blocks both. This one sends a single ``clear_parking_stop``, which needs no control
of the arm, and nothing else that acts on it: no initialize, motor target or calibrate.
Any other stop, the E-stop included, is left alone.
"""

import threading
import time

import numpy as np

from .arm_calibration import MAX_CHANGE_RAD, MAX_SPEED_RAD_S
from .manual_release import check_start, checked_row
from .x7 import HardwareSafetyError

API_COMMUNICATION_TIMEOUT = 5  # ParkingStopCategory.PscAPICommunicationTimeout
PREFLIGHT_TIMEOUT_S = 5.
SEND_TIMEOUT_S = 1.
CLEAR_TIMEOUT_S = 3.
SETTLE_S = .5


class ClearStopGate:
    """Passes one ``clear_parking_stop``, checked again as it is sent, and no other arm command."""

    def __init__(self):
        self.lock = threading.Lock()
        self.permit = None
        self.sent = False

    def open(self, permit):
        with self.lock:
            self.permit = permit

    def close(self):
        with self.lock:
            self.permit = None

    def filter(self, message):
        with self.lock:
            kind = message.WhichOneof("down")
            if kind in {"set_report_frequency", "placeholder_message"}:
                return message
            if kind != "arm_command" or message.arm_command.WhichOneof("command") != "arm_shared_command":
                return None
            shared = message.arm_command.arm_shared_command
            if shared.WhichOneof("command") != "clear_parking_stop" or not shared.clear_parking_stop:
                return None
            permit, self.permit = self.permit, None
            if permit is None:
                return None
            permit()  # Raises unless the arm may still be cleared.
            self.sent = True
            return message


def clear_stop_api_type(base, gate):
    class ClearStopApi(base):
        async def _send_down_message(self, data):
            allowed = gate.filter(data)
            if allowed is not None:
                return await super()._send_down_message(allowed)

        async def _device_periodic_runner(self, device_id):
            return  # Would clear, initialize and calibrate by itself.
    return ClearStopApi


def check_clearable(device, row):
    """The arm is free, healthy and at rest, stopped by nothing but a communication timeout.

    It may read past a joint limit: an arm that timed out there has to be cleared before it can be
    released and carried back, and the clear command sends no target and takes no control.
    """
    stop = row["parking_stop"]
    if not stop:
        raise HardwareSafetyError("The arm is not stopped; nothing was sent")
    if stop["category"] != API_COMMUNICATION_TIMEOUT or not stop["is_remotely_clearable"]:
        raise HardwareSafetyError(f"Only a communication timeout can be cleared here; the arm reports {stop}")
    if row["motor_states"] != ["normal"] * 7:
        raise HardwareSafetyError(f"motor_states={row['motor_states']}")
    check_start(device, row, within_limits=False)


def clear_session(device, tap, gate, send, stopped, heartbeat, record, *, clock=time.monotonic, sleep=time.sleep):
    """Clear the stop and watch the arm until it has settled. Returns the error, if any."""
    def allowed():
        if stopped() or not 0 <= clock() - heartbeat() <= .25:
            raise HardwareSafetyError("Stopped before anything was sent")

    try:
        deadline = clock() + PREFLIGHT_TIMEOUT_S
        while True:
            allowed()
            row = checked_row(tap, clock(), health=False)
            if row["motor_states"] is not None or clock() >= deadline:
                break
            sleep(.02)
        check_clearable(device, row)
        initial = np.asarray(row["pos"])

        def moved(row):
            change = np.asarray(row["pos"]) - initial
            joint = int(np.argmax(np.abs(change)))
            if abs(change[joint]) > MAX_CHANGE_RAD or np.max(np.abs(row["vel"])) > MAX_SPEED_RAD_S:
                raise HardwareSafetyError(f"The arm moved (J{joint+1} by {np.degrees(change[joint]):+.2f} deg); "
                                          "keep supporting it and use the E-stop if it does not stop")
            return float(abs(change[joint]))

        def permit():
            allowed()
            row = checked_row(tap, clock(), health=False)
            check_clearable(device, row)
            moved(row)

        record("clearing")
        gate.open(permit)
        try:
            send()
        finally:
            gate.close()
        if not gate.sent:
            raise HardwareSafetyError("The clear command was not sent")
        until, since, largest = clock() + CLEAR_TIMEOUT_S, None, 0.
        while since is None or clock() - since < SETTLE_S:
            now = clock()
            row = tap.read()
            if not 0 <= now - row["received"] <= .1:
                since = None  # A late frame proves nothing; wait for the next.
            else:
                largest = max(largest, moved(row))
                stop = row["parking_stop"]
                if stop and stop["category"] != API_COMMUNICATION_TIMEOUT:
                    raise HardwareSafetyError(f"The arm now reports another stop: {stop}")
                if row["motor_states"] != ["normal"] * 7:
                    raise HardwareSafetyError(f"motor_states={row['motor_states']}")
                since = None if stop else (now if since is None else since)
            if since is None and now >= until:
                raise HardwareSafetyError(f"Still stopped {CLEAR_TIMEOUT_S:g} s after the clear command")
            sleep(.02)
        record("cleared", max_change_rad=largest)
    except Exception as error:
        reason = str(error) or type(error).__name__
        record("fault", error=reason)
        return reason
    return None
