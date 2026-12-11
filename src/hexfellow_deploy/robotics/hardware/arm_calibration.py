"""Operator-requested calibrate command for one arm whose controller reports calibrated=False.

While it holds an uncalibrated arm, the vendor SDK sends ``calibrate`` every cycle until
the controller reports calibrated. Every other session here blocks that. This one lets it
through for a limited time, sends no motor target but BRAKE, and stops if the arm moves
or its joint readings change. The vendor does not document what the command does.
"""

import time

import numpy as np

from .manual_release import ZeroTorqueGate, acquire, check_start, checked_row, confirm_stop
from .x7 import HardwareSafetyError

CALIBRATE_TIMEOUT_S = 5.
SETTLE_S = .3
# Well above encoder noise on a locked arm, well below a step that matters for a zero.
MAX_CHANGE_RAD = .02
MAX_SPEED_RAD_S = .1


class CalibrationGate(ZeroTorqueGate):
    """Passes ``calibrate`` and empty keep-alives while active, and BRAKE while stopping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.finished = False
        self.counts["calibrate"] = 0

    def filter(self, message):
        from hex_device.generated import public_api_down_pb2

        with self.lock:
            self.watch()
            exclusive = message.arm_command.arm_exclusive_command
            kind = exclusive.WhichOneof("exclusive_command")
            if message.WhichOneof("down") == "arm_command" and kind == "calibrate":
                if not self.owned:
                    return None
                if self.phase == "stopping":
                    # The SDK never sends the requested brake to an uncalibrated arm.
                    brake = public_api_down_pb2.APIDown()
                    targets = brake.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets.targets
                    for _ in range(7):
                        targets.add(brake=True)
                    self.counts["brake"] += 1
                    return brake
                if self.phase == "active" and not self.finished:
                    self.counts["calibrate"] += 1
                    return message
                return None
            if self.phase == "active" and kind == "arm_api_control_command":
                control = exclusive.arm_api_control_command
                if control.WhichOneof("command") == "motor_targets" and not control.motor_targets.targets:
                    return message if self.owned else None
                return self.reject()
            return super().filter(message)


def preflight(tap, stopped, heartbeat, *, clock, sleep):
    deadline = clock()+5.
    while True:
        now = clock()
        if stopped() or not 0 <= now-heartbeat() <= .25:
            raise HardwareSafetyError("stopped before calibration")
        row = checked_row(tap, now, health=False)
        if row["motor_states"] is not None or now >= deadline:
            return checked_row(tap, clock(), calibrated=False)
        sleep(.02)


def calibration_session(device, tap, gate, command_type, stopped, heartbeat, record,
                        *, clock=time.monotonic, sleep=time.sleep):
    """Returns only after confirmed stop, or before any control request was made."""
    error = None
    try:
        row = preflight(tap, stopped, heartbeat, clock=clock, sleep=sleep)
        if row["calibrated"]:
            raise HardwareSafetyError("The arm is already calibrated; nothing was sent")
        # An uncalibrated arm past a joint limit cannot be released to carry it back, so it is
        # calibrated where it is. No motor target is sent, and any change in its readings stops this.
        check_start(device, row, within_limits=False)
        initial = np.asarray(row["pos"])
        acquire(device, tap, gate, stopped, heartbeat, record, initial, clock=clock, sleep=sleep, calibrated=False)
        until, since = clock()+CALIBRATE_TIMEOUT_S, None
        while since is None or clock()-since < SETTLE_S:
            now = clock()
            row = checked_row(tap, now, calibrated=False)
            change = np.asarray(row["pos"])-initial
            joint = int(np.argmax(np.abs(change)))
            with gate.lock:
                gate.owned = row["mine"] != 0 and row["session_holder"] == row["mine"]
                gate.finished |= row["calibrated"]
                if not gate.owned:
                    raise HardwareSafetyError("selected arm control ownership lost")
                if abs(change[joint]) > MAX_CHANGE_RAD or np.max(np.abs(row["vel"])) > MAX_SPEED_RAD_S:
                    raise HardwareSafetyError(
                        f"The arm moved or its readings changed (J{joint+1} by {np.degrees(change[joint]):+.2f} deg); "
                        f"controller reports calibrated={row['calibrated']}. Check the mechanical zero before using this arm")
                if stopped():
                    raise HardwareSafetyError("Stopped before calibration was confirmed")
                if gate.fault or gate.phase != "active" or now > gate.deadline or not 0 <= now-heartbeat() <= .25:
                    raise HardwareSafetyError(gate.fault or "operator heartbeat expired")
                gate.deadline = min(now+.1, row["received"]+.1)
            record("sample", sdk_positions=row["pos"], sdk_velocities=row["vel"], received=row["received"])
            if not row["calibrated"]:
                since = None
            elif since is None:
                since = now
            if since is None and now >= until:
                raise HardwareSafetyError(f"Still not calibrated after {CALIBRATE_TIMEOUT_S:g} s")
            sleep(.02)
        record("calibrated", max_change_rad=float(np.abs(change).max()))
    except Exception as exc:
        error = str(exc)
        record("fault", error=error, feedback_snapshot=getattr(exc, "feedback_snapshot", None))
    finally:
        confirm_stop(device, tap, gate, command_type, record, error, clock=clock, sleep=sleep)
    return error
