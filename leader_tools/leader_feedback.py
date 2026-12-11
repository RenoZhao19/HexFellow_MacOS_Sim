"""Torque on the leader servos, for force feedback. Off unless asked for.

The leader is otherwise read-only. With force feedback, each J1..J7 servo is put in
Current Control Mode and receives a goal current every read cycle:

    goal current = sign * torque / torque constant

``torque`` is in the robot model's joint coordinates (Nm), the coordinates the
mapped leader angles are in, and ``sign`` is the mapping's direction sign: a
positive model torque pushes the joint toward a larger mapped angle.

Setup needs every servo with its torque off (nothing else is commanding it). It
records each servo's operating mode, switches it to Current Control Mode
(an EEPROM write, so only with the torque off), sets the goal current to zero,
turns the torque on and, on firmware 38 or later, sets a 240 ms bus watchdog
(the servo's own fail-safe if the reader process dies without cleaning up).
``close`` sends zero current, turns the torque off, clears the watchdog and
restores the recorded operating mode. A servo left with torque on can be
released from DYNAMIXEL Wizard (Torque Enable = 0).

The torque constants are the datasheet stall points at 12 V. Current and output
torque are only roughly proportional (gear friction, efficiency), so the leader
torque is approximate; treat the gain as a feel setting, not a calibration.
"""
from dataclasses import dataclass
import time

import numpy as np

MODEL_NUMBER, FIRMWARE, OPERATING_MODE, CURRENT_LIMIT = 0, 6, 11, 38
TORQUE_ENABLE, BUS_WATCHDOG, GOAL_CURRENT = 64, 98, 102
CURRENT_MODE = 0
WATCHDOG_FIRMWARE = 38
# x 20 ms. Longer than a read retried twice (about 130 ms), so only a dead reader trips it.
WATCHDOG_UNITS = 12
# Quiet time after each goal-current SYNC_WRITE. The servos do not answer a request that
# follows it directly: on this leader (2026-12-09) the read right behind the write timed
# out 100 times in 100, and never with a 1 ms pause. Without the pause every read of a
# session is retried, and the torque-off that follows the last write is lost.
SETTLE_S = .002
# A release step whose reply is lost is repeated before it is reported as failed.
RELEASE_ATTEMPTS = 3


@dataclass(frozen=True)
class Servo:
    name: str
    unit_a: float     # Goal Current register unit
    nm_per_a: float   # stall torque / stall current at 12 V
    ceiling_nm: float  # largest torque this tool will ever ask of it, about a third of stall


# Reno's leader: XM430-W210 for J1-J2, XC330-T288 for J3-J7.
MODELS = {
    1030: Servo('XM430-W210', .00269, 3.0/2.3, 1.0),
    1220: Servo('XC330-T288', .001, 1.0/.88, .35),
}
DEFAULT_MAX_NM = (.6, .6, .25, .25, .15, .15, .15)


def torque_to_units(torque_nm, signs, servos, max_nm):
    """Goal Current register values for model-coordinate torques, each clipped to its cap."""
    torque = np.nan_to_num(np.asarray(torque_nm, dtype=float), nan=0., posinf=0., neginf=0.)
    torque = np.clip(torque, -np.asarray(max_nm), np.asarray(max_nm))
    amps = np.asarray(signs)*torque/np.array([s.nm_per_a for s in servos])
    return np.rint(amps/np.array([s.unit_a for s in servos])).astype(int)


class CurrentWriter:
    """Goal current for a set of servos on one bus, in the order given (J1..J7 per arm).

    ``port`` and ``packet`` are the Dynamixel SDK handlers of an open Reader.
    """

    def __init__(self, port, packet, ids, signs, max_nm, *, watchdog=True, sleep=time.sleep):
        from dynamixel_sdk import GroupSyncWrite
        self.port, self.packet, self.sleep = port, packet, sleep
        self.ids, self.signs = tuple(ids), np.asarray(signs, dtype=float)
        self.max_nm = np.asarray(max_nm, dtype=float)
        if not (len(self.ids) == len(self.signs) == len(self.max_nm)) or np.any(~np.isin(self.signs, (-1, 1))):
            raise ValueError('Each servo needs a direction sign of +1 or -1 and a torque cap')
        if not np.all(np.isfinite(self.max_nm)) or np.any(self.max_nm < 0):
            raise ValueError('Torque caps must be finite and nonnegative')
        self.group = GroupSyncWrite(port, packet, GOAL_CURRENT, 2)
        self.servos, self.modes, self.enabled, self.watched = [], {}, [], []
        try:
            self._setup(watchdog)
        except BaseException:
            self.close()
            raise

    def _check(self, motor, result, error, what):
        if result != 0:
            raise RuntimeError(f'ID {motor} {what}: {self.packet.getTxRxResult(result)}')
        if error & 0x7f:
            raise RuntimeError(f'ID {motor} {what}: {self.packet.getRxPacketError(error)}')

    def _read(self, motor, address, size, what):
        value, result, error = getattr(self.packet, f'read{size}ByteTxRx')(self.port, motor, address)
        self._check(motor, result, error, what)
        return value

    def _write(self, motor, address, size, value, what):
        result, error = getattr(self.packet, f'write{size}ByteTxRx')(self.port, motor, address, value)
        self._check(motor, result, error, what)

    def _setup(self, watchdog):
        found = []
        for motor, cap in zip(self.ids, self.max_nm):
            model = self._read(motor, MODEL_NUMBER, 2, 'model number')
            if model not in MODELS:
                raise RuntimeError(f'ID {motor}: model number {model} has no torque constant here; '
                                   f'known: {", ".join(s.name for s in MODELS.values())}')
            servo = MODELS[model]
            if cap > servo.ceiling_nm:
                raise ValueError(f'ID {motor} ({servo.name}): torque cap {cap:g} Nm is above its {servo.ceiling_nm:g} Nm ceiling')
            if self._read(motor, TORQUE_ENABLE, 1, 'torque enable'):
                raise RuntimeError(f'ID {motor} has its torque on: another program may be commanding it. '
                                   'Close it, or turn the torque off in DYNAMIXEL Wizard')
            limit = self._read(motor, CURRENT_LIMIT, 2, 'current limit')
            if round(cap/servo.nm_per_a/servo.unit_a) > limit:
                raise RuntimeError(f'ID {motor}: its Current Limit is below the {cap:g} Nm cap')
            firmware = self._read(motor, FIRMWARE, 1, 'firmware')
            found.append((motor, servo, self._read(motor, OPERATING_MODE, 1, 'operating mode'), firmware))
        self.servos = [servo for _, servo, _, _ in found]
        for motor, _, mode, firmware in found:
            if mode != CURRENT_MODE:
                self.modes[motor] = mode
                self._write(motor, OPERATING_MODE, 1, CURRENT_MODE, 'operating mode')
            self._write(motor, GOAL_CURRENT, 2, 0, 'goal current')
            self.enabled.append(motor)
            self._write(motor, TORQUE_ENABLE, 1, 1, 'torque enable')
            if watchdog and firmware >= WATCHDOG_FIRMWARE:
                self.watched.append(motor)
                self._write(motor, BUS_WATCHDOG, 1, 0, 'bus watchdog')
                self._write(motor, BUS_WATCHDOG, 1, WATCHDOG_UNITS, 'bus watchdog')

    def write(self, torque_nm):
        """Send one goal current to every servo; raises if the bus refuses the packet."""
        units = torque_to_units(torque_nm, self.signs, self.servos, self.max_nm)
        self.group.clearParam()
        for motor, value in zip(self.ids, units):
            value &= 0xffff
            self.group.addParam(motor, [value & 0xff, value >> 8])
        result = self.group.txPacket()
        self.sleep(SETTLE_S)
        if result != 0:
            raise RuntimeError(f'Leader goal current: {self.packet.getTxRxResult(result)}')
        return units

    def close(self):
        """Zero current, torque off, watchdog cleared, operating mode restored. Returns the steps that failed."""
        errors = []

        def attempt(step, *args):
            for attempts_left in reversed(range(RELEASE_ATTEMPTS)):
                try:
                    return step(*args)
                except Exception as error:  # every servo is still released
                    if attempts_left == 0:
                        errors.append(f'{type(error).__name__}: {error}')
                    else:
                        self.sleep(SETTLE_S)
        if self.enabled:
            attempt(self.write, np.zeros(len(self.ids)))
        for motor in self.enabled:
            attempt(self._write, motor, TORQUE_ENABLE, 1, 0, 'torque off')
        for motor in self.watched:
            attempt(self._write, motor, BUS_WATCHDOG, 1, 0, 'bus watchdog')
        for motor, mode in self.modes.items():
            attempt(self._write, motor, OPERATING_MODE, 1, mode, 'operating mode')
        self.enabled, self.watched, self.modes = [], [], {}
        return errors
