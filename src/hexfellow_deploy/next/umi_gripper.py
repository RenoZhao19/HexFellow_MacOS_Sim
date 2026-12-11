"""The UMI servo gripper on USB: open, close on an object, release.

The board (USB c0de:cafe) carries two STS3250 servos, one per finger, an encoder
per finger and a load cell in each fingertip. It streams ``S`` records with the
load cells, and passes a servo packet through when it is sent as ``SRV>`` +
length + packet; the servo's answer comes back in an ``F`` frame. Frames are
``A5, type, length, payload, CRC-8``. The wire format, the per-gripper servo
limits and load-cell spans are the supplier's (their host driver,
``apps/grasp_object/vendor/umi_gripper_driver`` on the main branch).

An opening is the mean finger angle in degrees: about 35 fully open (10 cm
between the pads), 20 for a 6 cm gap, -2.5 where the pads meet.

The board has no watchdog: with torque on the servos hold their last goal until
``release`` or until their 12 V supply is cut.
"""
import fcntl
import os
import select
import struct
import termios
import time

STEP_DEG = 360. / 4096
ZERO_DEG = .373  # each finger reads this in the closed fixture
OPEN_SIGN = {1: -1, 2: 1}  # servo 1 counts down as its finger opens, servo 2 up
LIMITS = {1: (1654, 2450), 2: (1646, 2442)}  # stored servo angle limits, steps
# Load-cell counts per newton, tip L and tip R, by the board's USB serial number.
SPANS = {"0042004a4232500320313658": (59.0076, -46.9400),  # 003L
         "0052004a4232500320313658": (60.0871, -58.2063)}  # 003R
OPEN_DEG = 33.
FLOOR_DEG = 2.  # a grasp closes no further: about 12 mm between the pads
TRAVEL_SPS, CLOSE_SPS = 340, 150  # steps/s: 30 deg/s to open, 13 deg/s to close on an object
ACC = 20  # x100 steps/s^2
GRIP_N = 5.  # mean fingertip force at which a grasp stops closing (2.5 N held the bottle loosely)


def find():
    """(device path, USB serial number) of the connected gripper."""
    from serial.tools import list_ports
    for port in list_ports.comports():
        if (port.vid, port.pid) == (0xc0de, 0xcafe):
            return port.device, port.serial_number
    raise FileNotFoundError("No UMI gripper on USB")


def _crc8(data):
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 7) & 255 if crc & 128 else (crc << 1) & 255
    return crc


def _packet(sid, instruction, params):
    body = bytes([sid, len(params) + 2, instruction, *params])
    return b"\xff\xff" + body + bytes([~sum(body) & 255])


def steps(sid, degrees):
    low, high = LIMITS[sid]
    return min(high, max(low, 2048 + OPEN_SIGN[sid] * round((degrees - ZERO_DEG) / STEP_DEG)))


def degrees(sid, position):
    return ZERO_DEG + OPEN_SIGN[sid] * (position - 2048) * STEP_DEG


class UmiGripper:
    def __init__(self, path=None, serial_number=None):
        if path is None:
            path, serial_number = find()
        self.spans = SPANS[serial_number]
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one owner
        settings = termios.tcgetattr(self.fd)
        settings[0] = settings[1] = settings[3] = 0  # raw bytes both ways
        settings[2] |= termios.CLOCAL | termios.CREAD
        termios.tcsetattr(self.fd, termios.TCSANOW, settings)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self.buffer = b""
        self.raw = None  # the newest load-cell counts, tip L and tip R
        self.zero = None  # those counts with nothing between the pads

    # --- the board's frames
    def _frames(self, timeout):
        """Frames that arrive within ``timeout``; load-cell records are kept in ``raw``."""
        select.select([self.fd], [], [], timeout)
        try:
            while True:  # everything that has arrived: the board sends 630 records a second
                self.buffer += os.read(self.fd, 4096)
        except BlockingIOError:
            pass
        found = []
        while True:
            start = self.buffer.find(b"\xa5")
            if start < 0:
                self.buffer = b""
                break
            self.buffer = self.buffer[start:]
            if len(self.buffer) < 3 or len(self.buffer) < 4 + self.buffer[2]:
                break
            size = self.buffer[2]
            frame = self.buffer[:4 + size]
            if size > 60 or _crc8(frame[1:3 + size]) != frame[3 + size]:
                self.buffer = self.buffer[1:]
                continue
            self.buffer = self.buffer[4 + size:]
            kind, payload = chr(frame[1]), frame[3:3 + size]
            if kind == "S" and len(payload) >= 32:
                words = struct.unpack("<8I", payload[:32])
                if not words[7] & 3:  # not a nulled record
                    self.raw = (words[5] & 0xffff, words[5] >> 16)
            found.append((kind, payload))
        return found

    def _servo(self, sid, instruction, params, count=0):
        """Send one servo packet; return the ``count`` bytes it reads."""
        request = _packet(sid, instruction, params)
        for _ in range(3):
            os.write(self.fd, b"SRV>" + bytes([len(request)]) + request)
            end = time.monotonic() + .05
            while time.monotonic() < end:
                for kind, payload in self._frames(.005):
                    if kind != "F" or len(payload) < 4:
                        continue
                    heard = payload[4:4 + struct.unpack("<I", payload[:4])[0]]
                    at = heard.find(bytes([255, 255, sid, count + 2]))
                    reply = heard[at:at + count + 6]
                    if at >= 0 and len(reply) == count + 6 and ~sum(reply[2:-1]) & 255 == reply[-1]:
                        return reply[5:-1]
        raise RuntimeError(f"UMI gripper servo {sid} did not answer")

    def _wait(self, seconds):
        """Let time pass while reading, so that ``raw`` stays the newest record."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._frames(.01)

    # --- what it measures
    def position(self, sid):
        low, high = self._servo(sid, 2, [56, 2], 2)
        return low | high << 8

    def opening(self):
        """Mean finger angle by the servos, degrees."""
        return sum(degrees(sid, self.position(sid)) for sid in (1, 2)) / 2

    def force(self):
        """Mean fingertip force in newtons since the last ``tare``."""
        self._frames(.02)
        return sum((raw - zero) / span for raw, zero, span in zip(self.raw, self.zero, self.spans)) / 2

    def tare(self):
        """Take the load cells' zero: nothing may press on the pads."""
        samples, end = [], time.monotonic() + .5
        while time.monotonic() < end:
            if any(kind == "S" for kind, _ in self._frames(.02)) and self.raw is not None:
                samples.append(self.raw)
        if not samples:
            raise RuntimeError("UMI gripper sends no load-cell records")
        self.zero = tuple(sum(column) / len(samples) for column in zip(*samples))

    # --- what it does
    def _go(self, opening, speed):
        for sid in (1, 2):
            goal = steps(sid, opening)
            self._servo(sid, 3, [41, ACC, goal & 255, goal >> 8, 0, 0, speed & 255, speed >> 8])

    def open(self, opening=OPEN_DEG):
        """Open the jaws and take the load cells' zero there."""
        for sid in (1, 2):
            here = self.position(sid)  # torque comes on where the finger is
            self._servo(sid, 3, [41, ACC, here & 255, here >> 8, 0, 0, CLOSE_SPS & 255, CLOSE_SPS >> 8])
            self._servo(sid, 3, [40, 1])
        self._go(opening, TRAVEL_SPS)
        end = time.monotonic() + 4.
        while abs(self.opening() - opening) > 1. and time.monotonic() < end:
            self._wait(.05)
        self._wait(.3)
        self.tare()

    def grasp(self, force=GRIP_N, floor=FLOOR_DEG):
        """Close until the fingertips press ``force`` newtons on something, and hold there.

        Returns (held, opening in degrees, newtons): ``held`` is false when the jaws
        reached ``floor`` with nothing between them."""
        self._go(floor, CLOSE_SPS)
        end = time.monotonic() + 6.
        while time.monotonic() < end:
            pressed = self.force()
            if pressed >= force:
                for sid in (1, 2):  # stop where the fingers are
                    here = self.position(sid)
                    self._servo(sid, 3, [41, ACC, here & 255, here >> 8, 0, 0, CLOSE_SPS & 255, CLOSE_SPS >> 8])
                self._wait(.3)
                return True, self.opening(), self.force()
            if self.opening() <= floor + .5:
                break
        return False, self.opening(), self.force()

    def release(self):
        """Torque off on both servos: the jaws go limp."""
        for _ in range(3):
            for sid in (1, 2):
                self._servo(sid, 3, [40, 0])

    def close(self):
        os.close(self.fd)
