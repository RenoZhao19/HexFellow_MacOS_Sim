"""STS3250 packets (plan section 3.6) and the whitelist. The firmware checks nothing in a servo packet, so
`check_allowed` is the only guard against EEPROM writes, broadcast and over-long lengths.

Request: FF FF id len instr params... checksum, len = params + 2, checksum = ~(id + len + instr + params) & 0xFF.
Reply:   FF FF id len error data... checksum.
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

READ, WRITE = 2, 3
ALLOWED_IDS = (1, 2)
MAX_PACKET = 16                        # the driver's longest packet is 14 bytes; the firmware caps at 64
MAX_READ = 42                          # so a reply fits the board's 48-byte buffer
MAX_SPEED = 4000                       # steps/s, 100 % (R5, raised by Hunter 2026-11-28; tested on hardware to 70 %)
MAX_ACC = 254                          # x100 steps/s^2: the register maximum (tested on hardware to 150); 0 would mean unlimited

ADDR_TORQUE = 40
ADDR_GOAL = 41                         # 41 acc, 42-43 goal, 44-45 time, 46-47 speed
ADDR_LOCK = 55
STATE_ADDR, STATE_COUNT = 40, 26       # 40..65 in one read
EEPROM_ADDR, EEPROM_COUNT = 5, 29      # 5..33: ID, limits, offset, mode


class Refused(ValueError):
    """A packet the whitelist refuses. Nothing was sent."""


class Missed(Exception):
    """A reply that doesn't count: missing, no FF FF, wrong id, wrong length or bad checksum."""


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def packet(sid: int, instr: int, params: bytes = b"") -> bytes:
    body = bytes([sid, len(params) + 2, instr]) + bytes(params)
    return b"\xff\xff" + body + bytes([checksum(body)])


def read(sid: int, addr: int, count: int) -> bytes:
    return packet(sid, READ, bytes([addr, count]))


def write_torque(sid: int, on: bool) -> bytes:
    return packet(sid, WRITE, bytes([ADDR_TORQUE, 1 if on else 0]))


def write_goal(sid: int, acc: int, goal: int, speed: int) -> bytes:
    return packet(sid, WRITE, bytes([ADDR_GOAL, acc & 0xFF, goal & 0xFF, goal >> 8, 0, 0, speed & 0xFF, speed >> 8]))


def check_allowed(pkt: bytes, limits: Dict[int, Tuple[int, int]], read_only: bool) -> None:
    """Raise Refused unless the packet is one the driver may send (plan section 3.6 whitelist)."""
    if len(pkt) < 6 or pkt[:2] != b"\xff\xff":
        raise Refused("not an STS packet")
    if len(pkt) > MAX_PACKET:
        raise Refused(f"packet of {len(pkt)} bytes, over {MAX_PACKET}")
    sid, ln, instr = pkt[2], pkt[3], pkt[4]
    params = pkt[5:-1]
    if ln != len(params) + 2 or checksum(pkt[2:-1]) != pkt[-1]:
        raise Refused("malformed packet")
    if sid not in ALLOWED_IDS:
        raise Refused(f"servo id {sid} (only 1 and 2; never broadcast)")
    if instr == READ:
        if len(params) != 2 or not 0 <= params[0] <= 70 or not 1 <= params[1] <= MAX_READ \
                or params[0] + params[1] > 71:
            raise Refused("read outside addresses 0-70 or count 1-42")
        return
    if instr != WRITE:
        raise Refused(f"instruction {instr} (only read and write)")
    if read_only:
        raise Refused("read-only port: no writes")
    if not params:
        raise Refused("write with no address")
    addr = params[0]
    if addr == ADDR_TORQUE:
        if len(params) != 2 or params[1] not in (0, 1):
            raise Refused("torque write must be one byte, 0 or 1")
        return
    if addr == ADDR_GOAL:
        if len(params) != 8:
            raise Refused("goal write must be exactly 7 bytes")
        if not 1 <= params[1] <= MAX_ACC:
            raise Refused(f"acceleration {params[1]} outside 1-{MAX_ACC} (0 means unlimited on the STS3250)")
        goal = params[2] | params[3] << 8
        time_ = params[4] | params[5] << 8
        speed = params[6] | params[7] << 8
        lo, hi = limits[sid]
        if time_ != 0:
            raise Refused("goal time must be 0")
        if not lo <= goal <= hi:
            raise Refused(f"goal {goal} outside servo {sid}'s limits {lo}-{hi}")
        if not 1 <= speed <= MAX_SPEED:
            raise Refused(f"speed {speed} outside 1-{MAX_SPEED} steps/s")
        return
    raise Refused(f"write to address {addr} (only 40 torque and 41 goal; no EEPROM, no lock)")


def wrap_srv(pkt: bytes) -> bytes:
    """SRV> + length + packet. Never length 0 (no F frame comes back), never over 64 (the rest spills into the
    board's command parser), and the driver refuses anything over 16."""
    if not 1 <= len(pkt) <= MAX_PACKET:
        raise Refused(f"pass-through length {len(pkt)} (1-{MAX_PACKET})")
    return b"SRV>" + bytes([len(pkt)]) + pkt


def parse_reply(heard: bytes, sid: int, count: int) -> Tuple[int, bytes]:
    """(error byte, data) from an F frame's bytes. Scans for FF FF (the frame can start with junk or 00 bytes).
    `count` is the data length expected: the read's count, or 0 for a write. Raises Missed."""
    if not heard:
        raise Missed("no reply")
    why = "no FF FF in the reply"
    i = heard.find(b"\xff\xff")
    while i >= 0:
        r = heard[i:]
        while len(r) > 2 and r[2] == 0xFF:          # a third FF is still header
            r = r[1:]
        if len(r) < 6:
            why = "reply cut short"
        elif r[2] != sid:
            why = f"reply from id {r[2]}, expected {sid}"
        elif r[3] != count + 2:
            why = f"reply length {r[3]}, expected {count + 2}"
        elif len(r) < 4 + r[3]:
            why = "reply cut short"
        elif checksum(r[2:3 + r[3]]) != r[3 + r[3]]:
            why = "bad reply checksum"
        else:
            ln = r[3]
            return r[4], bytes(r[5:3 + ln])
        i = heard.find(b"\xff\xff", i + 1)
    raise Missed(why)


def _signed(v: int, bit: int) -> int:
    return -(v & ((1 << bit) - 1)) if v & (1 << bit) else v


@dataclass
class ServoState:
    torque: int
    acc: int
    goal: int
    time: int
    speed_cmd: int
    lock: int
    pos: int
    speed: int                         # steps/s, signed
    load: int                          # 0.1 % units, signed
    volt: float                        # V
    temp: int                          # deg C
    status: int

    @property
    def load_pct(self) -> float:
        return abs(self.load) / 10.0


def decode_state(data: bytes) -> ServoState:
    """26 bytes read from address 40."""
    if len(data) != STATE_COUNT:
        raise Missed(f"state read of {len(data)} bytes")
    d = data
    o = lambda a: a - STATE_ADDR
    u16 = lambda a: d[o(a)] | d[o(a) + 1] << 8
    return ServoState(torque=d[o(40)], acc=d[o(41)], goal=u16(42), time=u16(44), speed_cmd=u16(46), lock=d[o(55)],
                      pos=u16(56), speed=_signed(u16(58), 15), load=_signed(u16(60), 10), volt=d[o(62)] / 10.0,
                      temp=d[o(63)], status=d[o(65)])


@dataclass
class ServoEeprom:
    sid: int
    min_limit: int
    max_limit: int
    offset_reg: int
    mode: int


def decode_eeprom(data: bytes) -> ServoEeprom:
    """29 bytes read from address 5."""
    if len(data) != EEPROM_COUNT:
        raise Missed(f"eeprom read of {len(data)} bytes")
    o = lambda a: a - EEPROM_ADDR
    u16 = lambda a: data[o(a)] | data[o(a) + 1] << 8
    return ServoEeprom(sid=data[o(5)], min_limit=u16(9), max_limit=u16(11), offset_reg=u16(31), mode=data[o(33)])


def describe(pkt: bytes) -> str:
    """One line for logs: what a packet does."""
    if len(pkt) < 6:
        return pkt.hex(" ")
    sid, instr, p = pkt[2], pkt[4], pkt[5:-1]
    if instr == READ and len(p) == 2:
        return f"servo {sid} read {p[1]} from {p[0]}"
    if instr == WRITE and p and p[0] == ADDR_TORQUE:
        return f"servo {sid} torque {'on' if p[1] else 'OFF'}"
    if instr == WRITE and p and p[0] == ADDR_GOAL and len(p) == 8:
        return f"servo {sid} goal {p[2] | p[3] << 8} speed {p[6] | p[7] << 8} acc {p[1]}"
    return f"servo {sid} instr {instr} " + p.hex(" ")


def reply_count(pkt: bytes) -> int:
    """Data bytes a reply to this packet carries: the read count, or 0 for a write."""
    return pkt[6] if pkt[4] == READ else 0


def packet_id(pkt: bytes) -> int:
    return pkt[2]


def is_torque_off(pkt: bytes) -> bool:
    return pkt[4] == WRITE and pkt[5] == ADDR_TORQUE and pkt[6] == 0


def opt(x: Optional[int]) -> str:
    return "?" if x is None else str(x)
