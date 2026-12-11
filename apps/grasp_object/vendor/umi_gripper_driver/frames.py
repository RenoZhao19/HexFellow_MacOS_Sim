"""The board's frames (plan section 3.4): [0xA5, type, length, payload, CRC-8]. CRC-8 polynomial 0x07, initial 0,
over type, length and payload. Payload words are little-endian u32. Every frame fits one 64-byte USB packet."""
import struct
from dataclasses import dataclass
from typing import List, Optional, Tuple

SYNC = 0xA5
MAX_PAYLOAD = 60                       # 64-byte packet minus sync, type, length and CRC
UNKNOWN_TICKS = 0xFFFFFFFFFFFFFFFF     # master time not known (all ones)
ENC_VALID_BIT = 1 << 31
ENC_STATUS_MASK = 0x3FF << 21          # bits 21-30: any set means no trustworthy angle (stricter than 21-23)
ROLES = {0: "listening", 1: "follower", 2: "master"}


def crc8(data: bytes) -> int:
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c


def encoder_angle(word: int) -> Optional[float]:
    """Degrees 0-360, or None unless bit 31 is set and no status bit is set."""
    if not word & ENC_VALID_BIT or word & ENC_STATUS_MASK:
        return None
    return (word & 0x1FFFFF) * 360.0 / (1 << 21)


@dataclass
class SRecord:
    seq: int
    master_ticks: int                  # UNKNOWN_TICKS when not known
    enc_l_word: int
    enc_r_word: int
    load_l: int
    load_r: int
    latency: int
    duration: int
    flags: int

    @property
    def enc_l(self) -> Optional[float]:
        return encoder_angle(self.enc_l_word)

    @property
    def enc_r(self) -> Optional[float]:
        return encoder_angle(self.enc_r_word)

    @property
    def nulled(self) -> bool:
        return bool(self.flags & 0b11)

    def enc_status(self, word: int) -> int:
        return (word >> 21) & 0x3FF


@dataclass
class TStatus:
    role: str
    pulse: int
    master_ticks: int
    uid: str
    rate_ppb: int
    epoch_known: bool
    rejected: int
    collisions: int
    records: int
    replans: int


@dataclass
class Frame:
    kind: str                          # 'S', 'T', 'M', 'F' or another letter
    payload: bytes

    def words(self) -> Tuple[int, ...]:
        n = len(self.payload) // 4
        return struct.unpack(f"<{n}I", self.payload[:4 * n])


def decode_s(f: Frame) -> Optional[SRecord]:
    w = f.words()
    if len(w) < 8:
        return None
    return SRecord(seq=w[0], master_ticks=(w[1] << 32) | w[2], enc_l_word=w[3], enc_r_word=w[4],
                   load_l=w[5] & 0xFFFF, load_r=w[5] >> 16, latency=w[6] & 0xFFFF, duration=w[6] >> 16, flags=w[7])


def decode_t(f: Frame) -> Optional[TStatus]:
    w = f.words()
    if len(w) < 13:
        return None
    rate = w[7] - (1 << 32) if w[7] & 0x80000000 else w[7]
    return TStatus(role=ROLES.get(w[0], "?"), pulse=w[1], master_ticks=(w[2] << 32) | w[3],
                   uid=f"{w[4]:08x}{w[5]:08x}{w[6]:08x}", rate_ppb=rate, epoch_known=bool(w[8]),
                   rejected=w[9], collisions=w[10], records=w[11], replans=w[12])


def decode_m(f: Frame) -> Optional[Tuple[int, int, Tuple[int, ...]]]:
    """(table, first word index, words). Table 2 is INFO: word 3 the image size, word 4 the image CRC-32."""
    w = f.words()
    if not w:
        return None
    return w[0] >> 16, w[0] & 0xFFFF, w[1:]


def decode_f(f: Frame) -> bytes:
    """The servo bus bytes heard in one 3 ms listen: count n in word 0, then n bytes packed 4 to a word."""
    if len(f.payload) < 4:
        return b""
    n = struct.unpack("<I", f.payload[:4])[0]
    return bytes(f.payload[4:4 + n])


class Parser:
    """Turns a byte stream into frames. Bytes that don't start a valid frame are skipped one at a time and counted."""

    def __init__(self):
        self.buf = b""
        self.crc_errors = 0
        self.skipped = 0

    def feed(self, data: bytes) -> List[Frame]:
        self.buf += data
        out = []
        b = self.buf
        while True:
            i = b.find(bytes([SYNC]))
            if i < 0:
                self.skipped += len(b)
                b = b""
                break
            self.skipped += i
            b = b[i:]
            if len(b) < 3:
                break
            n = b[2]
            if n > MAX_PAYLOAD:
                b = b[1:]
                self.skipped += 1
                continue
            if len(b) < 4 + n:
                break
            fr = b[:4 + n]
            if crc8(fr[1:3 + n]) != fr[3 + n]:
                self.crc_errors += 1
                b = b[1:]
                continue
            out.append(Frame(chr(fr[1]), bytes(fr[3:3 + n])))
            b = b[4 + n:]
        self.buf = b
        return out


# ---------------------------------------------------------------- encoding (the sim board and checks use these)
def encode(kind: str, payload: bytes) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("frame payload over 60 bytes")
    body = bytes([ord(kind), len(payload)]) + payload
    return bytes([SYNC]) + body + bytes([crc8(body)])


def encode_words(kind: str, words) -> bytes:
    return encode(kind, struct.pack(f"<{len(words)}I", *[w & 0xFFFFFFFF for w in words]))


def encode_s(r: SRecord) -> bytes:
    return encode_words("S", [r.seq, r.master_ticks >> 32, r.master_ticks & 0xFFFFFFFF, r.enc_l_word, r.enc_r_word,
                              r.load_l | (r.load_r << 16), r.latency | (r.duration << 16), r.flags])


def encode_f(data: bytes) -> bytes:
    data = bytes(data[:48])
    padded = data + b"\0" * (-len(data) % 4)
    return encode("F", struct.pack("<I", len(data)) + padded)


def encoder_word(deg: float, valid: bool = True) -> int:
    return ((round(deg % 360.0 * (1 << 21) / 360.0) & 0x1FFFFF) | (ENC_VALID_BIT if valid else 0))
