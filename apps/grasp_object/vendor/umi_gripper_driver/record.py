"""Recording (plan section 5.11).

- `RawLog`: every byte in both directions with a monotonic time, a direction and the board UID. Standard library
  only. Always on.
- `replay`: a raw log's board-to-host bytes back through the frame parser, with no port.
- `McapLog`: the Quest's topics (`/left/sensors`, `/right/sensors`, `/gripper/force-calibration`) plus the driver's
  `/left/servo`, `/right/servo` and `/gripper/events`. Imports `mcap` only inside `McapLog.__init__`.
"""
import json
import os
import struct
import threading
import time
from typing import Iterator, Tuple

from . import frames
from .facts import TIMER_HZ

MAGIC = b"UMIRAW1\n"
HEAD = struct.Struct("<qBI")            # t_ns, direction (0 in, 1 out), length


class RawLog:
    def __init__(self, path: str, uid: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.failed = ""                    # why a write failed, once one has (runlog.problem refuses torque on with it)
        self.f = open(path, "ab", buffering=0)
        if self.f.tell() == 0:
            self.f.write(MAGIC + uid.encode() + b"\n")
        self.lock = threading.Lock()

    def write(self, t_ns: int, direction: int, data: bytes) -> None:
        """Never raises: a full disk must not stop the driver (the first failure is printed once)."""
        try:
            with self.lock:
                if self.f:
                    self.f.write(HEAD.pack(t_ns, direction, len(data)) + data)
        except Exception as e:
            if not self.failed:
                self.failed = str(e) or repr(e)
                try:
                    import sys
                    sys.stderr.write(f"umi_gripper raw log {self.path}: write failed, logging stops: {e}. This run goes on; the "
                                     "next startup is refused\n")
                except Exception:
                    pass

    def close(self) -> None:
        with self.lock:
            if self.f:
                try:
                    self.f.close()
                except Exception:
                    pass
                self.f = None


def read_raw(path: str) -> Tuple[str, Iterator[Tuple[int, int, bytes]]]:
    f = open(path, "rb")
    if f.read(len(MAGIC)) != MAGIC:
        raise ValueError(f"{path} is not a UMI raw log")
    uid = f.readline().decode().strip()

    def it():
        while True:
            h = f.read(HEAD.size)
            if len(h) < HEAD.size:
                return
            t, d, n = HEAD.unpack(h)
            yield t, d, f.read(n)
    return uid, it()


def replay(path: str):
    """(uid, [(t_ns, Frame)]) for every board-to-host frame in a raw log."""
    uid, it = read_raw(path)
    p = frames.Parser()
    out = []
    for t, d, data in it:
        if d == 0:
            out.extend((t, f) for f in p.feed(data))
    return uid, out, p.crc_errors


SENSORS_SCHEMA = {"type": "object", "properties": {
    "board": {"type": "string"}, "seq": {"type": "integer"}, "masterTimeTicks": {"type": "integer"},
    "timerHz": {"type": "integer"}, "encodersDeg": {"type": "array", "items": {"type": ["number", "null"]}},
    "encoderStatus": {"type": "array", "items": {"type": "integer"}}, "loads": {"type": "array", "items": {"type": "integer"}},
    "loadsNulled": {"type": "array", "items": {"type": "boolean"}},
    "forceN": {"type": "array", "items": {"type": ["number", "null"]}}, "forceVersion": {"type": ["integer", "null"]}}}


def _compact(o) -> bytes:
    return json.dumps(o, separators=(",", ":")).encode()


def sensors_message(uid: str, r: frames.SRecord, forces, force_version):
    def deg(word):
        a = frames.encoder_angle(word)
        return None if a is None else (a if a <= 180 else a - 360)    # signed degrees, as the Quest writes them
    return {"board": uid, "seq": r.seq,
            "masterTimeTicks": -1 if r.master_ticks == frames.UNKNOWN_TICKS else r.master_ticks, "timerHz": TIMER_HZ,
            "encodersDeg": [deg(r.enc_l_word), deg(r.enc_r_word)],
            "encoderStatus": [r.enc_status(r.enc_l_word), r.enc_status(r.enc_r_word)],
            "loads": [r.load_l, r.load_r], "loadsNulled": [r.nulled, r.nulled],
            "forceN": list(forces) if forces else [None, None], "forceVersion": force_version}


class McapLog:
    def __init__(self, path: str):
        from mcap.writer import Writer
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(path, "wb")
        self.w = Writer(self.f)
        self.w.start(profile="", library="henry_policy.deploy.umi_gripper")
        self.lock = threading.Lock()
        self.channels = {}
        self.closed = False
        self.mono_to_wall = time.time_ns() - time.monotonic_ns()
        self.sensor_schema = self.w.register_schema("umi.gripper.Sensors", "jsonschema", _compact(SENSORS_SCHEMA))

    def _ch(self, topic: str, schema: int) -> int:
        if topic not in self.channels:
            self.channels[topic] = self.w.register_channel(topic, "json", schema)
        return self.channels[topic]

    def write(self, topic: str, obj, t_mono_ns: int = None, schema: int = 0) -> None:
        """Never raises (a recording failure must not reach the driver)."""
        try:
            t = (t_mono_ns if t_mono_ns is not None else time.monotonic_ns()) + self.mono_to_wall
            with self.lock:
                if not self.closed:
                    self.w.add_message(self._ch(topic, schema), log_time=t, publish_time=t, data=_compact(obj))
        except Exception:
            pass

    def sensors(self, side: str, msg, t_mono_ns: int) -> None:
        self.write(f"/{side}/sensors", msg, t_mono_ns, self.sensor_schema)

    def close(self) -> None:
        with self.lock:
            if not self.closed:
                self.closed = True
                self.w.finish()
                self.f.close()
