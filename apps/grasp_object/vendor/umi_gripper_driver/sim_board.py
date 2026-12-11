"""A software gripper board and its two servos (plan phase 4), for runs with no gripper. It speaks the real byte
protocol: S frames at 120 Hz, T and M (INFO) at 10 Hz, SRV> pass-through answered as F frames about 3 ms later. So
`port.Port` and everything above it run unchanged against it.

The servo model is simple: torque on moves the position toward the goal at the commanded speed with the commanded
acceleration; the fingers meet at the gripper's contact opening (earlier
when sheared, from the measured table); load is motor drive (speed term plus a push term
at contact or against a block). It is a stand-in, not a physics model.

Switches (`SimBoard.switches`), for the fault rehearsals:
  block: {sid}            the finger can't move (load rises against it)
  drop: {sid: n}          the next n requests to that servo get no reply (-1: forever)
  hot: {sid: n}           the next n state reads report 75 C
  status: {sid: bits}     the status byte
  stop_s: bool            no S records
  jump_ticks: int         master time jumps by this many ticks once
  lose_port: bool         the transport raises on read and write
  no_12v: bool            servos limp and silent
  reset: {sid: "off" | "goal0"}   the servo resets once: torque off, or torque on with goal 0
  late: {sid: n}          the next n replies from that servo come 30 ms late (past the driver's 20 ms wait)
  volt: {sid: V}          that servo reports this voltage
  silent_after_torque_on: {sid}   the servo goes silent right after it accepts a torque-on write
  object: {"jaw": deg, "n_per_deg": k, "extra_n": n}   an object between the pads: the jaw can't close below
                          `jaw`, and both tips read k N per degree the goals squeeze past it, plus extra_n while
                          touching (grip mode rehearsals; None: no object)
  (load_base, an attribute)  each tip's raw count with nothing on it; shift it to fake a zero step
  (bias, an attribute)    servo - encoder per finger, degrees; change it to fake a slipped linkage or a bad encoder

Realism on by default (SimBoard args): +-1 step jitter on position reads (`noise_steps`), occasional invalid encoder
words (`invalid_p`), and the ~535-record stale S backlog a real board sends when the port opens (`SimTransport`).
"""
import random
import threading

import numpy as np
import time
from typing import Dict

from . import frames, sts
from .angles import finger_l, finger_r, servo_deg
from .facts import FIRMWARE_CRC, FIRMWARE_SIZE, TIMER_HZ, GripperFacts

S_PERIOD = 1 / 120
T_PERIOD = 0.1


class SimWorld:
    """Shared master clock for the boards of one sim."""

    def __init__(self):
        self.t0 = time.monotonic_ns()

    def ticks(self) -> int:
        return (time.monotonic_ns() - self.t0) * TIMER_HZ // 1_000_000_000


class SimServo:
    def __init__(self, sid: int, facts: GripperFacts, pos: int):
        sf = facts.servos[sid]
        self.sid, self.limits, self.offset_reg = sid, sf.limits, sf.offset_reg
        self.pos = float(pos)
        self.vel = 0.0
        self.goal, self.speed_cmd, self.acc, self.time_ = pos, 0, 0, 0
        self.torque = 0
        self.load = 0.0                 # %
        self.temp, self.volt, self.status = 31, 12.3, 0

    def mem(self, noise: int = 0) -> Dict[int, int]:
        m = {}
        def u16(a, v):
            m[a], m[a + 1] = v & 0xFF, (v >> 8) & 0xFF
        m[5] = self.sid
        u16(9, self.limits[0])
        u16(11, self.limits[1])
        u16(31, self.offset_reg)
        m[33] = 0
        m[40] = self.torque
        m[41] = self.acc
        u16(42, self.goal)
        u16(44, self.time_)
        u16(46, self.speed_cmd)
        m[55] = 1
        u16(56, (int(round(self.pos)) + (random.randint(-noise, noise) if noise else 0)) & 0xFFFF)
        v = int(round(abs(self.vel)))
        u16(58, (v | 0x8000) if self.vel < 0 else v)
        ld = int(round(abs(self.load) * 10))
        u16(60, (min(ld, 1023) | 0x400) if self.load < 0 else min(ld, 1023))
        m[62] = int(round(self.volt * 10))
        m[63] = self.temp
        m[65] = self.status
        return m


class SimBoard:
    def __init__(self, world: SimWorld, facts: GripperFacts, start_opening: float = 10.0, torque_on: bool = False,
                 noise_steps: int = 1, invalid_p: float = 0.005):
        self.world, self.facts, self.uid = world, facts, facts.uid
        p1 = 2048 - round((start_opening - 0.373) / (360 / 4096))
        p2 = 2048 + round((start_opening - 0.373) / (360 / 4096))
        self.servos = {1: SimServo(1, facts, p1), 2: SimServo(2, facts, p2)}
        if torque_on:
            for s in self.servos.values():
                s.torque = 1
        self.zero_pos = facts.zero_pos           # the encoder zeros the chips report (a test may change them)
        self.bias = {1: -0.15, 2: 0.10}           # servo - encoder, degrees
        self.noise_steps, self.invalid_p = noise_steps, invalid_p
        self.brake = 3.0                          # how much harder than its acceleration a servo brakes. Ahead
        # mode's reversals of re-sent goals measured 1x on 003L/003R (2026-11-29), but 1x here fails fast_100 and
        # fast_100_acc254, which passed on the real grippers (Hunter, 2026-11-28), so the board keeps 3x for now
        self.contact_deg = facts.contact_slow_deg  # where the fingers meet (jaw opening) at zero shear
        self.switches = {"block": set(), "drop": {}, "hot": {}, "status": {}, "stop_s": False, "jump_ticks": 0,
                         "lose_port": False, "no_12v": False, "reset": {}, "late": {}, "volt": {},
                         "silent_after_torque_on": set(), "object": None}
        self.obj_force = 0.0                      # N on each tip from `object`
        self.load_base = [2257, 1795]
        self.lock = threading.RLock()
        self.out = bytearray()
        self.pending = []                         # (due monotonic, bytes)
        self.seq = 0
        self.tick_offset = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"sim-{facts.name}", daemon=True)
        self.thread.start()

    # -------------------------------------------------------------- physics and streams
    def _run(self):
        last = time.monotonic()
        next_s = last
        next_t = last
        while not self.stop.is_set():
            now = time.monotonic()
            dt = now - last
            last = now
            with self.lock:
                self._step(dt)
                if now >= next_s:
                    next_s += S_PERIOD
                    if not self.switches["stop_s"]:
                        self.out += self._s_frame()
                if now >= next_t:
                    next_t += T_PERIOD
                    self.out += self._t_frame() + self._m_frame()
                due = [b for d, b in self.pending if d <= now]
                self.pending = [(d, b) for d, b in self.pending if d > now]
                for b in due:
                    self.out += b
            time.sleep(0.002)

    def _step(self, dt: float):
        sw = self.switches
        for sid, s in self.servos.items():
            if sid in sw["reset"]:
                kind = sw["reset"].pop(sid)
                s.torque = 0 if kind == "off" else 1
                if kind == "goal0":
                    s.goal = 0
            if sw["no_12v"]:
                s.torque, s.volt = 0, 0.0
            if not s.torque:
                s.vel, s.load = 0.0, 0.0
                continue
            goal = max(s.limits[0], min(s.limits[1], s.goal))
            d = goal - s.pos
            vmax = float(s.speed_cmd or 4000)
            amax = float(max(s.acc, 1) * 100)
            brake = (2.0 * amax * abs(d)) ** 0.5                         # decelerate in time to stop at the goal
            want = max(-vmax, min(vmax, d / max(dt, 1e-3)))
            want = max(-brake, min(brake, want))
            # accelerate at the register's rate and brake `self.brake` times that
            lim = amax * dt * (self.brake if abs(want) < abs(s.vel) or want * s.vel < 0 else 1.0)
            dv = max(-lim, min(lim, want - s.vel))
            s.vel += dv
            if sid in sw["block"]:
                s.vel = 0.0
            s.pos += s.vel * dt
            s.load = 0.6 * (abs(s.vel) / 4000 * 100) + (2.0 if abs(s.vel) > 1 else 0.5)
            if sid in sw["block"]:                # rises slowly, so the stuck rule (R14) can act before R8
                s.load = min(100.0, 1.0 + 0.02 * abs(d))
        # the fingers meet at the contact opening, earlier when sheared (facts.contact_by_shear, measured)
        L, R = servo_deg(1, self.servos[1].pos), servo_deg(2, self.servos[2].pos)
        contact = self._contact_at((L - R) / 2)
        if (L + R) / 2 < contact:
            push = contact - (L + R) / 2
            for sid in (1, 2):
                s = self.servos[sid]
                s.pos += (-1 if sid == 1 else 1) * push / (360 / 4096)      # each finger back open to contact
                s.vel = 0.0
                if s.torque:                       # pushing on past contact: about 3 % per degree
                    gl = servo_deg(sid, max(s.limits[0], min(s.limits[1], s.goal)))
                    s.load = max(s.load, min(100.0, 1.5 + 3.0 * max(0.0, servo_deg(sid, s.pos) - gl)))

        self._object()

    def _contact_at(self, shear: float) -> float:
        """Jaw where the fingers meet at this shear. Example: 003L at shear 30 -> -2.05 (contact_deg at 0 shear)."""
        table = self.facts.contact_by_shear
        if not table:
            return self.contact_deg
        sh, jw = zip(*table)
        at0 = float(np.interp(0.0, sh, jw))
        return self.contact_deg + float(np.interp(max(min(shear, sh[-1]), sh[0]), sh, jw)) - at0

    def _object(self):
        """The `object` switch: the fingers stop at its width; the tips read the squeeze the goals ask past it."""
        obj, self.obj_force = self.switches["object"], 0.0
        if not obj:
            return
        L, R = servo_deg(1, self.servos[1].pos), servo_deg(2, self.servos[2].pos)
        if (L + R) / 2 < obj["jaw"]:
            push = obj["jaw"] - (L + R) / 2
            for sid in (1, 2):
                s = self.servos[sid]
                s.pos += (-1 if sid == 1 else 1) * push / (360 / 4096)
                s.vel = 0.0
        if not all(s.torque for s in self.servos.values()):
            return
        gl = [servo_deg(sid, max(s.limits[0], min(s.limits[1], s.goal))) for sid, s in self.servos.items()]
        L, R = servo_deg(1, self.servos[1].pos), servo_deg(2, self.servos[2].pos)
        squeeze = max(0.0, (L + R) / 2 - (gl[0] + gl[1]) / 2) if (L + R) / 2 <= obj["jaw"] + 0.05 else 0.0
        touching = (L + R) / 2 <= obj["jaw"] + 0.05
        self.obj_force = obj["n_per_deg"] * squeeze + (obj.get("extra_n", 0.0) if touching else 0.0)
        for sid, s in self.servos.items():               # pushing on the object: about 3 % per degree, as at contact
            s.load = max(s.load, min(100.0, 1.5 + 3.0 * squeeze))

    def _s_frame(self, ticks: int = None, offset_deg: float = 0.0) -> bytes:
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        ticks = self.world.ticks() + self.tick_offset if ticks is None else ticks
        if self.switches["jump_ticks"]:
            self.tick_offset += self.switches["jump_ticks"]
            self.switches["jump_ticks"] = 0
        L = servo_deg(1, self.servos[1].pos) - self.bias[1] + offset_deg
        R = servo_deg(2, self.servos[2].pos) - self.bias[2] + offset_deg
        enc_l = (L + 360 - 0.373) % 360
        enc_r = (0.373 - R) % 360
        load_l = self.load_base[0] + int(random.gauss(0, 6)) + (70 if random.random() < 0.015 else 0) + \
            int(self.obj_force * self.facts.spans[0])
        load_r = self.load_base[1] + int(random.gauss(0, 8)) + (70 if random.random() < 0.015 else 0) + \
            int(self.obj_force * self.facts.spans[1])
        load_l, load_r = (max(0, min(4095, x)) for x in (load_l, load_r))   # a 12-bit ADC saturates (~31 N here)
        bad = random.random() < self.invalid_p
        r = frames.SRecord(self.seq, ticks, frames.encoder_word(enc_l, valid=not bad), frames.encoder_word(enc_r),
                           load_l, load_r, 3, 4, 0)
        return frames.encode_s(r)

    def _t_frame(self) -> bytes:
        t = self.world.ticks() + self.tick_offset
        u = self.uid
        w = [2, 0, t >> 32, t & 0xFFFFFFFF, int(u[0:8], 16), int(u[8:16], 16), int(u[16:24], 16), 0, 1, 0, 0, 0, 0]
        return frames.encode_words("T", w)

    def _m_frame(self) -> bytes:
        chip = lambda z: 0x0F000000 | (z & 0xF) << 20 | (z >> 4) << 8 | 0xC1
        return frames.encode_words("M", [(2 << 16) | 0, 0, 0, 0, FIRMWARE_SIZE, FIRMWARE_CRC]) + \
            frames.encode_words("M", [(3 << 16) | 0, 0x454E4331, 1, 1, *(chip(z) for z in self.zero_pos)])

    # -------------------------------------------------------------- servo bus
    def servo_packet(self, pkt: bytes) -> bytes:
        """The bytes heard on the bus for one request (the servo's reply, or nothing)."""
        if len(pkt) < 6 or pkt[:2] != b"\xff\xff":
            return b""
        sid, ln, instr = pkt[2], pkt[3], pkt[4]
        if sid not in self.servos or sts.checksum(pkt[2:-1]) != pkt[-1]:
            return b""
        sw = self.switches
        if sw["no_12v"]:
            return b""
        n = sw["drop"].get(sid, 0)
        if n:
            sw["drop"][sid] = n - 1 if n > 0 else -1
            return b""
        s = self.servos[sid]
        params = pkt[5:5 + ln - 2]
        err = 0
        data = b""
        if instr == sts.READ:
            addr, count = params[0], params[1]
            m = s.mem(self.noise_steps)
            if sw["hot"].get(sid):
                sw["hot"][sid] -= 1
                m[63] = 75
            if sid in sw["status"]:
                m[65] = sw["status"][sid]
            if sid in sw["volt"]:
                m[62] = int(round(sw["volt"][sid] * 10))
            data = bytes(m.get(a, 0) for a in range(addr, addr + count))
        elif instr == sts.WRITE:
            addr = params[0]
            if addr == 40:
                s.torque = params[1]
                if params[1] == 1 and sid in sw["silent_after_torque_on"]:
                    sw["drop"][sid] = -1               # accepted the write, then silent: no reply from here on
                    return b""
            elif addr == 41 and len(params) == 8:
                s.acc, s.goal = params[1], params[2] | params[3] << 8
                s.time_, s.speed_cmd = params[4] | params[5] << 8, params[6] | params[7] << 8
            else:
                err = 0x08
        else:
            return b""
        body = bytes([sid, len(data) + 2, err]) + data
        return b"\xff\xff" + body + bytes([sts.checksum(body)])

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1.0)

    # -------------------------------------------------------------- truth, for checks
    def fingers(self):
        return (servo_deg(1, self.servos[1].pos) - self.bias[1], servo_deg(2, self.servos[2].pos) - self.bias[2])


class SimTransport:
    """The host side of a SimBoard's USB link, with the board's 4-byte command matching."""

    def __init__(self, board: SimBoard, backlog: int = 535):
        self.b = board
        self.inbuf = bytearray()
        self.commands = []
        with board.lock:                           # the stale backlog a real board sends at open (~4.5 s of records),
            now = board.world.ticks() + board.tick_offset   # oldest first, before anything live
            period = TIMER_HZ // 120
            old = bytearray()
            for k in range(backlog, 0, -1):
                old += board._s_frame(max(0, now - k * period - TIMER_HZ * 4), offset_deg=8.0)  # old, other angles
            board.out[:0] = old

    def _check(self):
        if self.b.switches["lose_port"]:
            raise OSError(5, "sim port lost")

    def read(self) -> bytes:
        self._check()
        if time.monotonic() < self.b.switches.get("hold_reads_until", 0.0):   # a host stall: bytes queue up
            return b""
        with self.b.lock:
            data = bytes(self.b.out)
            self.b.out.clear()
        return data

    def write(self, data: bytes) -> int:
        self._check()
        self.inbuf += data
        while True:
            i = self.inbuf.find(b"SRV>")
            j = min([k for k in (self.inbuf.find(b"MUTE"), self.inbuf.find(b"NULL")) if k >= 0], default=-1)
            if j >= 0 and (i < 0 or j < i):
                self.commands.append(bytes(self.inbuf[j:j + 4]))
                del self.inbuf[:j + 4]
                continue
            if i < 0 or len(self.inbuf) < i + 5:
                break
            n = self.inbuf[i + 4]
            if n == 0 or len(self.inbuf) < i + 5 + n:
                break
            pkt = bytes(self.inbuf[i + 5:i + 5 + n])
            del self.inbuf[:i + 5 + n]
            with self.b.lock:                    # answered at once: the real board's 3 ms listen is left out, so
                heard = self.b.servo_packet(pkt)  # Python thread hops in the sim don't stack on top of it
                sid = pkt[2] if len(pkt) > 2 else 0
                late = self.b.switches["late"].get(sid, 0)
                if late:
                    self.b.switches["late"][sid] = late - 1
                    self.b.pending.append((time.monotonic() + 0.030, frames.encode_f(heard)))
                else:
                    self.b.out += frames.encode_f(heard)
        return len(data)

    def wait(self, timeout: float) -> None:
        time.sleep(min(timeout, 0.001))

    def close(self) -> None:
        pass
