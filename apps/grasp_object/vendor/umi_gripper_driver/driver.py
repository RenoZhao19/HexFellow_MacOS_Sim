"""One gripper (plan sections 3.10, 5.3, 5.6, 5.7): states, the loop thread, the checks, torque on and off, faults.

States: CLOSED -> CONNECTED -> CHECKED -> ARMED -> ACTIVE <-> HOLDING -> PARKED; any state -> FAULT (latched).
FAULT is left only by a person's `clear_fault`; nothing else can overwrite it (`_set_state`).

Every fault RELEASES (handoff, prevailing over the plan's freeze): torque off on both servos, written 3 times and
read back (R19), and the pair releases the other gripper too. In FAULT the loop keeps reading the servos; a servo
that comes back with torque on (a reset or a brownout return) is released again. The driver never turns torque on
in FAULT and never clears a fault by itself. A lost port cannot be released: the servos hold their last goal at full
strength until 12 V is cut, and the alarm says so once a second.

Torque on needs the caller to confirm the jaws are empty (`startup(jaws_empty=True)`), as the handoff's startup says.

Servo-only: the load cells are an add-on (`loadcells.py`) that gets the sensor records through `add_listener`. No
rule here uses force, and nothing here needs a load-cell zero.

Logging never raises: a full disk or a closed log must not stop a release (`event`, `say`, `record.RawLog`). But torque
does not go on without working logs (`runlog.problem`), and a log that fails during a run is announced.
"""
import collections
import json
import math
import os
import sys
import threading
import time
from typing import Callable, Dict, Optional

from . import frames, runlog, safety, sts
from .angles import finger_l, finger_r, jaw, servo_deg, servo_steps
from .clock import GripperClock
from .config import DriverConfig
from .encoder_loop import Correction
from .grip import Grip
from .facts import FIRMWARE_CRC, FULL_SPEED, STEP_DEG, GripperFacts, acc_for_speed

TESTED_ACC_MAX = 150                     # fast-move acceleration without high_speed (the 11/27 bring-up's top)
from .motion import GoalPlanner, GoalWrite
from .policy_io import Sample, SensorWindow
from .port import Port, PortLost

BANNER = """UMI GRIPPER DRIVER: NO FIRMWARE WATCHDOG.
If this program or the USB link dies, the servos HOLD THEIR LAST GOAL AT FULL STRENGTH.
The only stop is cutting 12 V to J4. The BASE E-STOP cuts it. Keep the base e-stop within reach the whole time.
Every fault RELEASES both grippers (torque off): the fingers go limp and drop anything held."""

CLOSED, CONNECTED, CHECKED, ARMED, ACTIVE, HOLDING, PARKED, FAULT = (
    "CLOSED", "CONNECTED", "CHECKED", "ARMED", "ACTIVE", "HOLDING", "PARKED", "FAULT")
PARK_DEG = 33.0                         # per finger, before torque off at shutdown: left open (Hunter, 2026-11-30; was 2.4)
CYCLE_LIMIT_S = 0.060                   # two loop cycles in a row over 60 ms are a fault (Hunter, 2026-11-28: one
                                        # host hiccup alone would release both grippers; the plan faults on one)
AGREE_DEG = 5.0                         # servo against encoder at startup (Hunter, 2026-11-30; was 1.0). While running,
                                        # R13 still releases past 3 deg + 20 ms of commanded travel
CONTACT_TOL_DEG = 0.2                   # the startup contact check: jaw at contact against facts.contact_slow_deg
OUTSIDE_OK_DEG = 5.0                    # Hunter's limit (2026-11-28, handoff "a finger up to 5 deg past its limit at
                                        # startup eases back inside"): torque on eases it back at 150 steps/s. Further
                                        # out is refused: a released finger is limp and can be pushed well past its
                                        # limit (003L +48 deg by hand, 003R 13.4 deg past after a release); a person
                                        # moves it back inside by hand. Raised to 20 on 2026-11-29, reverted the same day
OPEN_HOLD_DEG = 33.0                    # after the startup contact check, open to here and hold. Not 35: at 30 deg/s 003R
                                        # overshot 35 by 1.5 deg and released on R17 (2026-11-30)
S_WAIT_S = 5.0                          # up to 3.3 s without records after a replug (plan section 7)
CMD_WINDOW_S = 0.3                      # the commanded rate for R9 / R13 / R14 is the highest of this window
STALL_S = 0.5                           # a fast move stopped > 8 steps short of its goal this long is stuck
AHEAD_CONTACT_MARGIN_DEG = 1.0          # ahead mode keeps a finger's braking distance this far above contact
AHEAD_BEHIND_STEPS = 45                 # ahead mode: a finger this far behind its goal (~4 deg), on the same side ...
AHEAD_BEHIND_S = 0.8                    # ... this long is held back (stuck)
GRIP_CONFIRM_S = 0.1                    # grip mode: a load past R8/R9 (or past grip_hold_load_pct) may last this long:
                                        # closing at speed, the load jumps the cycle the pads land, before the tip
                                        # force confirms the object (42 % at impact on 003L, 2026-11-29)
GRIP_RESEND_STEPS = 3                   # ahead mode re-sends finer while gripping: 11 steps (1 deg) is ~6 N on a
                                        # stiff object, which made the force limit oscillate (sim, 2026-11-29)
AHEAD_FINGER_LIMIT_DEG = 33.0           # ahead mode's fast goals stay within this (servo clamp 35): a finger arriving
                                        # at speed overshoots, and at the open limit the encoder reads ~0.7 over the
                                        # servo; 003L reached +37.16 at 35 (R17's end stop is 36.5), 2026-11-29
AHEAD_RESEND_STEPS = 11                 # ahead mode re-sends a goal only when the target moved this far (~1 deg):
                                        # every write restarts the servo's profile
HOST_STALL_MAX_S = 0.5                  # one stall of this process is tolerated only up to this long
RELEASED_OK = ("released", "torque was off")


class GripperError(RuntimeError):
    pass


class Gripper:
    def __init__(self, facts: GripperFacts, cfg: DriverConfig, transport_factory: Callable, run_dir: str,
                 allow_torque: bool = False, mcap=None):
        self.facts, self.cfg, self.uid, self.name = facts, cfg, facts.uid, facts.name
        self.transport_factory = transport_factory
        self.allow_torque = allow_torque
        self.run_dir = run_dir
        self.mcap = mcap                    # events only; sensor records go to listeners (loadcells.py logs them)
        self.limits = {sid: s.limits for sid, s in facts.servos.items()}
        self.state = CLOSED
        self.fault_info: Optional[dict] = None
        self.on_fault: Callable = lambda g, info: None          # set by the pair
        self.lock = threading.RLock()
        self.port: Optional[Port] = None
        self.rawlog = None
        self.events = None
        self.events_failed = False
        self.real = False                   # on a real port (set at connect): its runs go to the running file in Git
        self.tried_torque = False           # a startup that may turn torque on was asked for, refused or not
        try:
            os.makedirs(run_dir, exist_ok=True)
            self.events = open(os.path.join(run_dir, f"{self.name}_events.jsonl"), "a", buffering=1)
        except OSError as e:
            self.say(f"event log unavailable: {e}")
        self.listeners = []                 # f(record, recv_ns, mapped_ns), called on the reader thread
        self.release_done = threading.Event()
        self.release_result: Dict[int, str] = {}
        self.loop_thread: Optional[threading.Thread] = None
        self.loop_stop = threading.Event()
        self._reset_link_state()
        self.last_alarm = 0.0
        self.cycles = 0
        self.cycle_ms_max = 0.0
        self.goal_writes = 0
        self.alarms = 0
        self.grip = Grip(cfg)                # grip mode; the bridge sets grip.force from the load cells

    def _reset_link_state(self) -> None:
        """Everything learned from one connection; cleared at each connect and by clear_fault."""
        self.clock = GripperClock()
        self.window = SensorWindow()
        self.last_s = None                  # (SRecord, recv_ns, mapped_ns, L, R) of the newest record
        self.last_valid = None              # (L, R, recv_ns, mapped_ns) of the newest record with both encoders valid
        self.s_count = 0
        self.tstatus = None
        self.firmware = None                # (size, crc)
        self.enc_zero = None                # (L, R) encoder ZERO_POS from the chips, or None if not calibrated
        self.servo: Dict[int, sts.ServoState] = {}
        self.missed = {1: 0, 2: 0}
        self.two = {1: safety.Persistent(), 2: safety.Persistent()}
        self.expect_torque: Dict[int, Optional[int]] = {1: None, 2: None}   # None: unknown, may be on
        self.written_goal: Dict[int, Optional[int]] = {1: None, 2: None}
        self.pending: Dict[int, Optional[GoalWrite]] = {1: None, 2: None}   # a goal write whose reply was missed
        self.planner = GoalPlanner(self.limits, self.cfg.speed_cap_pct, self.cfg.loop_period_s)
        self.corr = {1: Correction(0.0), 2: Correction(0.0)}
        self.tracking = {1: safety.Tracking(), 2: safety.Tracking()}
        self.behind_since = {1: None, 2: None}
        self.cmd_hist = {1: collections.deque(), 2: collections.deque()}
        self.p2p = None                     # an operator point-to-point move in progress (move_fast)
        self.ease = {}                      # sid -> (|encoder deg| at start, until): easing in from past a limit
        self.load_wait = {}                 # sid -> since when a load past R8/R9 waits for grip mode's tip force
        self.p2p_end = 0.0
        self.peak_load = {1: 0.0, 2: 0.0}
        self.target = None                  # (L, R) finger target, clamped
        self.grip_target = None             # the target with grip mode's squeeze, as last run
        self.target_jaw = (0.0, 0.0)
        self.clamp_flags = ()
        self.lease_t = None
        self.pinned = False                 # hold_here: targets are ignored until unpin()
        self.requests = []                  # actions for the loop thread: (what, Event)
        self.release_flag = False
        self.backlog_gate = False           # after connect: drop S records older than the first T frame's master time
        self.backlog_floor = None
        self.backlog_dropped = 0

    # ================================================================ logging (never raises)
    def event(self, kind: str, **kw) -> None:
        try:
            rec = {"t": time.time(), "mono_ns": time.monotonic_ns(), "gripper": self.name, "state": self.state,
                   "event": kind, **kw}
            if self.events:
                self.events.write(json.dumps(rec, default=str) + "\n")
            if self.mcap:
                self.mcap.write("/gripper/events", rec)
        except Exception as e:
            if not self.events_failed:
                self.events_failed = True
                self.say(f"EVENT LOG FAILED: {e}. This run goes on; the next startup is refused. Fix it and restart the program.")

    def say(self, msg: str) -> None:
        try:
            sys.stderr.write(f"[{self.name}] {msg}\n")
            sys.stderr.flush()
        except Exception:
            pass

    # ================================================================ state
    def _set_state(self, new: str) -> bool:
        """Every state change but FAULT and clear_fault goes through here, so a latched fault is never overwritten."""
        with self.lock:
            if self.state == FAULT:
                return False
            self.state = new
            return True

    # ================================================================ sensors (reader thread)
    def _on_s(self, r: frames.SRecord, recv_ns: int) -> None:
        if self.backlog_gate:               # the stale backlog at open: judged by master time, not by arrival.
            floor = self.backlog_floor      # For the whole connection, nothing older than the first T frame's time
            if floor is None or r.master_ticks == frames.UNKNOWN_TICKS or r.master_ticks < floor:   # (- 0.2 s)
                self.backlog_dropped += 1   # is ever used, whatever order the bytes come in.
                return
        mapped = self.clock.at(r.master_ticks, recv_ns)
        el, er = r.enc_l, r.enc_r
        L = finger_l(el) if el is not None else None
        R = finger_r(er) if er is not None else None
        self.window.push(Sample(mapped, r.seq, L, R))
        with self.lock:
            self.last_s = (r, recv_ns, mapped, L, R)
            self.s_count += 1
            if L is not None and R is not None:
                self.last_valid = (L, R, recv_ns, mapped)
        for fn in self.listeners:
            try:
                fn(r, recv_ns, mapped)
            except Exception as e:          # a listener (load cells, a page view) never stops the servo driver
                self.event("listener_error", why=repr(e))

    def add_listener(self, fn) -> None:
        """Raw sensor records for add-ons (load cells, a page view): fn(SRecord, recv_ns, mapped_ns), on the reader
        thread, so it must be quick. The driver itself uses only the encoders."""
        self.listeners.append(fn)

    def _on_t(self, t: frames.TStatus, recv_ns: int) -> None:
        self.tstatus = t
        if self.backlog_gate and self.backlog_floor is None and t.master_ticks != frames.UNKNOWN_TICKS:
            self.backlog_floor = t.master_ticks - 34_000_000   # 0.2 s before the board time now

    def _on_m(self, m, recv_ns: int) -> None:
        table, first, words = m
        if table == 2 and first == 0 and len(words) >= 5:
            self.firmware = (words[3], words[4])
        if table == 3 and first == 0 and len(words) >= 5 and words[0] == 0x454E4331:
            zp = [((w >> 8 & 0xFF) << 4) | (w >> 20 & 0xF) for w in words[3:5]]   # zero high, then zero low's top 4 bits
            self.enc_zero = tuple(zp) if all(w & 0xFF == 0xC1 for w in words[3:5]) else None

    def _on_lost(self, why: str) -> None:
        self.say(f"PORT LOST: {why}")
        self.fault("port_lost", why=why)

    def _valid(self, max_age_s: float = None):
        """(L, R, age_s) of the newest valid encoder sample, or None if there is none or it is older than max_age_s."""
        with self.lock:
            v = self.last_valid
        if v is None:
            return None
        age = (time.monotonic_ns() - v[2]) / 1e9
        if max_age_s is not None and age > max_age_s:
            return None
        return v[0], v[1], age

    # ================================================================ servo transactions (with R12 counting)
    def _xfer(self, pkt: bytes):
        sid = sts.packet_id(pkt)
        try:
            err, data = self.port.transact(pkt)
        except sts.Missed as e:
            self.missed[sid] += 1
            if self.missed[sid] >= safety.MISSED_REPLIES:
                raise GripperError(f"servo {sid} silent: {self.missed[sid]} missed replies in a row (R12): {e}")
            return None
        self.missed[sid] = 0
        if err:
            raise GripperError(f"servo {sid} error byte {err:#04x} (R11)")
        return data

    def _read_state(self, sid: int, tries: int = 1) -> Optional[sts.ServoState]:
        for _ in range(tries):
            d = self._xfer(sts.read(sid, sts.STATE_ADDR, sts.STATE_COUNT))
            if d is not None:
                st = sts.decode_state(d)
                self.servo[sid] = st
                return st
        return None

    # ================================================================ connect and check (no writes)
    def connect(self) -> None:
        if self.state != CLOSED:
            return
        from .port import TtyTransport
        from .record import RawLog
        try:
            runlog.write_info(self.run_dir)
            self.rawlog = RawLog(os.path.join(self.run_dir, f"{self.name}.raw"), self.uid)
        except OSError as e:
            self.rawlog = None
            self.say(f"raw log unavailable: {e}")
        transport = self.transport_factory()
        self.real = isinstance(transport, TtyTransport)
        with self.lock:
            self.backlog_gate, self.backlog_floor, self.backlog_dropped = True, None, 0
        self.port = Port(transport, self.uid, self.limits, read_only=True, rawlog=self.rawlog,
                         on_s=self._on_s, on_t=self._on_t, on_m=self._on_m, on_lost=self._on_lost)
        time.sleep(0.1)                     # drain: F frames before the first request are discarded. The ~535-record
                                            # S backlog is dropped by master time (backlog_gate, _on_t, _on_s).
        st = None
        for _ in range(3):
            try:
                st = self._read_state(1)
            except GripperError:
                st = None
            if st:
                break
        if st is None:
            raise GripperError(f"{self.name}: no valid reply from servo 1 in 3 tries. Replug this gripper's USB "
                               "(that resets the board's parser). Is 12 V on J4?")
        self.missed = {1: 0, 2: 0}
        end = time.monotonic() + S_WAIT_S
        while time.monotonic() < end and (self.s_count < 10 or self.tstatus is None or self.firmware is None
                                         or self.enc_zero is None):
            time.sleep(0.02)
        if self.s_count < 10:
            raise GripperError(f"{self.name}: no sensor records within {S_WAIT_S:.0f} s (time sync not settled?)")
        self._set_state(CONNECTED)
        self.event("connected", firmware=self.firmware, role=self.tstatus.role if self.tstatus else None,
                   backlog_dropped=self.backlog_dropped)

    def check(self) -> dict:
        """Startup steps 1, 2, 4, 5, with no write. Returns the report; raises GripperError on a refusal."""
        rep = {"name": self.name, "uid": self.uid, "problems": [], "torque_on": []}
        p = rep["problems"]
        t = self.tstatus
        if t is None or t.uid != self.uid:
            p.append(f"T frame UID {t.uid if t else None} is not {self.uid}")
        rep["role"] = t.role if t else None
        if self.firmware is None:
            p.append("no firmware INFO table (M table 2)")
        elif self.firmware[1] != FIRMWARE_CRC:
            p.append(f"firmware CRC {self.firmware[1]:#x} is not {FIRMWARE_CRC:#x}")
        if self.enc_zero is None:
            p.append("no encoder zero table (M table 3) or an encoder not marked calibrated")
        elif self.enc_zero != self.facts.zero_pos:
            p.append(f"encoder ZERO_POS {self.enc_zero}, expected {self.facts.zero_pos} (re-zeroed? check, then update facts.py)")
        rep["encoder_zero_pos"] = list(self.enc_zero) if self.enc_zero else None
        rep["firmware"] = {"size": self.firmware[0], "crc": hex(self.firmware[1])} if self.firmware else None
        for sid, sf in self.facts.servos.items():
            ee = None
            for _ in range(3):                   # a late or lost reply is not a refusal (R12 allows two in a row)
                ee = self._xfer(sts.read(sid, sts.EEPROM_ADDR, sts.EEPROM_COUNT))
                if ee is not None:
                    break
            st = self._read_state(sid, tries=3)
            if ee is None or st is None:
                p.append(f"servo {sid} did not answer")
                continue
            if st.temp >= safety.TEMP_MAX_C:                 # R10: one-off hot readings are normal; read again
                st = self._read_state(sid, tries=3) or st
            e = sts.decode_eeprom(ee)
            rep[f"servo{sid}"] = {"id": e.sid, "limits": [e.min_limit, e.max_limit], "offset_reg": e.offset_reg,
                                  "mode": e.mode, "lock": st.lock, "torque": st.torque, "goal": st.goal,
                                  "pos": st.pos, "deg": round(servo_deg(sid, st.pos), 2), "load_pct": st.load_pct,
                                  "volt": st.volt, "temp": st.temp, "status": st.status}
            if e.sid != sid:
                p.append(f"servo {sid} reports ID {e.sid}")
            if (e.min_limit, e.max_limit) != sf.limits:
                p.append(f"servo {sid} limits {e.min_limit}-{e.max_limit}, expected {sf.limits[0]}-{sf.limits[1]}")
            if e.offset_reg != sf.offset_reg:
                p.append(f"servo {sid} offset register {e.offset_reg}, expected {sf.offset_reg} "
                         "(re-zero in the fixture before any torque on)")
            if e.mode != 0:
                p.append(f"servo {sid} mode {e.mode} (0 = position)")
            if st.lock != 1:
                p.append(f"servo {sid} EEPROM not locked")
            if st.status:
                p.append(f"servo {sid} status {st.status:#04x}")
            if st.volt < safety.VOLT_MIN_V:
                p.append(f"servo {sid} at {st.volt:.1f} V (is 12 V on J4?)")
            if st.temp >= safety.TEMP_MAX_C:
                p.append(f"servo {sid} at {st.temp} C twice in a row")
            past = max(sf.limits[0] - st.pos, st.pos - sf.limits[1], 0) * STEP_DEG
            if past > OUTSIDE_OK_DEG:
                p.append(f"servo {sid} at {st.pos}, {past:.1f} deg past its limits {sf.limits} (more than "
                         f"{OUTSIDE_OK_DEG:g}): move it back inside by hand first")
            elif past > 0:
                rep.setdefault("outside_limits", []).append({"sid": sid, "pos": st.pos, "deg_past": round(past, 2)})
            if st.torque:
                rep["torque_on"].append(sid)
        v = self._valid(max_age_s=0.2)
        if v is None:
            p.append("no valid encoder reading in the last 0.2 s (bit 31 set, no status bits)")
        else:
            L, R, _ = v
            rep["encoders"] = {"L": round(L, 2), "R": round(R, 2), "opening": round((L + R) / 2, 2),
                               "shear": round((L - R) / 2, 2)}
            if self.last_s:
                rep["loads"] = [self.last_s[0].load_l, self.last_s[0].load_r]
            for sid, enc in ((1, L), (2, R)):
                st = self.servo.get(sid)
                if st and f"servo{sid}" in rep:
                    d = servo_deg(sid, st.pos) - enc
                    rep[f"servo{sid}"]["minus_encoder"] = round(d, 2)
                    if abs(d) > AGREE_DEG:
                        p.append(f"servo {sid} and its encoder {d:+.2f} deg apart (limit {AGREE_DEG})")
        if self.port:
            rep["link"] = {"missed": self.port.stats["missed"], "crc_errors": self.port.parser.crc_errors,
                           "rtt_ms_max": round(max(self.port.stats["rtt_ms"] or [0]), 1)}
        self.event("check", report=rep)
        return rep

    # ================================================================ torque
    def _torque_on(self, sid: int) -> None:
        """R7: goal = present position at 150 steps/s, read back within 2 steps, only then torque on, read back.
        A finger up to OUTSIDE_OK_DEG past a stored limit gets the limit as its goal instead, so at torque on it eases
        back inside at 150 steps/s (13 deg/s) rather than jumping. expect_torque goes to 1 BEFORE the torque write, so
        an interruption anywhere after it still releases."""
        st = self._read_state(sid, tries=3)
        if st is None:
            raise GripperError(f"servo {sid} did not answer before torque on")
        lo, hi = self.limits[sid]
        past = max(lo - st.pos, st.pos - hi, 0) * STEP_DEG
        if past > OUTSIDE_OK_DEG:
            raise GripperError(f"servo {sid} at {st.pos}, {past:.1f} deg past its limits {lo}-{hi}: not turning torque on")
        goal = max(lo, min(hi, st.pos))
        if goal != st.pos:
            self.event("start_outside_limits", sid=sid, pos=st.pos, goal=goal, deg_past=round(past, 2))
            v = self._valid(max_age_s=0.2)
            enc = abs(v[0] if sid == 1 else v[1]) if v else abs(servo_deg(sid, st.pos))
            ease_s = past / safety.sps_to_dps(safety.APPROACH_SPS) + 1.5   # the time to come back in, with margin
            self.ease[sid] = (enc, time.monotonic() + max(2.0, ease_s))   # R17 tolerates it while it eases back in
        self._xfer(sts.write_goal(sid, 5, goal, safety.APPROACH_SPS))
        back = self._read_state(sid, tries=3)
        if back is None or abs(back.goal - goal) > 2:
            raise GripperError(f"servo {sid}: goal readback {back.goal if back else None}, expected {goal}")
        self.written_goal[sid] = back.goal
        self.expect_torque[sid] = 1
        self._xfer(sts.write_torque(sid, True))
        back = self._read_state(sid, tries=3)
        if back is None or back.torque != 1:
            raise GripperError(f"servo {sid}: torque enable did not read back 1")
        self.event("torque_on", sid=sid, goal=self.written_goal[sid])

    def _torque_off(self, sid: int) -> str:
        """R19: torque off written 3 times, then register 40 read back; up to 3 rounds. The only code that writes
        register 40 = 0. Returns 'released', 'unconfirmed' or 'port lost'."""
        if self.port is None or self.port.lost:
            return "port lost"
        was_read_only = self.port.read_only
        self.port.read_only = False                 # torque off is always allowed
        try:
            for _ in range(safety.TORQUE_OFF_ROUNDS):
                for _ in range(safety.TORQUE_OFF_WRITES):
                    try:
                        self.port.transact(sts.write_torque(sid, False))
                    except sts.Missed:
                        pass
                try:
                    err, d = self.port.transact(sts.read(sid, 40, 1))
                    if d and d[0] == 0:
                        self.expect_torque[sid] = 0
                        return "released"
                except sts.Missed:
                    pass
            return "unconfirmed"
        except PortLost:
            return "port lost"
        except Exception as e:                      # never let a release attempt throw
            self.event("torque_off_error", sid=sid, why=repr(e))
            return "unconfirmed"
        finally:
            if self.port is not None:
                self.port.read_only = was_read_only

    def _release(self) -> Dict[int, str]:
        res, interrupted = {}, None
        for sid in (1, 2):
            try:
                res[sid] = self._torque_off(sid)
            except BaseException as e:              # even an interrupt: still try the other servo, then re-raise
                res[sid] = "unconfirmed"
                interrupted = interrupted or e
        self.release_result = res
        if interrupted is not None:
            self.release_done.set()
            raise interrupted
        self.release_done.set()
        self.event("release", result=res)
        if any(v != "released" for v in res.values()):
            self.say(f"RELEASE NOT CONFIRMED {res}: CUT 12 V NOW (press the base e-stop).")
        return res

    def _torque_maybe_on(self) -> bool:
        return any(v != 0 for v in self.expect_torque.values())

    # ================================================================ startup and shutdown
    def startup(self, jaws_empty: bool) -> dict:
        """The handoff's startup: checks, recover torque left on, goal = present then torque on, learn the start
        correction, the slow close to contact (unless the config turns it off), open a little, hold. Torque on only
        with jaws_empty=True from a person, and only when this gripper was built with allow_torque."""
        with self.lock:
            if self.state == FAULT:
                raise GripperError(f"{self.name}: fault latched ({self.fault_info['reason']}); clear it first")
            if self.state not in (CLOSED, CONNECTED, CHECKED, PARKED):
                raise GripperError(f"{self.name}: startup in {self.state}; shut down first")
        self.tried_torque = self.tried_torque or self.allow_torque
        self.connect()
        rep = self.check()
        if rep["torque_on"]:
            if not self.allow_torque:
                raise GripperError(f"{self.name}: TORQUE IS ON (servo {rep['torque_on']}) and this port is read-only. "
                                   "Run the startup with torque allowed to release it, or cut 12 V.")
            for sid in rep["torque_on"]:
                r = self._torque_off(sid)
                self.event("startup_torque_found_on", sid=sid, result=r)
                if r != "released":
                    raise GripperError(f"servo {sid} found with torque on and could not be released ({r}): cut 12 V")
            rep = self.check()
        if rep["problems"]:
            raise GripperError(f"{self.name}: refused: " + "; ".join(rep["problems"]))
        self._set_state(CHECKED)
        if not self.allow_torque:
            self.event("checked_read_only")
            return rep
        if not jaws_empty:
            raise GripperError("torque on needs a person to confirm the jaws are empty and the base e-stop is in reach")
        why = "an event could not be written" if self.events_failed else \
            runlog.problem(self.run_dir, self.events, self.rawlog)
        if why:                                 # logs are mandatory (Hunter, 2026-11-29)
            self.event("log_refused", why=why)
            raise GripperError(f"{self.name}: refused: logging is mandatory and {why} (in {self.run_dir})")
        self.say(BANNER.replace("\n", "\n    "))
        self.event("banner", text=BANNER)
        try:
            if self.state == FAULT:
                raise GripperError(f"fault latched during startup: {self.fault_info['reason']}")
            self.port.read_only = False
            for sid in (1, 2):
                self._torque_on(sid)
                if self.state == FAULT:
                    raise GripperError(f"fault latched during startup: {self.fault_info['reason']}")
            v = self._valid(max_age_s=0.2)
            if v is None:
                raise GripperError("no valid encoder reading at torque on")
            L, R, _ = v
            st = self.servo
            self.corr = {1: Correction(servo_deg(1, st[1].pos) - L), 2: Correction(servo_deg(2, st[2].pos) - R)}
            start = self._measured_fingers()
            if self.cfg.position_source == "servo":   # from the goals written (a finger past a limit starts at it)
                start = (servo_deg(1, self.written_goal[1]), servo_deg(2, self.written_goal[2]))
            self.planner.start(start[0], start[1], dict(self.written_goal))
            self.target = None
            if not self._set_state(ARMED):
                raise GripperError(f"fault latched during startup: {self.fault_info['reason']}")
        except BaseException as e:
            res = self._release()
            if any(v != "released" for v in res.values()):
                self.fault("release_unconfirmed", result=res, cause=repr(e))
                self._start_watch()
                if isinstance(e, Exception):
                    raise GripperError(f"{self.name}: torque on failed and the release is NOT confirmed {res}: "
                                       "cut 12 V")
                raise
            if self.state != FAULT:
                self._set_state(CHECKED)
            if isinstance(e, Exception):
                raise GripperError(f"{self.name}: torque on failed, released: {e}")
            raise
        self.event("armed", start=start, corr={k: v.value for k, v in self.corr.items()})
        eased = dict(self.ease)                # fingers torque on is easing back from past a limit
        self._start_loop()
        self._wait_eased(eased)
        if self.cfg.contact_check_at_startup:
            rep["contact"] = self.contact_check()
            self.move_to(OPEN_HOLD_DEG, 0.0)   # open wide and hold there (Hunter, 2026-11-30)
            self.hold()
        return rep

    def _wait_eased(self, eased: dict) -> None:
        """Startup: wait until every finger easing back from past a limit has reached its limit goal, before the
        setpoint moves. The planner starts at the limit, so a contact close at 30 deg/s that began while a finger was
        still 13 deg out left it a steady 150 steps behind, and R14 released (003R, 2026-11-29). A finger that has not
        arrived by its ease deadline (+0.5 s) is a fault: both release."""
        if not eased:
            return
        deadline = max(e[1] for e in eased.values()) + 0.5
        while time.monotonic() < deadline:
            if self.state == FAULT:
                self.release_done.wait(1.5)      # the loop thread releases; report only once it has
                raise GripperError(f"{self.name}: fault while easing back inside: {self.fault_info['reason']}")
            st = dict(self.servo)
            if all(sid in st and abs(st[sid].pos - self.written_goal[sid]) <= safety.DONE_STEPS for sid in eased):
                self.event("eased_inside", sids=sorted(eased))
                return
            time.sleep(self.cfg.loop_period_s)
        st = dict(self.servo)
        far = {sid: abs(st[sid].pos - self.written_goal[sid]) if sid in st else None for sid in eased}
        self.fault("ease_timeout", steps_from_limit=far)
        self.release_done.wait(1.5)
        raise GripperError(f"{self.name}: a finger did not ease back inside its limit in time ({far} steps): released")

    def _measured_fingers(self):
        if self.cfg.position_source == "encoder":
            v = self._valid(max_age_s=self.cfg.stale_feedback_s)
            if v is None:
                raise GripperError("no valid encoder reading")
            return v[0], v[1]
        return servo_deg(1, self.servo[1].pos), servo_deg(2, self.servo[2].pos)

    def contact_check(self, timeout_s: float = 30.0) -> dict:
        """Slow close to the -3.0 deg target (R2, R4); the jaw by encoder should land at the slow contact value
        +-0.2 deg. A miss releases and latches a fault (the angles or the mechanics changed)."""
        self.move_to(safety.CLOSE_TARGET_DEG, 0.0, timeout_s=timeout_s)
        v = self._valid(max_age_s=self.cfg.stale_feedback_s)
        if v is None:
            self.fault("contact_check", why="no valid encoder reading")
            raise GripperError(f"{self.name}: contact check without a valid encoder reading: released")
        op = (v[0] + v[1]) / 2
        want = self.facts.contact_slow_deg
        st = dict(self.servo)                   # which finger moved, if the contact did: servo - encoder at contact
        gaps = {sid: round(servo_deg(sid, st[sid].pos) - v[sid - 1], 3) for sid in (1, 2) if sid in st}
        res = {"jaw_deg": round(op, 3), "expected": want, "ok": abs(op - want) <= CONTACT_TOL_DEG,
               "servo_minus_encoder": gaps}
        self.event("contact_check", **res)
        if not res["ok"]:
            self.fault("contact_check", jaw=op, expected=want)
            raise GripperError(f"{self.name}: contact at {op:+.2f} deg, expected {want:+.2f} +-{CONTACT_TOL_DEG:g}: released")
        return res

    def move_to(self, opening: float, shear: float, timeout_s: float = 60.0) -> None:
        """Operator moves (slow-ends, contact check): follow a held target until the setpoint arrives and the servos
        settle (R6). The lease does not apply in HOLDING, so this sets the target directly."""
        c = safety.clamp_grip(opening, shear, self.facts, self.cfg.position_source)   # raises on non-finite
        with self.lock:
            if self.state not in (ARMED, HOLDING, ACTIVE):
                raise GripperError(f"{self.name}: can't move in {self.state}")
            self.target, self.clamp_flags = (c.L, c.R), c.flags
            self.target_jaw = (opening, shear)
            self.pinned = False
            self.state = HOLDING
        t0 = time.monotonic()
        done = None
        while time.monotonic() - t0 < timeout_s:
            if self.state == FAULT:
                raise GripperError(f"{self.name}: fault during the move: {self.fault_info['reason']}")
            sp = self.planner.setpoint()
            if sp and abs(sp[0] - c.L) < 1e-6 and abs(sp[1] - c.R) < 1e-6 and len(self.servo) == 2:
                goals = {sid: self.planner.last_goal[sid] for sid in (1, 2)}
                if done is None:
                    done = safety.CloseDone(time.monotonic())
                if done.feed(time.monotonic(), dict(self.servo), goals):
                    return
            time.sleep(self.cfg.loop_period_s)
        raise GripperError(f"{self.name}: move to {opening:+.1f} / {shear:+.1f} did not finish in {timeout_s:.0f} s")

    def move_fast(self, opening: float, shear: float, speed_pct: float, advance: int = 20, acc: int = None) -> dict:
        """An operator point-to-point move (the handoff's cycle_run.py method, tested at 70 % x 100 on 003L/003R):
        one goal per servo at `speed_pct` (at most the config's speed cap), the servo running its own profile with
        the tested acceleration for that speed, or `acc` (1-254, x100 steps/s^2) for operator tests above it. A close below +3 deg goes in two parts: at speed to +3 deg jaw, then
        150 steps/s (R4). Done when both servos are within `advance` steps of the goal, or settled per R6 (fingers
        that meet before the goal). Every check runs meanwhile, with this move's own speed as the commanded speed;
        stuck (R14) is against the expected trajectory. Not for streamed policy targets (those stay in track mode)."""
        if self.cfg.position_source != "servo":
            raise GripperError("fast moves are servo-driven only (encoder mode untested for them)")
        c = safety.clamp_grip(opening, shear, self.facts, self.cfg.position_source)
        cap = min(self.cfg.speed_cap_pct, 100.0 if self.cfg.high_speed else 70.0) / 100.0 * FULL_SPEED
        sps = int(min(speed_pct / 100.0 * FULL_SPEED, cap, safety.MAX_SPS))
        if sps < 1:
            raise GripperError(f"speed {speed_pct} % is under one step/s")
        if acc is None:
            acc = acc_for_speed(sps)             # the tested pair, kept for the slow part too (as cycle_run.py)
        elif not 1 <= int(acc) <= (sts.MAX_ACC if self.cfg.high_speed else TESTED_ACC_MAX):
            raise GripperError(f"acceleration {acc} outside 1-{sts.MAX_ACC if self.cfg.high_speed else TESTED_ACC_MAX}"
                               f"{'' if self.cfg.high_speed else ' (up to 254 only with high_speed)'}")
        acc = int(acc)
        with self.lock:
            if self.state not in (ARMED, HOLDING):
                raise GripperError(f"{self.name}: fast moves only from ARMED or HOLDING, not {self.state}")
            self.state, self.pinned = HOLDING, False
        m = self._measured_fingers()
        sp = self.planner.setpoint()             # the previous commanded pose: a shear sweep at opening 0 is not a
        op_cur = (sp[0] + sp[1]) / 2 if sp else (m[0] + m[1]) / 2   # close (the measured jaw can read +1.4 there)
        op_tgt = (c.L + c.R) / 2
        A = safety.APPROACH_AT_DEG
        if op_tgt < A and op_cur > A + 0.5 and sps > safety.APPROACH_SPS:
            k = (op_cur - A) / (op_cur - op_tgt)  # the point on the straight path where the jaw reaches +3 deg
            pre = (m[0] + (c.L - m[0]) * k, m[1] + (c.R - m[1]) * k)
            # the fast part settles at +3 deg (3 steps) before the slow part starts, so no speed is carried below
            # +3 deg whatever the servo's braking (cycle_run.py advanced 20 steps here; untested braking made that risky)
            segs = [(pre, sps, 3, False), ((c.L, c.R), safety.APPROACH_SPS, 3, True)]
        elif op_tgt < A and op_tgt < op_cur - 0.5:   # a close that starts near closed: all of it slowly (R4)
            segs = [((c.L, c.R), min(sps, safety.APPROACH_SPS), 3, True)]
        else:
            segs = [((c.L, c.R), sps, advance, False)]
        result = {"segments": [], "peak_load": None}
        self.peak_load = {1: 0.0, 2: 0.0}
        mine = None
        try:
            for tgt, spd, adv, slow in segs:
                goals = {}
                for sid, finger in ((1, tgt[0]), (2, tgt[1])):
                    lo, hi = self.limits[sid]
                    goals[sid] = max(lo, min(hi, servo_steps(sid, finger)))
                dist = max(abs(goals[sid] - self.servo[sid].pos) for sid in (1, 2)) if len(self.servo) == 2 else 800
                eta = dist / spd + 3.0
                t0 = time.monotonic()
                mine = {"goals": goals, "speed": spd, "acc": acc, "target": tgt, "written": set(), "t0": {},
                        "start": {}, "still_since": {}}
                with self.lock:
                    if self.state == FAULT:
                        raise GripperError(f"{self.name}: fault: {self.fault_info['reason']}")
                    self.p2p = mine
                    self.planner.set_L, self.planner.set_R = tgt
                    self.target, self.target_jaw = tgt, (opening, shear)
                done, seen = None, self.cycles
                while True:
                    if self.state == FAULT:
                        raise GripperError(f"{self.name}: fault during the move: {self.fault_info['reason']}")
                    if self.p2p is not mine:
                        raise GripperError(f"{self.name}: move cancelled (hold here)")
                    if time.monotonic() - t0 > eta:
                        self.fault("move_timeout", goals=goals, eta_s=round(eta, 2))
                        raise GripperError(f"{self.name}: fast move did not finish in {eta:.1f} s: released")
                    if len(mine["written"]) == 2 and len(self.servo) == 2 and self.cycles != seen:
                        seen = self.cycles               # judge each fresh read once (R6's reads in a row)
                        servo = dict(self.servo)
                        if all(abs(servo[sid].pos - goals[sid]) <= adv for sid in (1, 2)):
                            break
                        if done is None:
                            done = safety.CloseDone(time.monotonic())
                        if done.feed(time.monotonic(), servo, goals):
                            break
                    time.sleep(0.003)
                result["segments"].append({"speed": spd, "slow": slow, "s": round(time.monotonic() - t0, 2)})
        finally:
            with self.lock:
                if self.p2p is mine:             # never clear a hold_here stop written over this move
                    self.p2p = None
                self.p2p_end = time.monotonic()
        result["peak_load"] = dict(self.peak_load)
        return result

    def shutdown(self) -> None:
        """Open to PARK_DEG per finger, then torque off, confirmed."""
        if self.state in (ARMED, ACTIVE, HOLDING):
            try:
                self.move_to(PARK_DEG, 0.0, timeout_s=30.0)
            except GripperError as e:
                self.event("park_failed", why=str(e))
            self._stop_loop()
            res = self._release()
            if all(v == "released" for v in res.values()):
                self._set_state(PARKED)
            else:
                self.fault("release_unconfirmed", result=res)
            self.event("shutdown", result=res)
        if self.state == FAULT and any(v not in RELEASED_OK for v in self.release_result.values()):
            self._start_watch()             # keep watching and alarming until close()
            return
        self._stop_loop()

    def close(self) -> None:
        """For every exit the process can see: release unless both servos are known to be off, then close."""
        self._stop_loop()
        try:
            if self.port and not self.port.lost and self._torque_maybe_on():
                self._release()
        finally:
            if self.port:
                self.port.close()
            if self.rawlog:
                self.rawlog.close()
            self._set_state(CLOSED)
            self.event("closed", release=self.release_result)

    # ================================================================ commands from other threads
    def set_target(self, opening: float, shear: float, t: float = None) -> tuple:
        """Board terms. Stores the newest clamped target and renews the lease. Never writes to a servo. A non-finite
        target is a fault (released): a NaN must never be read as 'fully open'."""
        try:
            c = safety.clamp_grip(opening, shear, self.facts, self.cfg.position_source)
        except ValueError as e:
            self.fault("bad_target", why=str(e))
            return ()
        op_c, sh_c = jaw(c.L, c.R)
        floor = safety.closed_floor(sh_c, self.facts)   # a streamed close stops just above contact: no squeeze
        if op_c < floor:
            c = safety.Clamped(floor + sh_c, floor - sh_c, tuple(c.flags) + ("contact",))
        with self.lock:
            self.lease_t = time.monotonic()
            if not self.pinned:
                self.target, self.clamp_flags, self.target_jaw = (c.L, c.R), c.flags, (opening, shear)
            if self.state in (ARMED, HOLDING):
                self.state = ACTIVE
        return c.flags

    def hold(self) -> None:
        """Keep the current target; no lease needed (end of a run, between runs)."""
        with self.lock:
            if self.state in (ARMED, ACTIVE):
                self.state = HOLDING

    def hold_here(self) -> None:
        """Stop where the fingers are now (the run's freeze button) and stay there: later targets are ignored until
        `unpin()`. Flag only; the loop thread does it."""
        self._request("hold_here", wait=False)

    def unpin(self) -> None:
        with self.lock:
            self.pinned = False

    def limp(self) -> Dict[int, str]:
        """Torque off now, confirmed (the page's Limp button), in any state. Outside FAULT it latches an
        'operator_limp' fault, so going on needs a person's Clear (and a fresh startup). Returns the release result
        once the release has run, or 'unconfirmed' for each servo if it did not run within 1.5 s."""
        self.release_done.clear()
        if self.state != FAULT:
            self.fault("operator_limp")
        elif self.loop_thread and self.loop_thread.is_alive():
            self._request("limp", wait=False)
        else:
            return self._release()
        if not self.release_done.wait(1.5):
            return {1: "unconfirmed", 2: "unconfirmed"}
        return dict(self.release_result)

    def clear_fault(self, jaws_empty: bool) -> dict:
        """A person's Clear: close the link, then the whole startup again from a fresh connection. Refused while a
        release is unconfirmed (cut 12 V first); a failed restart latches a fault again."""
        with self.lock:
            if self.state != FAULT:
                return {}
            if self.port is not None and self.port.lost:
                raise GripperError(f"{self.name}: the port is lost; cut 12 V, replug, and restart the program")
            if not self.release_result or any(v not in RELEASED_OK for v in self.release_result.values()):
                raise GripperError(f"{self.name}: release not confirmed {self.release_result or 'yet'}: wait, or cut "
                                   "12 V first and restart the program")
        self._stop_loop()
        self.event("fault_cleared", was=self.fault_info)
        if self.port:
            self.port.close()
        if self.rawlog:
            self.rawlog.close()
        with self.lock:
            self.port, self.rawlog = None, None
            self.state, self.fault_info = CLOSED, None
            self._reset_link_state()
        try:
            return self.startup(jaws_empty)
        except BaseException as e:
            self.fault("clear_failed", why=repr(e))
            self._start_watch()
            raise

    def fault(self, reason: str, **details) -> None:
        """Latch a fault and release. Callable from any thread; the release runs on the loop thread when it is
        running, here otherwise. The other hand is always told, even if the release attempt throws."""
        with self.lock:
            if self.state == FAULT:
                return
            prev = self.state
            self.state = FAULT
            self.fault_info = {"reason": reason, "details": details, "from_state": prev, "t": time.time()}
            self.release_result = {}            # until this fault's release has run; Clear refuses meanwhile
            self.release_done.clear()
        try:
            self.say(f"FAULT {reason} {details if details else ''}")
            self.event("fault", reason=reason, details=details, from_state=prev)
            loop_alive = self.loop_thread is not None and self.loop_thread.is_alive() and \
                threading.current_thread() is not self.loop_thread
            if loop_alive:
                self.release_flag = True
            elif self._torque_maybe_on() or prev in (ARMED, ACTIVE, HOLDING):
                self._release()
            else:
                self.release_result = {1: "torque was off", 2: "torque was off"}
                self.release_done.set()
        finally:
            try:
                self.on_fault(self, self.fault_info)
            except Exception as e:
                self.event("on_fault_error", why=repr(e))

    def _request(self, what: str, wait: bool):
        ev = threading.Event()
        with self.lock:
            self.requests.append((what, ev))
        if wait:
            ev.wait(timeout=2.0)
        return ev

    # ================================================================ the loop thread
    def _start_loop(self) -> None:
        with self.lock:
            if self.state == FAULT:
                raise GripperError(f"fault latched: {self.fault_info['reason']}")
            if self.loop_thread and self.loop_thread.is_alive():
                return
            self.loop_stop.clear()
            self.loop_thread = threading.Thread(target=self._loop, name=f"umi-loop-{self.name}", daemon=True)
            self.loop_thread.start()

    def _start_watch(self) -> None:
        """Run the loop in FAULT (the fault watch and its alarm) when no loop is running."""
        with self.lock:
            if self.loop_thread and self.loop_thread.is_alive():
                return
            if self.port is None:
                return
            self.loop_stop.clear()
            self.loop_thread = threading.Thread(target=self._loop, name=f"umi-watch-{self.name}", daemon=True)
            self.loop_thread.start()

    def _stop_loop(self) -> None:
        if self.loop_thread and self.loop_thread is not threading.current_thread():
            self.loop_stop.set()
            self.loop_thread.join(timeout=2.0)
        self.loop_thread = None

    def _safe_fault(self, reason: str, **details) -> None:
        """For the loop's exception handlers: a fault that cannot itself end the loop thread."""
        try:
            self.fault(reason, **details)
        except BaseException as e:
            self.event("fault_error", why=repr(e))
            try:
                self._release()
            except BaseException:
                pass

    def _loop(self) -> None:
        period = self.cfg.loop_period_s
        last = time.monotonic()
        slow = 0
        while not self.loop_stop.is_set():
            t0 = time.monotonic()
            try:
                if self.state == FAULT:
                    self._fault_watch()
                else:
                    gap = t0 - last
                    if gap > HOST_STALL_MAX_S:          # nothing watched the servos for this long: never tolerated
                        self._safe_fault("host_stall", s=round(gap, 3))
                    else:
                        self._cycle(t0, gap, stalled=gap > CYCLE_LIMIT_S + period)
            except PortLost as e:
                self._safe_fault("port_lost", why=str(e))
            except (GripperError, sts.Refused) as e:
                self._safe_fault("check", why=str(e))
            except Exception as e:                       # a bug in a cycle is a fault, not a dead thread
                self._safe_fault("driver_exception", why=repr(e))
            try:
                self._serve_requests()
            except Exception as e:
                self._safe_fault("driver_exception", why=repr(e))
            dt = time.monotonic() - t0
            self.cycle_ms_max = max(self.cycle_ms_max, dt * 1000)
            self.cycles += 1
            last = t0
            slow = slow + 1 if dt > CYCLE_LIMIT_S else 0
            if dt > HOST_STALL_MAX_S and self.state != FAULT:
                self._safe_fault("slow_cycle", ms=round(dt * 1000, 1), over_s=HOST_STALL_MAX_S)
            if slow == 1:
                self.event("slow_cycle_once", ms=round(dt * 1000, 1), missed=dict(self.missed))
            if slow >= 2 and self.state != FAULT:
                self._safe_fault("slow_cycle", ms=round(dt * 1000, 1), missed=dict(self.missed), in_a_row=slow)
            time.sleep(max(0.0, period - dt))

    def _serve_requests(self) -> None:
        with self.lock:
            reqs, self.requests = self.requests, []
        for what, ev in reqs:
            try:
                if what == "limp":
                    self._release()
                    self.event("limp")
                elif what == "hold_here" and self.state in (ARMED, ACTIVE, HOLDING):
                    m = self._measured_fingers()
                    with self.lock:
                        if self.state == FAULT:
                            continue
                        old = self.p2p
                        if old is not None and len(self.servo) == 2:   # stop a fast move at its own speed/acc
                            here = {sid: self.servo[sid].pos for sid in (1, 2)}
                            self.p2p = {"goals": here, "speed": old["speed"], "acc": old["acc"], "target": m,
                                        "written": set(), "t0": {}, "start": {}, "still_since": {}, "stop": True}
                        else:
                            self.p2p = None
                        self.planner.set_L, self.planner.set_R = m
                        self.target, self.pinned, self.state = m, True, HOLDING
                    self.event("hold_here", at=m)
            finally:
                ev.set()

    def _cmd_sps(self, sid: int, now: float) -> float:
        """The commanded speed for R9 / R13 / R14: the highest setpoint rate of this finger over the last 0.3 s
        (steps/s). The servo's speed register is only a cap (2x headroom) and goes stale, so it is not used."""
        h = self.cmd_hist[sid]
        p2p = self.p2p
        moving = p2p is not None and not p2p.get("arrived")   # an ahead goal reached: the servo is holding
        h.append((now, float(p2p["speed"]) if moving else self.planner.finger_sps.get(sid, 0.0)))
        while h and now - h[0][0] > CMD_WINDOW_S:
            h.popleft()
        return max(x[1] for x in h)

    def _cycle(self, now: float, dt: float, stalled: bool = False) -> None:
        """Plan 5.6: read both servos, the newest valid S record, every check, the lease, the correction, writes."""
        if self.release_flag:                            # a fault raised on another thread
            self.release_flag = False
            self._release()
            return
        states = {}
        for sid in (1, 2):
            st = self._read_state(sid)
            if st is not None:
                states[sid] = st
                self.peak_load[sid] = max(self.peak_load[sid], st.load_pct)
        v = self._valid()
        age = v[2] if v else float("inf")
        why = safety.check_stale(age, self.cfg.stale_feedback_s)
        if why and stalled and v is not None:
            # Hunter, 2026-11-28: this process itself just stalled (records queue up in the tty while nothing reads),
            # so give the reader one cycle to deliver them; still stale next cycle is a fault (one stall, like the
            # two-slow-cycles rule). Records that really stopped coming still fault one cycle later.
            self.event("stale_after_stall", age_s=round(age, 3))
            return
        if why:
            return self.fault("stale_feedback", why=why)
        L, R = v[0], v[1]
        why = safety.check_end_stops(L, R)
        if self.ease:                                    # a finger easing back in from past a limit at startup
            fingers = {1: L, 2: R}
            if why:
                bad = (L + R) / 2 < safety.END_JAW_DEG
                for sid, x in fingers.items():
                    if abs(x) > safety.END_STOP_DEG:
                        e = self.ease.get(sid)
                        bad = bad or e is None or now > e[1] or abs(x) > e[0] + 0.5   # never further out, <= 2 s
                why = why if bad else None
            for sid in list(self.ease):
                if abs(fingers[sid]) <= safety.END_STOP_DEG:
                    self.ease.pop(sid, None)
        if why:
            return self.fault("end_stop", why=why)
        eff, gripping = self.target, False           # grip mode: the target with the squeeze, and whether in contact
        if self.grip.enabled and self.target is not None and self.state in (ACTIVE, HOLDING):
            op_t, sh_t = jaw(*self.target)
            floor = safety.closed_floor(sh_t, self.facts)
            goal_op = jaw(*self.grip_target)[0] if self.grip_target is not None else op_t
            squeeze, why = self.grip.update(now, (L + R) / 2, floor, op_t, goal_op)
            if why:
                return self.fault("grip", why=why)
            gripping = self.grip.contact
            if squeeze != 0:
                op_g = min(max(op_t - squeeze, floor), safety.SERVO_CLAMP_DEG - abs(sh_t))
                eff = (op_g + sh_t, op_g - sh_t)
        self.grip_target = eff
        enc_mode = self.cfg.position_source == "encoder"
        for sid, st in states.items():
            expect_goal = self.planner.last_goal[sid]
            p = self.pending[sid]
            if p is not None:                            # a goal write whose reply was missed: did it land?
                self.pending[sid] = None
                if st.goal == p.goal:
                    self.planner.written(p)
                    expect_goal = p.goal
                    if self.p2p and self.p2p["goals"].get(sid) == p.goal:
                        self.p2p["written"].add(sid)
                elif st.goal != expect_goal:
                    return self.fault("servo", sid=sid, why=f"goal reads {st.goal}, expected {expect_goal} or "
                                                            f"{p.goal} (servo reset or a foreign write)")
            cmd = self._cmd_sps(sid, now)
            glim = self.cfg.grip_hold_load_pct if self.grip.enabled else None
            why = safety.check_servo(st, self.expect_torque[sid], expect_goal, cmd, self.two[sid],
                                     self.cfg.holding_load_pct, now=now, grip_load_pct=glim)
            if why and not (glim and why.startswith("load")):
                return self.fault("servo", sid=sid, why=why)
            if glim and not why and not gripping:        # past R8/R9 with no tip force yet
                why = safety.check_servo(st, self.expect_torque[sid], expect_goal, cmd, self.two[sid],
                                         self.cfg.holding_load_pct, now=now)
            if glim and why:      # grip mode: a load excess may last GRIP_CONFIRM_S (the pads landing at speed)
                if now - self.load_wait.setdefault(sid, now) > GRIP_CONFIRM_S:
                    return self.fault("servo", sid=sid, why=f"{why} for over {GRIP_CONFIRM_S} s (grip mode)")
            else:
                self.load_wait.pop(sid, None)
            enc = L if sid == 1 else R
            if not enc_mode:
                why = safety.check_cross(servo_deg(sid, st.pos), enc, age, cmd)
                if why:
                    return self.fault("cross_check", sid=sid, why=why)
            if gripping:                                 # blocked by the object: grip mode's rules instead of R14
                self.behind_since[sid] = None
                if self.p2p is not None:
                    self.p2p["still_since"].pop(sid, None)
                    self.p2p["t_chain"] = now
                continue
            p2p = self.p2p
            if p2p is not None and p2p["t0"].get(sid) is not None:
                start, g, t0, spd = p2p["start"][sid], p2p["goals"][sid], p2p["t0"][sid], p2p["speed"]
                el = now - t0
                sgn = 1 if g >= start else -1
                progress = (st.pos - start) * sgn
                expect = min(abs(g - start), max(0.0, el - safety.STUCK_AFTER_S) * spd)   # cycle_run.py's R14
                # Ahead mode's slow close (R4): a policy closing while it shears rubs the pads on each other, and the
                # finger runs slower than 150 steps/s without being stuck (2026-11-29, 003L after 150 s of a replayed
                # recording). The stall rule below still catches a finger that stops short.
                rubbing_ok = p2p.get("ahead") and spd <= safety.APPROACH_SPS
                if not rubbing_ok and expect - progress > safety.stuck_tolerance(spd):
                    return self.fault("stuck", sid=sid, why=f"{expect - progress:.0f} steps behind a {spd} steps/s "
                                                            f"move (limit {safety.stuck_tolerance(spd):.0f}, R14)")
                # stall: stopped short of the goal (a blocked finger at any speed; R14's tolerance can exceed a move)
                short = abs(g - st.pos)
                el_stall = now - p2p.get("t_chain", t0)    # ahead mode: re-sends must not restart the stall clock
                if el_stall > 0.3 and abs(st.speed) < safety.DONE_SPS and short > safety.DONE_STEPS:
                    p2p["still_since"].setdefault(sid, now)
                    if now - p2p["still_since"][sid] > STALL_S:
                        return self.fault("stuck", sid=sid, why=f"stalled {short} steps short of its goal for over "
                                                                f"{STALL_S} s during a fast move (R14)")
                else:
                    p2p["still_since"].pop(sid, None)
                # ahead mode, held back: over 4 deg behind its goal on the same side for 0.8 s. A hand holding a
                # finger lets it wobble (never still enough for the stall rule, nor slow enough for a speed test)
                # while the servo pushes up to R9's limit: 003L was held 14 deg open for 7 s with no fault
                # (2026-11-29). Policy strokes flip the side every stroke (~0.24 s), and a full-range move at the
                # speed cap takes under 0.5 s, so neither trips it; the slow close (R4) is the stall rule's.
                held = p2p.setdefault("behind", {})
                err = g - st.pos
                if p2p.get("ahead") and not rubbing_ok and abs(err) > AHEAD_BEHIND_STEPS:
                    side = 1 if err > 0 else -1
                    if held.get(sid, (0,))[0] != side:
                        held[sid] = (side, now)
                    elif now - held[sid][1] > AHEAD_BEHIND_S:
                        return self.fault("stuck", sid=sid, why=f"{abs(err)} steps behind its goal on one side for "
                                                                f"over {AHEAD_BEHIND_S} s (held back)")
                else:
                    held.pop(sid, None)
                continue
            goal = self.planner.last_goal[sid]
            ease = self.ease.get(sid)
            if ease is not None and now <= ease[1]:  # easing back in from past a limit: R17's ease window guards it
                self.behind_since[sid] = None        # (never further out, back inside 36.5 deg by its deadline)
                continue
            if goal is not None:
                behind = abs(goal - st.pos)
                if behind > safety.stuck_tolerance(cmd):
                    if self.behind_since[sid] is None:
                        self.behind_since[sid] = now
                else:
                    self.behind_since[sid] = None
                why = safety.check_stuck(behind, cmd, now - self.behind_since[sid] if self.behind_since[sid] else 0.0)
                if why:
                    return self.fault("stuck", sid=sid, why=why)
        if self.state == ACTIVE and (self.lease_t is None or now - self.lease_t > self.cfg.command_lease_s):
            return self.fault("stale_command", why=f"no target for {now - (self.lease_t or now):.3f} s "
                                                   f"(lease {self.cfg.command_lease_s} s)")
        if len(states) < 2:
            return                                       # a missed reply: no goal writes this cycle (R12 counts)
        opening, shear = self.target_jaw
        if enc_mode:
            for sid, enc in ((1, L), (2, R)):
                st = states[sid]
                self.corr[sid].learn(servo_deg(sid, st.pos), enc, st.load_pct, st.speed, opening, shear)
                why = safety.check_slip(self.corr[sid].value, self.corr[sid].start)
                if why:
                    return self.fault("slip", sid=sid, why=why)
                sp = self.planner.setpoint()
                if sp and not self.p2p and now - self.p2p_end > 0.5:
                    why = self.tracking[sid].feed(now, (sp[0] if sid == 1 else sp[1]) - enc,
                                                  self.planner.last_rate_dps)
                    if why:
                        return self.fault("tracking", sid=sid, why=why)
        if self.cfg.fast_moves == "ahead" and self.state == ACTIVE and not self.pinned:
            fine = gripping or self.grip.share > 0 or self.grip.offset != 0
            self._ahead(now, states, eff, GRIP_RESEND_STEPS if fine else AHEAD_RESEND_STEPS)   # may replace self.p2p
        ap = self.p2p
        if ap is not None and ap.get("ahead") and len(states) == 2:   # at the goal and still: checks as holding
            ap["arrived"] = all(abs(states[sid].pos - ap["goals"][sid]) <= safety.DONE_STEPS and
                                abs(states[sid].speed) < safety.DONE_SPS for sid in (1, 2))
        p2p = self.p2p                                   # read once: move_fast may replace or clear it
        if p2p is not None:
            for sid in (1, 2):
                if sid in p2p["written"] or self.pending[sid] is not None:
                    continue
                if self.state == FAULT:
                    return
                w = GoalWrite(sid, p2p["goals"][sid], p2p["speed"], p2p["acc"])
                p2p["start"].setdefault(sid, states[sid].pos)
                p2p["t0"].setdefault(sid, now)
                if self._xfer(sts.write_goal(w.sid, w.acc, w.goal, w.speed)) is None:
                    self.pending[sid] = w
                else:
                    self.planner.written(w)
                    p2p["written"].add(sid)
                    self.goal_writes += 1
            return
        corr = {sid: self.corr[sid].value for sid in (1, 2)} if enc_mode else {1: 0.0, 2: 0.0}
        target = eff if self.state in (ACTIVE, HOLDING) else None
        for w in self.planner.plan(now, dt, target, corr):
            if self.state == FAULT:
                return
            if self._xfer(sts.write_goal(w.sid, w.acc, w.goal, w.speed)) is None:
                self.pending[w.sid] = w                  # reply missed: the next read settles whether it landed
            else:
                self.planner.written(w)
                self.goal_writes += 1

    def _ahead(self, now: float, states: dict, tgt=None, resend: int = None) -> None:
        """Ahead mode: the streamed target becomes one goal per servo at the speed cap, with the tested acceleration
        for that speed, run on the servo's own profile like move_fast, with every check live (R9 / R13 against this
        speed, R14 against the move, the stall rule across re-sends). A goal is re-sent only when the target moved
        AHEAD_RESEND_STEPS or the speed changes. A close below +3 deg goes at speed to +3 deg on the straight path,
        then at 150 steps/s (R4)."""
        tgt = self.target if tgt is None else tgt
        if tgt is None or len(states) < 2:
            return
        op_t, sh_t = jaw(*tgt)                           # fast goals keep 3.5 deg from the end stop: trim shear first
        op_t = min(op_t, AHEAD_FINGER_LIMIT_DEG)
        room = AHEAD_FINGER_LIMIT_DEG - abs(op_t)
        sh_t = max(-room, min(room, sh_t))
        tgt = (op_t + sh_t, op_t - sh_t)
        m = (servo_deg(1, states[1].pos), servo_deg(2, states[2].pos))
        op_cur, op_tgt = (m[0] + m[1]) / 2, (tgt[0] + tgt[1]) / 2
        cap = min(self.cfg.speed_cap_pct, 100.0 if self.cfg.high_speed else 70.0) / 100.0 * FULL_SPEED
        sps = int(max(1, min(cap, safety.MAX_SPS)))
        A = safety.APPROACH_AT_DEG
        goal_f, speed = tgt, sps
        if op_tgt < A and op_tgt < op_cur - 0.5:         # a close to below +3 deg
            if op_cur > A + 0.5 and sps > safety.APPROACH_SPS:
                k = (op_cur - A) / (op_cur - op_tgt)     # where the straight path reaches +3 deg jaw
                goal_f = (m[0] + (tgt[0] - m[0]) * k, m[1] + (tgt[1] - m[1]) * k)
            else:
                speed = min(sps, safety.APPROACH_SPS)
        slow = speed <= safety.APPROACH_SPS
        acc = acc_for_speed(speed) if slow or not self.cfg.ahead_acc else int(self.cfg.ahead_acc)
        if not slow:                                     # near contact: slow enough to brake before the fingers meet
            speed = min(speed, self._contact_speed(min(op_cur, (goal_f[0] + goal_f[1]) / 2), acc))
        goals = {}
        for sid, finger in ((1, goal_f[0]), (2, goal_f[1])):
            lo, hi = self.limits[sid]
            goals[sid] = max(lo, min(hi, servo_steps(sid, finger)))
        old = self.p2p
        if old is not None and old.get("ahead") and not old.get("stop") and abs(old["speed"] - speed) < 0.2 * speed and \
                all(abs(goals[sid] - old["goals"][sid]) < (resend or AHEAD_RESEND_STEPS) for sid in (1, 2)):
            return                                       # close enough to the goal being run: no re-send
        chain = old if old is not None and old.get("ahead") and not old.get("stop") else None
        self.p2p = {"goals": goals, "speed": speed, "acc": acc, "target": goal_f, "written": set(),
                    "t0": {}, "start": {}, "ahead": True,
                    "still_since": dict(chain["still_since"]) if chain else {},
                    "behind": dict(chain.get("behind", {})) if chain else {},
                    "t_chain": chain.get("t_chain", now) if chain else now}
        self.planner.set_L, self.planner.set_R = goal_f

    def _contact_speed(self, jaw_deg: float, acc: int) -> int:
        """Ahead mode's speed near contact (steps/s): the STS3250 brakes no harder than its acceleration register
        (measured 2026-11-29), so a finger moving at v carries v^2 / 2a on after a reversed goal. Keep that inside the
        jaw's margin above contact (two fingers closing on each other each carry it, and the jaw is their mean), with
        AHEAD_CONTACT_MARGIN_DEG to spare. Example: jaw 8 deg, contact -2.6, acc 140 -> about 1600 steps/s."""
        a_dps2 = acc * 100 * STEP_DEG
        margin = max(0.5, jaw_deg - self.facts.contact_slow_deg - AHEAD_CONTACT_MARGIN_DEG)
        return int(max(safety.APPROACH_SPS, min(safety.MAX_SPS, safety.dps_to_sps((2 * a_dps2 * margin) ** 0.5))))

    def _fault_watch(self) -> None:
        """In FAULT: release anything found torqued, never turn torque on, alarm while a release is not confirmed."""
        if self.release_flag:
            self.release_flag = False
            self._release()
        if self.port is None or self.port.lost:
            self._alarm("the port is lost: the servos may hold their last goal at full strength")
            return
        for sid in (1, 2):
            try:
                st = self._read_state(sid)
            except GripperError:
                st = None
            if st is not None and st.torque:
                r = self._torque_off(sid)
                self.release_result[sid] = r
                self.event("released_again", sid=sid, result=r)
            elif st is not None:
                self.release_result[sid] = "released"
                self.expect_torque[sid] = 0
        if any(v not in RELEASED_OK for v in self.release_result.values()):
            self._alarm(f"release not confirmed {self.release_result}")

    def _alarm(self, what: str) -> None:
        now = time.monotonic()
        if now - self.last_alarm >= 1.0:
            self.last_alarm = now
            self.alarms += 1
            self.say(f"ALARM: {what}. PRESS THE BASE E-STOP (cut 12 V).")
            self.event("alarm", what=what)

    # ================================================================ reads for callers
    def observation(self, now_ns: int = None, window_ns: int = None):
        """The policy's jaw input (grip only; forces are the load-cell add-on's). `window_ns`: None is the 100 ms median."""
        return self.window.observation(now_ns or time.monotonic_ns(), window_ns)

    def observation_at(self, t_ns: int, now_ns: int = None):
        """The jaw input at mapped master time `t_ns` (policy_io.SensorWindow.observation_at), for `align: image`."""
        return self.window.observation_at(t_ns, now_ns or time.monotonic_ns())

    def measured_jaw(self):
        """(opening, shear) from the newest valid encoder sample no older than the stale limit, or None."""
        v = self._valid(max_age_s=self.cfg.stale_feedback_s)
        return None if v is None else jaw(v[0], v[1])

    def status(self) -> dict:
        d = {"name": self.name, "uid": self.uid, "state": self.state, "fault": self.fault_info,
             "release": self.release_result, "cycles": self.cycles, "goal_writes": self.goal_writes,
             "cycle_ms_max": round(self.cycle_ms_max, 1), "role": self.tstatus.role if self.tstatus else None,
             "samples": self.s_count, "clamp": list(self.clamp_flags), "pinned": self.pinned,
             "grip": self.grip.status()}
        m = self.measured_jaw()
        if m:
            d["jaw"] = [round(x, 2) for x in m]
        d["servos"] = {sid: {"pos": st.pos, "deg": round(servo_deg(sid, st.pos), 2), "load": st.load_pct,
                             "temp": st.temp, "volt": st.volt, "torque": st.torque} for sid, st in self.servo.items()}
        return d
