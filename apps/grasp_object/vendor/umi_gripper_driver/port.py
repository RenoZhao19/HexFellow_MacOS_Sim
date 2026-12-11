"""One gripper's link (plan sections 3.5 and 5.1): finding it by UID, an exclusive tty, the one reader thread, and
servo transactions with at most one request outstanding.

A `Transport` moves bytes: `TtyTransport` for a real board, `sim_board.SimTransport` for the software board. The
reader and the transaction code are the same for both, so a sim run exercises the real parser and matching.
"""
import fcntl
import glob
import os
import queue
import subprocess
import sys
import termios
import threading
import time
from typing import Callable, Dict, Optional, Tuple

from . import frames, sts

LINUX_BY_ID = "/dev/serial/by-id/usb-Gradient_Robotics_UMI_gripper_{uid}-if00"
REPLY_WAIT_S = 0.020                   # wait for the F frame of the one outstanding request (3-5 ms typical)
LATE_WAIT_S = 0.025                    # after a timeout, wait for the late F (then discard it) or give up.
                                       # The plan says 100 ms; that alone would break the 60 ms cycle rule on
                                       # the first missed reply, which R12 allows twice in a row.
COMMANDS = (b"MUTE", b"NULL")          # the only 4-byte board commands the driver may send


class PortLost(Exception):
    """The tty failed or vanished. The driver never reconnects by itself."""


def find_port(uid: str) -> str:
    """The tty of the gripper with this USB serial number (= UID). Linux: /dev/serial/by-id. macOS: ioreg."""
    if sys.platform.startswith("linux"):
        p = LINUX_BY_ID.format(uid=uid)
        if os.path.exists(p):
            return p
        hits = glob.glob(f"/dev/serial/by-id/*{uid}*")
        if len(hits) == 1:
            return hits[0]
        raise FileNotFoundError(f"gripper {uid} not found under /dev/serial/by-id")
    if sys.platform == "darwin":
        out = subprocess.run(["ioreg", "-r", "-c", "IOUSBHostDevice", "-n", "UMI gripper", "-l", "-w0"],
                             capture_output=True, timeout=10).stdout.decode("utf-8", errors="replace")
        serial = None
        for ln in out.splitlines():
            if '"USB Serial Number" =' in ln:
                serial = ln.split('"')[3]
            elif '"IOCalloutDevice" =' in ln and serial == uid:
                return ln.split('"')[3]
        raise FileNotFoundError(f"gripper {uid} not found on USB")
    raise OSError(f"finding grippers on {sys.platform} is not supported")


class TtyTransport:
    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self.fd, termios.TIOCEXCL)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self.fd)
            raise RuntimeError(f"another process has this gripper ({path})")
        a = termios.tcgetattr(self.fd)
        a[0] = a[1] = a[3] = 0
        a[2] |= termios.CLOCAL | termios.CREAD
        termios.tcsetattr(self.fd, termios.TCSANOW, a)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

    def read(self) -> bytes:
        try:
            return os.read(self.fd, 4096)
        except BlockingIOError:
            return b""

    def write(self, data: bytes) -> int:
        return os.write(self.fd, data)

    def wait(self, timeout: float) -> None:
        import select
        select.select([self.fd], [], [], timeout)

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


class Port:
    """Owns one transport. Callers on other threads never read the tty; they get frames through callbacks."""

    def __init__(self, transport, uid: str, limits: Dict[int, Tuple[int, int]], read_only: bool = True,
                 rawlog=None, on_s: Callable = None, on_t: Callable = None, on_m: Callable = None,
                 on_lost: Callable = None):
        self.t = transport
        self.uid = uid
        self.limits = limits
        self.read_only = read_only
        self.rawlog = rawlog
        self.on_s, self.on_t, self.on_m = on_s or (lambda *a: None), on_t or (lambda *a: None), on_m or (lambda *a: None)
        self.on_lost = on_lost or (lambda why: None)
        self.parser = frames.Parser()
        self.replies: "queue.Queue[bytes]" = queue.Queue()
        self.req_lock = threading.Lock()       # one request outstanding
        self.awaiting = False
        self.discard_late = 0                  # late F frames still to throw away
        self.first_request_sent = False
        self.lost: Optional[str] = None
        self.stats = {"requests": 0, "missed": 0, "late_discarded": 0, "early_discarded": 0, "rtt_ms": []}
        self.stop = threading.Event()
        self.reader = threading.Thread(target=self._reader, name=f"umi-reader-{uid[:8]}", daemon=True)
        self.reader.start()

    # -------------------------------------------------------------- reader thread: the only reader of the tty
    def _reader(self) -> None:
        while not self.stop.is_set():
            try:
                data = self.t.read()
            except OSError as e:
                self._lose(f"read failed: {e}")
                return
            if not data:
                if hasattr(self.t, "wait"):
                    self.t.wait(0.002)
                else:
                    time.sleep(0.001)
                continue
            now = time.monotonic_ns()
            if self.rawlog:
                self.rawlog.write(now, 0, data)
            for f in self.parser.feed(data):
                try:
                    self._route(f, now)
                except Exception as e:             # a bad callback must not kill the reader
                    sys.stderr.write(f"umi_gripper {self.uid[:8]}: frame handler error: {e!r}\n")

    def _route(self, f: frames.Frame, now: int) -> None:
        if f.kind == "S":
            r = frames.decode_s(f)
            if r:
                self.on_s(r, now)
        elif f.kind == "T":
            t = frames.decode_t(f)
            if t:
                self.on_t(t, now)
        elif f.kind == "M":
            m = frames.decode_m(f)
            if m:
                self.on_m(m, now)
        elif f.kind == "F":
            heard = frames.decode_f(f)
            if not self.first_request_sent:
                self.stats["early_discarded"] += 1     # old replies from before this connection
            elif self.discard_late:
                self.discard_late -= 1
                self.stats["late_discarded"] += 1
            elif self.awaiting:
                self.replies.put(heard)
            else:
                self.stats["late_discarded"] += 1

    def _lose(self, why: str) -> None:
        if self.lost is None:
            self.lost = why
            self.on_lost(why)

    # -------------------------------------------------------------- writes
    def _send(self, data: bytes) -> None:
        """One os.write per request, checked: a split write could leave a half packet in the board's parser."""
        if self.lost:
            raise PortLost(self.lost)
        try:
            n = self.t.write(data)
        except OSError as e:
            self._lose(f"write failed: {e}")
            raise PortLost(self.lost)
        if self.rawlog:
            self.rawlog.write(time.monotonic_ns(), 1, data)
        if n != len(data):
            self._lose(f"short write ({n} of {len(data)} bytes)")
            raise PortLost(self.lost)

    def transact(self, pkt: bytes) -> Tuple[int, bytes]:
        """Send one STS packet through SRV> and return (error byte, data). Raises sts.Refused (nothing sent),
        sts.Missed (one missed reply) or PortLost."""
        sts.check_allowed(pkt, self.limits, self.read_only)
        wrapped = sts.wrap_srv(pkt)
        with self.req_lock:
            self._settle_late()
            while not self.replies.empty():
                self.replies.get_nowait()
            self.awaiting = True
            t0 = time.monotonic()
            try:
                self.first_request_sent = True
                self._send(wrapped)
                self.stats["requests"] += 1
                try:
                    heard = self.replies.get(timeout=REPLY_WAIT_S)
                except queue.Empty:
                    self.discard_late += 1
                    self.stats["missed"] += 1
                    raise sts.Missed(f"no F frame within {REPLY_WAIT_S * 1000:.0f} ms")
            finally:
                self.awaiting = False
            self.stats["rtt_ms"] = (self.stats["rtt_ms"] + [(time.monotonic() - t0) * 1000])[-200:]
        try:
            return sts.parse_reply(heard, sts.packet_id(pkt), sts.reply_count(pkt))
        except sts.Missed:
            self.stats["missed"] += 1
            raise

    def _settle_late(self) -> None:
        """After a timeout, wait for the late F (discarded by the reader) or 100 ms, so it can't answer this request."""
        if self.discard_late:
            end = time.monotonic() + LATE_WAIT_S
            while self.discard_late and time.monotonic() < end and not self.lost:
                time.sleep(0.002)
            self.discard_late = 0

    def command(self, cmd: bytes) -> None:
        """A 4-byte board command: only MUTE (camera mapping) and NULL (amplifier self-test)."""
        if cmd not in COMMANDS:
            raise sts.Refused(f"board command {cmd!r} (only {', '.join(c.decode() for c in COMMANDS)})")
        with self.req_lock:
            self._send(cmd)

    def close(self) -> None:
        self.stop.set()
        self.reader.join(timeout=1.0)
        self.t.close()
