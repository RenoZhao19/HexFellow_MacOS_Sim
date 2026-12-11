"""Both grippers (plan sections 5.3 and 5.9): hands from the mounting file, shear signs, shared faults, and the
policy's observation and targets in policy terms, ordered (left, right).

A fault in one gripper releases the other and latches an `other_hand` fault on it. `fault()` tells the bridge, which
halts the arms.
"""
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from . import runlog
from .config import Mount
from .driver import FAULT, Gripper

SIDES = ("left", "right")


class GripperPair:
    def __init__(self, grippers: List[Gripper], mount: Optional[Mount] = None):
        self.by_uid: Dict[str, Gripper] = {g.uid: g for g in grippers}
        self.mount = mount
        self.lock = threading.Lock()
        self.first_fault: Optional[dict] = None
        self.sent_log = False
        for g in grippers:
            g.on_fault = self._on_fault

    # -------------------------------------------------------------- hands
    def hands(self) -> List[Gripper]:
        """[left, right]. Needs the mounting file: the driver never guesses a hand."""
        if self.mount is None:
            raise ValueError("no mounting file: hand and shear_sign are not set for these grippers")
        out = []
        for side in SIDES:
            uid = [u for u, e in self.mount.entries.items() if e.hand == side and u in self.by_uid]
            if not uid:
                raise ValueError(f"no gripper mounted on the {side} hand")
            out.append(self.by_uid[uid[0]])
        return out

    def shear_sign(self, g: Gripper) -> int:
        return self.mount.entries[g.uid].shear_sign

    # -------------------------------------------------------------- faults
    def _on_fault(self, g: Gripper, info: dict) -> None:
        with self.lock:
            if self.first_fault is None:
                self.first_fault = {"gripper": g.name, **info}
        for other in self.by_uid.values():
            if other is not g and other.state != FAULT:
                other.fault("other_hand", gripper=g.name, cause=info.get("reason"))

    def fault(self) -> Optional[dict]:
        """The first latched fault, or None."""
        return self.first_fault

    def fault_all(self, reason: str, **details) -> None:
        """For the bridge watchdog and other outside causes: release both and latch."""
        for g in self.by_uid.values():
            g.fault(reason, **details)

    def limp(self) -> None:
        for g in self.by_uid.values():
            g.limp()

    def clear_fault(self, jaws_empty: bool) -> None:
        with self.lock:
            self.first_fault = None
        for g in self.by_uid.values():
            g.clear_fault(jaws_empty)

    # -------------------------------------------------------------- lifetime
    def startup(self, jaws_empty: bool) -> dict:
        reps = {}
        for g in self.by_uid.values():
            reps[g.name] = g.startup(jaws_empty)
        why = runlog.not_sent() if any(g.real for g in self.by_uid.values()) else ""
        if why:
            print(f"grippers: this computer's last run log did not reach GitHub: {why}", flush=True)
        return reps

    def shutdown(self) -> None:
        for g in self.by_uid.values():
            g.shutdown()

    def close(self) -> None:
        for g in self.by_uid.values():
            try:
                g.close()
            except Exception as e:
                g.event("close_error", why=repr(e))
        # after the release, in its own process. Read-only runs (status, watch) go along with the next of these.
        if not self.sent_log and any(g.real and g.tried_torque for g in self.by_uid.values()):
            self.sent_log = True
            runlog.launch_sync()

    # -------------------------------------------------------------- policy terms
    def observation(self, now_ns: int = None, window_ns: int = None) -> dict:
        """grip [2, 2] (opening, shear) per hand in policy terms, fresh, age_s, why. Forces are the load-cell
        add-on's (umi_bridge puts them together). `window_ns` is the median window; None is the driver's 100 ms."""
        now_ns = now_ns or time.monotonic_ns()
        grip = np.zeros((2, 2), np.float32)
        fresh, ages, why = True, [], []
        for i, g in enumerate(self.hands()):
            o = g.observation(now_ns) if window_ns is None else g.observation(now_ns, window_ns)
            grip[i] = [o.grip[0], self.shear_sign(g) * o.grip[1]]
            fresh = fresh and o.fresh
            ages.append(o.age_s)
            if o.why:
                why.append(f"{g.name}: {o.why}")
        return {"grip": grip, "fresh": fresh, "age_s": ages, "why": why}

    def observation_at(self, t_ns: int, now_ns: int = None) -> dict:
        """`observation` with every value read at time `t_ns` on the host monotonic clock, for `align: image`."""
        now_ns = now_ns or time.monotonic_ns()
        grip = np.zeros((2, 2), np.float32)
        fresh, ages, why = True, [], []
        for i, g in enumerate(self.hands()):
            o = g.observation_at(int(t_ns), now_ns)
            grip[i] = [o.grip[0], self.shear_sign(g) * o.grip[1]]
            fresh = fresh and o.fresh
            ages.append(o.age_s)
            if o.why:
                why.append(f"{g.name}: {o.why}")
        return {"grip": grip, "fresh": fresh, "age_s": ages, "why": why}

    def measured_grip(self) -> np.ndarray:
        out = np.zeros((2, 2), np.float32)
        for i, g in enumerate(self.hands()):
            m = g.measured_jaw()
            if m is None:
                raise RuntimeError(f"{g.name}: no valid encoder reading")
            out[i] = [m[0], self.shear_sign(g) * m[1]]
        return out

    def set_target(self, grip, t: float = None) -> List[tuple]:
        """grip [2, 2] (opening, shear) per hand in policy terms. Renews each driver's lease. Returns clamp flags."""
        flags = []
        for i, g in enumerate(self.hands()):
            flags.append(g.set_target(float(grip[i][0]), self.shear_sign(g) * float(grip[i][1]), t))
        return flags

    def hold(self) -> None:
        for g in self.by_uid.values():
            g.hold()

    def hold_here(self) -> None:
        for g in self.by_uid.values():
            g.hold_here()

    def unpin(self) -> None:
        for g in self.by_uid.values():
            g.unpin()

    def wait_released(self, timeout_s: float) -> bool:
        """After a fault: wait (bounded) until every gripper has a release result. True if all ran in time."""
        end = time.monotonic() + timeout_s
        for g in self.by_uid.values():
            if not g.release_done.wait(max(0.0, end - time.monotonic())):
                return False
        return True

    def ready(self) -> Optional[str]:
        """None when the servos are ready for a policy run: no fault, both armed or holding, a mounting file."""
        if self.first_fault:
            return f"fault latched: {self.first_fault['gripper']} {self.first_fault['reason']}"
        try:
            hands = self.hands()
        except ValueError as e:
            return str(e)
        for g in hands:
            if g.state not in ("ARMED", "HOLDING", "ACTIVE"):
                return f"{g.name} is {g.state}, not armed"
        return None

    def status(self) -> dict:
        return {"fault": self.first_fault, "grippers": [g.status() for g in self.by_uid.values()]}
