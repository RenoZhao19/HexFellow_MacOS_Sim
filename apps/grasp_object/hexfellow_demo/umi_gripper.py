"""Adapter for the supplied 003L/003R UMI driver. Opening and shear are in degrees."""
from math import isfinite
from time import monotonic, monotonic_ns


class UmiGripper:
    """Use the selected, initialized Gripper and its attached, zeroed LoadCells.

    The panel owns driver startup, mounting, power, and eventual release. While a
    commanded jaw move is pending, poll grasp_feedback() faster than the driver's
    command lease. The 50 Hz pickup loop does this automatically.
    """

    def __init__(self, gripper, loadcells, *, open_deg: float, grasp_deg: float):
        if not all(map(isfinite, (open_deg, grasp_deg))) or not -3 <= grasp_deg < open_deg <= 33:
            raise ValueError("UMI angles must satisfy -3 <= grasp_deg < open_deg <= 33")
        if gripper.uid != loadcells.uid or not gripper.grip.enabled or not loadcells.calibrated:
            raise ValueError("Supply matching UMI hand and calibrated load cells with grip mode enabled")
        self.driver, self.cells = gripper, loadcells
        self.open_deg, self.grasp_deg = open_deg, grasp_deg
        self._pending = self._last_renewal = None
        self._holding = False
        self.closure_requested = False

    @classmethod
    def from_bridge(cls, bridge, side, *, open_deg, grasp_deg):
        """Select a mounted hand from an existing BridgeGrippers without opening another port."""
        if side not in ("left", "right"):
            raise ValueError("Choose a mounted left or right UMI hand")
        reason = bridge.ready()
        if reason:
            raise RuntimeError(reason)
        hand = bridge.pair.hands()[0 if side == "left" else 1]
        return cls(hand, bridge.loadcells[hand.uid], open_deg=open_deg, grasp_deg=grasp_deg)

    def _state(self):
        state = self.driver.status()
        if state["fault"] or state["state"] not in ("ARMED", "ACTIVE", "HOLDING"):
            raise RuntimeError(f"UMI hand {state['state']}: {state['fault']}")
        if state["pinned"]:
            raise RuntimeError("UMI hand pinned by operator")
        return state

    def _sample(self):
        status = self._state()
        now_ns = monotonic_ns()
        jaw = self.driver.observation(now_ns)
        if not jaw.fresh or not isfinite(jaw.age_s):
            raise RuntimeError("Stale UMI jaw encoder feedback")
        tips = self.cells.grip_force(now_ns)
        if tips is None or not all(map(isfinite, tips)):
            raise RuntimeError("Missing calibrated UMI fingertip forces")
        with self.cells.lock:
            force_sample = self.cells.last_force
        if force_sample is None:
            raise RuntimeError("Missing UMI force timestamp")
        force_time = force_sample[0] * 1e-9
        encoder_time = now_ns * 1e-9 - jaw.age_s
        stamp = min(force_time, encoder_time)
        now = monotonic()
        if not (0 <= now - force_time <= 0.05 and 0 <= now - encoder_time <= 0.05
                and isfinite(jaw.grip[0])):
            raise RuntimeError("Invalid or stale UMI contact measurements")
        grip = status["grip"]
        contact = bool(grip["contact"])
        if contact:
            updated = self.driver.grip.last_t
            if not grip["force_ok"] or updated is None or not 0 <= now - updated <= 0.1:
                raise RuntimeError("Stale UMI grip-control contact state")
            stamp = min(stamp, updated)
        return stamp, contact, float(jaw.grip[0])

    def _send(self, angle):
        self._last_renewal = monotonic()
        self.driver.set_target(angle, 0.0)  # board zero shear is also zero in policy axes

    def _start(self, angle):
        self._sample()
        self._pending = angle
        self._holding = False
        self._send(angle)

    def open(self):
        self._start(self.open_deg)

    def close(self):
        if self._pending == self.open_deg:
            raise RuntimeError("UMI hand has not reached the commanded opening")
        self.closure_requested = True
        self._start(self.grasp_deg)

    def grasp_feedback(self):
        stamp, contact, measured_deg = self._sample()
        if self._pending is not None:
            if monotonic() - self._last_renewal >= self.driver.cfg.command_lease_s:
                raise RuntimeError("UMI jaw command lease expired")
            closing = self._pending == self.grasp_deg
            arrived = contact if closing else abs(measured_deg - self.open_deg) <= 0.5
            if arrived:
                # Driver HOLDING maintains this target including force-limited grip.
                self.driver.hold()
                self._holding = closing
                self._pending = None
            else:
                self._send(self._pending)
        return stamp, contact

    def stop_motion(self):
        """Keep a confirmed grip; pin any interrupted or unconfirmed jaw move in place."""
        try:
            if self._holding and self._sample()[1]:
                self.driver.hold()
                return
        except (RuntimeError, ValueError):
            pass  # If feedback is lost, pin if the driver's own fault hasn't already released.
        if self.driver.state in ("ARMED", "ACTIVE", "HOLDING"):
            self.driver.hold_here()
        self._holding = False
        self._pending = None
