"""The only module that knows both the bridge (`loop.BridgeLoop`) and the UMI gripper driver (plan section 5.9).

`BridgeGrippers` wraps a `umi_gripper.pair.GripperPair` for the bridge loop:

- `observation()`  grip [2, 2] from the servo driver, force [2, 2] and force_hist [2, 2, 12] from the load-cell add-on,
  in policy terms; `fresh` (the jaw readings; the load cells share their stream), `why`
- `measured_grip()` [4], where the fingers are, so the executor starts there
- `set_target(grip [4], t)`  every control tick: the lease. Clamping happens in the driver.
- `fault()`  the first latched fault, or None; the loop halts the arms on one
- `freeze(reason)`  for the bridge watchdog, called after the arms are halted: latches a fault on both grippers and
  waits at most 0.15 s for their releases. By the handoff's rule (prevailing over the plan) every fault RELEASES.
- `hold()`, `hold_here()`  end of a run; the run's freeze button

`UMI_EXECUTOR_LIMITS` tightens the executor for a UMI run (decisions 7-9). `LoopConfig.validate` refuses a `limits`
entry looser than these when `grip_source == "umi"`.

`open_grippers` builds both grippers with absolute paths for `scripts/robot_run.py`: the real ports, or Hunter's
software boards (`sim=True`) with their own state folder, so a rehearsal never touches the real mounting file or zeros.
"""
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np

UMI_EXECUTOR_LIMITS = dict(opening_range=(-3.0, 33.0), shear_range=(-35.0, 35.0), max_grip_speed=246.0)
STALE_STOP_STEPS = 3                   # decision 10: skip a stale step, stop after 3 in a row
ZERO_SETTLE_S = 2.0                    # handoff startup step 8: open, empty and still for 2 s or more, then zero


def looser_than_umi(limits: dict) -> list:
    """Names of `limits` entries looser than UMI_EXECUTOR_LIMITS (None counts as looser: it disables a limit)."""
    bad = []
    for k, v in limits.items():
        if k not in UMI_EXECUTOR_LIMITS:
            continue
        u = UMI_EXECUTOR_LIMITS[k]
        if v is None:
            bad.append(k)
        elif k == "max_grip_speed":
            if float(v) > u:
                bad.append(k)
        elif float(v[0]) < u[0] or float(v[1]) > u[1]:
            bad.append(k)
    return bad


class BridgeGrippers:
    """The servo driver's pair plus the load-cell add-on (`loadcells.LoadCells` per gripper UID)."""

    def __init__(self, pair, loadcells: dict, sim_boards: list = None, mcap=None):
        self.pair = pair
        self.loadcells = loadcells
        self.sim_boards = list(sim_boards or [])
        self.mcap = mcap                       # umi_gripper.record.McapLog: sensors (via the load cells) and targets
        # The jaw median and force mean window of `observation()`. None is the driver's 100 ms, one 10 Hz policy step.
        # The bridge loop sets 50 ms for a 20 Hz policy, as its data was converted (docs/data.md § Action rate).
        self.window_ns = None

    def observation(self, t_ns: int = None) -> dict:
        """`t_ns` (host monotonic ns) asks for every value at that time, for `align: image` (docs/data.md § Image-time
        alignment): linear between the sensor samples around it, with no median or mean. None is the default input."""
        w = self.window_ns
        obs = (self.pair.observation() if w is None else self.pair.observation(window_ns=w)) if t_ns is None else self.pair.observation_at(t_ns)
        force = np.zeros((2, 2), np.float32)
        hist = np.zeros((2, 2, 12), np.float32)
        for i, g in enumerate(self.pair.hands()):
            lc = self.loadcells.get(g.uid)
            if lc is None:
                obs["fresh"] = False
                obs["why"].append(f"{g.name}: no load cells attached")
                continue
            f, fh, why = (lc.forces() if w is None else lc.forces(window_ns=w)) if t_ns is None else lc.forces_at(int(t_ns))
            force[i], hist[i] = f, fh
            if why:
                obs["fresh"] = False
                obs["why"].append(f"{g.name}: {why}")
        obs["force"], obs["force_hist"] = force, hist
        return obs

    def covers(self, t_ns: int) -> bool:
        """True when the encoder and the force stream of both grippers each have a sample at or after `t_ns`, so
        `observation(t_ns)` reads between two samples and holds nothing. The image-time tick waits for this."""
        for g in self.pair.hands():
            lc = self.loadcells.get(g.uid)
            if lc is None:
                return False
            with g.window.lock:
                enc = next((s.t_ns for s in reversed(g.window.ring) if s.L is not None and s.R is not None), None)
            with lc.lock:
                force = lc.ring[-1][0] if lc.ring else None
            if enc is None or force is None or enc < t_ns or force < t_ns:
                return False
        return True

    def measured_grip(self) -> np.ndarray:
        return self.pair.measured_grip().reshape(4).astype(np.float64)

    def set_target(self, grip, t: float = None):
        g = np.asarray(grip, np.float64).reshape(2, 2)
        if self.mcap is not None:              # the command as sent, policy terms, beside the sensors
            for side, (o, s) in zip(("left", "right"), g):
                self.mcap.write(f"/{side}/grip_target", {"openingDeg": float(o), "shearDeg": float(s)})
        return self.pair.set_target(g, t)

    def fault(self) -> Optional[dict]:
        return self.pair.fault()

    def freeze(self, reason: str = "bridge_watchdog", wait_s: float = 0.15) -> bool:
        """Latch a fault on both grippers (each releases on its own loop thread), then wait at most `wait_s` for the
        releases, so a watchdog exit that follows does not leave one gripper torqued. True if both released in time.
        If the process is killed before, the servos hold their last goal (no firmware watchdog): cut 12 V."""
        self.pair.fault_all(reason)           # fault() resets each gripper's release_done when it latches
        return self.pair.wait_released(wait_s) if wait_s > 0 else False

    def start_run(self) -> None:
        self.pair.unpin()

    def hold(self) -> None:
        self.pair.hold()

    def hold_here(self) -> None:
        self.pair.hold_here()

    def connect(self) -> None:
        """Open both ports read-only: sensor records flow (the page's live view), torque stays off."""
        for g in self.pair.by_uid.values():
            g.connect()

    def startup(self, jaws_empty: bool) -> dict:
        """Torque on for both (the person confirmed the jaws are empty and the e-stop is in reach), then a fresh
        load-cell zero on each gripper: the handoff's startup step 8, "hold open, empty and still for 2 s or more and
        zero the load cells". So any computer can run the robot with no saved zero. A failed zero keeps the last one
        saved on this machine, if any, and says why; `ready()` then names what is missing."""
        reps = self.pair.startup(jaws_empty)
        if jaws_empty:
            time.sleep(ZERO_SETTLE_S)
            reps["zeros"] = {lc.name: self._zero(lc) for lc in self.loadcells.values()}
            for name, msg in reps["zeros"].items():
                print(f"gripper {name}: {msg}", flush=True)
        return reps

    @staticmethod
    def _zero(lc) -> str:
        """One zero by hand, retried once (a touch or a noisy second). Returns the load cells' message."""
        for _ in range(2):
            lc.zero_by_hand()
            t0 = time.monotonic()
            while lc.zero.mode and time.monotonic() - t0 < 4:
                time.sleep(0.05)
            if lc.zero.message.startswith("Zeroed"):
                break
        return lc.zero.message

    def close(self) -> None:
        """Release and close both grippers (torque off, confirmed), then the sim boards if any. Safe to call twice."""
        self.pair.close()
        for b in self.sim_boards:
            b.close()
        self.sim_boards = []
        if self.mcap is not None:
            self.mcap.close()                  # closing twice is a no-op

    def ready(self) -> Optional[str]:
        """None when a policy run may start: the servos are ready, and each gripper's load cells have a zero (the
        policy needs real forces). A missing zero never touches servo control; it only refuses the run."""
        why = self.pair.ready()
        if why:
            return why
        for g in self.pair.hands():
            lc = self.loadcells.get(g.uid)
            if lc is None or not lc.calibrated:
                return (f"{g.name} has no load-cell zero: turn torque on with the jaws empty (it zeroes at startup), "
                        "or press Zero forces on the page")
        return None


def open_grippers(repo, run_dir, sim: bool = False, config_path: str = None, auto_zero: bool = False,
                  **overrides) -> BridgeGrippers:
    """Both UMI grippers behind one `BridgeGrippers`, not yet started (torque stays off until `startup`).

    Real: each gripper's port is found by its UID. The mounting comes from the repo's `configs/umi_mount.json`
    (`config.mount_path`; a `mount.json` in the state folder overrides it), and the load-cell zeros are taken at
    startup and kept in `<repo>/runs/umi_gripper/state`. With `sim`, Hunter's software boards stand in, with their own state folder
    `<repo>/runs/umi_gripper/sim_state` and a sim mounting file (003L left, 003R right, shear sign +1).
    `overrides` are DriverConfig fields, such as speed_cap_pct or grip; a value that loosens a limit is refused.
    `auto_zero` re-zeroes each gripper's load cells automatically after a touch (loadcells.LoadCells._auto_zero).
    With no mounting file the grippers still open (watch, torque on); a policy run is refused until it exists.

    Example: open_grippers(Path("/home/sharpa/henry-policy"), "runs/robot_run/x/grippers", sim=True,
    speed_cap_pct=30.0) -> BridgeGrippers with two Gripper objects in state INIT.
    """
    from .umi_gripper import config, driver, facts, loadcells, pair, port, sim_board

    repo = Path(repo).resolve()
    state = repo / "runs" / "umi_gripper" / ("sim_state" if sim else "state")
    if sim:
        state.mkdir(parents=True, exist_ok=True)
        json.dump({"recorded_by": "sim", "date": time.strftime("%Y-%m-%d"),
                   "grippers": {u: {"hand": "left" if f.name == "003L" else "right", "shear_sign": 1}
                                for u, f in facts.GRIPPERS.items()}}, open(state / "mount.json", "w"))
        overrides.setdefault("contact_check_at_startup", False)
    cfg = config.DriverConfig.load(config_path, state_dir=str(state), **overrides)
    os.makedirs(run_dir, exist_ok=True)
    world = sim_board.SimWorld() if sim else None
    grips, boards = [], []
    for f in facts.GRIPPERS.values():
        if sim:
            b = sim_board.SimBoard(world, f, start_opening=15.0)
            boards.append(b)
            transport = (lambda b=b: sim_board.SimTransport(b))
        else:
            path = port.find_port(f.uid)
            transport = (lambda path=path: port.TtyTransport(path))
        grips.append(driver.Gripper(f, cfg, transport, str(run_dir), allow_torque=True))
    try:                                       # mount.json is needed for a policy run, not to watch or for torque on;
        mount = config.require_mount(cfg.state_dir, [g.uid for g in grips])
    except ValueError:                         # without it, ready() refuses the run and says why
        mount = None
    p = pair.GripperPair(grips, mount)
    spans = str(repo / "configs" / "gripper_spans.json")
    log = None
    if mount is not None:                      # Hunter's MCAP log: each hand's sensor records, recording format
        try:
            from .umi_gripper.record import McapLog
            log = McapLog(os.path.join(str(run_dir), "grippers.mcap"))
        except ImportError as e:               # a log must never stop the grippers: go on without it, say so once
            print(f"grippers: no MCAP log ({e}); install mcap==1.6.0 (scripts/setup_hw_env.py)", flush=True)
    hand = {u: e.hand for u, e in mount.entries.items()} if mount else {}
    cells = {g.uid: loadcells.LoadCells(g.uid, cfg.state_dir, spans, mcap=log, side=hand.get(g.uid)).attach(g)
             for g in grips}
    for g in grips:                            # grip mode reads the tips; robot runs re-zero them automatically
        g.grip.force = cells[g.uid].grip_force
        cells[g.uid].auto = auto_zero
    return BridgeGrippers(p, cells, boards, mcap=log)
