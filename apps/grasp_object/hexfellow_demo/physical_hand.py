"""One mounted physical UMI hand, addressed by the vendor's USB UID."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

from .umi_gripper import UmiGripper


@dataclass(frozen=True)
class HandSettings:
    state_dir: Path
    open_deg: float
    grasp_deg: float

    def __post_init__(self):
        if not all(type(a) in (int, float) and isfinite(a) for a in (self.open_deg, self.grasp_deg)):
            raise ValueError("Supply measured UMI open_deg and grasp_deg")
        if not -3 <= self.grasp_deg < self.open_deg <= 33:
            raise ValueError("Expected -3 <= grasp_deg < open_deg <= 33")


def mounted_hand(settings, side):
    from vendor.umi_gripper_driver.config import load_mount
    from vendor.umi_gripper_driver.facts import GRIPPERS

    mount = load_mount(str(settings.state_dir))
    for uid, entry in mount.entries.items():
        if entry.hand == side:
            return GRIPPERS[uid]
    raise ValueError(f"No UMI hand recorded on the {side} arm in the mount file")


def _zero_empty_jaws(cells):
    old = cells.zero.zero
    cells.zero_by_hand()
    deadline = monotonic() + 6.0
    while cells.zero.mode and monotonic() < deadline:
        sleep(.02)
    if cells.zero.mode or cells.zero.zero is old or not cells.calibrated:
        raise RuntimeError(f"UMI empty-jaw tare failed: {cells.zero.message}")
    # The force reader needs new samples acquired under the new zero.
    while cells.grip_force() is None and monotonic() < deadline:
        sleep(.01)
    if cells.grip_force() is None:
        raise RuntimeError("No fresh UMI forces after tare")


@contextmanager
def physical_hand(settings, side, output, *, jaws_empty, cancel=None):
    from vendor.umi_gripper_driver.config import DriverConfig
    from vendor.umi_gripper_driver.driver import Gripper
    from vendor.umi_gripper_driver.loadcells import LoadCells
    from vendor.umi_gripper_driver.port import TtyTransport, find_port

    if jaws_empty is not True:
        raise ValueError("Confirm the empty jaws before physical hand startup")
    facts = mounted_hand(settings, side)
    path = find_port(facts.uid)
    cfg = DriverConfig(state_dir=str(settings.state_dir), grip=True).validate()
    driver = Gripper(facts, cfg, lambda: TtyTransport(path), str(output), allow_torque=True)
    startup_done = Event()

    def watch_startup():
        # Vendor startup owns the empty-jaw contact motion. Its fault handler
        # interrupts that motion and performs its normal torque-off sequence.
        while not startup_done.wait(.02):
            if cancel.is_set() and driver.state in ("ARMED", "ACTIVE", "HOLDING"):
                driver.fault("operator_stop", why="Empty-jaw startup cancelled")
                return

    watch = Thread(target=watch_startup, name="umi-startup-stop") if cancel is not None else None
    try:
        cells = LoadCells(facts.uid, cfg.state_dir).attach(driver)
        driver.grip.force = cells.grip_force
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Cancelled before UMI startup")
        if watch:
            watch.start()
        # Vendor startup verifies the board/servos and moves the empty jaws for its contact check.
        driver.startup(jaws_empty=jaws_empty)
        _zero_empty_jaws(cells)
        startup_done.set()
        if watch:
            watch.join()
            if cancel.is_set():
                raise RuntimeError("Cancelled during UMI startup")
        yield UmiGripper(driver, cells, open_deg=settings.open_deg, grasp_deg=settings.grasp_deg)
    finally:
        startup_done.set()
        if watch and watch.ident is not None:
            watch.join()
        driver.close()
