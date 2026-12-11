"""Run the supplied UMI host driver on its software board inside a temporary run."""

import shutil
import sys
from contextlib import contextmanager
from math import dist
from time import monotonic, sleep


@contextmanager
def software_hand(archive, side, output):
    # The driver's runlog resolves its root relative to its package. This keeps
    # its host record, calibration, and all device logs inside the rehearsal.
    vendor = output / "vendor"
    vendor.mkdir()
    local_zip = shutil.copyfile(archive, vendor / "umi_gripper_driver.zip")
    sys.path.insert(0, str(local_zip))
    try:
        from umi_gripper_driver.config import DriverConfig
        from umi_gripper_driver.driver import Gripper
        from umi_gripper_driver.facts import by_name
        from umi_gripper_driver.loadcells import LoadCells
        from umi_gripper_driver.sim_board import SimBoard, SimTransport, SimWorld
    finally:
        sys.path.remove(str(local_zip))

    from .umi_gripper import UmiGripper

    facts = by_name("003R" if side == "right" else "003L")
    config = DriverConfig(state_dir=str(output / "umi_state"), grip=True,
                          contact_check_at_startup=False).validate()
    board = SimBoard(SimWorld(), facts, start_opening=17)
    driver = Gripper(facts, config, lambda: SimTransport(board),
                     str(output / "umi_log"), allow_torque=True)
    cells = LoadCells(facts.uid, config.state_dir).attach(driver)
    driver.grip.force = cells.grip_force
    try:
        driver.startup(jaws_empty=True)
        # With the simulated jaws empty, run the driver's own calibration.
        for attempt in range(2):
            cells.zero_by_hand()
            deadline = monotonic() + 6
            while monotonic() < deadline and cells.zero.mode:
                sleep(0.02)
            if cells.calibrated:
                break
        if not cells.calibrated:
            raise RuntimeError(f"UMI simulated load-cell zero failed: {cells.zero.message}")
        deadline = monotonic() + 1
        while cells.grip_force() is None and monotonic() < deadline:
            sleep(0.01)
        # Only these simulated jaw angles and object parameters are supplied here.
        hand = UmiGripper(driver, cells, open_deg=17.0, grasp_deg=11.5)
        yield _BottleAtPinch(hand, board)
    finally:
        try:
            driver.close()
        finally:
            board.close()


class _BottleAtPinch:
    """The native arm's rigid test scene places the bottle between simulated pads."""

    def __init__(self, hand, board):
        self.hand, self.board = hand, board
        self.pinch = self.bottle = None
        self.grasped = False

    def open(self):
        self.hand.open()

    def close(self):
        if dist(self.pinch, self.bottle) < 0.005:
            with self.board.lock:
                self.board.switches["object"] = {"jaw": 12.0, "n_per_deg": 1.0, "extra_n": 0.4}
        self.hand.close()

    def stop_motion(self):
        self.hand.stop_motion()

    def grasp_feedback(self):
        stamp, self.grasped = self.hand.grasp_feedback()
        return stamp, self.grasped

    def opening_deg(self):
        jaw = self.hand.driver.measured_jaw()
        return None if jaw is None else jaw[0]
