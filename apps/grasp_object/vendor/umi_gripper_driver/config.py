"""DriverConfig and the mounting file (plan section 5.2). Unknown keys are refused. A value that loosens a limit is
refused. Fault behaviour is not config: every fault releases (safety.FAULT_ACTION)."""
import dataclasses
import json
import os
from dataclasses import dataclass
from typing import Dict

from .facts import GRIPPERS

DEFAULT_STATE_DIR = os.path.join("runs", "umi_gripper", "state")


@dataclass
class DriverConfig:
    speed_cap_pct: float = 9.0           # 30 deg/s in track mode (Hunter, 2026-11-30; was 1.25 = 4.4 deg/s). Refuse above
                                         # 70, or above 100 with high_speed (R5)
    high_speed: bool = False             # opt-in past the long-tested range: speed_cap_pct up to 100 and fast-move
                                         # acceleration up to 254 (tested 2026-11-28, free air, 10 cycles each)
    position_source: str = "servo"       # "servo" or "encoder" (plan 3.8)
    fast_moves: str = "off"              # "off": track mode, streamed targets at most 30 deg/s. "ahead": each streamed
                                         # target becomes one goal per servo at the speed cap (driver._ahead)
    ahead_acc: int = 0                   # ahead mode's acceleration register (x100 steps/s^2): 0 = the tested pair
                                         # for the speed (facts.acc_for_speed); up to 150, or 254 with high_speed. The
                                         # STS3250 brakes at this rate too (measured 2026-11-29), so it sets the pace
    command_lease_s: float = 0.1         # refuse above 0.1
    stale_feedback_s: float = 0.15       # refuse above 0.15 (R18)
    holding_load_pct: float = 15.0       # refuse above 15 (R8, R21)
    loop_period_s: float = 0.02          # refuse above 0.03
    state_dir: str = DEFAULT_STATE_DIR
    contact_check_at_startup: bool = True   # the handoff's startup step 7 (slow close to contact); see driver.startup
    grip: bool = False                   # grip mode (grip.py): squeeze objects, limited by the load cells
    grip_force_max_n: float = 8.0        # the squeeze is cut above this mean tip force; refuse above 10
    grip_force_fault_n: float = 12.0     # a tip force over this for 3 samples is a fault; refuse above 15
    grip_hold_load_pct: float = 50.0     # servo load allowed while in contact; refuse above 60 (003L reached 42 % at
                                         # 11 N landing on an object, 2026-11-29)
    grip_max_s: float = 60.0             # longest contact; refuse above 120

    def validate(self) -> "DriverConfig":
        bad = []
        top = 100 if self.high_speed else 70
        if not 0 < self.speed_cap_pct <= top:
            bad.append(f"speed_cap_pct {self.speed_cap_pct} (0 < x <= {top}"
                       f"{'' if self.high_speed else '; up to 100 only with high_speed'})")
        if self.position_source not in ("servo", "encoder"):
            bad.append(f"position_source {self.position_source!r} (servo or encoder)")
        if self.fast_moves not in ("off", "ahead"):
            bad.append(f"fast_moves {self.fast_moves!r} (off or ahead)")
        if self.fast_moves == "ahead" and self.position_source != "servo":
            bad.append("fast_moves 'ahead' is servo-driven only (position_source servo)")
        acc_top = 254 if self.high_speed else 150
        if not 0 <= self.ahead_acc <= acc_top:
            bad.append(f"ahead_acc {self.ahead_acc} (0 = tested pair, else 1-{acc_top}"
                       f"{'' if self.high_speed else '; up to 254 only with high_speed'})")
        if not 0 < self.command_lease_s <= 0.1:
            bad.append(f"command_lease_s {self.command_lease_s} (0 < x <= 0.1)")
        if not 0 < self.stale_feedback_s <= 0.15:
            bad.append(f"stale_feedback_s {self.stale_feedback_s} (0 < x <= 0.15)")
        if not 0 < self.holding_load_pct <= 15:
            bad.append(f"holding_load_pct {self.holding_load_pct} (0 < x <= 15)")
        if not 0 < self.loop_period_s <= 0.03:
            bad.append(f"loop_period_s {self.loop_period_s} (0 < x <= 0.03)")
        if not 0 < self.grip_force_max_n <= 10:
            bad.append(f"grip_force_max_n {self.grip_force_max_n} (0 < x <= 10)")
        if not self.grip_force_max_n < self.grip_force_fault_n <= 15:
            bad.append(f"grip_force_fault_n {self.grip_force_fault_n} (grip_force_max_n < x <= 15)")
        if not 0 < self.grip_hold_load_pct <= 60:
            bad.append(f"grip_hold_load_pct {self.grip_hold_load_pct} (0 < x <= 60)")
        if not 0 < self.grip_max_s <= 120:
            bad.append(f"grip_max_s {self.grip_max_s} (0 < x <= 120)")
        if bad:
            raise ValueError("refused gripper config: " + "; ".join(bad))
        return self

    @staticmethod
    def load(path: str = None, **overrides) -> "DriverConfig":
        j = json.load(open(path)) if path else {}
        j.update(overrides)
        names = {f.name for f in dataclasses.fields(DriverConfig)}
        unknown = sorted(set(j) - names)
        if unknown:
            raise ValueError(f"refused gripper config: unknown keys {unknown}")
        return DriverConfig(**j).validate()


@dataclass
class MountEntry:
    hand: str                            # "left" or "right"
    shear_sign: int                      # policy shear = shear_sign * board shear


@dataclass
class Mount:
    entries: Dict[str, MountEntry]
    recorded_by: str
    date: str


# The robot's mounting is a fact of the robot, not of the computer driving it, so it is in git.
REPO_MOUNT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, os.pardir, "configs",
                          "umi_mount.json")


def mount_path(state_dir: str) -> str:
    """The mounting file a run uses: `<state_dir>/mount.json` if this machine has one (another robot, or the sim),
    else the repo's `configs/umi_mount.json`.

    Example: mount_path("runs/umi_gripper/state") -> ".../configs/umi_mount.json" on a fresh checkout.
    """
    local = os.path.join(state_dir, "mount.json")
    return local if os.path.exists(local) else os.path.normpath(REPO_MOUNT)


def load_mount(state_dir: str) -> Mount:
    """The mounting file (`mount_path`): {"recorded_by": name, "date": "YYYY-MM-DD", "grippers": {uid: {"hand",
    "shear_sign"}}}. `hand` and `shear_sign` have no default. Raises with every missing or wrong field named."""
    p = mount_path(state_dir)
    if not os.path.exists(p):
        raise ValueError(f"no mounting file: neither {os.path.join(state_dir, 'mount.json')} nor {p} exists. It needs "
                         "recorded_by, date, and hand and shear_sign per gripper UID (docs/UMI_GRIPPER.md, step 4)")
    j = json.load(open(p))
    problems, entries = [], {}
    if not j.get("recorded_by") or not j.get("date"):
        problems.append("recorded_by and date are required")
    for uid, e in (j.get("grippers") or {}).items():
        if uid not in GRIPPERS:
            problems.append(f"{uid} is not a known gripper")
            continue
        hand, sign = e.get("hand"), e.get("shear_sign")
        if hand not in ("left", "right"):
            problems.append(f"{GRIPPERS[uid].name}: hand must be left or right, got {hand!r}")
        if sign not in (1, -1):
            problems.append(f"{GRIPPERS[uid].name}: shear_sign must be +1 or -1, got {sign!r}")
        entries[uid] = MountEntry(hand, sign)
    hands = [e.hand for e in entries.values()]
    if len(hands) != len(set(hands)):
        problems.append("two grippers on one hand")
    if problems:
        raise ValueError(f"refused {p}: " + "; ".join(problems))
    return Mount(entries, j["recorded_by"], j["date"])


def require_mount(state_dir: str, uids) -> Mount:
    m = load_mount(state_dir)
    missing = [GRIPPERS[u].name if u in GRIPPERS else u for u in uids if u not in m.entries]
    if missing:
        raise ValueError(f"{mount_path(state_dir)} has no hand and shear_sign for {', '.join(missing)}")
    return m
