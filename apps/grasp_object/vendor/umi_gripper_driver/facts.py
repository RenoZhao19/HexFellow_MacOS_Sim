"""The two grippers' stored values (plan section 3.1, handoff "The two grippers"), keyed by UID.

The driver refuses torque on when a board reads differently from this table. Changing a value here needs the same
evidence as the handoff: a read of the board, not a guess.
"""
from dataclasses import dataclass
from typing import Dict, Tuple

TIMER_HZ = 170_000_000                 # master time ticks per second
FIRMWARE_CRC = 0x9485C745              # main 119ce0d, M table 2 word 4
FIRMWARE_SIZE = 62072                  # bytes, M table 2 word 3
ADC_MAX = 4095

STEPS_PER_TURN = 4096
STEP_DEG = 360.0 / STEPS_PER_TURN
FULL_SPEED = 4000                      # steps/s = 100 %
ZERO_DEG = 0.373                       # each finger reads +0.373 deg in the closed fixture
OPEN_SIGN = {1: -1, 2: +1}             # servo 1 counts down as its finger opens, servo 2 up


@dataclass(frozen=True)
class ServoFacts:
    sid: int
    offset: int                        # signed, as the handoff gives it
    offset_reg: int                    # the register value: magnitude in bits 0-10, sign in bit 11
    limits: Tuple[int, int]            # stored min, max angle limit (steps)
    mode: int = 0                      # position mode
    lock: int = 1


@dataclass(frozen=True)
class GripperFacts:
    name: str
    uid: str
    servos: Dict[int, ServoFacts]
    encoder_clamp_deg: float           # per-finger clamp by encoder (R3)
    contact_slow_deg: float            # jaw by encoder at a slow -3.0 deg close (startup contact check)
    spans: Tuple[float, float]         # counts per newton, tip L, tip R (11/15, 500 g)
    zero_pos: Tuple[int, int]          # encoder ZERO_POS in the chips, L, R (enc_cal.py burn): checked at startup
    # (board shear, jaw) where the fingers meet in a slow close, by encoder: the pads meet earlier when sheared.
    # Measured 2026-11-29 by scripts/gripper_hw_tests.py contact_table (two runs agree within 0.02 deg).
    contact_by_shear: Tuple[Tuple[float, float], ...] = ()


def offset_register(offset: int) -> int:
    return abs(offset) | (0x800 if offset < 0 else 0)


def _servo(sid, offset, limits):
    return ServoFacts(sid, offset, offset_register(offset), limits)


GRIPPERS: Dict[str, GripperFacts] = {
    "0042004a4232500320313658": GripperFacts(
        "003L", "0042004a4232500320313658",
        {1: _servo(1, -545, (1654, 2450)), 2: _servo(2, -1238, (1646, 2442))},
        encoder_clamp_deg=34.0, contact_slow_deg=-2.66, spans=(59.0076, -46.9400), zero_pos=(4068, 2559),
        contact_by_shear=((-30, -2.29), (-20, -2.77), (-10, -2.97), (0, -2.88), (10, -2.80), (20, -2.57), (30, -2.05))),
    "0052004a4232500320313658": GripperFacts(
        "003R", "0052004a4232500320313658",
        {1: _servo(1, -1877, (1654, 2450)), 2: _servo(2, -114, (1646, 2442))},
        # contact -2.47 measured 2026-11-30 after re-zeroing (two slow -3.0 deg closes, both -2.469); it was -2.55 (Hunter,
        # 11/27-28) and -2.84 after the 2026-11-29 squeeze. 003L's -2.66 (-2.655, -2.661) is from the same session.
        # contact_by_shear below predates the new zeros and, on 003L, the new finger bases: not re-measured.
        encoder_clamp_deg=34.0, contact_slow_deg=-2.47, spans=(60.0871, -58.2063), zero_pos=(3164, 2056),
        contact_by_shear=((-30, -2.53), (-20, -2.96), (-10, -2.96), (0, -2.88), (10, -2.97), (20, -2.98), (30, -2.74))),
}
# Encoder clamp: the handoff (prevailing over the plan's +-35 deg for 003L) uses encoder targets of +-34 deg on BOTH
# grippers, because 003L's left finger reads up to +35.9 deg by encoder at the servo's +35 deg limit.

CONTACT_TOLERANCE_DEG = 0.2

# Tested (speed steps/s -> acceleration register) pairs from the load table (plan section 3.2). A move uses the
# acceleration of the nearest tested speed at or below its own speed.
TESTED_ACC = ((50, 5), (1200, 30), (2000, 100), (2800, 140))


def acc_for_speed(speed: int) -> int:
    acc = TESTED_ACC[0][1]
    for s, a in TESTED_ACC:
        if speed >= s:
            acc = a
    return acc


def by_name(name: str) -> GripperFacts:
    for g in GRIPPERS.values():
        if g.name.lower() == name.lower() or g.uid == name:
            return g
    raise KeyError(f"no gripper named {name!r}; known: {', '.join(g.name for g in GRIPPERS.values())}")


def track_acc(speed: int) -> int:
    """Acceleration for track-mode writes, as the handoff's enc_run.py (its tested slow ramp and 75 % runs):
    speed / 20, at least 10 and at most 150. The plan's 'nearest tested speed at or below' gives 5 (44 deg/s^2)
    for a 683 steps/s register, which lags a 30 deg/s setpoint by about 10 deg and trips R16."""
    return int(min(150, max(10, speed / 20)))
