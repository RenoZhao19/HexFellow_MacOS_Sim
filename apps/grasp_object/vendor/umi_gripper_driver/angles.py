"""Angles (plan section 3.3). Per finger, degrees, positive open. Finger L is servo 1 / encoder L, finger R is
servo 2 / encoder R (board naming, not the robot's left or right hand)."""
from .facts import OPEN_SIGN, STEP_DEG, ZERO_DEG


def delta(a: float, z: float) -> float:
    """((a - z + 540) mod 360) - 180, the Quest's EncoderCalibration.delta."""
    return ((a - z + 540.0) % 360.0 + 360.0) % 360.0 - 180.0


def finger_l(enc_l: float) -> float:
    return delta(enc_l, 360.0 - ZERO_DEG)


def finger_r(enc_r: float) -> float:
    return -delta(enc_r, ZERO_DEG)


def servo_deg(sid: int, pos: int) -> float:
    return ZERO_DEG + OPEN_SIGN[sid] * (pos - 2048) * STEP_DEG


def servo_steps(sid: int, deg: float) -> int:
    return 2048 + OPEN_SIGN[sid] * round((deg - ZERO_DEG) / STEP_DEG)


def jaw(l: float, r: float):
    """(opening, shear) from the two finger angles."""
    return (l + r) / 2.0, (l - r) / 2.0


def fingers(opening: float, shear: float):
    """(L, R) from opening and shear."""
    return opening + shear, opening - shear
