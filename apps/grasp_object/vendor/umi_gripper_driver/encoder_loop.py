"""Encoder closed loop (plan section 3.8, from the handoff's enc_run.py): each servo's goal = the finger target by
encoder + a learned (servo - encoder) correction for that finger."""

GAIN = 0.25
LEARN_MAX_LOAD_PCT = 8.0
LEARN_MAX_SPS = 100
LEARN_OPEN_MIN_DEG = -1.0              # learn while the target jaw opening is >= -1 deg ...
LEARN_SHEAR_DEG = 10.0                 # ... or the target |shear| >= 10 deg; frozen otherwise (near closed)


class Correction:
    """One finger's (servo - encoder) correction, in degrees."""

    def __init__(self, start: float):
        self.start = start
        self.value = start
        self.frozen = False

    def learn(self, servo_deg: float, enc_deg: float, load_pct: float, speed_sps: float,
              target_opening: float, target_shear: float) -> None:
        self.frozen = not (target_opening >= LEARN_OPEN_MIN_DEG or abs(target_shear) >= LEARN_SHEAR_DEG)
        if self.frozen or load_pct > LEARN_MAX_LOAD_PCT or abs(speed_sps) >= LEARN_MAX_SPS:
            return
        self.value += GAIN * ((servo_deg - enc_deg) - self.value)
