"""Signed approach pitch about the robot base Y axis for the stationary-lift solver."""
from math import acos, cos, degrees, radians, sin
import numpy as np

WRIST_TOL_DEG = 3.


def pitch_delta(pitch_deg, fraction):
    """Rotation from the measured initial orientation to this approach setpoint."""
    angle = radians(pitch_deg) * fraction
    c, s = cos(angle), sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def set_pinch_goal(native_goal, native_start, start_pinch, desired_pinch, delta):
    """Rotate the native-TCP-to-custom-pinch offset as the tool pitches."""
    native_goal.translation = np.asarray(desired_pinch) + delta @ (native_start.translation - start_pinch)
    native_goal.rotation = delta @ native_start.rotation


def angular_error_deg(measured, requested):
    """Shortest angle between two rotation matrices."""
    value = (np.trace(measured.T @ requested) - 1.) / 2.
    if not np.isfinite(value):
        raise ValueError("Nonfinite wrist orientation")
    return degrees(acos(float(np.clip(value, -1., 1.))))
