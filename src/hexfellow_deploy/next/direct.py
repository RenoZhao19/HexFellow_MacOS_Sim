"""Joint-reference admission for offline NEXT collection; no IK/QP solve.

Reject invalid trajectories instead of silently reshaping excitation. This is
simulation collection, not a replacement for hardware ownership/wire gates.
"""
import numpy as np

from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.robotics.control.mit_command import MitCommand


class DirectJointReference:
    def __init__(self, model, profile, gravity, initial_q, *, velocity_mode='zero', feedforward='gravity'):
        if velocity_mode not in ('zero', 'trajectory') or feedforward not in ('zero', 'gravity'):
            raise ValueError('Unknown direct MIT reference policy')
        self.model, self.profile, self.gravity = model, profile, gravity
        self.initial_q = np.array(initial_q, dtype=float, copy=True)
        self.velocity_mode, self.feedforward = velocity_mode, feedforward
        self.last_time = None
        self.last_acceleration = np.zeros(14)
        self.last_q = self.initial_q.copy()
        self.velocity_limit = np.minimum(model.velocityLimit[1:], profile.arm_velocity_rad_s)

    def command(self, time_s, target, velocity, acceleration, measured_q, measured_velocity):
        arrays = [np.asarray(v, dtype=float) for v in
                  (target, velocity, acceleration, measured_q, measured_velocity)]
        if any(v.shape != (15,) or not np.isfinite(v).all() for v in arrays):
            raise ValueError('Direct MIT requires finite 15-coordinate states')
        target, velocity, acceleration, measured_q, measured_velocity = arrays
        if not np.isfinite(time_s) or time_s < 0 or (self.last_time is not None and time_s <= self.last_time):
            raise ValueError('Direct reference clock must increase')
        for label, q in (('reference', target), ('measured', measured_q)):
            if np.any(q < self.model.lowerPositionLimit-1e-8) or np.any(q > self.model.upperPositionLimit+1e-8):
                raise ValueError(f'{label} joint position limit violation')
        if abs(target[0]-self.initial_q[0]) > 1e-10 or abs(velocity[0]) > 1e-10:
            raise ValueError('Direct collection keeps the lift fixed')
        if np.any(abs(velocity[1:]) > self.velocity_limit+1e-8):
            raise ValueError('Reference joint velocity limit violation')
        if np.any(abs(measured_velocity[1:]) > self.velocity_limit+1e-8):
            raise ValueError('Measured joint velocity limit violation')
        if np.any(abs(acceleration[1:]) > np.asarray(self.profile.arm_acceleration_rad_s2)+1e-8):
            raise ValueError('Reference joint acceleration limit violation')
        if self.last_time is None:
            if not np.allclose(target, self.initial_q, atol=1e-8, rtol=0):
                raise ValueError('Trajectory must start at the initial measured posture')
        elif np.any(abs(target[1:]-self.last_q[1:]) > self.velocity_limit*(time_s-self.last_time)+1e-8):
            raise ValueError('Reference position jump exceeds velocity limit')
        if self.last_time is not None:
            jerk = abs(acceleration[1:]-self.last_acceleration)/(time_s-self.last_time)
            limit = np.asarray(getattr(self.profile, 'arm_jerk_rad_s3', np.full(14, np.inf)))
            if np.any(jerk > limit+1e-8):
                raise ValueError('Reference joint jerk limit violation')
        ff = self.gravity.evaluate(measured_q)[1:] if self.feedforward == 'gravity' else np.zeros(14)
        servo = self.profile.mit_servo
        command = MitCommand(tuple(JOINTS[1:]), target[1:],
            velocity[1:] if self.velocity_mode == 'trajectory' else np.zeros(14),
            ff, servo.kp, servo.kd, time_s)
        self.last_time, self.last_q = time_s, target.copy()
        self.last_acceleration = acceleration[1:].copy()
        return command
