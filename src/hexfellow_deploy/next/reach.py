"""A planned reach that yields to a push and comes back to its path.

    reference = planned joint path at the plan clock + joint admittance offset

The path is a straight line of the tool point, solved once from the posture the
arm is in when the reach starts; the hand keeps its orientation. With ``via`` the
arm first moves joint by joint to that posture (from the straight-down home
posture no straight hand line leads forward), and the line starts there. The joint
admittance (``hardware_joint``) has a spring on every joint about its goal, so
when a push ends the arm returns to the path by itself. The plan clock runs only
while that offset is small: a pushed arm comes back to where it left the path
and continues from there. At the end of the path the feedback is switched off,
the springs close the remaining offset and the reach is done: the hand rests at
the target.
"""
from __future__ import annotations

import math

import numpy as np

from hexfellow_deploy.robot.joints import JOINTS

_ARM14 = {"left": slice(0, 7), "right": slice(7, 14)}
DT = .01
SPACING_M = .005
HAND_SPEED_M_S = .05
JOINT_SPEED_RAD_S = .15
# The plan clock slows as the admittance offset grows and stands still from here,
# about 3 cm at the hand. A firm push moves a joint 0.2 to 0.3 rad. The estimate of
# an untouched arm can sit up to 1 Nm outside its deadband after a motion (0.03 rad
# on joints 1 and 2); that must slow the reach, not stop it.
PAUSE_RAD = .06
# The reach is finished once the path has ended and the offset has stayed below
# this for SETTLE_S: nobody is pushing. The feedback is then switched off, which
# also removes what such an estimate error left of the offset.
SETTLE_RAD = .03
SETTLE_S = .3
# With the feedback off the springs close the offset; below this the arm is at the target.
DONE_RAD = .002
# The position servos sag under gravity, more with the arm held out than hanging:
# on 2026-12-11 J1 ended 0.025 rad and J4 0.008 rad low at the target (2 cm at the
# hand, runs/next_hw_reach_home_01 and _02). Once arrived, the command is moved by
# the measured joint error until the arm is where the plan has it.
SAG_TIME_S = .5
SAG_MAX_RAD = .06
# The estimator's bias is taken where the reach starts. Along the path the estimate
# of the untouched arm moves away from it: up to 4.2 Nm on joints 1 and 2 and 2.5 Nm
# on joint 4 from home on 2026-12-11, the same within 0.3 Nm in two runs at the same
# progress. An untouched run of the same reach gives it as a table against progress,
# which is then subtracted, so the deadband need not cover it.
BIAS_ROWS = 101
# Smallest singular value of the hand Jacobian below which the arm is called
# stretched out straight: the home posture with joint 4 at zero gives 0.001.
STRETCHED = .02


def hand_line(kinematics, side, lift, q14, points, tool_offset=(0., 0., 0.), spacing=SPACING_M):
    """Arm joint rows that take the tool point through ``points`` along straight lines.

    ``points`` are base-frame metres; ``tool_offset`` is from the model TCP to the
    tool point in TCP axes. Returns the rows (the first is the given posture) and
    the row index at which each point is reached.
    """
    import pinocchio as pin

    arm = _ARM14[side]
    q = np.array(q14, dtype=float)

    def pose():
        kinematics.update(dict(zip(JOINTS, np.r_[lift, q])))
        return kinematics.pose(side)

    start = pose()
    rotation = start.rotation.copy()
    carried = rotation @ np.asarray(tool_offset, dtype=float)
    tool = start.translation + carried
    began = tool.copy()
    stretched = np.linalg.svd(kinematics.jacobian(side), compute_uv=False)[-1] < STRETCHED
    rows, marks = [q[arm].copy()], []
    for point in np.asarray(points, dtype=float).reshape(-1, 3):
        count = max(1, math.ceil(np.linalg.norm(point - tool) / spacing))
        for k in range(1, count + 1):
            wanted = tool + (point - tool) * k / count - carried
            for _ in range(30):
                now = pose()
                error = np.r_[wanted - now.translation, pin.log3(rotation @ now.rotation.T)]
                if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-4:
                    break
                jacobian = kinematics.jacobian(side)
                q[arm] += jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-6 * np.eye(6), error)
            else:
                raise ValueError(
                    f"The {side} arm cannot reach {np.round(point, 3).tolist()} m from its tool point "
                    f"{np.round(began, 3).tolist()} m with this hand orientation"
                    + (". The arm starts stretched out straight (elbow, joint 4, at "
                       f"{q14[arm][3]:+.2f} rad): start from a posture with the elbow bent"
                       if stretched else ""))
            rows.append(q[arm].copy())
        tool = point
        marks.append(len(rows) - 1)
    return np.array(rows), marks


def path_bias(rows, side):
    """(101, 7) Nm on the robot against progress, from the status rows of an untouched run."""
    bins = [[] for _ in range(BIAS_ROWS)]
    for row in rows:
        reach, arm = row.get("reach"), row.get(side) or {}
        if reach and arm.get("filtered_torque_nm") is not None:
            # what that run itself subtracted is part of the estimate
            torque = np.asarray(arm["filtered_torque_nm"]) + np.asarray(reach.get("bias_nm") or np.zeros(7))
            bins[round(reach["progress"] * (BIAS_ROWS - 1))].append(torque)
    filled = [index for index, values in enumerate(bins) if values]
    if not filled or filled[-1] != BIAS_ROWS - 1:
        raise ValueError("The run's reach did not finish: it cannot give the estimate along the whole path")
    medians = np.array([np.median(bins[index], axis=0) for index in filled])
    return np.column_stack([np.interp(range(BIAS_ROWS), filled, medians[:, joint]) for joint in range(7)])


def bias_at(table, progress):
    """The table's row at ``progress``, 7 Nm."""
    table = np.asarray(table, dtype=float)
    at = progress * (len(table) - 1)
    low = min(int(at), len(table) - 2)
    return table[low] + (at - low) * (table[low + 1] - table[low])


def joint_leg(start, end, speed):
    """Rows every 10 ms from one arm posture to another, joint by joint, at rest at both ends."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    duration = max(DT, 1.875 * np.max(np.abs(end - start)) / speed)
    u = np.minimum(1., np.arange(1, math.ceil(duration / DT) + 1) * DT / duration)[:, None]
    return np.vstack([start, start + (end - start) * u ** 3 * (10 + u * (-15 + 6 * u))])


def timed(rows, marks, distances, *, hand_speed=HAND_SPEED_M_S, joint_speed=JOINT_SPEED_RAD_S):
    """Sample the rows every 10 ms; each leg starts and ends at rest (quintic)."""
    table, first = [rows[0]], 0
    for last, distance in zip(marks, distances):
        leg = rows[first:last + 1]
        steps = len(leg) - 1
        fastest = np.max(np.abs(np.diff(leg, axis=0))) * steps  # joint travel per unit of the leg
        # The quintic's peak rate is 1.875 times its mean.
        duration = 1.875 * max(distance / hand_speed, fastest / joint_speed)
        for index in range(1, max(1, math.ceil(duration / DT)) + 1):
            u = min(1., index * DT / duration)
            along = u ** 3 * (10 + u * (-15 + 6 * u)) * steps
            low = min(int(along), steps - 1)
            table.append(leg[low] + (along - low) * (leg[low + 1] - leg[low]))
        first = last
    return np.array(table)


class Reach:
    """The planned path of one arm and its clock. ``step`` returns the 14-joint goal."""

    def __init__(self, side, goal14, increments, *, pause=PAUSE_RAD, measured14=None):
        self.side, self.start = side, np.array(goal14, dtype=float)
        self.increments = np.asarray(increments, dtype=float)  # (rows, 7), from the starting posture
        # where the measured arm should end: the line was solved from the measured posture
        self.end = (None if measured14 is None
                    else np.asarray(measured14, dtype=float)[_ARM14[side]] + self.increments[-1])
        self.sag = np.zeros(7)
        self.pause = pause
        self.clock = 0.  # in rows
        self.settled = 0.
        self.feedback_off = False  # the path has ended and nobody is pushing
        self.done = False  # and the offset has closed

    @classmethod
    def plan(cls, kinematics, side, lift, q14, goal14, points, *, tool_offset=(0., 0., 0.),
             hand_speed=HAND_SPEED_M_S, joint_speed=JOINT_SPEED_RAD_S, low14=None, high14=None,
             via=None, via_speed=None):
        """Plan from the measured posture ``q14``; the path is added to the held ``goal14``.

        A POSITION servo rests a little short of its reference under gravity. The
        line is solved for the measured arm and applied as joint travel from the
        reference, so the measured tool point is what arrives at the target.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        q14 = q14_measured = np.array(q14, dtype=float)
        q14 = q14.copy()
        first = np.zeros((1, 7))
        if via is not None:
            # Joint by joint to the via posture; the line is solved from there.
            leg = joint_leg(q14[_ARM14[side]], via, via_speed or joint_speed)
            first = leg - leg[0]
            q14[_ARM14[side]] = via
        rows, marks = hand_line(kinematics, side, lift, q14, points, tool_offset)
        kinematics.update(dict(zip(JOINTS, np.r_[lift, q14])))
        pose = kinematics.pose(side)
        corners = np.vstack([pose.translation + pose.rotation @ np.asarray(tool_offset, dtype=float), points])
        distances = np.linalg.norm(np.diff(corners, axis=0), axis=1)
        line = timed(rows, marks, distances, hand_speed=hand_speed, joint_speed=joint_speed) - rows[0]
        increments = np.vstack([first, first[-1] + line[1:]])
        reference = np.asarray(goal14, dtype=float)[_ARM14[side]] + increments
        if low14 is not None:
            low, high = np.asarray(low14)[_ARM14[side]], np.asarray(high14)[_ARM14[side]]
            outside = [f"J{j + 1} would go {reference[:, j].min():+.2f}..{reference[:, j].max():+.2f} rad, "
                       f"allowed {low[j]:+.2f}..{high[j]:+.2f}" for j in range(7)
                       if reference[:, j].min() < low[j] or reference[:, j].max() > high[j]]
            if outside:
                raise ValueError(f"The reach leaves the {side} arm's joint range ({'; '.join(outside)}). "
                                 "Holding the hand orientation, a smaller or different move, or another "
                                 "starting posture, is needed")
        return cls(side, goal14, increments, measured14=q14_measured)

    @property
    def progress(self):
        return self.clock / (len(self.increments) - 1)

    def step(self, dt, offset14, q14=None):
        """Advance the clock by ``dt`` seconds, slower the further the arm is pushed.

        After arrival the measured posture ``q14`` takes out the servos' sag."""
        last = len(self.increments) - 1
        pushed = float(np.max(np.abs(np.asarray(offset14)[_ARM14[self.side]])))
        self.clock = min(last, self.clock + dt / DT * max(0., 1. - pushed / self.pause))
        self.settled = self.settled + dt if self.clock >= last and pushed < SETTLE_RAD else 0.
        self.feedback_off = self.feedback_off or self.settled >= SETTLE_S
        # A plan that starts with the feedback off (a lift, see hardware_runtime) is done at its end.
        self.done = self.done or (self.feedback_off and pushed < DONE_RAD and self.clock >= last)
        low = min(int(self.clock), last - 1)
        if self.done and q14 is not None and self.end is not None:
            error = self.end - np.asarray(q14, dtype=float)[_ARM14[self.side]]
            self.sag = np.clip(self.sag + min(1., dt / SAG_TIME_S) * error, -SAG_MAX_RAD, SAG_MAX_RAD)
        goal = self.start.copy()
        goal[_ARM14[self.side]] += self.sag + (self.increments[low]
                                    + (self.clock - low) * (self.increments[low + 1] - self.increments[low]))
        return goal
