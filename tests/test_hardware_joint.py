"""Joint-space admittance references; synthetic joints only, no robot and no solver."""
import numpy as np
import pytest

from hexfellow_deploy.next.hardware_joint import (
    DEADBAND_NM, LEAD_RAD, SPEED_DEADBAND_NM_S_RAD, STIFFNESS_NM_RAD, JointAdmittance)
from hexfellow_deploy.next.hardware_runtime import DemoEngine
from hexfellow_deploy.next.live import CausalArmSampler
from hexfellow_deploy.robotics.hardware.reference_shaper import ReferenceShaper, ShaperSettings


Q0 = np.linspace(-.6, .7, 14)


def follow(controller, torque_at, steps, *, q=None, hand=None):
    """The arm trails the reference by 0.05 s; ``hand(index, q)`` may move it instead."""
    q = Q0.copy() if q is None else q
    controller.start(q, np.zeros(14), 100.)
    rows = []
    for index in range(1, steps + 1):
        target, status = controller.step(q, np.zeros(14), torque_at(index), 100. + .01 * index)
        q = q + (target - q) * (.01 / .05)
        if hand is not None:
            q = hand(index, q)
        rows.append((target.copy(), q.copy(), status))
    return rows


def constant(joint, value, until=10**9):
    def torque(index):
        result = np.zeros(14)
        if index <= until:
            result[joint] = value
        return result
    return torque


@pytest.mark.parametrize("joint", [7, 8, 10, 12])
def test_travel_is_proportional_beyond_the_deadband_and_the_joint_returns(joint):
    band, spring = DEADBAND_NM[joint - 7], STIFFNESS_NM_RAD[joint - 7]
    for excess in (.25 * spring * .35, .5 * spring * .35):
        rows = follow(JointAdmittance("right"), constant(joint, -(band + excess), until=600), 1000)
        pushed = rows[599][0] - Q0
        assert pushed[joint] == pytest.approx(-excess / spring, rel=.03)
        assert np.count_nonzero(pushed) == 1  # No other joint and nothing on the left arm moved.
        assert rows[599][2]["right"]["gate_active"] and not rows[599][2]["left"]["gate_active"]
        np.testing.assert_allclose(rows[-1][0], Q0, atol=2e-4)
        np.testing.assert_allclose(rows[-1][1], Q0, atol=1e-3)
        assert not rows[-1][2]["right"]["gate_active"]
        assert not any(row[2]["right"]["limited"] for row in rows)


def test_estimate_inside_the_deadband_moves_nothing():
    torque = np.r_[np.zeros(7), .95 * np.array(DEADBAND_NM)]
    rows = follow(JointAdmittance("right"), lambda index: torque * (-1) ** (index // 40), 400)
    assert all(np.array_equal(row[0], Q0) for row in rows)
    assert not any(row[2]["right"]["gate_active"] for row in rows)


def test_reference_keeps_its_speed_and_travel_limits_under_a_very_large_estimate():
    controller = JointAdmittance("right", max_excursion=.2, reference_speed=.25)
    rows = follow(controller, constant(8, 80.), 300)
    targets = np.array([row[0] for row in rows])
    assert np.max(np.abs(np.diff(np.vstack([Q0, targets]), axis=0))) / .01 <= .25 + 1e-9
    assert np.max(np.abs(targets - Q0)) == pytest.approx(.2)
    assert rows[-1][2]["right"]["limited"]


def test_hand_stronger_than_the_servo_never_stops_the_controller_and_the_return_starts_from_the_arm():
    # 2026-12-08: a hand slid right joints 1 and 2 about 0.17 rad from the reference
    # at up to 0.39 rad/s and the hand-goal solver stopped both sessions.
    for slide, waits_at in ((.3, .3 - LEAD_RAD), (.5, .35)):
        def hand(index, q):
            if index <= 200:  # slid at 0.5 rad/s and held, with no estimated torque at all
                q = q.copy()
                q[7] = Q0[7] + min(.005 * index, slide)
            return q

        rows = follow(JointAdmittance("right"), lambda index: np.zeros(14), 700, hand=hand)
        targets, measured = np.array([row[0] for row in rows]), np.array([row[1] for row in rows])
        # While held, the reference waits one lead behind the arm, inside its travel limit.
        assert targets[199, 7] - Q0[7] == pytest.approx(waits_at)
        assert np.max(np.abs(targets[:, 7] - Q0[7])) <= .35 + 1e-12
        # Released, it leaves from there, never further ahead of the arm than the lead, and both come home.
        assert np.all(np.diff(targets[199:, 7]) <= 1e-12)
        assert np.all(measured[200:, 7] - targets[200:, 7] <= max(LEAD_RAD, slide - .35) + 1e-9)
        np.testing.assert_allclose(targets[-1], Q0, atol=1e-3)
        np.testing.assert_allclose(measured[-1], Q0, atol=3e-3)
        assert np.all(targets[:, :7] == Q0[:7])


def test_both_arms_yield_independently_and_the_other_arm_is_held_exactly():
    torque = np.zeros(14)
    torque[1], torque[8] = 9., -6.
    both = follow(JointAdmittance("both"), lambda index: torque, 600)[-1][0] - Q0
    assert both[1] == pytest.approx(6. / 30, rel=.03) and both[8] == pytest.approx(-3. / 30, rel=.03)
    left = follow(JointAdmittance("left"), lambda index: torque, 600)[-1][0] - Q0
    assert left[1] == pytest.approx(both[1]) and np.all(left[7:] == 0.)


def test_disabled_feedback_lets_the_springs_return():
    controller = JointAdmittance("right")
    controller.start(Q0, np.zeros(14), 100.)
    q, torque = Q0.copy(), constant(8, 12.)(1)
    for index in range(1, 901):
        q, status = controller.step(q, np.zeros(14), torque, 100. + .01 * index, enabled=index <= 600)
        if index == 600:
            assert q[8] - Q0[8] == pytest.approx(9. / 30, rel=.03)
    np.testing.assert_allclose(q, Q0, atol=2e-4)
    assert not status["right"]["gate_active"]


def test_reference_stays_inside_the_reviewed_bounds():
    controller = JointAdmittance("right")
    low, high = Q0 - 1., Q0 + 1.
    high[8] = Q0[8] + .11
    controller.set_bounds(low, high)
    rows = follow(controller, constant(8, 20.), 300)
    assert max(row[0][8] for row in rows) == pytest.approx(Q0[8] + .10)
    assert rows[-1][2]["right"]["limited"]
    with pytest.raises(ValueError, match="no room"):
        controller.set_bounds(Q0, Q0 + .01)


def test_closed_loop_with_the_position_transport_is_smooth_and_returns():
    """The session's shaper and leash around a servo that trails its command by 0.04 s."""
    controller = JointAdmittance("right")
    settings = ShaperSettings(max_speed_rad_s=.30 / .9, max_accel_rad_s2=.5 * .30 / .135)
    q = Q0.copy()
    controller.start(q, np.zeros(14), 100.)
    shaper = ReferenceShaper(q[7:], q[7:] - 2, q[7:] + 2, settings)
    travel, speed = [], []
    for index in range(1, 901):
        torque = np.zeros(14)
        if 50 < index <= 400:
            torque[7:11] = [-11., 9., -6., 5.]
        target, _ = controller.step(q, np.zeros(14), torque, 100. + .01 * index)
        command = shaper.step(target[7:], q[7:], .01)
        moved = q[7:] + (command - q[7:]) * (.01 / .04)
        speed.append(np.max(np.abs(moved - q[7:])) / .01)
        q = np.r_[q[:7], moved]
        travel.append(q[7:11] - Q0[7:11])
    travel = np.array(travel)
    np.testing.assert_allclose(travel[399], np.array([-8., 6., -4.5, 3.5]) / [30., 30., 20., 20.], atol=.01)
    assert max(speed) <= settings.max_speed_rad_s + 1e-9
    # No overshoot past the pushed posture and none through the goal on the way back.
    assert np.all(np.abs(travel).max(0) <= np.abs(travel[399]) + .003)
    assert np.all(travel[400:] * np.sign(travel[399]) > -.003)
    np.testing.assert_allclose(travel[-1], 0., atol=2e-3)


def test_deadband_widens_with_the_measured_speed_of_that_joint():
    controller = JointAdmittance("right")
    controller.start(Q0, np.zeros(14), 100.)
    speed, torque = np.zeros(14), np.zeros(14)
    speed[8], torque[8], torque[9] = -.2, 5.5, 2.5
    for index in range(1, 601):
        target, status = controller.step(Q0, speed, torque, 100. + .01 * index)
    band = status["right"]["deadband_nm"]
    assert band[1] == pytest.approx(3. + 15. * .2) and band[2] == pytest.approx(1.5)
    # 5.5 Nm moves a resting joint 2 but not one already moving at 0.2 rad/s; joint 3 is unaffected.
    assert target[8] == Q0[8] and target[9] - Q0[9] == pytest.approx(1. / 20, rel=.03)
    assert status["right"]["torque_beyond_deadband_nm"][1] == 0.


def servo_loop(error_per_speed, **options):
    """Shaper, leash and a 0.04 s servo; the estimate is wrong by ``error_per_speed`` times the joint speed."""
    controller = JointAdmittance("right", **options)
    settings = ShaperSettings(max_speed_rad_s=.30 / .9, max_accel_rad_s2=.5 * .30 / .135)
    q, speed = Q0.copy(), np.zeros(14)
    controller.start(q, speed, 100.)
    shaper = ReferenceShaper(q[7:], q[7:] - 2, q[7:] + 2, settings)
    travel = []
    for index in range(1, 1201):
        hand = np.r_[np.zeros(7), 11., -9., 6., -5., 1., 0., 0.] * np.clip(min(index - 100, 430 - index) / 30, 0., 1.)
        target, _ = controller.step(q, speed, hand + error_per_speed * speed, 100. + .01 * index)
        command = shaper.step(target[7:], q[7:], .01)
        moved = np.r_[q[:7], q[7:] + (command - q[7:]) * (.01 / .04)]
        speed, q = (moved - q) / .01, moved
        travel.append(q - Q0)
    return np.array(travel)


@pytest.mark.parametrize("scale", [-1.3, 0., 1., 1.3])
def test_estimate_that_follows_the_joint_speed_does_not_keep_the_arm_moving(scale):
    # Largest slopes of the 2026-12-08 sessions, Nm per rad/s; positive pushes along the motion.
    measured = np.r_[np.zeros(7), 11., 11., 11., 8., 1., 1., 1.]
    travel = servo_loop(scale * measured)
    held = travel[420]
    assert np.all(np.abs(held[7:11]) > .12)
    assert np.all(travel[430:] * np.sign(held) > -.003)  # never through the goal
    np.testing.assert_allclose(travel[900:], 0., atol=2e-3)  # and at rest there
    # Without the widening and the contact damper the same error keeps the arm swinging.
    if scale == 1.3:
        free = servo_loop(scale * measured, speed_deadband=[0.] * 7, contact_damping=1.)
        assert np.max(np.abs(free[900:])) > .05
    assert SPEED_DEADBAND_NM_S_RAD[0] > 11.


@pytest.mark.parametrize("arguments, message", [
    (dict(selected_arm="elbow"), "left, right or both"),
    (dict(stiffness=[30.] * 6), "stiffness must contain 7"),
    (dict(stiffness=[30., 30., 20., 20., 3., 3., 0.]), "stiffness must contain 7 finite positive"),
    (dict(deadband=[3., 3., 1.5, 1.5, .3, .3, -.1]), "must be nonnegative"),
    (dict(speed_deadband=[15., 15., 15., 10., 1., 1., -1.]), "must be nonnegative"),
    (dict(contact_damping=.5), "contact_damping"),
    (dict(max_excursion=.7), "max_excursion must be within"),
    (dict(reference_speed=.5), "reference_speed must be within"),
    (dict(reference_speed=True), "reference_speed must be within"),
])
def test_invalid_configuration_is_rejected(arguments, message):
    with pytest.raises(ValueError, match=message):
        JointAdmittance(**arguments)


def held_by_a_hand(hand_stiffness, **options):
    """A hand that holds joint 1 of the right arm 0.3 rad away for 7 s: a spring, not a constant torque."""
    controller = JointAdmittance("right", **options)
    settings = ShaperSettings(max_speed_rad_s=.30 / .9, max_accel_rad_s2=.5 * .30 / .135)
    q, speed = Q0.copy(), np.zeros(14)
    controller.start(q, speed, 100.)
    shaper = ReferenceShaper(q[7:], q[7:] - 2, q[7:] + 2, settings)
    stiffness, lag = 310., .04  # joint 1's servo, fitted on 2026-12-08
    travel = []
    for index in range(1, 1101):
        grip = np.clip(min(index - 100, 800 - index) / 40, 0., 1.)
        torque = lambda position: hand_stiffness * (-.3 * grip - (position - Q0[7])) if grip > 0 else 0.
        estimate = np.zeros(14)
        estimate[7] = torque(q[7])
        target, _ = controller.step(q, speed, estimate, 100. + .01 * index)
        command = shaper.step(target[7:], q[7:], .01)
        moved = q.copy()
        for _ in range(10):
            moved[7] += .001 * (stiffness * (command[0] - moved[7]) + torque(moved[7])) / (stiffness * lag)
        speed, q = (moved - q) / .01, moved
        travel.append(q[7] - Q0[7])
    return np.array(travel)


@pytest.mark.parametrize("hand_stiffness", [50., 200., 600.])
def test_arm_held_in_place_by_a_hand_does_not_shake(hand_stiffness):
    travel = held_by_a_hand(hand_stiffness)
    held = travel[400:760]
    assert held.mean() < -.12  # it yielded
    assert np.ptp(held) < .002  # and stays there
    np.testing.assert_allclose(travel[950:], 0., atol=2e-3)  # back after the release
    if hand_stiffness == 200.:
        # The damper of an untouched joint alone lets it shake (the 2026-12-09 sessions).
        assert np.ptp(held_by_a_hand(hand_stiffness, contact_damping=1.)[400:760]) > .015


@pytest.mark.parametrize("hand_stiffness", [20., 50., 200., 600.])
def test_arm_with_soft_springs_held_by_a_hand_does_not_come_back_against_it(hand_stiffness):
    # 5 Nm/rad on joints 1 to 4, as used for a light hand (2026-12-11).
    travel = held_by_a_hand(hand_stiffness, stiffness=(5., 5., 5., 5., 3., 3., 3.))
    held = travel[400:760]
    assert held.mean() < -.1  # it yielded
    steps = np.diff(held)
    assert not np.any(steps > 2e-5)  # and never moves back towards the hand
    assert np.ptp(travel[610:760]) < .002
    np.testing.assert_allclose(travel[1000:], 0., atol=3e-3)  # back after the release


def test_goal_is_the_held_reference_and_the_arm_returns_to_it():
    # The servo rests 0.015 rad short of its reference; a 0.04 s servo follows the target.
    droop = np.r_[np.zeros(7), -.015, .012, .006, -.005, 0., 0., 0.]
    reference = Q0.copy()
    q = reference + droop
    controller = JointAdmittance("right")
    goal = controller.start(q, np.zeros(14), 100., reference14=reference)
    np.testing.assert_array_equal(goal, reference)
    torque = np.zeros(14)
    for index in range(1, 701):
        torque[7] = 12. if 100 <= index < 300 else 0.
        target, status = controller.step(q, np.zeros(14), torque, 100. + .01 * index)
        q = q + (target + droop - q) * (.01 / .04)
        if index == 99:
            np.testing.assert_array_equal(target, reference)  # nothing moves at the start
        if index == 299:
            assert target[7] - reference[7] > .25
    np.testing.assert_allclose(target, reference, atol=1e-4)
    np.testing.assert_allclose(q, reference + droop, atol=1e-3)  # where it rested before the push
    # The same push with the measured posture as the goal leaves the arm a second droop away.
    q = reference + droop
    measured_goal = JointAdmittance("right")
    measured_goal.start(q, np.zeros(14), 100.)
    for index in range(1, 301):
        target, _ = measured_goal.step(q, np.zeros(14), np.zeros(14), 100. + .01 * index)
        q = q + (target + droop - q) * (.01 / .04)
    assert q[7] - (reference + droop)[7] == pytest.approx(-.015, abs=1e-3)


def test_held_reference_far_from_the_measured_arm_is_rejected():
    controller = JointAdmittance("right")
    reference = Q0.copy()
    reference[8] += .051
    with pytest.raises(ValueError, match="more than 0.05 rad from the measured arm"):
        controller.start(Q0, np.zeros(14), 100., reference14=reference)
    with pytest.raises(ValueError, match="reference14"):
        controller.start(Q0, np.zeros(14), 100., reference14=np.r_[Q0[:13], np.nan])
    controller.start(Q0, np.zeros(14), 100., reference14=Q0 + .049)


def test_engine_takes_the_held_reference_as_the_goal():
    engine, run = joint_engine(arm="both")
    reference = Q0 + np.r_[.01, -.012, 0., 0., 0., 0., 0., .015, -.012, -.006, .005, 0., 0., 0.]
    for tick in range(1, 210):
        status = run(packet(tick, reference=reference))
    for tick in range(210, 420):
        status = run(packet(tick, state="follow", reference=reference))
        np.testing.assert_allclose(status["target"], reference, atol=1e-12)
    np.testing.assert_array_equal(engine.goal_q, reference)


def test_start_needs_a_stationary_arm_and_bad_samples_latch():
    controller = JointAdmittance("right")
    with pytest.raises(RuntimeError, match="start"):
        controller.step(Q0, np.zeros(14), np.zeros(14), 100.01)
    with pytest.raises(ValueError, match="stationary"):
        controller.start(Q0, np.r_[np.zeros(13), .02], 100.)
    controller.start(Q0, np.zeros(14), 100.)
    with pytest.raises(RuntimeError, match="reacquisition"):
        controller.start(Q0, np.zeros(14), 100.5)
    # An ordinary late sample is accepted; the session, not this class, times the loop.
    controller.step(Q0, np.zeros(14), np.zeros(14), 100.03)
    with pytest.raises(ValueError, match="50 ms"):
        controller.step(Q0, np.zeros(14), np.zeros(14), 100.20)
    with pytest.raises(RuntimeError, match="latched"):
        controller.step(Q0, np.zeros(14), np.zeros(14), 100.21)
    other = JointAdmittance("right")
    other.start(Q0, np.zeros(14), 100.)
    with pytest.raises(ValueError, match="torque_on_robot14"):
        other.step(Q0, np.zeros(14), np.r_[np.zeros(13), np.nan], 100.01)
    with pytest.raises(RuntimeError, match="reacquisition"):
        other.start(Q0, np.zeros(14), 101., reacquire=True)


class ZeroEstimator:
    """Predicts no torque, so the residual is the measured torque."""
    history = 3

    def __init__(self):
        self.rows = 0

    def append(self, *, time_s, q, qdot, tau_motor):
        self.rows += 1
        ready = self.rows >= self.history
        return dict(ready=ready, history_fill=min(self.rows, self.history),
                    prediction=np.zeros(14) if ready else None, residual=tau_motor.copy() if ready else None)


def packet(tick, *, state="hold", torque=None, q=None, reference=None, bounds=None):
    torque = np.zeros(14) if torque is None else np.asarray(torque, dtype=float)
    position = Q0 if q is None else np.asarray(q, dtype=float)
    result = dict(now=tick * .01 + .001, state=state, reference=Q0 if reference is None else reference,
                  frames={side: dict(received=tick * .01 - .001, q=position[sl], qdot=np.zeros(7),
                                     tau_motor=torque[sl])
                          for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14)))})
    if bounds is not None:
        result["bounds"] = bounds
    return result


def joint_engine(**options):
    engine = DemoEngine(ZeroEstimator(), CausalArmSampler(), mode="compliance", admittance="joint", **options)
    engine.test_now = 0.
    engine.clock = lambda: engine.test_now

    def run(item):
        engine.test_now = item["now"]
        return engine.process(item)
    return engine, run


def test_engine_drives_the_joint_controller_with_the_on_robot_sign_and_passes_bounds():
    engine, run = joint_engine(arm="both", max_excursion=.25, reference_speed=.4,
                               joint_deadband=[2.] * 7, joint_stiffness=[40.] * 7)
    assert engine.controller.metadata["implementation"].endswith("JointAdmittance")
    assert engine.excursion == pytest.approx(.25)
    bias = np.linspace(-1., 1., 14)
    for tick in range(1, 210):
        status = run(packet(tick, torque=bias))
    assert status["ready"]
    bounds = {side: dict(low=Q0[sl] - 1., high=Q0[sl] + (.06 if side == "left" else 1.))
              for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14)))}
    motor = bias.copy()
    motor[2], motor[9] = bias[2] - 10., bias[9] + 4.4  # reaction torque: the load on the robot is the negative
    for tick in range(210, 820):
        status = run(packet(tick, state="follow", torque=motor, bounds=bounds))
    target = status["target"] - Q0
    assert target[9] == pytest.approx(-2.4 / 40, rel=.03)
    assert target[2] == pytest.approx(.05)  # (10 - 2) / 40 = 0.2 rad, held 0.01 rad inside the left bound
    assert status["left"]["limited"] and status["left"]["gate_active"] and status["right"]["gate_active"]
    assert not status["right"]["limited"]  # Bounds that do not bind leave the motion untouched.
    assert status["phase"] == "following"


def test_engine_rejects_both_arms_for_the_hand_solver_and_unknown_admittance():
    for options in (dict(mode="compliance", arm="both"), dict(mode="monitor", arm="both", admittance="joint"),
                    dict(mode="compliance", arm="right", admittance="elbow")):
        with pytest.raises(ValueError):
            DemoEngine(ZeroEstimator(), CausalArmSampler(), lift_position=.3,
                       controller_factory=lambda *a, **k: None, **options)
