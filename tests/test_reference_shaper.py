import numpy as np
import pytest

from hexfellow_deploy.robotics.hardware.reference_shaper import (
    ReferenceShaper, ShaperSettings,
)


def shaper(**settings):
    return ReferenceShaper(np.zeros(7), -np.ones(7), np.ones(7), ShaperSettings(**settings))


def run(s, target, ticks, *, dt=.01, track=True, jitter=0.):
    """Follow ``target(t)`` with a perfectly tracking arm unless ``track`` is false."""
    rng = np.random.default_rng(1)
    measured = s.q.copy()
    t, q, v = 0., [s.q.copy()], [s.v.copy()]
    for _ in range(ticks):
        step = dt+rng.uniform(0, jitter)
        t += step
        reference = s.step(None if target is None else target(t), measured, step)
        if track:
            measured = reference
        q.append(reference)
        v.append(s.v.copy())
    return np.array(q), np.array(v)


def test_reaches_a_fixed_target_within_speed_and_acceleration_without_overshoot():
    target = np.array([.2, .01, .001, -.3, .0001, .5, -.05])
    s = shaper()
    q, v = run(s, lambda t: target, 600, jitter=.003)
    np.testing.assert_allclose(q[-1], target, atol=1e-12)
    assert s.stopped
    assert np.max(abs(v)) <= .30+1e-9
    assert np.max(abs(np.diff(q, axis=0))) <= s.settings.max_step_rad+1e-12
    # Never past the target, and never backwards on the way.
    assert np.all((q-target)*np.sign(target) <= 1e-12)
    assert np.all(np.diff(q, axis=0)*np.sign(target) >= -1e-12)
    # Speed builds no faster than the motion limit (0.5 rad/s^2 over at most 13 ms).
    gained = np.diff(abs(v), axis=0)
    assert np.max(gained) <= .5*.013+1e-9


@pytest.mark.parametrize('speed,accel', [(.5, 2.), (.5, 3.), (1., 4.)])
def test_high_limits_reach_full_speed_and_stop_on_the_target(speed, accel):
    s = shaper(max_speed_rad_s=speed, max_accel_rad_s2=accel)
    # Tick spacing measured on the robot.
    q, v = run(s, lambda t: np.full(7, .4), 300, dt=.01025, jitter=.001)
    assert np.max(v) == pytest.approx(speed)
    assert np.max(q) <= .4+1e-12
    np.testing.assert_allclose(q[-1], .4, atol=1e-12)


def test_fast_and_reversing_leader_stays_inside_the_envelope():
    s = shaper()
    q, v = run(s, lambda t: np.full(7, .6*np.sin(3*t)), 1000)
    assert np.max(abs(v)) <= .30+1e-9
    assert np.max(abs(np.diff(v, axis=0)))/.01 <= 2.+1e-6
    assert np.max(abs(q)) <= .6


def test_target_outside_bounds_stops_at_the_bound_and_follows_back():
    s = shaper()
    q, _ = run(s, lambda t: np.r_[1.4, np.zeros(6)], 900)
    assert q[:, 0].max() == pytest.approx(1.)
    assert s.limited.tolist() == [True]+[False]*6
    q, _ = run(s, lambda t: np.r_[.9, np.zeros(6)], 200)
    assert q[-1, 0] == pytest.approx(.9)
    assert not s.limited.any()


def test_reference_does_not_run_ahead_of_a_blocked_arm():
    s = shaper()
    q, _ = run(s, lambda t: np.full(7, .5), 400, track=False)
    np.testing.assert_allclose(q[-1], .040)
    assert s.leashed.all()
    # A displaced arm takes the reference with it, at no more than the step cap.
    before = s.q.copy()
    s.step(np.full(7, .5), np.full(7, -.02), .01)
    np.testing.assert_allclose(before-s.q, s.settings.max_step_rad)


def test_hold_decelerates_to_rest_and_stays():
    s = shaper()
    run(s, lambda t: np.full(7, .9), 200)
    assert s.v[0] == pytest.approx(.30)
    start = s.q.copy()
    q, v = run(s, None, 40)
    assert s.stopped
    # 0.30 rad/s at 2 rad/s^2: about 0.15 s and 0.0225 rad.
    assert .015 < q[-1, 0]-start[0] < .030
    assert np.count_nonzero(v[:, 0]) <= 16
    np.testing.assert_array_equal(q[-1], q[-10])


def test_hold_at_the_highest_speed_stops_within_eight_degrees():
    s = shaper(max_speed_rad_s=1., max_accel_rad_s2=4.)
    run(s, lambda t: np.full(7, .95), 40)
    assert s.v[0] > .95
    start = s.q.copy()
    q, _ = run(s, None, 40)
    assert s.stopped
    assert np.degrees(q[-1, 0]-start[0]) < 8.


def test_largest_step_stays_below_the_sdk_validator_limit():
    # SDK 1.4.10, J1-J4: 3.77 rad/s over one 250 Hz send.
    assert ShaperSettings(max_speed_rad_s=1.).max_step_rad <= .8*3.77/250


def test_late_tick_cannot_exceed_the_wire_step():
    s = shaper(max_speed_rad_s=1., max_accel_rad_s2=4.)
    measured = np.zeros(7)
    for _ in range(100):
        measured = s.step(np.full(7, .9), measured, .01)
    before = s.q.copy()
    s.step(np.full(7, .9), measured, .2)
    assert np.max(abs(s.q-before)) <= s.settings.max_step_rad+1e-12


def test_selected_joints_only():
    follow = np.zeros(7, dtype=bool)
    follow[6] = True
    s = ReferenceShaper(np.zeros(7), np.r_[-np.ones(6), -.02], np.r_[np.ones(6), .02], follow=follow)
    q, _ = run(s, lambda t: np.full(7, .5), 300)
    np.testing.assert_allclose(q[-1], np.r_[np.zeros(6), .02])
    assert s.limited.tolist() == [False]*6+[True]


@pytest.mark.parametrize('settings', [dict(max_speed_rad_s=1.01), dict(max_accel_rad_s2=0.), dict(max_accel_rad_s2=4.1),
                                      dict(leash_rad=.05), dict(stop_accel_rad_s2=float('nan'))])
def test_settings_outside_the_limits_are_rejected(settings):
    with pytest.raises(ValueError):
        shaper(**settings)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match='outside the reference bounds'):
        ReferenceShaper(np.full(7, 2.), -np.ones(7), np.ones(7))
    s = shaper()
    for target, measured, dt in ((np.full(7, np.nan), np.zeros(7), .01), (np.zeros(7), np.full(7, np.inf), .01),
                                 (np.zeros(7), np.zeros(7), 0.), (np.zeros(6), np.zeros(7), .01)):
        with pytest.raises(ValueError):
            s.step(target, measured, dt)
