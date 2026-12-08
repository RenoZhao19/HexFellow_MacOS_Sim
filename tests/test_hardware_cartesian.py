"""Offline tests of real owned FK/IK; ideal reference tracking is not hardware evidence."""
import numpy as np
import pytest

from hexfellow_deploy.next.hardware_cartesian import FixedGoalAdmittance


@pytest.fixture
def q14():
    # Offline configuration only: the adapter never chooses a startup pose.
    right = np.array([-1.2474970114201773, .5043878145917352, -.5124911622895918,
                      1.3629251005083702, 1.932356295405531, .6020770602933879,
                      -.19650667000133545])
    return np.r_[right * [-1, 1, -1, 1, -1, 1, -1], right]


def make_adapter(tmp_path, side="right"):
    return FixedGoalAdmittance(.3, side, profile_directory=tmp_path)


def jacobian(adapter, q, side):
    region = slice(1, 8) if side == "left" else slice(8, 15)
    return adapter.pin.computeFrameJacobian(
        adapter.core.model, adapter._fk_data, adapter._q15(q), adapter._frame_ids[side],
        adapter.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, region]


def test_captures_measured_goals_and_holds_both_arms(tmp_path, q14):
    adapter = make_adapter(tmp_path)
    q14[3] += .03
    np.testing.assert_array_equal(adapter.start(q14, np.zeros(14), 100.), q14)
    for index in range(1, 11):
        target, status = adapter.step(q14, np.zeros(14), np.zeros(14), 100. + .01 * index)
        np.testing.assert_allclose(target, q14, atol=1e-9)
        assert status["left"]["tcp_error_m"] < 1e-12
        assert status["right"]["tcp_error_m"] < 1e-12
    assert adapter.core._last_feedback_received is None
    assert adapter.core.config.control_dt == .01
    assert adapter.core.model.nq == 15
    assert adapter.metadata["qualification"] == "uncommissioned"
    assert adapter.metadata["self_collision_enabled"] is False
    assert "POSITION" in adapter.metadata["actuation"]


@pytest.mark.parametrize("side", ["left", "right"])
def test_owned_ik_push_direction_release_and_reference_limits(tmp_path, q14, side):
    adapter = make_adapter(tmp_path, side)
    adapter.start(q14, np.zeros(14), 100.)
    initial_pose = adapter.goals[side].translation.copy()
    active = slice(0, 7) if side == "left" else slice(7, 14)
    inactive = slice(7, 14) if side == "left" else slice(0, 7)
    q, velocity = q14.copy(), np.zeros(14)
    positions, offsets, errors = [q.copy()], [], []
    peak_x = 0.
    for index in range(1, 601):
        torque = np.zeros(14)
        if 30 < index <= 230:
            torque[active] = jacobian(adapter, q, side).T @ np.array([5., 0, 0, 0, 0, 0])
        target, status = adapter.step(q, velocity, torque, 100. + .01 * index)
        np.testing.assert_array_equal(target[inactive], q14[inactive])
        assert adapter.last_result.positions[0] == .3
        assert np.all(target >= adapter.core.model.lowerPositionLimit[1:])
        assert np.all(target <= adapter.core.model.upperPositionLimit[1:])
        offsets.append(status[side]["offset"])
        errors.append(status[side]["tcp_error_m"])
        if index == 230:
            pose = adapter._poses(adapter._q15(q))[side]
            peak_x = pose.translation[0] - initial_pose[0]
            assert status[side]["gate_active"]
        velocity = (target - q) / .01
        q = target
        positions.append(q.copy())
    offsets, positions = np.asarray(offsets), np.asarray(positions)
    assert peak_x > .015  # Positive on-robot x force produces positive TCP displacement.
    assert np.max(np.linalg.norm(offsets[:, :3], axis=1)) <= .02 + 1e-12
    assert np.max(np.linalg.norm(offsets[:, 3:], axis=1)) <= .05 + 1e-12
    speed = np.diff(positions, axis=0) / .01
    acceleration = np.diff(np.vstack([np.zeros(14), speed]), axis=0) / .01
    jerk = np.diff(np.vstack([np.zeros(14), acceleration]), axis=0) / .01
    assert np.max(np.abs(speed)) <= .15 + 1e-8
    assert np.max(np.abs(acceleration)) <= .5 + 1e-6
    assert np.max(np.abs(jerk)) <= 5. + 1e-3
    assert errors[-1] < .0015
    assert np.max(errors[-100:]) < .002
    assert np.linalg.norm(offsets[-1]) < 1e-6
    assert not status[side]["gate_active"]


def test_opposite_arm_torque_and_selected_null_torque_do_not_move_reference(tmp_path, q14):
    adapter = make_adapter(tmp_path)
    adapter.start(q14, np.zeros(14), 100.)
    _, _, vt = np.linalg.svd(jacobian(adapter, q14, "right"), full_matrices=True)
    torque = np.r_[np.full(7, 20.), 10. * vt[-1]]
    for index in range(1, 21):
        target, status = adapter.step(q14, np.zeros(14), torque, 100. + .01 * index)
        np.testing.assert_allclose(target, q14, atol=1e-9)
        assert not status["left"]["gate_active"]
        assert not status["right"]["gate_active"]
    assert status["right"]["discarded_null_torque_norm_nm"] == pytest.approx(10.)


@pytest.mark.parametrize("time_delta,control_delta,match", [
    (.02, .02, "contiguous"), (.01, .06, "stale"), (.01, 0., "future"),
])
def test_timing_fault_latches(tmp_path, q14, time_delta, control_delta, match):
    adapter = make_adapter(tmp_path)
    adapter.start(q14, np.zeros(14), 100.)
    with pytest.raises(ValueError, match=match):
        adapter.step(q14, np.zeros(14), np.zeros(14), 100. + time_delta,
                     control_time_s=100. + control_delta)
    with pytest.raises(RuntimeError, match="latched"):
        adapter.step(q14, np.zeros(14), np.zeros(14), 100.01)
    with pytest.raises(RuntimeError, match="fault-free"):
        adapter.start(q14, np.zeros(14), 101., reacquire=True)


def test_explicit_stationary_reacquisition_reuses_core(tmp_path, q14):
    adapter = make_adapter(tmp_path)
    core = adapter.core
    adapter.start(q14, np.zeros(14), 100.)
    adapter.step(q14, np.zeros(14), np.zeros(14), 100.01)
    with pytest.raises(RuntimeError, match="reacquisition"):
        adapter.start(q14, np.zeros(14), 101.)
    q14[3] += .02
    adapter.start(q14, np.zeros(14), 101., reacquire=True)
    assert adapter.core is core
    target, _ = adapter.step(q14, np.zeros(14), np.zeros(14), 101.01)
    np.testing.assert_allclose(target, q14, atol=1e-9)
    with pytest.raises(ValueError, match="stationary"):
        adapter.start(q14, np.ones(14) * .02, 102., reacquire=True)


def test_nonfinite_torque_latches_and_enabled_requires_boolean(tmp_path, q14):
    adapter = make_adapter(tmp_path)
    adapter.start(q14, np.zeros(14), 100.)
    torque = np.zeros(14)
    torque[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        adapter.step(q14, np.zeros(14), torque, 100.01)
    other = make_adapter(tmp_path / "other")
    other.start(q14, np.zeros(14), 100.)
    with pytest.raises(ValueError, match="boolean"):
        other.step(q14, np.zeros(14), np.zeros(14), 100.01, enabled="yes")


@pytest.mark.parametrize("arguments", [
    {"lift_position": -.01}, {"lift_position": .6}, {"lift_position": True},
    {"lift_position": .3, "selected_arm": "both"},
    {"lift_position": .3, "max_translation": .03},
    {"lift_position": .3, "gate_on": {"left": 1.}},
    {"lift_position": .3, "gate_on": .5, "gate_off": .6},
])
def test_invalid_configuration_rejected_before_native_initialization(arguments):
    with pytest.raises(ValueError):
        FixedGoalAdmittance(**arguments)


def test_control_clock_can_advance_faster_than_grid_when_draining_recent_samples(tmp_path, q14):
    adapter = make_adapter(tmp_path)
    adapter.start(q14, np.zeros(14), 100.)
    # Distinct real receive-grid epochs, with separate increasing host clocks.
    # The worker still has to check completion age and bound its catch-up queue.
    first, _ = adapter.step(q14, np.zeros(14), np.zeros(14), 100.01,
                            control_time_s=100.025)
    second, _ = adapter.step(q14, np.zeros(14), np.zeros(14), 100.02,
                             control_time_s=100.026)
    np.testing.assert_allclose(first, q14, atol=1e-9)
    np.testing.assert_allclose(second, q14, atol=1e-9)
