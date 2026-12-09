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
    # The solver may now change speed at 8 rad/s2 and 800 rad/s3 to slow for a held
    # joint. An unobstructed push stays far below both: its smoothness comes from
    # the virtual mass, the Cartesian target limits and the acceleration cost.
    assert np.max(np.abs(acceleration)) <= 1.
    assert np.max(np.abs(jerk)) <= 20.
    assert errors[-1] < .0015
    assert np.max(errors[-100:]) < .002
    assert np.linalg.norm(offsets[-1]) < 1e-6
    assert not status[side]["gate_active"]


def pushed_offsets(adapter, q14, forces):
    """Largest hand travel for each sustained x force, with ideal reference tracking."""
    adapter.start(q14, np.zeros(14), 100.)
    q, velocity, travel, index = q14.copy(), np.zeros(14), [], 0
    for force in forces:
        peak = 0.
        for _ in range(250):
            index += 1
            torque = np.zeros(14)
            torque[7:] = jacobian(adapter, q, "right").T @ np.array([force, 0, 0, 0, 0, 0])
            target, status = adapter.step(q, velocity, torque, 100. + .01 * index)
            peak = max(peak, float(np.linalg.norm(status["right"]["offset"][:3])))
            velocity, q = (target - q) / .01, target
        travel.append(peak)
    return travel


def test_force_clip_and_deadband_make_travel_follow_the_push(tmp_path, q14):
    # On 2026-12-07 every push that opened the 4 Nm gate was above the 8 N clip
    # (median 15.5 N), so with 100 N/m each one asked for the whole 2 cm.
    default = make_adapter(tmp_path / "default")
    assert pushed_offsets(default, q14, [12., 24.]) == pytest.approx([.02, .02], abs=1e-9)
    # Clip above the pushes, deadband at the gate's force, spring sized to the travel.
    adapter = FixedGoalAdmittance(.3, "right", profile_directory=tmp_path / "scaled",
                                  stiffness=1100., max_force=30., force_deadband=8.)
    light, firm, clipped = pushed_offsets(adapter, q14, [12., 24., 60.])
    assert light == pytest.approx((12-8)/1100, rel=.15)
    assert firm == pytest.approx((24-8)/1100, rel=.15)
    assert clipped == pytest.approx(.02, abs=1e-9)
    assert adapter.metadata["max_force_n"] == 30. and adapter.metadata["force_deadband_n"] == 8.


def test_smaller_hand_rotation_leaves_the_wrist_more_travel(tmp_path, q14):
    # On 2026-12-08 a sideways push at the 2 cm and 0.05 rad limits put right
    # joint 7 at the 0.15 rad excursion guard and the session stopped.
    def wrist_travel(adapter):
        adapter.start(q14, np.zeros(14), 100.)
        q, velocity, rotation, travel = q14.copy(), np.zeros(14), 0., 0.
        for index in range(1, 301):
            torque = np.zeros(14)
            torque[7:] = jacobian(adapter, q, "right").T @ np.array([0, 20., 0, 0, 0, -3.])
            target, status = adapter.step(q, velocity, torque, 100. + .01 * index)
            rotation = max(rotation, float(np.linalg.norm(status["right"]["offset"][3:])))
            travel = max(travel, float(np.max(np.abs(target - q14)[11:])))
            velocity, q = (target - q) / .01, target
        assert np.linalg.norm(status["right"]["offset"][:3]) == pytest.approx(.02, abs=1e-6)
        return rotation, travel

    rotation, travel = wrist_travel(make_adapter(tmp_path / "default"))
    assert rotation == pytest.approx(.05, abs=1e-6)
    limited = FixedGoalAdmittance(.3, "right", profile_directory=tmp_path / "limited", max_rotation=.005)
    small_rotation, small_travel = wrist_travel(limited)
    assert small_rotation <= .005 + 1e-9
    assert small_travel < travel - .02
    assert limited.metadata["max_rotation_rad"] == .005


def slid_joint_run(adapter, q14, joint, gap=.25, speed=.35):
    """A hand slides one joint away from a reference that holds its goal."""
    adapter.start(q14, np.zeros(14), 100.)
    q = q14.copy()
    for index in range(1, int(gap / speed / .01) + 1):
        velocity = np.zeros(14)
        velocity[joint] = speed
        q[joint] += speed * .01
        adapter.step(q, velocity, np.zeros(14), 100. + .01 * index)
    return abs(q[joint] - q14[joint])


@pytest.mark.parametrize("joint, fault", [(8, "NoSolutionFound"), (1, "inactive coordinate")])
def test_nominal_gain_scale_sets_how_far_a_hand_may_slide_a_joint(tmp_path, q14, joint, fault):
    # 2026-12-08: a firm push slid right joint 1, right joint 2 and, in a third
    # session, joint 2 of the locked left arm about 0.17 rad from the reference.
    # The motors gave 15 Nm; the rule counted 46.8 Nm and stopped each session.
    with pytest.raises(RuntimeError, match=fault):
        slid_joint_run(make_adapter(tmp_path / "nominal"), q14.copy(), joint)
    scaled = FixedGoalAdmittance(.3, "right", profile_directory=tmp_path / "scaled", nominal_gain_scale=.4)
    assert slid_joint_run(scaled, q14.copy(), joint) == pytest.approx(.2485, abs=.004)
    assert scaled.metadata["nominal_servo_gain_scale"] == .4
    # The rule is still there, further out.
    further = FixedGoalAdmittance(.3, "right", profile_directory=tmp_path / "further", nominal_gain_scale=.4)
    with pytest.raises(RuntimeError, match=fault):
        slid_joint_run(further, q14.copy(), joint, gap=.6)


@pytest.mark.parametrize("speed", [.174, .3, .5])
def test_joint_snapping_back_does_not_stop_or_speed_up_the_reference(tmp_path, q14, speed):
    # On 2026-12-07 right J1 broke free of static friction after a release; the
    # solver rejected its 0.18 rad/s. It now accepts up to 0.5; the session brakes at 0.6.
    adapter = make_adapter(tmp_path)
    adapter.start(q14, np.zeros(14), 100.)
    q, reference = q14.copy(), [q14.copy()]
    for index in range(1, 201):
        torque, velocity = np.zeros(14), np.zeros(14)
        if 10 < index <= 100:
            torque[7:] = jacobian(adapter, q, "right").T @ np.array([5., 0, 0, 0, 0, 0])
        if 100 < index <= 106:
            velocity[7] = speed
            q[7] += speed * .01
        target, _ = adapter.step(q, velocity, torque, 100. + .01 * index)
        reference.append(target)
    assert np.max(np.abs(np.diff(reference, axis=0))) / .01 <= .135 + 1e-8
    assert np.max(np.abs(np.asarray(reference) - q14)) > .01


def held_arm_run(adapter, q14, holds, steps=600):
    """Joints trail the reference like the POSITION servo; a hand stops them during ``holds``."""
    adapter.start(q14, np.zeros(14), 100.)
    q, target, lead = q14.copy(), q14.copy(), 0.
    for index in range(1, steps + 1):
        torque = np.zeros(14)
        if 10 < index <= 400:
            torque[7:] = jacobian(adapter, q, "right").T @ np.array([8., 0, 0, 0, 0, 0])
        held = any(first < index <= last for first, last in holds)
        moved = q.copy() if held else q + (target - q) * (.01 / .14)
        velocity, q = (moved - q) / .01, moved
        target, _ = adapter.step(q, velocity, torque, 100. + .01 * index)
        lead = max(lead, np.max(np.abs(target - q)))
    return lead


def test_hand_holding_the_arm_slows_the_reference_instead_of_stopping(tmp_path, q14):
    # Four hardware sessions on 2026-12-07 stopped with "NoSolutionFound": the
    # reference was ahead of a held wrist joint and could not slow down.
    adapter = FixedGoalAdmittance(.3, "right", profile_directory=tmp_path, max_translation=.05)
    lead = held_arm_run(adapter, q14, [(150, 400), (430, 500)])
    assert lead > .05  # The holds did leave the reference ahead of the arm.


def test_rejected_reference_names_the_limits_in_conflict(tmp_path, q14, monkeypatch):
    from hexfellow_deploy.next import hardware_cartesian
    # The limits used on 2026-12-07, to produce the solver failure seen then.
    monkeypatch.setattr(hardware_cartesian, "REFERENCE_ACCELERATION_RAD_S2", .5)
    monkeypatch.setattr(hardware_cartesian, "REFERENCE_JERK_RAD_S3", 5.)
    adapter = FixedGoalAdmittance(.3, "right", profile_directory=tmp_path, max_translation=.05)
    with pytest.raises(RuntimeError, match=r"NoSolutionFound.*right joint \d: .*JointReferenceLimit"
                                           r".*reference leads the measured joint by"):
        held_arm_run(adapter, q14, [(0, 400)])
    failure = adapter.last_failure
    assert failure["fault_kind"] == "qp_no_solution"
    assert {"JointReferenceLimit", "JerkLimit"} == {
        failure["conflicts"][0]["lower_limit"], failure["conflicts"][0]["upper_limit"]}
    assert np.max(np.abs(failure["reference_minus_measured_rad"])) > .04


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
    {"lift_position": .3, "max_translation": .11},
    {"lift_position": .3, "reference_speed": .3},
    {"lift_position": .3, "gate_on": {"left": 1.}},
    {"lift_position": .3, "gate_on": .5, "gate_off": .6},
    {"lift_position": .3, "max_force": 41.},
    {"lift_position": .3, "max_rotation": .06},
    {"lift_position": .3, "nominal_gain_scale": .29},
    {"lift_position": .3, "nominal_gain_scale": 1.01},
    {"lift_position": .3, "max_rotation": 0.},
    {"lift_position": .3, "max_force": 8., "force_deadband": 8.},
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
