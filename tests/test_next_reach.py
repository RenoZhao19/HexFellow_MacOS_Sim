"""A planned reach under joint admittance: pushed off its path, the arm returns and arrives.

The robot model plans the path; the arm is a synthetic servo behind the POSITION
session's shaper, as in test_hardware_joint. No robot and no torque model.
"""
import numpy as np
import pytest

from hexfellow_deploy.next.hardware_runtime import DemoEngine
from hexfellow_deploy.next.live import CausalArmSampler
from hexfellow_deploy.next.reach import Reach, hand_line, path_bias
from hexfellow_deploy.robot.joints import JOINTS
from hexfellow_deploy.robotics.hardware.reference_shaper import ReferenceShaper, ShaperSettings

# Both arms as recorded at rest on the robot (runs/next_hw_qv_joint_both_05).
Q0 = np.array([1.367, .622, .436, 1.324, 1.201, -.594, -.198, -1.32, .611, -.468, 1.333, -1.211, -.591, .189])
LIFT = .3
RIGHT = slice(7, 14)
# The servo rests this far from its reference under gravity (0.009 to 0.018 rad measured on joints 1 and 2).
DROOP = np.r_[np.zeros(7), -.015, .012, .006, -.005, 0., 0., 0.]
MOVE = np.array([.10, -.03, -.05])
APPROACH = np.array([0., 0., .05])
PUSH = np.r_[np.zeros(7), 11., -9., 6., -5., 0., 0., 0.]  # a firm hand on the right arm, Nm on the robot
TOOL = (0., 0., .02)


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


def tool_point(engine, q14):
    engine.kinematics.update(dict(zip(JOINTS, np.r_[LIFT, q14])))
    pose = engine.kinematics.pose("right")
    return pose.translation + pose.rotation @ np.array(TOOL)


def distance_from_path(point, corners):
    best = np.inf
    for a, b in zip(corners[:-1], corners[1:]):
        along = np.clip((point - a) @ (b - a) / ((b - a) @ (b - a)), 0., 1.)
        best = min(best, np.linalg.norm(point - a - along * (b - a)))
    return best


def run_reach(push_ticks=(), ticks=3200, move=MOVE, hold_at=None, error=np.zeros(14), start_q=Q0, via=None,
              sag=np.zeros(14), push=PUSH, **settings):
    """``sag`` is extra servo droop per radian J4 has bent from the start: gravity on the held-out arm."""
    """Hold for the bias, arm, reach. Returns the engine, the path corners and one row per tick."""
    engine = DemoEngine(ZeroEstimator(), CausalArmSampler(), mode="compliance", admittance="joint", arm="right",
                        lift_position=LIFT, joint_stiffness=settings.pop("stiffness", None),
                        reach=dict(move_m=move.tolist(), approach_m=APPROACH.tolist(),
                                   tool_offset_m=TOOL, via_rad=via, **settings))
    now = [0.]
    engine.clock = lambda: now[0]
    reference = start_q - DROOP
    q, speed = start_q.copy(), np.zeros(14)
    start = tool_point(engine, q if via is None else np.r_[q[:7], via])
    target = start + move
    corners = [start, target + APPROACH, target]
    shaper = ReferenceShaper(reference[RIGHT], reference[RIGHT] - 3, reference[RIGHT] + 3,
                             ShaperSettings(max_speed_rad_s=.30 / .9, max_accel_rad_s2=.5 * .30 / .135))
    bounds = {side: dict(low=Q0[sl] - 3., high=Q0[sl] + 3.) for side, sl in (("left", slice(0, 7)), ("right", RIGHT))}
    rows = []
    for tick in range(1, ticks + 1):
        following = tick > 210 and not (hold_at is not None and hold_at[0] <= tick < hold_at[1])
        torque = (push if push_ticks and push_ticks[0] <= tick < push_ticks[1] else np.zeros(14)) + (
            # an estimate error that appears once the arm moves, or one given against progress
            error(engine.plan.progress if engine.plan else 0.) if callable(error) else error if tick > 400 else 0.)
        now[0] = tick * .01 + .001
        status = engine.process(dict(
            now=now[0], state="follow" if following else "hold", reference=reference, bounds=bounds,
            frames={side: dict(received=tick * .01 - .001, q=q[sl], qdot=speed[sl], tau_motor=-torque[sl])
                    for side, sl in (("left", slice(0, 7)), ("right", RIGHT))}))
        if following:
            reference = np.r_[reference[:7], shaper.step(status["target"][RIGHT], q[RIGHT], .01)]
        droop = DROOP + sag * abs(q[RIGHT][3] - start_q[RIGHT][3])
        moved = q + (reference + droop - q) * (.01 / .04)
        speed, q = (moved - q) / .01, moved
        tool = tool_point(engine, q)
        offset = np.r_[np.zeros(7), status["right"].get("offset") or np.zeros(7)]
        rows.append(dict(status=status, q=q.copy(), tool=tool, off_path=distance_from_path(tool, corners),
                         reach=status.get("reach"),
                         # how far each joint is from where the plan has it, radians
                         off_plan=float(np.max(np.abs(q - (status["target"] - offset + droop))[RIGHT]))))
        if status.get("reach", {}).get("done") and tick > 400 and rows[-200]["reach"]["done"]:
            break
    return engine, corners, rows


def test_untouched_reach_follows_the_two_lines_and_arrives():
    engine, corners, rows = run_reach()
    final = rows[-1]
    assert final["reach"]["done"] and final["reach"]["progress"] == 1.
    # The measured tool point, droop included, arrives at the target and stays on the lines.
    assert np.linalg.norm(final["tool"] - corners[-1]) < 1e-3
    assert final["reach"]["tool_error_m"] == pytest.approx(np.linalg.norm(final["tool"] - corners[-1]), abs=2e-4)
    assert max(row["off_path"] for row in rows) < 3e-3
    assert not any(row["status"]["right"]["gate_active"] for row in rows[210:])
    # The left arm is never moved.
    assert all(np.array_equal(row["status"]["target"][:7], (Q0 - DROOP)[:7]) for row in rows)


def test_pushed_arm_yields_waits_returns_to_the_path_and_arrives():
    engine, corners, rows = run_reach(push_ticks=(600, 900))
    progress = np.array([row["reach"]["progress"] if row["reach"] else 0. for row in rows])
    off_path = np.array([row["off_path"] for row in rows])
    # Pushed for 3 s: the hand is carried well off the path and the plan clock stands still.
    assert off_path[880] > .05
    assert progress[899] - progress[640] < .002
    assert 0. < progress[640] < .5
    # Released: the arm is back on the path before the reach has moved on by 3% ...
    back = 900 + int(np.argmax(off_path[900:] < 3e-3))
    assert back < 1200 and progress[back] - progress[899] < .03
    # ... and from there it stays on the path and arrives as an untouched reach does.
    assert off_path[back:].max() < 3e-3
    final = rows[-1]
    assert final["reach"]["done"] and np.linalg.norm(final["tool"] - corners[-1]) < 1e-3
    # It took the untouched reach's time plus about the time it was pushed and returned.
    untouched = len(run_reach()[2])
    assert 300 < len(rows) - untouched < 500


def test_estimate_error_outside_the_deadband_slows_the_reach_but_it_still_arrives():
    # After a motion the estimate of an untouched arm reached 3.8 Nm on joint 1, 0.8 Nm past its deadband.
    error = np.zeros(14)
    error[7], error[8] = 3.9, -3.6
    engine, corners, rows = run_reach(error=error)
    carried = rows[1000]["status"]["right"]["offset"]
    # Less than 0.9 Nm / 30 Nm/rad: the deadband is wider on a moving joint.
    assert .015 < carried[0] < .9 / 30
    assert rows[1000]["off_path"] > .005  # the arm follows the path that far beside it
    untouched = len(run_reach()[2])
    assert untouched < len(rows) < 2.2 * untouched
    # At the end the feedback is switched off; done means the error no longer displaces the arm.
    assert rows[-1]["reach"]["done"] and np.linalg.norm(rows[-1]["tool"] - corners[-1]) < 1e-3


def test_push_at_the_end_is_followed_by_a_return_before_the_reach_is_done():
    engine, corners, rows = run_reach()
    last = len(rows) - 200  # the tick at which the untouched reach was first done
    engine, corners, rows = run_reach(push_ticks=(last - 60, last + 240))
    assert not any(row["reach"]["done"] for row in rows[:last + 240] if row["reach"])
    assert rows[last + 200]["off_path"] > .05
    assert rows[-1]["reach"]["done"] and np.linalg.norm(rows[-1]["tool"] - corners[-1]) < 1e-3
    # Done switches the feedback off: a later push no longer moves the arm.
    status = rows[-1]["status"]
    assert not status["right"]["gate_active"] and status["right"]["torque_beyond_deadband_nm"] == [0.] * 7


def test_hold_and_arming_again_plans_a_new_reach_to_the_same_target():
    engine, corners, rows = run_reach(hold_at=(700, 1000))
    assert rows[850]["reach"] is None  # no reach while held
    np.testing.assert_allclose(rows[990]["q"], rows[800]["q"], atol=1e-4)  # and the arm stays where it stopped
    assert rows[1002]["reach"]["progress"] < .01  # a new path from there
    assert rows[-1]["reach"]["done"] and np.linalg.norm(rows[-1]["tool"] - corners[-1]) < 1e-3


def test_target_out_of_reach_or_out_of_range_is_refused_when_the_reach_starts():
    with pytest.raises(ValueError, match="cannot reach"):
        run_reach(move=np.array([0., 0., -.30]), ticks=230)
    engine, _, _ = run_reach(ticks=205)
    low, high = Q0 - 3., Q0 + 3.
    high[8] = Q0[8] + .05
    with pytest.raises(ValueError, match="joint range"):
        Reach.plan(engine.kinematics, "right", LIFT, Q0, Q0, [tool_point(engine, Q0) + [.10, 0., -.08]],
                   tool_offset=TOOL, low14=low, high14=high)


def test_target_given_in_base_metres_is_the_same_reach():
    probe, corners, _ = run_reach(ticks=205)
    engine = DemoEngine(ZeroEstimator(), CausalArmSampler(), mode="compliance", admittance="joint", arm="right",
                        lift_position=LIFT, reach=dict(target_m=corners[-1].tolist(), approach_m=APPROACH.tolist(),
                                                       tool_offset_m=TOOL))
    relative = DemoEngine(ZeroEstimator(), CausalArmSampler(), mode="compliance", admittance="joint", arm="right",
                          lift_position=LIFT, reach=dict(move_m=MOVE.tolist(), approach_m=APPROACH.tolist(),
                                                         tool_offset_m=TOOL))
    np.testing.assert_allclose(engine._plan_reach(Q0, Q0 - DROOP, {}).increments,
                               relative._plan_reach(Q0, Q0 - DROOP, {}).increments, atol=1e-9)


def test_reach_from_the_straight_home_posture_names_the_stretched_elbow():
    # The arm as it was at Enter on 2026-12-11 (runs/next_hw_reach_right_01): hanging straight down.
    home = Q0.copy()
    home[RIGHT] = [-1.565, 1.561, -1.572, .007, -.003, -.005, -.001]
    engine, _, _ = run_reach(ticks=205)
    start = tool_point(engine, home)
    with pytest.raises(ValueError, match=r"elbow, joint 4, at \+0.01 rad\): start from a posture with the elbow bent"):
        Reach.plan(engine.kinematics, "right", LIFT, home, home, [start + [.10, -.03, 0.]], tool_offset=TOOL)
    with pytest.raises(ValueError) as refused:  # a bent arm that cannot reach is not called stretched
        Reach.plan(engine.kinematics, "right", LIFT, Q0, Q0, [tool_point(engine, Q0) + [0., 0., -.30]], tool_offset=TOOL)
    assert "cannot reach" in str(refused.value) and "stretched" not in str(refused.value)


def test_reach_needs_one_arm_joint_admittance_and_the_lift_position():
    reach = dict(target_m=[.5, -.3, .8])
    for options in (dict(arm="both", lift_position=LIFT), dict(arm="right"),
                    dict(arm="right", lift_position=LIFT, admittance="hand", controller_factory=lambda *a, **k: None)):
        with pytest.raises(ValueError, match="reach needs"):
            DemoEngine(ZeroEstimator(), CausalArmSampler(), mode="compliance",
                       **dict(dict(admittance="joint"), **options), reach=reach)


def test_path_is_a_straight_line_of_the_tool_point_with_the_hand_orientation_kept():
    engine, _, _ = run_reach(ticks=205)
    kinematics = engine.kinematics
    start = tool_point(engine, Q0)
    kinematics.update(dict(zip(JOINTS, np.r_[LIFT, Q0])))
    rotation = kinematics.pose("right").rotation.copy()
    rows, marks = hand_line(kinematics, "right", LIFT, Q0, [start + MOVE], TOOL)
    assert marks == [len(rows) - 1]
    for row in rows:
        q = np.r_[Q0[:7], row]
        assert distance_from_path(tool_point(engine, q), [start, start + MOVE]) < 2e-5
        np.testing.assert_allclose(kinematics.pose("right").rotation, rotation, atol=2e-4)
    np.testing.assert_allclose(tool_point(engine, np.r_[Q0[:7], rows[-1]]), start + MOVE, atol=2e-5)


def test_preview_and_plot_tools_describe_a_pushed_reach(tmp_path, capsys):
    import importlib.util
    import json
    from pathlib import Path
    from hexfellow_deploy.next.hardware_runtime import plain
    path = Path(__file__).resolve().parents[1] / "scripts/next_reach.py"
    spec = importlib.util.spec_from_file_location("next_reach_tool", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    observed = tmp_path / "observe"
    observed.mkdir()
    (observed / "diagnostic_samples.jsonl").write_text(json.dumps(dict(q=Q0.tolist(), qdot=[0.] * 14)) + "\n")
    tool.main(["preview", str(observed), "--reach-move", *map(str, MOVE), "--reach-approach", *map(str, APPROACH),
               "--reach-tool-offset", *map(str, TOOL), "--lift-position", str(LIFT)])
    assert "Duration" in capsys.readouterr().out and (observed / "reach_preview.png").is_file()

    _, _, rows = run_reach(push_ticks=(600, 900))
    run = tmp_path / "reach"
    run.mkdir()
    (run / "invocation.json").write_text(json.dumps(dict(arm="right", lift_position=LIFT, reach_plan=dict(
        target_m=None, move_m=MOVE.tolist(), approach_m=APPROACH.tolist(), tool_offset_m=list(TOOL)))))
    (run / "diagnostic_samples.jsonl").write_text("".join(json.dumps(plain(r["status"])) + "\n" for r in rows))
    tool.main(["plot", str(run)])
    out = capsys.readouterr().out
    pushes = [line for line in out.splitlines() if "pushed" in line]
    assert len(pushes) == 1 and "progress stood at 29-30%" in pushes[0]  # it slows as the push builds
    carried, back = (float(v) for v in __import__("re").findall(r"([\d.]+) mm off", pushes[0]))
    assert carried > 100 and back < 5
    assert "tool point 0.0 mm from the target" in out and (run / "reach_plot.png").is_file()


# The right arm hanging straight down, as measured at home (runs/next_hw_reach_right_01), and a
# posture with the hand in front of it that the arm was in (runs/next_hw_reach_pose_01).
HOME = np.r_[Q0[:7], -1.565, 1.561, -1.572, .007, -.003, -.005, -.001]
FRONT = [-1.728, 1.282, -1.198, 1.79, -.166, .364, .13]
FURTHER = np.array([.15, 0., -.05])


def test_from_home_the_arm_moves_to_the_front_posture_then_reaches_further_and_arrives():
    engine, corners, rows = run_reach(start_q=HOME, via=FRONT, move=FURTHER, ticks=6000)
    final = rows[-1]
    assert final["reach"]["done"] and np.linalg.norm(final["tool"] - corners[-1]) < 1e-3
    np.testing.assert_allclose(corners[-1] - corners[0], FURTHER, atol=1e-9)
    # It passes through the front posture: the measured arm is there when the line begins.
    at_front = min(rows, key=lambda row: np.max(np.abs(row["q"][RIGHT] - FRONT)))
    assert np.max(np.abs(at_front["q"][RIGHT] - FRONT)) < 2e-3
    assert max(row["off_plan"] for row in rows) < .03  # servo lag only
    # The straight part stays on its two lines.
    line = rows[rows.index(at_front) + 5:]
    assert max(row["off_path"] for row in line) < 3e-3
    assert len(rows) < 4000  # under 40 s, the bias included


@pytest.mark.parametrize("push", [(800, 1100), (2400, 2700)])  # in the joint move, in the straight line
def test_from_home_a_push_on_either_part_is_followed_by_a_return_to_the_plan(push):
    engine, corners, rows = run_reach(start_q=HOME, via=FRONT, move=FURTHER, push_ticks=push, ticks=7000)
    off = np.array([row["off_plan"] for row in rows])
    progress = np.array([row["reach"]["progress"] if row["reach"] else 0. for row in rows])
    assert off[push[1] - 20] > .1  # carried well off the plan
    assert progress[push[1] - 1] - progress[push[0] + 40] < .002  # while the plan waited
    back = push[1] + int(np.argmax(off[push[1]:] < .03))
    assert back < push[1] + 150 and off[back:].max() < .03
    assert rows[-1]["reach"]["done"] and np.linalg.norm(rows[-1]["tool"] - corners[-1]) < 1e-3


def test_after_arrival_the_sag_of_the_held_out_arm_is_taken_out():
    # As measured on 2026-12-11: J1 0.025 rad and J4 0.008 rad off at the end, none at home.
    # J1 the other way here, so that with DROOP it stays inside the transport's 0.04 rad leash.
    sag = np.r_[np.zeros(7), .025, 0., 0., -.008, 0., 0., 0.] / 1.8
    engine, corners, rows = run_reach(start_q=HOME, via=FRONT, move=FURTHER, ticks=6000, sag=sag)
    arrived = next(i for i, row in enumerate(rows) if row["reach"] and row["reach"]["done"])
    assert np.linalg.norm(rows[arrived]["tool"] - corners[-1]) > .005  # the sag, before
    assert np.linalg.norm(rows[-1]["tool"] - corners[-1]) < 1e-3  # 2 s later


# The springs used for a light hand: 5 Nm/rad on joints 1 to 4.
SOFT = (5., 5., 5., 5., 3., 3., 3.)
LIGHT = np.r_[np.zeros(7), 4.5, -4., 0., -2.5, 0., 0., 0.]  # 1 to 1.5 Nm past the deadband


def posture_error(progress):
    """The untouched estimate from home on 2026-12-11, roughly: joints 1, 2 and 4 against progress."""
    return np.r_[np.zeros(7), np.interp(progress, [0, .2, .6, .8, 1], [0, 2.1, .8, -4.1, -3.4]),
                 np.interp(progress, [0, .2, .6, 1], [0, 1.8, 3.5, 4.2]), 0.,
                 np.interp(progress, [0, .15, .6, .7, 1], [0, 1.4, -2.5, -.5, .4]), 0., 0., 0.]


def test_with_soft_springs_the_path_estimate_of_an_untouched_run_keeps_the_arm_on_the_plan():
    home = dict(start_q=HOME, via=FRONT, move=FURTHER, ticks=9000, error=posture_error)
    # Not subtracted, the estimator's posture error stops the soft arm's plan half way.
    engine, corners, stuck = run_reach(**home, stiffness=SOFT)
    assert not stuck[-1]["reach"]["done"] and max(row["off_plan"] for row in stuck) > .1
    with pytest.raises(ValueError, match="did not finish"):
        path_bias([row["status"] for row in stuck], "right")
    # With the default springs the untouched reach is slowed but arrives, as on the robot.
    engine, corners, first = run_reach(**home)
    table = path_bias([row["status"] for row in first], "right")
    engine, corners, rows = run_reach(**home, stiffness=SOFT, bias_nm=table.tolist())
    assert max(row["off_plan"] for row in rows) < .03  # servo lag only
    assert rows[-1]["reach"]["done"] and np.linalg.norm(rows[-1]["tool"] - corners[-1]) < 1e-3
    assert len(rows) < 3300  # the planned time: nothing slowed the clock
    # A table made from a run that itself subtracted one is the same table.
    again = path_bias([row["status"] for row in rows], "right")
    assert np.max(np.abs(again - table)) < .3


@pytest.mark.parametrize("ticks", [(800, 1100), (2400, 2700)])
def test_with_soft_springs_a_light_push_is_followed_and_the_arm_returns_to_the_plan(ticks):
    home = dict(start_q=HOME, via=FRONT, move=FURTHER, ticks=9000, error=posture_error)
    table = path_bias([row["status"] for row in run_reach(**home)[2]], "right")
    engine, corners, rows = run_reach(**home, stiffness=SOFT, bias_nm=table.tolist(), push_ticks=ticks, push=LIGHT)
    off = np.array([row["off_plan"] for row in rows])
    assert off[ticks[1] - 20] > .1  # a light hand carries it well off the plan
    back = ticks[1] + int(np.argmax(off[ticks[1]:] < .03))
    assert back < ticks[1] + 250 and off[back:].max() < .03
    assert rows[-1]["reach"]["done"] and np.linalg.norm(rows[-1]["tool"] - corners[-1]) < 1e-3
