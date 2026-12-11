"""Known-weight test: hold specs, the export guard, the fixed scoring windows and the score step."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

NAMES = [f"j{i}" for i in range(14)]
HOLD = dict(pose="P0_nominal", approach="plus", contains_external_load=True,
            hang_after_still_s=8., remove_after_still_s=23., guard_s=3.)


def test_hold_specs_pass_the_trajectory_checks_and_hold_still():
    pytest.importorskip("pinocchio")
    import qpsolvers  # noqa: F401  (collector import order)
    import collect_next_hold as hold
    from collect_next_varied import ExcitationTrajectory
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics

    model = Kinematics(ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                       load_assembly(ROOT / "configs/robot/maver_gp80.yaml")).model
    geo = hold.varied.geometry()
    for index, (pose, approach) in enumerate(hold.episodes()):
        spec = hold.make_hold_spec(index, pose, approach, geo)
        test = spec["hold_test"]
        assert test["contains_external_load"]
        # Both moments and their guard bands fit inside the still window, with something left after.
        length = test["still_window_s"][1] - test["still_window_s"][0]
        assert 1. + 1. <= test["hang_after_still_s"] - test["guard_s"]
        assert test["remove_after_still_s"] + test["guard_s"] + 1.5 <= length
        trajectory = ExcitationTrajectory(model, spec["initial_joint_state"], spec)
        still = np.array([trajectory.joint_state(t)[0] for t in np.arange(25., 60.001, .05)])
        assert np.abs(still - still[0]).max() == 0.
        before = trajectory.joint_state(19.9)[0]
        expected = 1. if approach == "plus" else -1.
        assert np.all(np.sign(before[1:5] - still[0][1:5]) == expected)
        velocity = np.array([trajectory.joint_state(t)[1] for t in np.arange(0., 60.001, .01)])
        assert np.abs(velocity).max() < .45


def test_training_export_refuses_a_weight_recording(tmp_path):
    from hexfellow_deploy.next.events import export_training, plans_external_load

    spec = dict(type="next_varied_session", hold_test=dict(contains_external_load=True))
    hardware = dict(backend="hardware", closed=True, plan=dict(planner=dict(parameters=spec)))
    assert plans_external_load(hardware)
    assert plans_external_load(dict(trajectory_spec=spec))
    assert not plans_external_load(dict(plan=dict(planner=dict(parameters=dict(type="next_varied_session")))))
    assert not plans_external_load({})
    raw = tmp_path / "replay" / "next_raw"
    raw.mkdir(parents=True)
    (raw / "metadata.json").write_text(json.dumps(hardware))
    with pytest.raises(ValueError, match="known-weight"):
        export_training(tmp_path / "replay", "test")
    assert not (tmp_path / "replay" / "training").exists()


def test_recorded_joint_coordinates_are_kept_and_checked_against_the_plan(tmp_path):
    import next_weight_test as wt

    rng = np.random.default_rng(0)
    planned = rng.uniform(-1., 1., 14)
    offset = np.zeros(14); offset[4], offset[11] = np.pi, -np.pi
    sign = np.ones(14); sign[[5, 6, 12, 13]] = -1.
    recorded = np.tile(planned * sign + offset, (300, 1))
    tau = rng.normal(size=(300, 14))
    spec = dict(initial_joint_state=[.3] + planned.tolist(), phases=[])
    meta = dict(backend="hardware", plan=dict(episode_start_s=0., lift_plan_m=.3, planner=dict(
        parameters=spec, j5_offset_rad=[np.pi, -np.pi], preserve_tool_axes_after_j5=True)))
    record = tmp_path / "x_record" / "replay"
    (record / "training").mkdir(parents=True); (record / "next_raw").mkdir()
    (record / "next_raw" / "metadata.json").write_text(json.dumps(meta))

    def save(q):
        np.savez(record / "training" / "episode_0000.npz", time_s=np.arange(300) / 100.,
                 joint_names=np.array(NAMES), q=q, q_cmd=q, qdot=np.zeros_like(q), tau_motor=tau)
    save(recorded)
    loaded = wt.load_recording(record / "training" / "episode_0000.npz")
    assert loaded["name"] == "x_record" and loaded["branch"] == "flipped"
    assert np.array_equal(loaded["q"], recorded) and np.array_equal(loaded["tau"], tau)
    save(np.tile(planned, (300, 1)))            # metadata says flipped, joints are not
    with pytest.raises(ValueError, match="wrist branch"):
        wt.load_recording(record / "training" / "episode_0000.npz")


def chain_model(path):
    """Fifteen-joint stand-in: a lift, then two seven-joint arms with a TCP site 17 cm off the last joint's axis."""
    mujoco = pytest.importorskip("mujoco")

    def arm(side, y):
        axes = ["0 0 1", "0 1 0", "1 0 0", "0 1 0", "1 0 0", "0 1 0", "0 0 1"]
        text, end = "", ""
        for j, axis in enumerate(axes):
            text += (f'<body name="{side}{j}" pos="{".1 " + str(y) + " 0" if j == 0 else ".12 0 -.03"}">'
                     f'<joint name="{side}_j{j}" axis="{axis}"/><geom size=".02" mass=".3"/>')
            end += "</body>"
        return text + f'<site name="{side}_tcp" pos=".17 0 -.02"/>' + end
    xml = ('<mujoco><worldbody><body name="lift"><joint name="maver_x4_asm_URDF_joint_1" type="slide" axis="0 0 1"/>'
           '<geom size=".05" mass="5"/>' + arm("left", .2) + arm("right", -.2) + '</body></worldbody></mujoco>')
    mujoco.mj_saveModel(mujoco.MjModel.from_xml_string(xml), str(path))
    return [f"{side}_j{j}" for side in ("left", "right") for j in range(7)]


def test_the_truth_is_taken_at_the_hang_point_on_j7(tmp_path):
    import next_weight_test as wt

    names = chain_model(tmp_path / "plant.mjb")
    q = np.random.default_rng(1).uniform(-.8, .8, 14)
    down = np.array([0., 0., -9.81])
    torque = lambda plant, arm: -(plant.jacobian(q, .3, arm).T @ down)
    j7 = wt.Plant(tmp_path / "plant.mjb", names)                       # the default
    assert j7.hang_text() == "J7 axis"
    for arm in wt.ARMS:
        on_axis = torque(j7, arm)
        assert abs(on_axis[6]) < 1e-12 and np.abs(on_axis[:4]).max() > .1      # nothing on J7 itself
        # Anywhere along the axis J7 still carries nothing; the model's TCP is 2 cm along and 17 cm out.
        assert abs(torque(wt.Plant(tmp_path / "plant.mjb", names, "j7", (.05, 0.)), arm)[6]) < 1e-12
        tcp = torque(wt.Plant(tmp_path / "plant.mjb", names, "tcp"), arm)
        assert np.allclose(torque(wt.Plant(tmp_path / "plant.mjb", names, "j7", (.02, .17)), arm), tcp)
        assert np.abs(tcp - on_axis).max() > .1
    # Only the vertical line matters: the same point on a link 20 cm lower gives the same torque.
    mujoco = j7.mj
    j7.jacobian(q, .3, "left")
    point, body = j7.hang_point("left"), j7.m.jnt_bodyid[j7.j7["left"]]
    jac = np.zeros((2, 3, j7.m.nv))
    mujoco.mj_jac(j7.m, j7.d, jac[0], None, point, body)
    mujoco.mj_jac(j7.m, j7.d, jac[1], None, point - [0., 0., .2], body)
    assert np.allclose(jac[0].T @ down, jac[1].T @ down)
    with pytest.raises(ValueError, match="hang point"):
        wt.Plant(tmp_path / "plant.mjb", names, "tcp", (.01, 0.))


class FakePlant:
    """Constant Jacobian: 1 kg at the TCP loads J1-J4 by 4, 3, -3.5 and 2.5 Nm."""
    J = np.zeros((3, 7))
    J[2, :4] = np.array([4., 3., -3.5, 2.5]) / 9.81
    J[0, 4:] = .05

    def __init__(self, *_, **__):
        pass

    def hang_text(self):
        return 'J7 axis'

    def jacobian(self, q, lift, arm):
        return self.J

    def gravity(self, Q, lift):
        return np.zeros_like(Q)


def free_torque(q):
    return 2. * np.sin(q) + .5


def recording(name="hold", *, arm="left", mass_g=775., motor_fraction=1., after_fraction=0., still_from=2500,
              samples=6000, on_s=None, off_s=None, hold=HOLD):
    """A held pose with a weight on [on, off): tau = free + fraction * truth, and a share that stays afterwards."""
    t = np.arange(samples) / 100.
    ramp = np.clip(t / (still_from / 100.), 0., 1.)[:, None]
    q = ramp * np.linspace(-.5, .6, 14)
    on = still_from + 800 if on_s is None else int(on_s * 100)
    off = still_from + 2300 if off_s is None else int(off_s * 100)
    truth = -(FakePlant.J.T @ np.array([0., 0., -mass_g / 1000. * 9.81]))
    tau = free_torque(q)
    s = slice(0, 7) if arm == "left" else slice(7, 14)
    tau[on:off, s] += motor_fraction * truth
    tau[off:, s] += after_fraction * truth
    return dict(name=name, path=Path(name), t=t, q=q, qd=np.gradient(q, .01, axis=0), tau=tau, q_cmd=q.copy(),
                lift=.3, hold=hold, joint_names=NAMES, branch="planned", meta={}, plan={}), truth


ESTIMATORS = {"exact": lambda rec: free_torque(rec["q"])}


def test_windows_follow_the_plan_schedule_and_leave_guard_bands():
    import next_weight_test as wt

    rec, _ = recording()
    spans, (on, off, a, b), source = wt.score_windows(rec, dict(), {})
    assert (a, b, on, off, source) == (2500, 6000, 3300, 4800, "schedule")
    assert spans == dict(pre=(2600, 3000), loaded=(3600, 4500), post=(5100, 5950))
    # Options override the plan; times in the log override both.
    spans, idx, _ = wt.score_windows(rec, dict(), dict(hang_after_still_s=10., guard_s=2.))
    assert idx[0] == 3500 and spans["pre"] == (2600, 3300) and spans["loaded"] == (3700, 4600)
    spans, idx, source = wt.score_windows(rec, dict(t_on="31", t_off="50"), {})
    assert idx[:2] == (3100, 5000) and source == "log" and spans["loaded"] == (3400, 4700)
    # A recording made before the plans carried a schedule uses the same defaults.
    assert wt.score_windows(recording(hold={})[0], dict(), {})[0] == dict(pre=(2600, 3000), loaded=(3600, 4500), post=(5100, 5950))
    with pytest.raises(ValueError, match="before the weight"):
        wt.score_windows(rec, dict(t_on="27", t_off="45"), {})
    with pytest.raises(ValueError, match="no still window"):
        wt.score_windows(recording(still_from=5500)[0], dict(), {})


def test_score_recovers_the_weight_and_separates_friction_from_the_model():
    import next_weight_test as wt

    row = dict(arm="left", mass_g="775")
    rec, truth = recording()
    res, series, *_ = wt.score_one(rec, row, FakePlant(), ESTIMATORS)[0::2]
    model = res["models"]["exact"]
    assert np.allclose(res["truth_J1_7"], truth)
    assert res["measured_vs_formula"] == pytest.approx(1.) and model["gain"] == pytest.approx(1.)
    assert model["force_N"]["vertical_ratio"] == pytest.approx(1.)
    assert model["false_rms_J1_4"] < 1e-9 and model["other_arm_step_J1_4"] < 1e-9
    assert res["motor_after_vs_formula"] == pytest.approx(0., abs=1e-9) and not res["timing_notes"]
    assert res["hang_point"] == "J7 axis" and res["largest_tracking_error"] == dict(rad=0., joint="J1")
    assert model["joints"]["J5"]["gain"] is None          # loaded by less than 1.5 Nm: not rated

    # Static friction carries 55% of the load: the motor only sees 45%. The model kept all of that.
    rec, _ = recording(motor_fraction=.45)
    res = wt.score_one(rec, row, FakePlant(), ESTIMATORS)[0]
    assert res["measured_vs_formula"] == pytest.approx(.45)
    assert res["models"]["exact"]["gain"] == pytest.approx(.45)
    assert res["models"]["exact"]["kept_of_motor_step"] == pytest.approx(1.)
    assert any("never rose" in note for note in res["timing_notes"])

    # An estimator that predicts half of the load away is told apart from friction.
    half = {"half": lambda r: free_torque(r["q"]) + .5 * (r["tau"] - free_torque(r["q"]))}
    res = wt.score_one(recording()[0], row, FakePlant(), half)[0]
    assert res["measured_vs_formula"] == pytest.approx(1.)
    assert res["models"]["half"]["kept_of_motor_step"] == pytest.approx(.5)


def test_torque_that_stays_after_removal_is_reported_and_does_not_move_the_windows():
    import next_weight_test as wt

    rec, _ = recording(after_fraction=1.)
    res, truth, series, idx = wt.score_one(rec, dict(arm="left", mass_g="775"), FakePlant(), ESTIMATORS)
    assert idx[:2] == (3300, 4800)
    assert res["models"]["exact"]["gain"] == pytest.approx(1.)
    assert res["motor_after_vs_formula"] == pytest.approx(1.)
    assert res["models"]["exact"]["after_vs_formula"] == pytest.approx(1.)
    assert any("stayed up" in note for note in res["timing_notes"])


def test_a_weight_at_the_wrong_time_is_flagged():
    import next_weight_test as wt

    rec, _ = recording(on_s=40., off_s=52.)
    res = wt.score_one(rec, dict(arm="left", mass_g="775"), FakePlant(), ESTIMATORS)[0]
    assert any("rose at 40.0 s" in note for note in res["timing_notes"])
    res = wt.score_one(rec, dict(arm="left", mass_g="775", t_on="40", t_off="52"), FakePlant(), ESTIMATORS)[0]
    assert res["models"]["exact"]["gain"] == pytest.approx(1.) and not res["timing_notes"]


def test_raw_hardware_logs_are_aligned_by_the_script_not_taken_from_a_page_export(tmp_path, monkeypatch):
    import next_weight_test as wt
    from hexfellow_deploy.next import events

    rec, _ = recording()
    replay = tmp_path / "runs" / "20261210_101500_000_record" / "replay"
    (replay / "next_raw").mkdir(parents=True); (replay / "training").mkdir()
    meta = dict(backend="hardware", closed=True, plan=dict(lift_plan_m=.3, planner=dict(parameters=dict(hold_test=HOLD))))
    (replay / "next_raw" / "metadata.json").write_text(json.dumps(meta))
    (replay / "next_raw" / "events.jsonl.gz").write_bytes(b"")
    arrays = dict(time_s=rec["t"], joint_names=np.array(NAMES), q=rec["q"], q_cmd=rec["q_cmd"], qdot=rec["qd"])
    np.savez(replay / "training" / "episode_0000.npz", tau_motor=rec["tau"] * 0., **arrays)   # a mistaken page export
    calls = []

    def fake_export(directory, output, **_):
        calls.append(Path(directory))
        Path(output).mkdir(parents=True)
        np.savez(Path(output) / "episode_0000.npz", tau_motor=rec["tau"][:100], **{k: v[:100] if k != "joint_names" else v
                                                                                 for k, v in arrays.items()})
        np.savez(Path(output) / "episode_0001.npz", tau_motor=rec["tau"], **arrays)
        quality = dict(episodes=[dict(path="episode_0000.npz", samples=100), dict(path="episode_0001.npz", samples=6000)])
        (Path(output) / "quality.json").write_text(json.dumps(quality))
        return quality
    monkeypatch.setattr(events, "export_episode", fake_export)
    messages = []
    recs = wt.weight_recordings([tmp_path / "runs"], tmp_path / "out" / "aligned", log=messages.append)
    assert calls == [replay / "next_raw"]
    assert len(recs) == 1 and recs[0]["name"] == "20261210_101500_000_record"
    assert np.array_equal(recs[0]["tau"], rec["tau"]) and recs[0]["hold"]["pose"] == "P0_nominal"
    assert any("2 valid segments" in m for m in messages)
    wt.weight_recordings([tmp_path / "runs"], tmp_path / "out" / "aligned", log=messages.append)
    assert len(calls) == 1                       # the aligned copy is reused


def test_score_keeps_going_and_writes_the_report_after_every_trial(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import next_weight_test as wt

    made = {"plus_ok": recording("plus_ok")[0], "minus_sticky": recording("minus_sticky", motor_fraction=.6, after_fraction=.6,
                                                                       hold=dict(HOLD, approach="minus"))[0],
            "too_late": recording("too_late")[0]}
    monkeypatch.setattr(wt, "weight_recordings", lambda paths, cache, log=print: list(made.values()))
    monkeypatch.setattr(wt, "Plant", FakePlant)
    monkeypatch.setattr(wt, "checkpoint_estimator", lambda path, plant_path=None: ESTIMATORS["exact"])
    written = []
    report = wt.write_report
    monkeypatch.setattr(wt, "write_report", lambda results, skipped, *rest: written.append((len(results), len(skipped)))
                        or report(results, skipped, *rest))
    log = tmp_path / "trials.csv"
    log.write_text("recording,arm,mass_g,t_on,t_off,notes\nplus_ok,left,775,,,plate\nmissing,left,775,,,\n"
                   "too_late,left,775,58,70,\nminus_sticky,left,775,,,\n")
    out = tmp_path / "report"
    wt.cmd_score(SimpleNamespace(out=out, models=None, checkpoint=["demo=/models/best.pt"], plant="plant.mjb",
                                 recordings=[tmp_path], log=log, hang_after=None, remove_after=None, guard=None,
                                 detect_fraction=.5, hang='j7', hang_offset_m=(0., 0.)))
    assert written[:4] == [(1, 0), (1, 1), (1, 2), (2, 2)]
    metrics = json.loads((out / "metrics.json").read_text())
    assert [t["recording"] for t in metrics["trials"]] == ["plus_ok", "minus_sticky"]
    assert [s["recording"] for s in metrics["skipped"]] == ["missing", "too_late"]
    assert sorted(p.name for p in out.glob("trial_*.png")) == ["trial_01_plus_ok.png", "trial_02_minus_sticky.png"]
    text = (out / "report.md").read_text()
    assert "Both approach directions" in text and "minus 0.60, plus 1.00; mean 0.80" in text
    assert "Not scored" in text and (out / "summary.png").is_file()
