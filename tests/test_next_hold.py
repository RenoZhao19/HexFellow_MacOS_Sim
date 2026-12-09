"""Known-weight test: hold specs are valid and still; the SDK joint convention round-trips."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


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
        trajectory = ExcitationTrajectory(model, spec["initial_joint_state"], spec)
        still = np.array([trajectory.joint_state(t)[0] for t in np.arange(25., 60.001, .05)])
        assert np.abs(still - still[0]).max() == 0.
        before = trajectory.joint_state(19.9)[0]
        expected = 1. if approach == "plus" else -1.
        assert np.all(np.sign(before[1:5] - still[0][1:5]) == expected)
        velocity = np.array([trajectory.joint_state(t)[1] for t in np.arange(0., 60.001, .01)])
        assert np.abs(velocity).max() < .45


def test_sdk_convention_round_trip(tmp_path):
    import next_weight_test as wt

    rng = np.random.default_rng(0)
    model_q = rng.uniform(-1., 1., (300, 14))
    tau = rng.normal(size=(300, 14))
    offset = np.zeros(14); offset[4], offset[11] = np.pi, -np.pi
    sign = np.ones(14); sign[[5, 6, 12, 13]] = -1.
    spec = dict(initial_joint_state=[.3] + model_q[0].tolist(), phases=[])
    meta = dict(backend="hardware", plan=dict(episode_start_s=0., lift_plan_m=.3, planner=dict(
        parameters=spec, j5_offset_rad=[np.pi, -np.pi], preserve_tool_axes_after_j5=True)))
    record = tmp_path / "x_record" / "replay"
    (record / "training").mkdir(parents=True); (record / "next_raw").mkdir()
    (record / "next_raw" / "metadata.json").write_text(json.dumps(meta))
    np.savez(record / "training" / "episode_0000.npz", time_s=np.arange(300) / 100.,
             joint_names=np.array([f"j{i}" for i in range(14)]), q=model_q * sign + offset,
             q_cmd=model_q * sign + offset, qdot=model_q * sign, tau_motor=tau * sign)
    loaded = wt.load_recording(record / "training" / "episode_0000.npz")
    assert loaded["convention"] == "sdk"
    assert np.allclose(loaded["q"], model_q) and np.allclose(loaded["tau"], tau)
