"""Model and clock contracts for hardware NEXT; never opens a device."""
import copy
import hashlib

import numpy as np
import pytest
import torch

from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES
from hexfellow_deploy.next.live import CausalArmSampler, LiveTorqueEstimator
from hexfellow_deploy.next.model import IndependentArmTorqueEstimator


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(12)
    data = dict(schema_version=3, model_architecture="independent_arms_lstm",
                feature_order=["q", "qdot"], n_joints=14,
                joint_names=list(HEXFELLOW_JOINT_NAMES), history=4,
                sample_interval_s=.01, target="tau_motor", target_units="Nm",
                model_state_dict=IndependentArmTorqueEstimator().state_dict(),
                input_mean=torch.linspace(-.5, .5, 28),
                input_scale=torch.linspace(.5, 1.5, 28), epoch=2)
    path = tmp_path/"best.pt"
    torch.save(data, path)
    return path, data


def feed(estimator, start=0., q=None, qdot=None, torque=None, length=4):
    results = []
    for i in range(length):
        results.append(estimator.append(time_s=start+i*.01,
            q=np.zeros(14) if q is None else q, qdot=np.zeros(14) if qdot is None else qdot,
            tau_motor=np.ones(14) if torque is None else torque))
    return results


def test_prediction_matches_offline_and_uses_inference_mode(checkpoint):
    path, data = checkpoint
    estimator = LiveTorqueEstimator(path)
    seen = []
    def hook(module, args):
        seen.append((module.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
    handle = estimator.model.register_forward_pre_hook(hook)
    result = feed(estimator)
    handle.remove()
    assert [row["ready"] for row in result] == [False, False, False, True]
    assert seen == [(False, False, True)]
    with torch.inference_mode():
        x = (torch.zeros(1, 4, 28)-data["input_mean"])/data["input_scale"]
        expected = estimator.model(x)[0].numpy()
    np.testing.assert_allclose(result[-1]["prediction"], expected)
    np.testing.assert_allclose(result[-1]["residual"], 1-expected.astype(np.float64))
    assert result[-1]["sample_time_s"] == .03
    assert estimator.checkpoint_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert estimator.provenance["target_units"] == "Nm"


def test_arms_and_measured_effort_are_isolated(checkpoint):
    path, _ = checkpoint
    estimator = LiveTorqueEstimator(path)
    baseline = feed(estimator)[-1]
    estimator.reset()
    changed_q = np.r_[np.ones(7)*.4, np.zeros(7)]
    changed_v = np.r_[np.ones(7)*.2, np.zeros(7)]
    changed = feed(estimator, q=changed_q, qdot=changed_v)[-1]
    np.testing.assert_array_equal(changed["prediction"][7:], baseline["prediction"][7:])
    assert not np.allclose(changed["prediction"][:7], baseline["prediction"][:7])
    estimator.reset()
    torque_changed = feed(estimator, torque=np.arange(14))[-1]
    np.testing.assert_array_equal(torque_changed["prediction"], baseline["prediction"])
    np.testing.assert_allclose(torque_changed["residual"]-baseline["residual"], np.arange(14)-1)


@pytest.mark.parametrize("mutation", [
    {"schema_version": 2}, {"schema_version": 4},
    {"feature_order": ["q", "qdot", "q_cmd_minus_q"]},
    {"joint_names": list(reversed(HEXFELLOW_JOINT_NAMES))},
    {"target_units": "A"}, {"sample_interval_s": .02},
    {"input_scale": torch.zeros(28)}, {"input_mean": torch.full((28,), float("nan"))},
])
def test_rejects_incompatible_checkpoint(checkpoint, mutation, tmp_path):
    _, data = checkpoint
    changed = copy.deepcopy(data)
    changed.update(mutation)
    path = tmp_path/"invalid.pt"
    torch.save(changed, path)
    with pytest.raises(ValueError):
        LiveTorqueEstimator(path)


@pytest.mark.parametrize("field,value", [
    ("q", np.zeros(7)), ("qdot", np.full(14, np.nan)),
    ("tau_motor", None), ("tau_motor", np.full(14, np.inf)),
    ("time_s", float("nan")), ("time_s", True),
])
def test_invalid_sample_clears_history(checkpoint, field, value):
    estimator = LiveTorqueEstimator(checkpoint[0])
    feed(estimator)
    row = dict(time_s=.04, q=np.zeros(14), qdot=np.zeros(14), tau_motor=np.ones(14))
    row[field] = value
    with pytest.raises(ValueError):
        estimator.append(**row)
    assert estimator.history_fill == 0


def test_gap_rewarms_and_duplicate_rejects(checkpoint):
    estimator = LiveTorqueEstimator(checkpoint[0])
    assert feed(estimator)[-1]["ready"]
    after_gap = feed(estimator, start=.06)
    assert [row["ready"] for row in after_gap] == [False, False, False, True]
    assert after_gap[0]["gap_reset"]
    with pytest.raises(ValueError, match="strictly"):
        feed(estimator, start=.09, length=1)
    assert estimator.history_fill == 0


def test_nonfinite_prediction_clears_history(checkpoint):
    estimator = LiveTorqueEstimator(checkpoint[0])
    with torch.no_grad():
        estimator.model.left.head[-1].bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="Predicted"):
        feed(estimator)
    assert estimator.history_fill == 0


def push(sampler, side, stamp, value=0.):
    return sampler.push(side, stamp, np.full(7, value), np.full(7, value+1), np.full(7, value+2))


def test_sampler_is_causal_and_preserves_arm_order():
    sampler = CausalArmSampler()
    push(sampler, "left", .098, 1)
    push(sampler, "right", .099, 10)
    push(sampler, "left", .104, 99)  # Arrived after the latest complete grid.
    push(sampler, "right", .105, 99)
    sample = sampler.sample(.106)
    assert sample["time_s"] == .1
    np.testing.assert_array_equal(sample["q"], np.r_[np.ones(7), np.ones(7)*10])
    np.testing.assert_array_equal(sample["tau_motor"], np.r_[np.ones(7)*3, np.ones(7)*12])
    assert sample["feedback_times"] == {"left": .098, "right": .099}
    assert max(sample["feedback_ages"].values()) <= .025
    assert sampler.sample(.108) is None
    # The already-received frames become usable at a later grid.
    np.testing.assert_array_equal(sampler.sample(.116)["q"], np.full(14, 99))


def test_sampler_copies_input_and_rejects_duplicates():
    sampler = CausalArmSampler()
    q = np.ones(7)
    assert sampler.push("left", .1, q, np.zeros(7), np.ones(7))
    q[:] = 100
    assert not push(sampler, "left", .1, 99)
    push(sampler, "right", .1)
    assert np.all(sampler.sample(.106)["q"][:7] == 1)
    assert sampler.sample(.141) is None  # Duplicate did not renew freshness.


def test_sampler_missing_stale_skewed_and_nonfinite():
    sampler = CausalArmSampler()
    push(sampler, "left", .1)
    assert sampler.sample(.105) is None
    push(sampler, "right", .119)
    assert sampler.sample(.125) is None  # 19ms inter-arm skew, though both fresh.
    push(sampler, "left", .119)
    assert sampler.sample(.125) is not None
    assert sampler.sample(.161) is None  # Both too old; excess backlog skipped.
    with pytest.raises(ValueError):
        sampler.push("left", .15, np.zeros(7), np.zeros(7), None)
    with pytest.raises(ValueError):
        sampler.push("left", .15, np.zeros(7), np.full(7, np.nan), np.zeros(7))


def test_sampler_regressions_reset():
    sampler = CausalArmSampler()
    push(sampler, "left", 1.)
    with pytest.raises(ValueError, match="regressed"):
        push(sampler, "left", .99)
    assert not sampler.frames["left"]
    sampler.sample(2.)
    with pytest.raises(ValueError, match="regressed"):
        sampler.sample(1.9)


def test_sampler_skips_backlog_and_estimator_rewarms(checkpoint):
    sampler = CausalArmSampler()
    estimator = LiveTorqueEstimator(checkpoint[0])
    for tick in (10, 11, 12, 13, 20):
        now = tick*.01+.001
        for side in ("left", "right"):
            push(sampler, side, tick*.01-.001)
        sample = sampler.sample(now)
        result = estimator.append(**{key: sample[key] for key in ("time_s", "q", "qdot", "tau_motor")})
        if tick == 13:
            assert result["ready"]
    assert not result["ready"]
    assert result["gap_reset"]
    assert result["history_fill"] == 1


def test_host_jitter_preserves_contiguous_100hz_history(checkpoint):
    path, data = checkpoint
    data["history"] = 50
    torch.save(data, path)
    estimator = LiveTorqueEstimator(path)
    sampler = CausalArmSampler()
    next_frame = 0
    emitted = []
    ready = []
    for control_tick in range(260):
        now = 1.001+control_tick*.01025
        # The receive callback collects independent 250 Hz frames before this
        # slower/jittered outer loop drains the completed 100 Hz history grids.
        while 1.+next_frame*.004 <= now:
            received = 1.+next_frame*.004
            push(sampler, "left", received, .1)
            push(sampler, "right", received, .2)
            next_frame += 1
        for _ in range(4):
            sample = sampler.sample(now)
            if sample is None:
                break
            assert sample["time_s"] <= now
            assert all(stamp <= sample["time_s"] for stamp in sample["feedback_times"].values())
            result = estimator.append(**{key: sample[key] for key in ("time_s", "q", "qdot", "tau_motor")})
            emitted.append(sample["time_s"])
            ready.append(result["ready"])
            assert not result["gap_reset"]
    np.testing.assert_allclose(np.diff(emitted), .01, rtol=0, atol=1e-12)
    assert len(emitted) > 260
    assert not any(ready[:49])
    assert all(ready[49:])
