"""End-to-end offline plumbing with synthetic inference and an ideal follower.

Uses the actual checkpoint loader/LSTM, causal sampler, DemoEngine, virtual
admittance and owned native FK/IK. The zero-weight checkpoint is deliberately
NOT a trained torque estimator; fake motor readings encode only a known test
load. Perfect POSITION tracking is not a robot/actuator/contact simulation.
Passing this test supplies no model-accuracy or hardware-stability evidence.
"""
import numpy as np
import pytest
import torch

from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES
from hexfellow_deploy.next.hardware_runtime import DemoEngine
from hexfellow_deploy.next.live import CausalArmSampler, LiveTorqueEstimator
from hexfellow_deploy.next.model import IndependentArmTorqueEstimator


class VirtualHostClock:
    """Controlled host epoch, strictly advancing on each control-clock read."""

    def __init__(self):
        self.now = 0.

    def __call__(self):
        self.now += 1e-6
        return self.now


@pytest.fixture
def synthetic_zero_checkpoint(tmp_path):
    model = IndependentArmTorqueEstimator()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    path = tmp_path / "synthetic_zero_schema3.pt"
    torch.save(dict(
        schema_version=3, model_architecture="independent_arms_lstm",
        feature_order=["q", "qdot"], n_joints=14,
        joint_names=list(HEXFELLOW_JOINT_NAMES), history=50,
        sample_interval_s=.01, target="tau_motor", target_units="Nm",
        model_state_dict=model.state_dict(), input_mean=torch.zeros(28),
        input_scale=torch.ones(28), epoch=0,
    ), path)
    return path


def initial_configuration():
    # Same offline fixture as test_hardware_cartesian; never a hardware home.
    right = np.array([-1.2474970114201773, .5043878145917352, -.5124911622895918,
                      1.3629251005083702, 1.932356295405531, .6020770602933879,
                      -.19650667000133545])
    return np.r_[right * [-1, 1, -1, 1, -1, 1, -1], right]


def packet(stamp, q, velocity, motor, *, state, reference, generation):
    # Feedback precedes the completed grid; the sampler must not use the
    # subsequently received sample to fill an earlier catch-up grid.
    return dict(now=stamp + .001, state=state, generation=generation,
                reference=reference.copy(), frames={
                    side: dict(received=stamp - .0005, q=q[region].copy(),
                               qdot=velocity[region].copy(), tau_motor=motor[region].copy())
                    for side, region in (("left", slice(0, 7)), ("right", slice(7, 14)))})


def test_real_engine_warmup_follow_catchup_push_and_release(synthetic_zero_checkpoint, tmp_path):
    estimator = LiveTorqueEstimator(synthetic_zero_checkpoint, threads=1)
    sampler = CausalArmSampler()
    clock = VirtualHostClock()
    engine = DemoEngine(estimator, sampler, mode="compliance", arm="right",
                        lift_position=.3, profile_directory=tmp_path / "profile", clock=clock)
    q0 = initial_configuration()
    zero = np.zeros(14)
    accepted_times, gap_resets = [], []
    original_append = estimator.append

    # Observe real calls without replacing inference or altering its results.
    def record_append(**kwargs):
        result = original_append(**kwargs)
        accepted_times.append(kwargs["time_s"])
        gap_resets.append(result["gap_reset"])
        return result

    estimator.append = record_append

    def process(row):
        clock.now = row["now"]
        result = engine.process(row)
        assert result is not None
        assert result["time_s"] <= row["now"]
        assert all(t <= result["time_s"] for t in result["feedback_times"].values())
        assert max(result["feedback_ages"].values()) <= .025
        return result

    # Complete actual 50-sample model warm-up and 200-sample frozen bias capture
    # while held; owned solver warm-up also completes before follow is allowed.
    for tick in range(260):
        held = process(packet(100. + tick * .01, q0, zero, zero,
                              state="hold", reference=q0, generation=0))
        np.testing.assert_array_equal(held["target"], q0)
    assert held["ready"] and held["controller_warmed"]
    assert held["phase"] == "ready"
    np.testing.assert_array_equal(held["bias_nm"], zero)
    assert engine.controller_started and not engine.controller_active

    # Starting follow must reacquire current measured goals and skip a same-time
    # step; the next sample, not the startup sample, advances the controller.
    first_time = 102.6
    first = process(packet(first_time, q0, zero, zero,
                           state="follow", reference=q0, generation=1))
    np.testing.assert_array_equal(first["target"], q0)
    assert first["phase"] == "following" and engine.controller_active
    q, velocity = q0.copy(), zero.copy()
    adapter = engine.controller
    initial_tcp = adapter.goals["right"].translation.copy()
    peak_displacement, final_error = 0., None
    previous_time = first_time
    catchup_seen = False
    samples = []
    for tick in range(1, 601):
        # One deliberately delayed host callback produces two accepted causal
        # grids while already following, before any force is applied.
        if tick == 20:
            continue
        stamp = first_time + tick * .01
        motor = zero.copy()
        if 30 < tick <= 230:
            jac = adapter.pin.computeFrameJacobian(
                adapter.core.model, adapter._fk_data, adapter._q15(q),
                adapter._frame_ids["right"],
                adapter.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, 8:15]
            # Zero-model free torque + resisting motor reaction to an on-robot
            # +5 N x force. The engine must negate the residual exactly once.
            motor[7:] = -(jac.T @ np.array([5., 0., 0., 0., 0., 0.]))
        previous_count = len(accepted_times)
        result = process(packet(stamp, q, velocity, motor,
                                state="follow", reference=q, generation=1))
        if tick == 21:
            assert len(accepted_times) - previous_count == 2
            np.testing.assert_allclose(accepted_times[-2:], [stamp - .01, stamp], atol=1e-12)
            catchup_seen = True
        assert result["ready"] and result["phase"] == "following"
        np.testing.assert_array_equal(result["left"]["free"], np.zeros(7))
        np.testing.assert_array_equal(result["right"]["free"], np.zeros(7))
        np.testing.assert_array_equal(result["left"]["residual"], np.zeros(7))
        np.testing.assert_array_equal(result["target"][:7], q0[:7])
        assert not result["left"]["gate_active"]
        assert np.isfinite(result["target"]).all()
        assert np.max(np.abs(result["target"] - q0)) <= .15
        assert np.linalg.norm(result["right"]["offset"][:3]) <= .02 + 1e-12
        if tick == 230:
            pose = adapter._poses(adapter._q15(q))["right"]
            peak_displacement = pose.translation[0] - initial_tcp[0]
            assert result["right"]["gate_active"]
            assert result["right"]["corrected_norm_nm"] > 1.
        # Ideal POSITION reference following, intentionally no hardware dynamics.
        velocity = (result["target"] - q) / (stamp - previous_time)
        q = np.array(result["target"], copy=True)
        previous_time = stamp
        assert np.max(np.abs(velocity)) <= .15 + 1e-8
        samples.append(result)
        final_error = result["right"]["tcp_error_m"]
    assert catchup_seen
    assert peak_displacement > .015
    assert final_error < .0015
    assert max(s["right"]["tcp_error_m"] for s in samples[-100:]) < .002
    assert not samples[-1]["right"]["gate_active"]
    assert np.linalg.norm(samples[-1]["right"]["offset"]) < 1e-6
    assert not any(gap_resets)
    np.testing.assert_allclose(np.diff(accepted_times), .01, rtol=0., atol=1e-12)
    assert adapter._fault is None
