"""Contracts between the richer recorder, existing NEXT demos and SDK feedback."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES
from hexfellow_deploy.next.model import IndependentArmTorqueEstimator
from hexfellow_deploy.next.recorder import Recorder


spec = importlib.util.spec_from_file_location(
    'next_push_merge_contract',
    Path(__file__).resolve().parents[1] / 'scripts/next_push_demo.py',
)
push_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(push_demo)


@pytest.fixture
def independent_checkpoint(tmp_path):
    # Synthetic weights exercise the inference contract, not estimator accuracy.
    with torch.random.fork_rng():
        torch.manual_seed(23)
        model = IndependentArmTorqueEstimator()
    path = tmp_path / 'independent.pt'
    torch.save(dict(
        schema_version=3, model_architecture='independent_arms_lstm',
        joint_names=HEXFELLOW_JOINT_NAMES, n_joints=14, history=3,
        sample_interval_s=.01, target='tau_motor', target_units='Nm',
        feature_order=['q', 'qdot'], input_mean=torch.zeros(28),
        input_scale=torch.ones(28), model_state_dict=model.state_dict(),
    ), path)
    return path


def estimator(path):
    return push_demo.RollingEstimator(path, HEXFELLOW_JOINT_NAMES)


def test_enriched_recorder_rows_match_measurement_only_inference(independent_checkpoint):
    direct = estimator(independent_checkpoint)
    enriched = estimator(independent_checkpoint)
    recorder = Recorder(HEXFELLOW_JOINT_NAMES)
    for i in range(5):
        q = np.linspace(-.2, .3, 14) + i * .001
        velocity = np.full(14, .1)
        command = q + .02
        torque = np.linspace(-2., 2., 14)
        recorder.record(
            .01 * (i + 1), q, velocity, command, torque,
            q_ref=command, qdot_ref=np.full(14, 500. + i),
            tau_ff=np.full(14, -800. - i), kp=np.full(14, 1000.),
            source_time_left=.01 * (i + 1), command_id_left=i,
            application_confirmed_left=True, valid_mask=True,
            tau_truth_reaction=np.full(14, 1e6 * (i + 1)),
        )
        expected = direct.append(.01 * (i + 1), q, velocity, command, torque)
        actual = enriched.append_record(recorder.samples[-1])
        np.testing.assert_array_equal(enriched.rows[-1], np.r_[q, velocity].astype(np.float32))
        assert actual['history_fill'] == expected['history_fill']
        if expected['prediction'] is None:
            assert actual['prediction'] is None
        else:
            np.testing.assert_array_equal(actual['prediction'], expected['prediction'])
            np.testing.assert_array_equal(actual['residual'], expected['residual'])


def test_v5_prediction_ignores_commands_and_motor_torque(independent_checkpoint):
    original = estimator(independent_checkpoint)
    changed = estimator(independent_checkpoint)
    for i in range(3):
        q = np.linspace(-.5, .5, 14) + i * .002
        velocity = np.linspace(-.2, .2, 14)
        baseline = original.append(.01 * (i + 1), q, velocity, q, np.ones(14))
        alternate = changed.append(
            .01 * (i + 1), q, velocity, q + 100. * (i + 1), np.full(14, 8.),
        )
    np.testing.assert_array_equal(alternate['prediction'], baseline['prediction'])
    # Measured torque changes only the subtraction, not predicted free-motion torque.
    np.testing.assert_allclose(alternate['residual'] - baseline['residual'], 7.)


def test_contact_training_mask_does_not_disable_live_inference(independent_checkpoint):
    model = estimator(independent_checkpoint)
    reference = estimator(independent_checkpoint)
    recorder = Recorder(HEXFELLOW_JOINT_NAMES)
    for i in range(3):
        recorder.record(.01 * (i + 1), np.zeros(14), np.zeros(14), np.zeros(14),
                        np.ones(14), valid_mask=False)
        row = recorder.samples[-1]
        actual = model.append_record(row)
        expected = reference.append_record(dict(row, valid_mask=True))
    np.testing.assert_array_equal(actual['prediction'], expected['prediction'])
    np.testing.assert_array_equal(actual['residual'], expected['residual'])
    assert np.isfinite(actual['prediction']).all()

    # Training admission is separate from measured-data validity.
    malformed = dict(row, time_s=.04, q=np.full(14, np.nan))
    with pytest.raises(ValueError, match='finite fourteen-joint vectors'):
        model.append_record(malformed)
    assert model.history_fill == 3
    assert model.last_time_s == .03


def test_arm_tap_keeps_raw_and_sdk_clocks_in_immutable_snapshots():
    from hexfellow_deploy.robotics.hardware.hexfellow_endpoint import TelemetryTap

    class FakeArm:
        _api_control_initialized = True
        _calibrated = True

        def _update(self, message, timestamp):
            self.status = message
            return True

        def get_simple_motor_status(self, pop=False):
            assert pop is False
            return self.status

        def get_parking_stop_detail(self):
            return None

        def get_motor_states(self):
            return ['normal'] * 7

        def get_session_holder(self):
            return 3

        def get_my_session_id(self):
            return 3

        def get_joint_names(self):
            return [f'j{i}' for i in range(7)]

        def get_joint_limits(self):
            return [[-3., 3.]] * 7

        def get_arm_series(self):
            return 'fake'

    arm = FakeArm()
    ingress = SimpleNamespace(raw_timestamp=dict(seconds=5, nanoseconds=100))
    ticks = iter([20.01, 20.011, 20.03, 20.031])
    tap = TelemetryTap('left', arm, clock=lambda: next(ticks), ingress=ingress)
    message = dict(pos=np.arange(7.) / 10, vel=np.full(7, .2), eff=np.arange(7.), ts=dict(s=20, ns=100))
    stamp = SimpleNamespace(to_dict=lambda: dict(s=20, ns=100))
    assert arm._update(message, stamp)
    first = tap.read()
    assert first['received'] == 20.01
    assert first['raw_timestamp'] == dict(seconds=5, nanoseconds=100)
    assert first['timestamp'] == first['status_sdk_timestamp'] == dict(s=20, ns=100)
    np.testing.assert_array_equal(first['effort_sdk_nm'], np.arange(7.))

    # SDK buffers and ingress context are reused; stored evidence must not change.
    message['pos'][:] = 9.
    message['eff'][:] = 8.
    message['ts']['ns'] = 200
    ingress.raw_timestamp['nanoseconds'] = 300
    np.testing.assert_allclose(first['pos'], np.arange(7.) / 10)
    np.testing.assert_array_equal(first['effort_sdk_nm'], np.arange(7.))
    assert first['status_sdk_timestamp'] == dict(s=20, ns=100)
    assert first['raw_timestamp'] == dict(seconds=5, nanoseconds=100)

    assert arm._update(message, SimpleNamespace(to_dict=lambda: dict(s=20, ns=200)))
    second = tap.read()
    assert second['sequence'] == first['sequence'] + 1
    assert second['received'] == 20.03
    assert second['raw_timestamp'] == dict(seconds=5, nanoseconds=300)
    assert second['status_sdk_timestamp'] == dict(s=20, ns=200)
    assert first['raw_timestamp'] == dict(seconds=5, nanoseconds=100)
    np.testing.assert_array_equal(first['effort_sdk_nm'], np.arange(7.))
