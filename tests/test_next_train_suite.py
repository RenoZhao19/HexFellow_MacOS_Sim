"""Per-joint loss weighting in the NEXT suite trainer (no recordings, no devices)."""
import numpy as np
import pytest
import torch

from hexfellow_deploy.next.checkpoint import (DIRECTION_FEATURE_ORDER, ERROR_FEATURE_ORDER, HEXFELLOW_JOINT_NAMES,
                                              INDEPENDENT_DIRECTION_ARCHITECTURE, INDEPENDENT_ERROR_ARCHITECTURE,
                                              MOTION_DIRECTION_THRESHOLD_RAD_S, last_motion_direction,
                                              load_estimator, make_features)
from hexfellow_deploy.next.model import IndependentArmTorqueEstimator
from hexfellow_deploy.next.train_suite import fit_statistics, train_epoch, validate

HISTORY = 4
# Shoulder-like and wrist-like torque sizes: unweighted, the small joints do not count.
SCALE = np.array([2., 1.5, .8, .6, .05, .07, .05]*2)


def episode(rows, seed):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 28)).astype(np.float32)
    return dict(features=features, qdot=features[:, 14:],
                torque=(rng.normal(size=(rows, 14))*SCALE+3.).astype(np.float32))


class LastRow(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(28, 14)

    def forward(self, history):
        return self.linear(history[:, -1])


def batch(ep):
    windows = torch.from_numpy(np.lib.stride_tricks.sliding_window_view(ep['features'], (HISTORY, 28))[:, 0].copy())
    targets = torch.from_numpy(ep['torque'][HISTORY-1:])
    return windows, targets, torch.ones(len(targets), dtype=torch.bool)


def test_target_scale_is_the_training_torque_spread_after_the_history():
    eps = [episode(400, 0), episode(300, 1)]
    eps[0]['torque'][:HISTORY-1] = 1e3  # never a label: no window ends there
    *_, baseline, scale = fit_statistics(eps, HISTORY)
    labels = np.concatenate([ep['torque'][HISTORY-1:] for ep in eps]).astype(np.float64)
    assert np.allclose(scale, labels.std(0)) and np.allclose(baseline, labels.mean(0))
    assert np.allclose(scale, SCALE, rtol=.15)
    eps[0]['torque'][:, 4] = eps[1]['torque'][:, 4] = .25  # a joint that never changes is left unscaled
    assert fit_statistics(eps, HISTORY)[3][4] == 1.


def test_weighted_loss_is_the_mse_of_standardized_targets():
    ep = episode(200, 2)
    scale = fit_statistics([ep], HISTORY)[3]
    inputs, targets, moving = batch(ep)

    def gradient(weight, targets=targets, zero=False):
        torch.manual_seed(0)
        model = LastRow()
        if zero:
            torch.nn.init.zeros_(model.linear.weight)
            torch.nn.init.zeros_(model.linear.bias)
        rmse = train_epoch(model, [(inputs, targets, moving)], torch.optim.SGD(model.parameters(), lr=0.),
                           torch.as_tensor(weight, dtype=torch.float32))
        return model, rmse, torch.cat([p.grad.flatten() for p in model.parameters()])

    model, rmse, weighted = gradient(scale**-2)
    # The reported training error stays in Nm whatever the weights.
    assert rmse == pytest.approx(float((model(inputs)-targets).square().mean().sqrt().detach()), rel=1e-5)
    assert gradient(np.ones(14))[1] == pytest.approx(rmse, rel=1e-6)

    model.zero_grad()
    unit = torch.as_tensor(scale, dtype=torch.float32)
    torch.nn.functional.mse_loss(model(inputs)/unit, targets/unit).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    expected = torch.cat([p.grad.flatten() for p in model.parameters()])
    assert torch.allclose(weighted, expected, rtol=1e-4, atol=1e-6)

    # A model that predicts the mean torque: unweighted, the wrist outputs receive almost none of the
    # gradient; weighted, every joint's error counts in units of its own spread.
    centred = targets-targets.mean(0)
    share = lambda g: float(g[:28*14].reshape(14, 28)[[4, 5, 6, 11, 12, 13]].square().sum()/g[:28*14].square().sum())
    assert share(gradient(np.ones(14), centred, zero=True)[2]) < .02
    assert share(gradient(scale**-2, centred, zero=True)[2]) > .4


def test_validation_reports_nm_and_the_error_in_units_of_each_joint():
    ep = episode(300, 3)
    scale = fit_statistics([ep], HISTORY)[3]
    model = LastRow()
    torch.nn.init.zeros_(model.linear.weight)
    torch.nn.init.zeros_(model.linear.bias)
    labels = ep['torque'][HISTORY-1:].astype(np.float64)
    out = validate(model, [batch(ep)], np.zeros(14), scale)
    assert out['rmse_nm'] == pytest.approx(np.sqrt((labels**2).mean()))
    assert out['normalized_rmse'] == pytest.approx(np.sqrt(((labels/scale)**2).mean()))
    # A joint that is wrong by its own spread counts the same whether it is a shoulder or a wrist.
    assert validate(model, [batch(ep)], np.zeros(14), np.ones(14))['normalized_rmse'] == pytest.approx(out['rmse_nm'])


def test_separate_arm_tracking_error_checkpoint_round_trip():
    q, v, cmd = (np.random.default_rng(k).normal(size=(6, 14)).astype(np.float32) for k in range(3))
    features = make_features(q, v, cmd, ERROR_FEATURE_ORDER)
    assert features.shape == (6, 42) and np.allclose(features[:, 28:], q-cmd)
    model = IndependentArmTorqueEstimator(features_per_joint=3).eval()
    saved = dict(schema_version=4, model_architecture=INDEPENDENT_ERROR_ARCHITECTURE, n_joints=14,
                 model_state_dict=model.state_dict(), joint_names=HEXFELLOW_JOINT_NAMES,
                 input_mean=torch.zeros(42), input_scale=torch.ones(42), history=50, sample_interval_s=.01,
                 feature_order=ERROR_FEATURE_ORDER, target='tau_motor', target_units='Nm')
    loaded, _, _, order = load_estimator(saved)
    assert order == ERROR_FEATURE_ORDER
    window = torch.randn(3, 50, 42)
    assert torch.equal(loaded(window), model(window))
    # Each arm reads its own three blocks only: the right arm's inputs do not move the left outputs.
    other = window.clone()
    for start in (7, 21, 35):
        other[..., start:start+7] += 1.
    assert torch.equal(model(other)[:, :7], model(window)[:, :7])
    assert not torch.equal(model(other)[:, 7:], model(window)[:, 7:])
    with pytest.raises(ValueError, match='Schema 3'):
        load_estimator({**saved, 'schema_version': 3})


def test_motion_direction_is_the_sign_of_the_last_measured_motion():
    speed = np.zeros((8, 14), dtype=np.float32)
    # Joint 0: at rest, forward, rest, a twitch under the threshold, back, rest. Joint 1 never moves.
    speed[:, 0] = [0., .01, 0., -.002, -.01, 0., .0029, 0.]
    direction = last_motion_direction(speed)
    assert direction[:, 0].tolist() == [0, 1, 1, 1, -1, -1, -1, -1] and not direction[:, 1:].any()
    # Carrying the last row on gives the same as one pass: live use can keep one row of state.
    assert np.array_equal(np.concatenate((last_motion_direction(speed[:3]),
                                          last_motion_direction(speed[3:], start=direction[2]))), direction)
    assert MOTION_DIRECTION_THRESHOLD_RAD_S == .003
    with pytest.raises(ValueError, match='-1, 0 or 1'):
        last_motion_direction(speed, start=np.full(14, .5))


def test_direction_checkpoint_round_trip_reads_no_command():
    rng = np.random.default_rng(0)
    q, v = (rng.normal(size=(6, 14)).astype(np.float32) for _ in range(2))
    features = make_features(q, v, None, DIRECTION_FEATURE_ORDER)
    assert features.shape == (6, 42) and np.array_equal(features[:, 28:], last_motion_direction(v))
    # The command is not an input, so changing it changes nothing.
    assert np.array_equal(make_features(q, v, q+1., DIRECTION_FEATURE_ORDER), features)
    carried = np.sign(rng.normal(size=14)).astype(np.float32)
    assert np.array_equal(make_features(q[0], v[0], None, DIRECTION_FEATURE_ORDER, carried)[28:], carried)
    with pytest.raises(ValueError, match='carried direction'):
        make_features(q[0], v[0], None, DIRECTION_FEATURE_ORDER)
    with pytest.raises(ValueError, match='-1, 0 or 1'):
        make_features(q, v, None, DIRECTION_FEATURE_ORDER, np.full((6, 14), .5))
    model = IndependentArmTorqueEstimator(features_per_joint=3).eval()
    saved = dict(schema_version=5, model_architecture=INDEPENDENT_DIRECTION_ARCHITECTURE, n_joints=14,
                 model_state_dict=model.state_dict(), joint_names=HEXFELLOW_JOINT_NAMES,
                 input_mean=torch.zeros(42), input_scale=torch.ones(42), history=50, sample_interval_s=.01,
                 feature_order=DIRECTION_FEATURE_ORDER, target='tau_motor', target_units='Nm',
                 motion_direction_threshold_rad_s=MOTION_DIRECTION_THRESHOLD_RAD_S)
    loaded, _, _, order = load_estimator(saved)
    window = torch.randn(3, 50, 42)
    assert order == DIRECTION_FEATURE_ORDER and torch.equal(loaded(window), model(window))
    with pytest.raises(ValueError, match='direction threshold'):
        load_estimator({**saved, 'motion_direction_threshold_rad_s': .02})
    with pytest.raises(ValueError, match='Schema 4'):
        load_estimator({**saved, 'schema_version': 4})


def test_live_estimators_do_not_take_a_direction_checkpoint(tmp_path):
    """The live paths keep no direction state, so they must keep refusing this checkpoint."""
    from hexfellow_deploy.next import live
    model = IndependentArmTorqueEstimator(features_per_joint=3)
    path = tmp_path/'best.pt'
    torch.save(dict(schema_version=5, model_architecture=INDEPENDENT_DIRECTION_ARCHITECTURE, n_joints=14,
                    model_state_dict=model.state_dict(), joint_names=HEXFELLOW_JOINT_NAMES,
                    input_mean=torch.zeros(42), input_scale=torch.ones(42), history=50, sample_interval_s=.01,
                    feature_order=DIRECTION_FEATURE_ORDER, target='tau_motor', target_units='Nm',
                    motion_direction_threshold_rad_s=MOTION_DIRECTION_THRESHOLD_RAD_S), path)
    with pytest.raises(ValueError, match='requires schema 3'):
        live.LiveTorqueEstimator(path)


def test_a_reused_split_ignores_recordings_added_since(tmp_path, monkeypatch):
    from hexfellow_deploy.next import train_suite
    from hexfellow_deploy.next.checkpoint import STATE_FEATURE_ORDER
    from hexfellow_deploy.next.evaluate import digest

    paths = []
    for index in range(3):
        rng = np.random.default_rng(index)
        path = tmp_path/f'episode_{index}.npz'
        np.savez(path, joint_names=np.array(HEXFELLOW_JOINT_NAMES), time_s=np.arange(60)*.01,
                 **{key: rng.normal(size=(60, 14)) for key in ('q', 'qdot', 'tau_motor')})
        paths.append(path)
    monkeypatch.setattr(train_suite, 'expand_source', lambda source, role: [source])
    monkeypatch.setattr(train_suite, 'collect_paths',
                        lambda source: (list(paths), dict(accepted_episodes=3, rejected_episodes=[])))
    saved = {digest(path) for path in paths[:2]}
    episodes, records, _, audit = train_suite.load_split(tmp_path, 'train', feature_order=STATE_FEATURE_ORDER, only=saved)
    assert {row['sha256'] for row in records} == saved and len(episodes) == 2 and audit['accepted_episodes'] == 2
    assert len(train_suite.load_split(tmp_path, 'train', feature_order=STATE_FEATURE_ORDER)[0]) == 3
    # A saved episode that is gone or changed still fails, in the check the trainer already runs.
    rows = [dict(split='train', sha256=sha) for sha in saved | {'0'*64}]
    with pytest.raises(ValueError, match='missing or changed'):
        train_suite.check_reused_identities(rows, records, [])
