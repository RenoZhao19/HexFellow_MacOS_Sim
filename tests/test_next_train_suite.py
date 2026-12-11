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


def test_only_the_hardware_estimator_takes_a_direction_checkpoint(tmp_path):
    """live.LiveTorqueEstimator carries the direction (tests/test_next_live.py); a schema it does not carry it for stays out."""
    from hexfellow_deploy.next import live
    model = IndependentArmTorqueEstimator(features_per_joint=3)
    path = tmp_path/'best.pt'
    torch.save(dict(schema_version=5, model_architecture=INDEPENDENT_DIRECTION_ARCHITECTURE, n_joints=14,
                    model_state_dict=model.state_dict(), joint_names=HEXFELLOW_JOINT_NAMES,
                    input_mean=torch.zeros(42), input_scale=torch.ones(42), history=50, sample_interval_s=.01,
                    feature_order=DIRECTION_FEATURE_ORDER, target='tau_motor', target_units='Nm',
                    motion_direction_threshold_rad_s=MOTION_DIRECTION_THRESHOLD_RAD_S), path)
    assert live.LiveTorqueEstimator(path).schema_version == 5
    for change in (dict(feature_order=['q', 'qdot']), dict(model_architecture='independent_arms_lstm'),
                   dict(motion_direction_threshold_rad_s=.02)):
        torch.save({**torch.load(path, weights_only=True), **change}, tmp_path/'changed.pt')
        with pytest.raises(ValueError):
            live.LiveTorqueEstimator(tmp_path/'changed.pt')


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
    # A copy of a saved recording made since is that recording, not a second one; unasked, it is still an error.
    copy = tmp_path/'copy_of_0.npz'
    copy.write_bytes(paths[0].read_bytes())
    paths.append(copy)
    again = train_suite.load_split(tmp_path, 'train', feature_order=STATE_FEATURE_ORDER, only=saved)
    assert len(again[0]) == 2 and [row['path'] for row in again[1]] == [row['path'] for row in records]
    with pytest.raises(ValueError, match='Duplicate episode contents'):
        train_suite.load_split(tmp_path, 'train', feature_order=STATE_FEATURE_ORDER)
    paths.pop()
    # A saved episode that is gone or changed still fails, in the check the trainer already runs.
    rows = [dict(split='train', sha256=sha) for sha in saved | {'0'*64}]
    with pytest.raises(ValueError, match='missing or changed'):
        train_suite.check_reused_identities(rows, records, [])


def arm_model(path, mass=1.):
    """Two seven-joint chains with the recorded joint names; small enough to check by hand."""
    def chain(names, x):
        bodies = ''.join(
            f'<body pos="{.1 if k else x} 0 {0 if k else 1}"><joint name="{name}" type="hinge" '
            f'axis="{("0 1 0", "1 0 0", "0 0 1")[k % 3]}"/><geom type="sphere" size=".02" pos=".05 0 0" mass="{mass}"/>'
            for k, name in enumerate(names))
        return bodies + '</body>'*len(names)
    path.write_text(f'<mujoco><worldbody>{chain(HEXFELLOW_JOINT_NAMES[:7], -.2)}'
                    f'{chain(HEXFELLOW_JOINT_NAMES[7:], .2)}</worldbody></mujoco>')
    return path


def gravity_checkpoint(gravity, model, mean, scale):
    from hexfellow_deploy.next.checkpoint import GRAVITY_DIRECTION_ARCHITECTURE
    from hexfellow_deploy.next.gravity import NETWORK_OUTPUT, gravity_contract
    return dict(schema_version=6, model_architecture=GRAVITY_DIRECTION_ARCHITECTURE, n_joints=14,
                model_state_dict=model.state_dict(), joint_names=HEXFELLOW_JOINT_NAMES,
                input_mean=mean, input_scale=scale, history=50, sample_interval_s=.01,
                feature_order=DIRECTION_FEATURE_ORDER, target='tau_motor', target_units='Nm',
                motion_direction_threshold_rad_s=MOTION_DIRECTION_THRESHOLD_RAD_S,
                network_output=NETWORK_OUTPUT, gravity_model=gravity_contract(gravity))


def test_gravity_is_the_static_inverse_dynamics_of_the_model(tmp_path):
    import mujoco
    from hexfellow_deploy.next.gravity import PlantGravity, check_gravity, gravity_contract
    gravity = PlantGravity(arm_model(tmp_path/'arm.xml'), HEXFELLOW_JOINT_NAMES)
    q = np.random.default_rng(0).uniform(-1., 1., (5, 14))
    torque = gravity(q)
    model = mujoco.MjModel.from_xml_path(str(tmp_path/'arm.xml'))
    data = mujoco.MjData(model)
    for row, position in enumerate(q):  # this model has no passive forces: the inverse is M*0 + C*0 + g
        data.qpos[:] = position
        mujoco.mj_inverse(model, data)
        assert np.allclose(torque[row], data.qfrc_inverse, atol=1e-9)
    assert np.abs(torque).max() > .5
    # An arm's gravity does not depend on the other arm, and a second call is unaffected by the first.
    other = q.copy()
    other[:, 7:] += .3
    assert np.array_equal(gravity(other)[:, :7], torque[:, :7]) and np.array_equal(gravity(q), torque)
    with pytest.raises(ValueError, match='fourteen joint positions'):
        gravity(q[:, :7])
    with pytest.raises(ValueError, match='lacks an arm joint'):
        PlantGravity(tmp_path/'arm.xml', ['missing'] + HEXFELLOW_JOINT_NAMES[1:])
    # A checkpoint remembers the model by its torques, and another model does not pass for it.
    contract = gravity_contract(gravity)
    check_gravity(contract, gravity)
    check_gravity(contract, PlantGravity(arm_model(tmp_path/'copy.xml'), HEXFELLOW_JOINT_NAMES))
    with pytest.raises(ValueError, match='differs from the checkpoint'):
        check_gravity(contract, PlantGravity(arm_model(tmp_path/'heavy.xml', mass=1.1), HEXFELLOW_JOINT_NAMES))
    with pytest.raises(ValueError, match='supply its gravity model'):
        check_gravity(contract, None)


def test_gravity_checkpoint_gives_motor_torque_and_needs_its_model(tmp_path):
    from hexfellow_deploy.next import live
    from hexfellow_deploy.next.gravity import PlantGravity
    gravity = PlantGravity(arm_model(tmp_path/'arm.xml'), HEXFELLOW_JOINT_NAMES)
    torch.manual_seed(0)
    model = IndependentArmTorqueEstimator(features_per_joint=3).eval()
    mean, scale = torch.randn(42), torch.rand(42)+.5
    saved = gravity_checkpoint(gravity, model, mean, scale)
    with pytest.raises(ValueError, match='supply its gravity model'):
        load_estimator(saved)  # a consumer that knows nothing of gravity cannot take the residual for torque
    loaded, _, _, order = load_estimator(saved, gravity)
    window = torch.randn(3, 50, 42)
    q = (window[:, -1, :14]*scale[:14]+mean[:14]).numpy()  # the positions the normalized window stands for
    with torch.inference_mode():
        expected = model(window).numpy() + gravity(q)
        assert order == DIRECTION_FEATURE_ORDER and np.allclose(loaded(window).numpy(), expected, atol=1e-5)
    with pytest.raises(ValueError, match='differs from the checkpoint'):
        load_estimator(saved, PlantGravity(arm_model(tmp_path/'heavy.xml', mass=2.), HEXFELLOW_JOINT_NAMES))
    with pytest.raises(ValueError, match='network_output'):
        load_estimator({k: v for k, v in saved.items() if k != 'network_output'}, gravity)
    with pytest.raises(ValueError, match='direction threshold'):
        load_estimator({**saved, 'motion_direction_threshold_rad_s': .02}, gravity)
    with pytest.raises(ValueError, match='Schema 5'):
        load_estimator({**saved, 'schema_version': 5}, gravity)
    path = tmp_path/'best.pt'
    torch.save(saved, path)
    assert torch.load(path, map_location='cpu', weights_only=True)['gravity_model']['probe_q'].shape == (8, 14)
    # The hardware estimator builds the robot of this checkout, which this toy model is not.
    with pytest.raises(ValueError, match='differs from the checkpoint'):
        live.LiveTorqueEstimator(path)


def test_hardware_estimator_adds_gravity_back_with_the_trained_model(tmp_path):
    from hexfellow_deploy.next import live
    from hexfellow_deploy.next.checkpoint import make_features
    from hexfellow_deploy.next.gravity import PlantGravity, robot_gravity
    gravity = PlantGravity(arm_model(tmp_path/'arm.xml'), HEXFELLOW_JOINT_NAMES)
    torch.manual_seed(1)
    model = IndependentArmTorqueEstimator(features_per_joint=3).eval()
    mean, scale = torch.randn(42)*.1, torch.rand(42)+.5
    saved = gravity_checkpoint(gravity, model, mean, scale)
    torch.save(saved, tmp_path/'best.pt')
    estimator = live.LiveTorqueEstimator(tmp_path/'best.pt', gravity=gravity)
    assert estimator.schema_version == 6 and estimator.provenance['network_output'] == 'tau_motor_minus_gravity'
    assert estimator.provenance['gravity_model']['matches_checkpoint_probes'] is True
    rng = np.random.default_rng(4)
    qdot = np.where(rng.random((70, 14)) < .3, rng.normal(0, .2, (70, 14)), 0.)
    q = rng.uniform(-1., 1., 14) + np.cumsum(qdot, axis=0)*.01
    live_rows = [estimator.append(time_s=row*.01, q=q[row], qdot=qdot[row], tau_motor=np.zeros(14)) for row in range(70)]
    # Offline: the whole recording at once, as evaluate.py and the weight test score it.
    loaded, _, _, order = load_estimator(saved, gravity)
    features = make_features(q, qdot, None, order)
    windows = ((torch.from_numpy(features)-mean)/scale).unfold(0, 50, 1).permute(0, 2, 1)
    with torch.inference_mode():
        expected, network = loaded(windows).numpy(), model(windows).numpy()
    found = np.stack([row['prediction'] for row in live_rows[49:]])
    assert [row['ready'] for row in live_rows] == [False]*49+[True]*21
    np.testing.assert_allclose(found, expected, atol=1e-5)
    # What is reported is motor torque: the network's output plus gravity at the newest sample.
    np.testing.assert_allclose(found-network, gravity(q[49:]), atol=1e-4)
    assert np.abs(gravity(q[49:])).max() > .5
    np.testing.assert_array_equal(live_rows[-1]['motion_direction'], features[-1, 28:])
    # A gravity model is for a checkpoint that was trained with one.
    torch.save({k: v for k, v in {**saved, 'schema_version': 5, 'model_architecture': INDEPENDENT_DIRECTION_ARCHITECTURE}.items()
                if k not in ('network_output', 'gravity_model')}, tmp_path/'direction.pt')
    assert live.LiveTorqueEstimator(tmp_path/'direction.pt').schema_version == 5
    with pytest.raises(ValueError, match='Only a schema 6'):
        live.LiveTorqueEstimator(tmp_path/'direction.pt', gravity=gravity)
    # Without one given, the estimator uses the robot built from this checkout's assets.
    robot = robot_gravity(HEXFELLOW_JOINT_NAMES)
    pose = rng.uniform(-1., 1., (3, 14))
    torque = robot(pose)
    assert torque.shape == (3, 14) and np.isfinite(torque).all() and np.abs(torque).max() > 1.
    np.testing.assert_array_equal(robot_gravity(HEXFELLOW_JOINT_NAMES)(pose), torque)  # built the same every time
    torch.save(gravity_checkpoint(robot, model, mean, scale), tmp_path/'robot.pt')
    default = live.LiveTorqueEstimator(tmp_path/'robot.pt')
    assert default.provenance['gravity_model']['source'].startswith('hexfellow_deploy assets')
    out = [default.append(time_s=row*.01, q=q[row], qdot=qdot[row], tau_motor=np.zeros(14)) for row in range(50)][-1]
    with torch.inference_mode():
        np.testing.assert_allclose(out['prediction'], model(windows[:1]).numpy()[0]+robot(q[49:50])[0], atol=1e-4)


def test_with_a_gravity_model_the_label_is_what_it_leaves_over():
    from hexfellow_deploy.next.train_suite import WindowDataset
    rng = np.random.default_rng(1)
    ep = dict(features=rng.normal(size=(20, 42)).astype(np.float32), qdot=rng.normal(size=(20, 14)).astype(np.float32),
              torque=rng.normal(size=(20, 14)).astype(np.float32))
    mean, scale = np.zeros(42, dtype=np.float32), np.ones(42, dtype=np.float32)
    assert torch.equal(WindowDataset(ep, mean, scale, HISTORY)[5][1], torch.from_numpy(ep['torque'][5+HISTORY-1]))
    ep['gravity'] = rng.normal(size=(20, 14)).astype(np.float32)
    assert torch.equal(WindowDataset(ep, mean, scale, HISTORY)[5][1],
                       torch.from_numpy((ep['torque']-ep['gravity'])[5+HISTORY-1]))
