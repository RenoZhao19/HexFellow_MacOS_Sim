"""Teleop additions preserve the LSTM physics-clock dataset contract."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hexfellow_deploy.robot.joints import LEFT, RIGHT
from hexfellow_deploy.robotics.control.mit_command import MitCommand
from hexfellow_deploy.simulation import SimulationPlant

ROOT = Path(__file__).resolve().parents[1]


def test_position_steps_keep_physics_and_existing_next_recording(tmp_path):
    names = LEFT + RIGHT
    kp = np.array([250., 250., 200., 120., 120., 150., 150.] * 2)
    kd = np.array([3., 3., 3., 2.4375, 2.4375, 3., 3.] * 2)
    bounds = np.array([52., 52., 28., 28., 6.8, 6.8, 6.8] * 2)
    profile = SimpleNamespace(mit_servo=SimpleNamespace(kp=kp, kd=kd))
    plant = SimulationPlant(ROOT/'configs/scenes/apple_on_table.yaml', tmp_path,
                            profile=profile, effort_limits=bounds, realtime=False)
    try:
        initial = plant.read()
        q = np.array([initial['joint_positions'][n] for n in names])
        target = q.copy()
        target[[3, 10]] += .2
        reference = dict(joint_positions={**initial['joint_positions'], **dict(zip(names, target))},
                         base_velocity_body=[0., 0., 0.], gripper_open=dict(left=None, right=None))
        plant.acquire()
        plant.submit(1, reference, MitCommand(names, target, np.zeros(14), np.zeros(14), kp, kd, 0.))
        plant.advance(.01)
        assert np.max(np.abs(plant.data.qpos[plant.next_qpos_indices]-q)) < .05
        plant.advance(.09)
        final_tau = np.array(plant.snapshot['effort_nm'])
        assert np.all(np.abs(final_tau) <= bounds+1e-9)
    finally:
        plant.close()
    with np.load(tmp_path/'next_data.npz') as data:
        assert data['joint_names'].tolist() == list(names)
        assert data['q'].shape == (10, 14)
        np.testing.assert_allclose(np.diff(data['time_s']), .01, atol=1e-12)
        np.testing.assert_allclose(data['q_cmd'], np.broadcast_to(target, (10, 14)))
        np.testing.assert_allclose(data['tau_motor'][-1], final_tau, atol=1e-10)
