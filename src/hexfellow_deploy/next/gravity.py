"""Nominal gravity torque of the fourteen arm joints, from the robot's MuJoCo model.

A schema-6 NEXT network predicts motor torque minus this torque, so the model supplies how
gravity couples the joints of an arm and the network learns the rest (friction, and the part
of gravity the model gets wrong). Only measured joint positions enter. Every other joint
stays at the model's `initial` keyframe: the lift height does not change arm gravity, and the
jaws are taken where the keyframe leaves them. Velocity and acceleration terms are left out;
on the hardware recordings up to 0.6 rad/s they change the model torque by under 0.01 Nm.

The model need not match the robot's masses: the hardware torque is 1.4 to 1.7 times this
torque on J1-J4 and the network learns the difference. What must not change is the model
itself, so a checkpoint stores this torque at fixed probe poses and refuses another model.
Offline tools read the model from a recording's plant.mjb; the hardware estimator builds
it from this checkout's assets (robot_gravity), which is the same robot.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

GRAVITY_KIND = "mujoco_static_rne"
NETWORK_OUTPUT = "tau_motor_minus_gravity"
PROBE_TOLERANCE_NM = 1e-6


class PlantGravity:
    """Callable: (T, 14) joint positions in the given joint order to (T, 14) torques in Nm."""

    def __init__(self, path, joint_names, model=None):
        """`path` is a plant.mjb or an MJCF file; with `model`, an already loaded MjModel, it only names the source."""
        import mujoco
        if model is None:
            self.path = Path(path).expanduser().resolve()
            self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
            load = mujoco.MjModel.from_binary_path if self.path.suffix == ".mjb" else mujoco.MjModel.from_xml_path
            model = load(str(self.path))
        else:
            self.path, self.sha256 = str(path), ""
        self._mj, self._model = mujoco, model
        self._data = mujoco.MjData(self._model)
        key = next((i for i in range(self._model.nkey) if self._model.key(i).name == "initial"),
                   0 if self._model.nkey else None)
        if key is not None:
            mujoco.mj_resetDataKeyframe(self._model, self._data, key)
        names = list(joint_names)
        if len(names) != 14 or len(set(names)) != 14:
            raise ValueError("Gravity needs the fourteen distinct arm joints.")
        try:
            joints = [self._model.joint(name) for name in names]
        except KeyError as error:
            raise ValueError(f"The gravity model lacks an arm joint: {error}") from error
        self._base = self._data.qpos.copy()
        self._qpos = np.array([joint.qposadr[0] for joint in joints])
        self._dof = np.array([joint.dofadr[0] for joint in joints])

    def __call__(self, q):
        q = np.asarray(q, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 14 or not np.isfinite(q).all():
            raise ValueError("Gravity needs finite rows of fourteen joint positions.")
        model, data, mj = self._model, self._data, self._mj
        out, full = np.empty_like(q), np.zeros(model.nv)
        data.qvel[:] = 0.
        data.qacc[:] = 0.
        for row, position in enumerate(q):
            data.qpos[:] = self._base
            data.qpos[self._qpos] = position
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            mj.mj_comVel(model, data)
            mj.mj_rne(model, data, 0, full)
            out[row] = full[self._dof]
        return out


ASSET_SOURCE = "hexfellow_deploy assets (the robot of configs/scenes/apple_on_table.yaml, as collections save it)"


def robot_gravity(joint_names):
    """PlantGravity of the robot this checkout simulates, built from its own assets.

    The same robot every collection saves as plant.mjb, without the scene's objects, so
    a consumer needs no file from a recording. Whether it is the model a checkpoint was
    trained with is for check_gravity to say: it is if the assets have not changed.
    """
    import contextlib
    import tempfile
    from hexfellow_deploy.benchmark.run import scene_for_run
    from hexfellow_deploy.robot.joints import JOINTS
    from hexfellow_deploy.sim.scene import build_scene
    from hexfellow_deploy.sim.scene_config import load_scene

    # The builder reports on stdout, which a panel child uses for its status lines.
    with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(sys.stderr):
        model = build_scene(load_scene(scene_for_run(directory, np.zeros(len(JOINTS)), .01)),
                            Path(directory)/"plant.xml").model
    return PlantGravity(ASSET_SOURCE, joint_names, model=model)


def probe_poses():
    """Fixed poses at which a checkpoint remembers its gravity model."""
    return np.random.default_rng(20261211).uniform(-1., 1., (8, 14))


def gravity_contract(gravity):
    """What a schema-6 checkpoint stores about the model its labels were made with."""
    poses = probe_poses()
    return dict(kind=GRAVITY_KIND, source=str(getattr(gravity, "path", "")),
                sha256=str(getattr(gravity, "sha256", "")),
                probe_q=torch.from_numpy(poses), probe_torque_nm=torch.from_numpy(np.asarray(gravity(poses))))


def check_gravity(contract, gravity):
    """Raise unless `gravity` reproduces the torques the checkpoint was trained against."""
    if not isinstance(contract, dict) or contract.get("kind") != GRAVITY_KIND:
        raise ValueError("Checkpoint lacks a mujoco_static_rne gravity model record.")
    poses, torque = contract.get("probe_q"), contract.get("probe_torque_nm")
    if (not all(isinstance(value, torch.Tensor) and not value.is_complex() for value in (poses, torque))
            or poses.ndim != 2 or poses.shape[0] < 1 or poses.shape[1] != 14 or torque.shape != poses.shape
            or not torch.isfinite(poses).all() or not torch.isfinite(torque).all()):
        raise ValueError("Checkpoint gravity probes must be aligned finite rows of fourteen joints.")
    if not callable(gravity):
        raise ValueError("This checkpoint predicts motor torque minus gravity: supply its gravity model.")
    found = np.asarray(gravity(poses.to(torch.float64).numpy()), dtype=np.float64)
    if found.shape != tuple(torque.shape) or not np.isfinite(found).all():
        raise ValueError("The gravity model must return one finite torque per joint and pose.")
    worst = float(np.abs(found - torque.to(torch.float64).numpy()).max())
    if worst > PROBE_TOLERANCE_NM:
        raise ValueError(f"The gravity model differs from the checkpoint's by up to {worst:.3g} Nm "
                         f"at its probe poses (trained with {contract.get('source') or 'an unnamed model'}).")
