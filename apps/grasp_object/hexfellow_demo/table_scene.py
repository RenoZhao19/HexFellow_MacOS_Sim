"""Tabletop scene and force-limited grasp coupling for the native MuJoCo demo."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


TABLE_HEIGHT_M = 0.72
BOTTLE_RADIUS_M = 0.026
NECK_RADIUS_M = 0.014
GRASP_HEIGHT_M = 0.106
BOTTLE_MASS_KG = 0.085
BOTTLE_COM_HEIGHT_M = 0.048


def _bottle_asset(path):
    """Opaque refill bottle. Origin at its bottom and neck sized for the UMI demo jaws."""
    root = ET.Element("mujoco")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body")
    ET.SubElement(body, "inertial", mass=str(BOTTLE_MASS_KG), pos=f"0 0 {BOTTLE_COM_HEIGHT_M}",
                  diaginertia=".000102 .000102 .000027")
    green, dark, ivory = ".13 .53 .37 1", ".055 .29 .22 1", ".97 .91 .73 1"
    for name, shape, height, size, rgba in (
        ("bodywall", "cylinder", .036, f"{BOTTLE_RADIUS_M} .036", green),
        ("shoulder", "ellipsoid", .072, ".026 .026 .017", green),
        ("neck", "cylinder", .102, f"{NECK_RADIUS_M} .023", green),
        ("cap", "cylinder", .131, ".015 .008", dark),
    ):
        ET.SubElement(body, "geom", name=name, type=shape, pos=f"0 0 {height}",
                      size=size, rgba=rgba, condim="4")
    ET.SubElement(body, "geom", name="label", type="cylinder", pos="0 0 .042",
                  size=".02615 .016", rgba=ivory, contype="0", conaffinity="0")
    ET.SubElement(body, "site", name="pinch", pos=f"0 0 {GRASP_HEIGHT_M}",
                  size="0.001", rgba="0 0 0 0", group="5")
    ET.ElementTree(root).write(path, encoding="unicode")


def make_table_scene(output, q, dt, side, *, dock_x_m=0.85):
    """Build an original deployment scene with a gravity-loaded bottle on a standing table."""
    import yaml
    from hexfellow_deploy.benchmark.run import scene_for_run
    from hexfellow_deploy.robot.upstream import PROJECT_ROOT

    if side not in ("left", "right"):
        raise ValueError("Choose the left or right X7 arm")
    output = Path(output)
    scene_path = scene_for_run(output, q, dt)
    config = yaml.safe_load(scene_path.read_text())
    source = yaml.safe_load((PROJECT_ROOT / "configs/scenes/apple_on_table.yaml").read_text())
    table = next(entity for entity in source["entities"] if entity["name"] == "table")
    sign = 1.0 if side == "left" else -1.0
    # Reuse the source table's 1.2 x 0.8 m footprint, move it 0.43 m ahead of the dock.
    table["position_m"] = [dock_x_m + 1.03, sign * .20, 0.0]
    for box in table["boxes"]:
        if box["name"] == "top":
            box["position_m"][2] = TABLE_HEIGHT_M - box["size_m"][2]/2
        else:
            box["size_m"][2] = TABLE_HEIGHT_M - .05
            box["position_m"][2] = box["size_m"][2]/2
    bottle_asset = output / "bottle.xml"
    _bottle_asset(bottle_asset)
    bottle = dict(name="bottle", static=False,
                  position_m=[dock_x_m + .535, sign * .33, TABLE_HEIGHT_M + .0002],
                  quaternion_xyzw=[0., 0., 0., 1.],
                  mesh_asset=dict(mjcf=str(bottle_asset.resolve()), scale=1., mass_kg=BOTTLE_MASS_KG))
    config["entities"] = [table, bottle]
    scene_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return scene_path


class TablePayload:
    """Declared weight of this demo bottle for the simulator's native MIT controller.

    The original JointStateGravity computes feedforward and IK effort headroom
    together. Use the bare tool until grasp confirmation, then the model with a
    known payload. The physical MuJoCo wrist still takes the full bottle reaction.
    """

    def __init__(self, executor, side, tcp_offset):
        self.executor = executor
        self.side = side
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)
        self.unloaded = executor.ik.core.gravity_model
        self.loaded = None

    def select(self, grasped):
        from hexfellow_deploy.robotics.control.ik_core import ARM_JOINTS
        from hexfellow_deploy.robotics.control.mit import GravityPayload, JointStateGravity

        ik = self.executor.ik
        if grasped and self.loaded is None:
            # Convert the upright bottle's declared COM into the IK tool frame.
            # Both the gripper orientation and the policy-to-IK transform are FK.
            grasp_to_com = np.array([0., 0., BOTTLE_COM_HEIGHT_M - GRASP_HEIGHT_M])
            rotation = self.executor.kinematics.pose(self.side).rotation
            com_policy = self.tcp_offset + rotation.T @ grasp_to_com
            com_ik = ik.policy_T_umi[self.side].actInv(com_policy)
            payload = GravityPayload(self.side + "_tcp", BOTTLE_MASS_KG, tuple(com_ik))
            bare = self.unloaded
            self.loaded = JointStateGravity(bare.model, ik.core.model, bare.auxiliary_names,
                                            bare.nominal_q, payloads=(payload,), correction=bare.correction,
                                            arm_joint_names=ARM_JOINTS)
        ik.core.gravity_model = self.loaded if grasped else self.unloaded


class TableBottle:
    """Simulation-only object dynamics. Attach only on observed UMI contact near the neck.

    Linear and angular springs with damping stand in for the two compliant fingertip pads.
    Equal and opposite wrenches act on the native wrist and free bottle. The bottle's rigid-body state is integrated
    by MuJoCo with table and robot contacts. Refresh the wrenches at each physics step.
    """
    BODY_RADIUS_M = BOTTLE_RADIUS_M
    GRASP_HEIGHT_M = GRASP_HEIGHT_M
    NECK_RADIUS_M = NECK_RADIUS_M
    TABLE_HEIGHT_M = TABLE_HEIGHT_M

    def __init__(self, plant, side, tcp_offset):
        self.model, self.data, self.mj = plant.model, plant.data, plant.mj
        self._tcp = self.data.site(side + "_tcp")
        self._offset = np.asarray(tcp_offset, dtype=float)
        self._wrist = int(self.model.site_bodyid[self._tcp.id])
        self._bottle = self.model.body("entity_bottle_body").id
        self._neck = self.data.site("entity_bottle_pinch")
        self._base = self.data.body("maver_x4_asm_maver_x4_base_link")
        self.geom_ids = frozenset(np.flatnonzero(self.model.geom_bodyid == self._bottle))
        self._top = self.model.geom("entity_table_top").id
        self._anchor = None
        self._jac = np.zeros((3, self.model.nv))
        self._angular_jac = np.zeros_like(self._jac)
        self._grasp_rotation = None
        self._initial_z = float(self._neck.xpos[2])
        self.max_stretch_m = 0.0

    def position_world(self):
        return tuple(float(x) for x in self._neck.xpos)

    def position_base(self):
        point = self._base.xmat.reshape(3, 3).T @ (self._neck.xpos - self._base.xpos)
        return tuple(float(x) for x in point)

    @property
    def attached(self):
        return self._anchor is not None

    def _velocity(self, body, point):
        self.mj.mj_jac(self.model, self.data, self._jac, self._angular_jac, point, body)
        return self._jac @ self.data.qvel, self._angular_jac @ self.data.qvel

    def _wrench(self, body, point, force, torque):
        self.data.xfrc_applied[body, :3] = force
        self.data.xfrc_applied[body, 3:] = torque + np.cross(point - self.data.xipos[body], force)

    def update(self, grasped: bool):
        """Refresh contact forces each arm tick. A lost grip immediately ends the coupling."""
        self.data.xfrc_applied[self._bottle] = 0.
        self.data.xfrc_applied[self._wrist] = 0.
        if not grasped:
            self._anchor = None
            return
        R = self._tcp.xmat.reshape(3, 3)
        bottle_rotation = self.data.xmat[self._bottle].reshape(3, 3)
        if self._anchor is None:
            pinch = self._tcp.xpos + R @ self._offset
            if np.linalg.norm(self._neck.xpos - pinch) > .007:
                raise RuntimeError("UMI contact reported away from the simulated bottle neck")
            # Take up the grasp where the pads made contact, without resetting the bottle pose.
            self._anchor = R.T @ (self._neck.xpos - self._tcp.xpos)
            self._grasp_rotation = R.T @ bottle_rotation
        desired = self._tcp.xpos + R @ self._anchor
        error = desired - self._neck.xpos
        stretch = float(np.linalg.norm(error))
        self.max_stretch_m = max(self.max_stretch_m, stretch)
        if stretch > .018:
            self._anchor = None
            raise RuntimeError("Bottle slipped out of the simulated fingertip grasp")
        wrist_v, wrist_w = self._velocity(self._wrist, desired)
        bottle_v, bottle_w = self._velocity(self._bottle, self._neck.xpos)
        force = 330.0 * error + 4.0 * (wrist_v - bottle_v)
        force *= min(1., 5.0 / max(np.linalg.norm(force), 1.e-12))
        # Rotational error in world axes (axis * sin(angle)). A two-pad grasp
        # transmits a finite moment about the neck, including torsional friction.
        desired_rotation = R @ self._grasp_rotation
        rot_error = .5 * np.cross(bottle_rotation.T, desired_rotation.T).sum(axis=0)
        torque = .06 * rot_error + .006 * (wrist_w - bottle_w)
        torque *= min(1., .04 / max(np.linalg.norm(torque), 1.e-12))
        self._wrench(self._bottle, self._neck.xpos, force, torque)
        self._wrench(self._wrist, desired, -force, -torque)

    def advance(self, plant, dt, grasped):
        """Step one control interval with one native MIT submission and receipt.

        Renew the modelled fingertip forces at the plant timestep. Holding a sampled
        derivative force across several physics steps can spuriously excite the neck.
        """
        if not grasped:
            self.update(False)
            plant.advance(dt)
            return
        h = self.model.opt.timestep
        steps = round(dt/h)
        if steps < 1 or not np.isclose(steps*h, dt, rtol=0, atol=1e-10):
            raise ValueError("Control interval must contain whole native physics steps")
        for _ in range(steps):
            self.update(True)
            plant.advance(h)

    @property
    def rise_m(self):
        return float(self._neck.xpos[2] - self._initial_z)

    def on_table(self):
        for contact in self.data.contact:
            if ((contact.geom1 in self.geom_ids and contact.geom2 == self._top) or
                    (contact.geom2 in self.geom_ids and contact.geom1 == self._top)):
                return True
        return False

    def lifted(self, height_m):
        """Check integrated object rise, load retention, and clearance from tabletop."""
        return self.attached and not self.on_table() and self.rise_m >= height_m
