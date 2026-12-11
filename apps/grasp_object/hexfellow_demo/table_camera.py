"""Ideal cap-pixel label and raycast RGB-D measurement in the Maver X4 simulator."""

import numpy as np

from .perception import Observation
from .table_scene import GRASP_HEIGHT_M


class TableCamera:
    """Simulate detection of the top centre of an upright bottle cap.

    Scene identity provides an ideal 2-D label. A separate ray through the
    quantized pixel measures optical depth, with the same visual geom groups
    as the deployment head camera. Encoder FK places that sample in base axes.
    """

    def __init__(self, plant, fk):
        self.plant = plant
        self.fk = fk
        self.cap = plant.model.geom("entity_bottle_cap").id
        self.cam = plant.model.camera("policy_rgb").id
        self.size = plant.scene.camera_size_wh
        self.k = np.asarray(plant.scene.camera_k)
        self.depth_range = plant.scene.config.data["camera"]["depth_range_m"]
        self.visual = np.array(plant.mj.MjvOption().geomgroup, dtype=np.uint8)
        self.visual[3] = 0  # Collision hulls are invisible to the policy RGB-D renderer.
        self.half_cap_height = plant.model.geom_size[self.cap, 1]
        self.top_to_grasp = plant.model.geom_pos[self.cap, 2] + self.half_cap_height - GRASP_HEIGHT_M
        self.near = float(plant.model.vis.map.znear * plant.model.stat.extent)

    def _cap_pixel(self, camera_origin, optical_axes):
        """Ideal keypoint detector. Only its rounded image coordinates leave this method."""
        data = self.plant.data
        cap_up = data.geom_xmat[self.cap].reshape(3, 3)[:, 2]
        cap_top = data.geom_xpos[self.cap] + cap_up * self.half_cap_height
        optical = optical_axes.T @ (cap_top - camera_origin)
        if optical[2] <= 0:
            return None
        uv = self.k @ (optical / optical[2])
        u, v = int(round(uv[0])), int(round(uv[1]))
        return (u, v) if 0 <= u < self.size[0] and 0 <= v < self.size[1] else None

    def observe(self, now):
        """Return a fresh metric neck-centre estimate, or None for a missed detection."""
        plant = self.plant
        data = plant.data
        origin = data.cam_xpos[self.cam]
        # OpenGL camera reads +Y up, -Z forward. Head optical reads +Y down, +Z forward.
        optical_axes = data.cam_xmat[self.cam].reshape(3, 3) * [1., -1., -1.]
        pixel = self._cap_pixel(origin, optical_axes)
        if pixel is None:
            return None
        u, v = pixel
        ray = np.array([(u - self.k[0, 2]) / self.k[0, 0],
                        (v - self.k[1, 2]) / self.k[1, 1], 1.])
        ray_length = np.linalg.norm(ray)
        direction = (optical_axes @ ray) / ray_length
        start = origin + (self.near * ray_length) * direction
        hit = np.empty(1, dtype=np.int32)
        normal = np.empty(3)
        distance = plant.mj.mj_ray(plant.model, data, start, direction,
                                   self.visual, True, -1, hit, normal)
        if distance < 0 or hit[0] != self.cap or normal[2] < 0.95:
            return None
        depth = round(self.near + distance / ray_length, 3)  # Optical Z in millimetre increments.
        if not self.depth_range[0] <= depth <= self.depth_range[1]:
            return None
        self.fk.update(plant.read()["joint_positions"])
        transform = self.fk.camera_pose()
        point = transform.translation + transform.rotation @ (ray * depth)
        point[2] -= self.top_to_grasp  # Known cap-to-neck height on this upright bottle.
        return Observation("bottle", tuple(map(float, point)), depth, 1.0, now)
