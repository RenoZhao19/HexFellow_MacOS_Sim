"""Playback of the native X7 joint log with a schematic UMI hand and demo bottle."""

from bisect import bisect_right
from copy import copy
from math import atan2, degrees, dist, isfinite, radians, sin
from time import monotonic, sleep

import mujoco as mj
import numpy as np


BASE_BODY = "maver_x4_asm_maver_x4_base_link"
TOOL_BODY = {"left": "robot_base", "right": "robot2_base"}
TEAL = (0.05, 0.82, 0.86, 1.0)
AMBER = (1.0, 0.52, 0.04, 1.0)
PLUM = (0.42, 0.23, 0.60, 1.0)
BRASS = (0.87, 0.68, 0.35, 1.0)
GREEN = (0.19, 0.63, 0.42, 1.0)
IVORY = (0.97, 0.95, 0.80, 1.0)


def make_display_model(model, side):
    """Hide the active stock hand in a display copy. FK and plant geometry stay intact."""
    display = copy(model)
    tool = display.body(TOOL_BODY[side]).id
    bodies = {tool}
    for index, parent in enumerate(display.body_parentid):
        if parent in bodies:
            bodies.add(index)
    for i, body in enumerate(display.geom_bodyid):
        if body in bodies:
            display.geom_group[i] = 5
    return display


def configure_camera(cam, model, data, frame, side):
    """Frame the working wrist and forearm in a three-quarter view."""
    base = data.body(BASE_BODY)
    aim = np.asarray(frame["bottle"]) + (-0.060, 0., 0.012)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = base.xpos + base.xmat.reshape(3, 3) @ aim
    cam.distance = 0.49
    cam.azimuth = 148 if side == "right" else -148
    cam.elevation = -19


class ReplayCamera:
    """Compose a static establishing shot and ease into the grasp during parking."""

    def __init__(self, cam, model, data, frames, side):
        self.cam = cam
        self.mobile = frames[0].get("table_demo", False)
        self.last_blend = None
        if not self.mobile:
            configure_camera(cam, model, data, frames[0], side)
            return

        # The base moves, so compose the overview once in world coordinates.
        # Include the fixed table as well as the robot at its starting position.
        base = data.body(BASE_BODY)
        table = data.body("entity_table_body")
        robot_start = base.xpos.copy()
        self.wide_aim = .45 * robot_start + .55 * table.xpos
        self.wide_aim[2] = robot_start[2] + .69
        span = np.linalg.norm(table.xpos[:2] - robot_start[:2])
        self.wide_distance = max(2.7, .90 * span + 1.35)
        self.wide_angle = 112 if side == "right" else -112

        park_index = next((i for i, f in enumerate(frames) if f["state"] == "park"), len(frames)-1)
        pickup_index = next((i for i, f in enumerate(frames[park_index:], park_index)
                             if f["state"] not in {"navigate", "park"}), len(frames)-1)
        self.park_start = frames[park_index]["time_s"]
        self.transition = max(.1, frames[pickup_index]["time_s"] - self.park_start)
        data.qpos[:] = frames[pickup_index]["qpos"]
        mj.mj_forward(model, data)
        base = data.body(BASE_BODY)
        rotation = base.xmat.reshape(3, 3)
        # Frame the recorded wrist path, shoulder of the bottle and its lifted
        # position together. Keep the camera still throughout yield and rejoin.
        points = np.array([p for f in frames[pickup_index:] for p in (f["pinch"], f["bottle"])])
        low = np.min(points, axis=0) - (.075, .035, .115)
        high = np.max(points, axis=0) + (.035, .035, .080)
        self.close_aim = base.xpos + rotation @ ((low + high) / 2)
        self.close_distance = max(.58, 1.42 * np.linalg.norm(high - low))
        self.close_angle = (148 if side == "right" else -148) + degrees(atan2(rotation[1, 0], rotation[0, 0]))
        data.qpos[:] = frames[0]["qpos"]
        mj.mj_forward(model, data)
        self.update(frames[0]["time_s"])

    def update(self, time_s):
        if not self.mobile:
            return
        u = min(1., max(0., (time_s - self.park_start) / self.transition))
        blend = u**3 * (10 - 15*u + 6*u*u)
        if blend == self.last_blend:
            return  # Leave orbit/zoom available between scripted camera moves.
        self.last_blend = blend
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = (1 - blend) * self.wide_aim + blend * self.close_aim
        self.cam.distance = self.wide_distance ** (1 - blend) * self.close_distance ** blend
        angle_delta = (self.close_angle - self.wide_angle + 180) % 360 - 180
        self.cam.azimuth = self.wide_angle + blend * angle_delta
        self.cam.elevation = (1 - blend) * -15 + blend * -19


_PHASE = {
    "navigate": "Driving to the table",
    "park": "Parking beside the table",
    "acquire": "Locating the bottle",
    "follow": "Following the approach",
    "yield": "Yielding to the push",
    "rejoin": "Returning to the paused point",
    "verify": "Verifying the bottle",
    "grasp": "Closing the UMI gripper",
    "lift": "Lifting the bottle",
    "done": "Lift complete",
    "stopped": "Operator stop",
    "fault": "Controller fault",
}


def describe_frame(frame, initial):
    state = frame["state"]
    phase = _PHASE.get(state, str(state))
    if state == "follow" and frame.get("paused") is not None:
        phase = "Resuming the approach"
    if state in ("navigate", "park"):
        detail = f"Distance to parking pose   {frame['drive_remaining_m']:.2f} m"
    elif state in ("yield", "rejoin") and frame.get("paused") is not None:
        gap = dist(frame["pinch"], frame["paused"])
        detail = f"Pinch to paused point   {gap * 1000:.1f} mm"
    else:
        lift = frame["bottle"][2] - initial["bottle"][2]
        detail = f"Bottle height change   {lift * 1000:+.1f} mm"
    if frame.get("table_demo") and state in ("acquire", "follow", "yield", "rejoin", "verify", "grasp"):
        # Inference runs at acquisition and again before closure. The intervening
        # frames carry the last observation while the head and base are stationary.
        depth = frame.get("target_depth_m")
        if depth is not None and isfinite(depth) and depth > 0:
            depth_label = f"Last bottle depth (optical Z)   {depth:.3f} m"
            if state in ("yield", "rejoin"):
                detail += "     |     " + depth_label
            else:
                detail = depth_label
        elif state in ("acquire", "verify"):
            detail = "Waiting for a registered RGB-D observation"
    return phase, detail


def draw_overlays(scene, model, data, frame, side):
    """Append virtual objects to a viewer user scene or an updated renderer scene."""
    base = data.body(BASE_BODY)
    rotation = base.xmat.reshape(3, 3)
    eye = np.eye(3)
    cylinder = mj.mjtGeom.mjGEOM_CYLINDER
    capsule = mj.mjtGeom.mjGEOM_CAPSULE
    sphere = mj.mjtGeom.mjGEOM_SPHERE

    def world(point):
        return base.xpos + rotation @ point

    def geom(kind, size, pos, color, orientation=eye):
        if scene.ngeom >= scene.maxgeom:
            raise ValueError("Replay scene has insufficient capacity for overlays")
        shape = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(shape, kind, size, pos, orientation.ravel(), color)
        scene.ngeom += 1
        return shape

    def stroke(start, end, radius, color):
        if np.linalg.norm(end - start) < 1e-7:
            return
        shape = geom(capsule, (1., 1., 1.), start, color)
        mj.mjv_connector(shape, capsule, radius, start, end)

    pinch = world(frame["pinch"])
    up = rotation[:, 2]
    if not frame.get("table_demo"):
        bottle = world(frame["bottle"])
        geom(cylinder, (0.013, 0.024, 0.), bottle, GREEN, rotation)
        geom(cylinder, (0.0131, 0.007, 0.), bottle - 0.007 * up, IVORY, rotation)
        geom(mj.mjtGeom.mjGEOM_ELLIPSOID, (0.013, 0.013, 0.009), bottle + 0.023 * up, GREEN, rotation)
        geom(cylinder, (0.006, 0.005, 0.), bottle + 0.032 * up, GREEN, rotation)
        geom(cylinder, (0.0075, 0.0045, 0.), bottle + 0.039 * up, IVORY, rotation)

    tool = data.body(TOOL_BODY[side])
    tool_axes = data.site(side + "_tcp").xmat.reshape(3, 3)
    lateral, forward = tool_axes[:, 1], tool_axes[:, 2]
    # The UMI driver reports a half-opening angle. Sketch two links around the
    # pinch point; these lengths illustrate the motion without claiming measured CAD.
    jaw_deg = frame.get("jaw_deg")
    angle = radians(17. if jaw_deg is None else float(jaw_deg))
    half_open = 0.004 + 0.055 * sin(angle)
    hinge = pinch - 0.052 * forward
    stroke(tool.xpos, hinge, 0.012, PLUM)
    stroke(hinge - 0.010 * lateral, hinge + 0.010 * lateral, 0.007, PLUM)
    for sign in (-1, 1):
        tip = pinch + sign * half_open * lateral
        knuckle = tip - 0.018 * forward
        stroke(hinge + sign * 0.010 * lateral, knuckle, 0.0045, BRASS)
        stroke(knuckle, tip + 0.004 * forward, 0.0035, PLUM)

    if frame["state"] in ("navigate", "park"):
        return
    # Raised pins remain visible above the bottle. Their stems end at the
    # actual base-frame coordinates of the measured and planned pinch points.
    rise = 0.056 * up
    stroke(pinch, pinch + rise, 0.0008, TEAL)
    geom(sphere, (0.003, 0., 0.), pinch + rise, TEAL)
    ref = frame.get("reference")
    if frame["state"] in ("yield", "rejoin") and frame.get("paused") is not None:
        ref = frame["paused"]
    if ref is not None:
        goal = world(ref)
        stroke(goal, goal + rise, 0.0008, AMBER)
        # Small cross remains visible even when its centre coincides with the measured pin.
        cross = 0.006 * rotation[:, 1]
        stroke(goal + rise - cross, goal + rise + cross, 0.0013, AMBER)
        if frame["state"] in ("yield", "rejoin"):
            stroke(pinch + rise, goal + rise, 0.001, AMBER)


def show_replay(model, frames, *, side):
    """Loop a recorded simulation in MuJoCo until the user closes the window."""
    import mujoco.viewer

    if not frames:
        raise ValueError("Replay requires recorded joint positions")
    display = make_display_model(model, side)
    data = mj.MjData(display)
    times = [f["time_s"] for f in frames]
    data.qpos[:] = frames[0]["qpos"]
    mj.mj_forward(display, data)
    with mujoco.viewer.launch_passive(display, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.opt.geomgroup[5] = 0
        camera = ReplayCamera(viewer.cam, display, data, frames, side)
        start = monotonic()
        duration = times[-1] - times[0]
        opened = False
        while viewer.is_running():
            elapsed = (monotonic() - start) % (duration + 1.5)
            t = times[0] + min(elapsed, duration)
            frame = frames[max(0, bisect_right(times, t) - 1)]
            with viewer.lock():
                data.qpos[:] = frame["qpos"]
                data.time = frame["time_s"]
                mj.mj_forward(display, data)
                camera.update(t)
                viewer.user_scn.ngeom = 0
                draw_overlays(viewer.user_scn, display, data, frame, side)
            phase, detail = describe_frame(frame, frames[0])
            legend = "" if frame["state"] in ("navigate", "park") else "\nTeal: measured pinch    Orange: planned point"
            viewer.set_texts((mj.mjtFontScale.mjFONTSCALE_100, mj.mjtGridPos.mjGRID_TOPLEFT,
                              f"Maver X4  |  {side} X7  |  {frame['time_s']:.2f} s\n"
                              f"{phase}\n{detail}{legend}", ""))
            viewer.sync()
            if not opened:
                print("MuJoCo replay window opened. Close the window to finish.", flush=True)
                opened = True
            sleep(1 / 60)
