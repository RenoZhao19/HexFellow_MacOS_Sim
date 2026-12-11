"""Camera target, gripper and the grasp script, without a camera, a gripper or a robot."""
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import next_grasp
import next_reach
from hexfellow_deploy.next import target_camera as camera
from hexfellow_deploy.next import umi_gripper
from hexfellow_deploy.next.reach import JOINTS, Reach

LIFT = .3


# --- the camera

FACTORY = """[LEFT_CAM_HD]
fx=531.2
fy=531.5
cx=645.1
cy=352.3
k1=0.1058
k2=0.2809
p1=-0.0003
p2=0.0003
k3=0.3577

[RIGHT_CAM_HD]
fx=530.4
fy=530.9
cx=637.8
cy=366.0
k1=-0.0021
k2=0.0770
p1=-0.0004
p2=0.0003
k3=0.1040

[LEFT_DISTO]
k1=0.1058
k2=0.2809
k3=0.3577
k4=0.2064
k5=0.1622
k6=0.4520
p1=-0.0003
p2=0.0003

[RIGHT_DISTO]
k1=-0.0021
k2=0.0770
k3=0.1040
k4=0.0638
k5=0.0253
k6=0.1379
p1=-0.0004
p2=0.0003

[STEREO]
Baseline=119.87
TY=0.21
TZ=-0.35
CV_HD=0.0081
RX_HD=0.0034
RZ_HD=-0.0012
"""


def eye(section):
    part = lambda name: dict(line.split("=") for line in FACTORY.split(f"[{name}]")[1].split("[")[0].split())
    values, lens = part(section), part(section.split("_")[0] + "_DISTO")
    K = np.array([[float(values["fx"]), 0, float(values["cx"])], [0, float(values["fy"]), float(values["cy"])],
                  [0, 0, 1.]])
    return K, np.array([float(lens[key]) for key in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])


def packed_view(depth_of, picture=None):
    """What the two raw eyes see of a random texture at depth ``depth_of(X, Y)`` in the left frame.

    ``picture`` (grey image, its left, top, right, bottom in metres) is pasted on the texture."""
    texture = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (1500, 2500)).astype(np.float32), (0, 0), 1.2)
    if picture is not None:
        u0, v0, u1, v1 = (int(edge / .0012 + middle) for edge, middle in zip(picture[1:], (1250, 750, 1250, 750)))
        texture[v0:v1, u0:u1] = cv2.resize(picture[0], (u1 - u0, v1 - v0)).astype(np.float32)
    u, v = np.meshgrid(np.arange(1280, dtype=np.float32), np.arange(720, dtype=np.float32))
    pixels = np.dstack([u, v]).reshape(-1, 1, 2)
    rotation = cv2.Rodrigues(np.array([.0034, .0081, -.0012]))[0]
    offset = np.array([-.11987, .00021, -.00035])
    eyes = []
    for section, origin, turn in (("LEFT_CAM_HD", np.zeros(3), np.eye(3)),
                                  ("RIGHT_CAM_HD", -rotation.T @ offset, rotation.T)):
        rays = np.c_[cv2.undistortPoints(pixels, *eye(section)).reshape(-1, 2), np.ones(len(pixels))] @ turn.T
        hit = None
        for depth in (.70, .90):  # the near patch hides the far wall
            point = origin + rays * ((depth - origin[2]) / rays[:, 2])[:, None]
            here = np.isclose(depth_of(point[:, 0], point[:, 1]), depth)
            hit = np.where(here[:, None], point, np.nan) if hit is None else np.where(np.isnan(hit), point, hit)
        image = cv2.remap(texture, (hit[:, 0] / .0012 + 1250).astype(np.float32).reshape(720, 1280),
                          (hit[:, 1] / .0012 + 750).astype(np.float32).reshape(720, 1280), cv2.INTER_LINEAR)
        eyes.append(cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2BGR))
    return np.hstack(eyes)


def test_stereo_from_the_factory_file_measures_depth_in_metres(tmp_path):
    (tmp_path / "SN1.conf").write_text(FACTORY)
    stereo = camera.Stereo(tmp_path / "SN1.conf")
    patch = lambda X, Y: np.where((np.abs(X - .05) < .10) & (np.abs(Y) < .08), .70, .90)
    image, points = stereo.points(packed_view(patch))
    assert image.shape == (720, 1280, 3) and abs(stereo.focal_baseline - 531 * .11987) < 1.
    # The near patch, 20 cm x 16 cm centred 5 cm right of the axis, is seen where it is.
    near = points[np.abs(points[..., 2] - .70) < .02]
    assert abs(np.median(near[:, 2]) - .70) < .005
    # Its first centimetre has no partner in the right eye's match, so no depth.
    np.testing.assert_allclose(np.percentile(near[:, 0], [1, 99]), [-.05, .15], atol=.015)
    np.testing.assert_allclose(np.percentile(near[:, 1], [1, 99]), [-.08, .08], atol=.01)
    wall = points[80:140, 200:400]
    assert np.isnan(wall[..., 2]).mean() < .05 and abs(np.nanmedian(wall[..., 2]) - .90) < .01


def view(bottles, table=.545, edge=.36, eye_at=(.115, .045, 1.32), size=(320, 240), focal=174.):
    """What a camera at ``eye_at``, looking forward and 41 degrees down, sees of bottles (x, y, radius,
    height) standing on a table whose near edge is at ``edge``: (base-frame points per pixel, eye, boxes)."""
    eye_at, tilt = np.array(eye_at), np.deg2rad(41.)
    turn = np.array([[0., -np.sin(tilt), np.cos(tilt)], [-1., 0., 0.], [0., -np.cos(tilt), -np.sin(tilt)]])
    u, v = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    rays = np.dstack([(u - size[0] / 2) / focal, (v - size[1] / 2) / focal, np.ones(u.shape)]) @ turn.T
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = (table - eye_at[2]) / rays[..., 2]
        on_table = eye_at[0] + reach * rays[..., 0]
        nearest, which = np.where((on_table > edge) & (on_table < 1.2), reach, np.inf), np.full(u.shape, -1)
        for index, (x, y, radius, height) in enumerate(bottles):
            # Its wall, then its top face.
            off, flat = eye_at[:2] - [x, y], rays[..., :2]
            a, b, c = (flat ** 2).sum(-1), 2 * flat @ off, off @ off - radius ** 2
            wall = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
            tall = eye_at[2] + wall * rays[..., 2]
            wall = np.where((tall > table) & (tall < table + height), wall, np.inf)
            lid = (table + height - eye_at[2]) / rays[..., 2]
            lid = np.where(np.linalg.norm(off + lid[..., None] * flat, axis=-1) < radius, lid, np.inf)
            hit = np.fmin(wall, lid)
            which, nearest = np.where(hit < nearest, index, which), np.fmin(hit, nearest)
    cloud = eye_at + np.where(np.isfinite(nearest), nearest, np.nan)[..., None] * rays
    boxes = [(u[which == index].min() - 2, v[which == index].min() - 2, u[which == index].max() + 2,
              v[which == index].max() + 2) for index in range(len(bottles))]
    return cloud + np.random.default_rng(1).normal(0, .0015, cloud.shape), eye_at, boxes


def test_the_bottle_in_a_box_is_found_and_its_axis_at_mid_height_is_the_grasp_point():
    cloud, eye_at, (box,) = view([(.45, -.105, .031, .19)])
    found = camera.locate(cloud, eye_at, box)
    np.testing.assert_allclose(found["target"], [.45, -.105, .545 + .095], atol=.008)
    assert abs(found["top"] - .735) < .008 and abs(found["table"] - .545) < .005
    assert abs(found["radius"] - .031) < .006 and abs(found["edge"] - .36) < .015


def test_the_box_says_which_of_two_objects_and_a_box_without_depth_is_an_error():
    cloud, eye_at, boxes = view([(.45, -.105, .031, .19), (.52, .12, .04, .10)])
    np.testing.assert_allclose(camera.locate(cloud, eye_at, boxes[0])["target"], [.45, -.105, .64], atol=.008)
    np.testing.assert_allclose(camera.locate(cloud, eye_at, boxes[1])["target"], [.52, .12, .595], atol=.008)
    cloud[int(boxes[0][1]):int(boxes[0][3]) + 1, int(boxes[0][0]):int(boxes[0][2]) + 1] = np.nan
    with pytest.raises(ValueError, match="Too little depth on the object"):
        camera.locate(cloud, eye_at, boxes[0])


def test_depth_counts_only_where_both_eyes_agree_and_see_texture(tmp_path):
    (tmp_path / "SN1.conf").write_text(FACTORY)
    stereo = camera.Stereo(tmp_path / "SN1.conf")
    packed = packed_view(lambda X, Y: np.full_like(X, .90))
    assert np.isnan(stereo.points(packed)[1][200:500, 300:900, 2]).mean() < .05
    packed[:, 1280:][200:500] = 128  # the right eye sees a plain band there
    assert np.isnan(stereo.points(packed)[1][220:480, 300:900, 2]).mean() > .95


@pytest.mark.skipif(not next_grasp.VISION_PYTHON.exists(), reason="YOLO is not installed in configs/local/vision-venv")
def test_camera_command_takes_the_grasp_point_from_the_detectors_box(tmp_path, capsys):
    # A picture of a bus, 36 cm x 48 cm, 0.70 m in front of the camera, before a wall at 0.90 m.
    bus = cv2.imread(str(next(next_grasp.VISION_PYTHON.parents[1].glob("lib/*/site-packages/ultralytics/assets/bus.jpg"))), 0)
    patch = lambda X, Y: np.where((np.abs(X - .05) < .18) & (np.abs(Y) < .24), .70, .90)
    (tmp_path / "SN1.conf").write_text(FACTORY)
    cv2.imwrite(str(tmp_path / "frame.png"), packed_view(patch, (bus, -.13, -.24, .23, .24)))
    arguments = ["camera", "--factory", str(tmp_path / "SN1.conf"), "--image", str(tmp_path / "frame.png"),
                 "--output", str(tmp_path / "look")]
    assert next_grasp.main([*arguments, "--label", "bus"]) == 0
    said = capsys.readouterr().out
    assert "Picked by YOLO's bus box" in said and (tmp_path / "look_camera.png").is_file()
    pose = camera.base_from_optical(next_reach.kinematics(), .3)
    centre = pose[:3, :3] @ [.05, 0., .70] + pose[:3, 3]  # where the picture is, in the base frame
    target = np.array([float(word) for word in said.split("Grasp point x")[1].split("m (base")[0].replace("y", "").replace("z", "").split()])
    # On the picture: a flat sheet leaning back, of which the detector boxes the bus in the middle.
    assert np.linalg.norm(target - centre) < .14
    with pytest.raises(SystemExit, match="YOLO sees no bottle; it sees"):
        next_grasp.main(arguments)


def test_the_camera_stands_on_the_lift_carriage_and_looks_forward_and_down():
    kinematics = next_reach.kinematics()
    low, high = (camera.base_from_optical(kinematics, lift) for lift in (.1, .3))
    np.testing.assert_allclose(high[:3, 3] - low[:3, 3], [0., 0., .2], atol=1e-9)
    np.testing.assert_allclose(high[:3, :3] @ high[:3, :3].T, np.eye(3), atol=1e-6)
    axis = high[:3, 2]  # the optical axis
    assert axis[0] > .7 and abs(axis[1]) < .1 and -.75 < axis[2] < -.55
    # Within a few centimetres and degrees of the model's own camera frame.
    kinematics.update(dict(zip(JOINTS, np.r_[.3, np.zeros(14)])))
    model = kinematics.camera_pose()
    assert np.linalg.norm(model.translation - high[:3, 3]) < .06 and model.rotation[:, 2] @ axis > .99


# --- the gripper

class Board(threading.Thread):
    """The gripper's board on a pseudo-terminal: two servos, two load cells, an object between the pads."""

    def __init__(self, object_deg=None):
        super().__init__(daemon=True)
        self.master, slave = os.openpty()
        self.path = os.ttyname(slave)
        self.object_deg = object_deg
        self.position = {1: 1790., 2: 2382.}  # as found on 2026-12-11: 23 and 30 degrees open
        self.goal, self.speed, self.torque = dict(self.position), {1: 0, 2: 0}, {1: 0, 2: 0}
        self.done, self.sequence = threading.Event(), 0

    def frame(self, kind, payload):
        body = bytes([ord(kind), len(payload)]) + payload
        try:
            os.write(self.master, b"\xa5" + body + bytes([umi_gripper._crc8(body)]))
        except BlockingIOError:
            pass  # nobody reads: the record is lost, as on a full USB buffer

    def opening(self):
        return sum(umi_gripper.degrees(sid, self.position[sid]) for sid in (1, 2)) / 2

    def run(self):
        os.set_blocking(self.master, False)
        heard, last = b"", time.monotonic()
        while not self.done.is_set():
            time.sleep(.002)
            now = time.monotonic()
            for sid in (1, 2):
                step = np.clip(self.goal[sid] - self.position[sid], -1, 1) * self.speed[sid] * (now - last)
                blocked = (self.object_deg is not None and self.opening() < self.object_deg - 2.
                           and step * umi_gripper.OPEN_SIGN[sid] < 0)
                if self.torque[sid] and not blocked:
                    self.position[sid] += step if abs(step) < abs(self.goal[sid] - self.position[sid]) else (
                        self.goal[sid] - self.position[sid])
            last = now
            squeeze = 0. if self.object_deg is None else max(0., self.object_deg - self.opening()) * 5.  # N
            loads = [int(2366 + squeeze * 60.0871), int(1862 + squeeze * -58.2063)]
            self.sequence += 1
            self.frame("S", struct.pack("<8I", self.sequence, 0, 0, 0, 0, loads[0] | loads[1] << 16, 0, 0))
            try:
                heard += os.read(self.master, 256)
            except BlockingIOError:
                pass
            while heard.startswith(b"SRV>") and len(heard) >= 5 and len(heard) >= 5 + heard[4]:
                packet, heard = heard[5:5 + heard[4]], heard[5 + heard[4]:]
                sid, instruction, params = packet[2], packet[4], packet[5:-1]
                assert packet[:2] == b"\xff\xff" and ~sum(packet[2:-1]) & 255 == packet[-1]
                data = b""
                if instruction == 2:
                    assert tuple(params) == (56, 2)
                    data = struct.pack("<H", int(round(self.position[sid])))
                elif params[0] == 40:
                    self.torque[sid] = params[1]
                else:
                    assert params[0] == 41 and len(params) == 8 and params[1] > 0
                    goal, self.speed[sid] = params[2] | params[3] << 8, params[6] | params[7] << 8
                    low, high = umi_gripper.LIMITS[sid]
                    assert low <= goal <= high and 0 < self.speed[sid] <= 400
                    self.goal[sid] = goal
                body = bytes([sid, len(data) + 2, 0]) + data
                reply = b"\xff\xff" + body + bytes([~sum(body) & 255])
                self.frame("F", struct.pack("<I", len(reply)) + reply + b"\0" * (-len(reply) % 4))


@pytest.fixture
def board(request):
    board = Board(getattr(request, "param", None))
    board.start()
    yield board
    board.done.set()
    board.join()


@pytest.mark.parametrize("board", [20.], indirect=True)  # a 6 cm bottle
def test_gripper_opens_closes_until_the_fingertips_press_and_holds_there(board):
    gripper = umi_gripper.UmiGripper(board.path, "0052004a4232500320313658")
    assert abs(gripper.opening() - 26.4) < .2 and board.torque == {1: 0, 2: 0}
    gripper.open()
    assert abs(gripper.opening() - 33.) < 1. and board.torque == {1: 1, 2: 1} and abs(gripper.force()) < .1
    held, opening, force = gripper.grasp()
    assert held and 18. < opening < 19.2 and umi_gripper.GRIP_N <= force < 9.
    gripper._wait(.3)
    assert abs(gripper.opening() - opening) < .2  # it stays there
    gripper.release()
    assert board.torque == {1: 0, 2: 0}
    gripper.close()


def test_gripper_with_nothing_between_the_pads_stops_at_its_floor(board):
    gripper = umi_gripper.UmiGripper(board.path, "0052004a4232500320313658")
    gripper.open()
    held, opening, force = gripper.grasp()
    assert not held and abs(opening - umi_gripper.FLOOR_DEG) < .6 and abs(force) < .1
    gripper.close()


# --- the reach to the grasp point, and the script

def test_reach_from_home_brings_the_pinch_point_onto_the_bottle_fingers_forward_and_20_degrees_down():
    kinematics, target = next_reach.kinematics(), np.array([.452, -.106, .640])  # the bottle the camera measured
    plan = Reach.plan(kinematics, "right", LIFT, next_reach.HOME, next_reach.HOME,
                      [target + next_grasp.APPROACH, target], tool_offset=next_grasp.PINCH, via=next_grasp.VIA)
    rows = np.repeat(next_reach.HOME[None], len(plan.increments), axis=0)
    rows[:, 7:] += plan.increments
    pinch = next_reach.tool_points(kinematics, "right", LIFT, rows, next_grasp.PINCH)
    np.testing.assert_allclose(pinch[-1], target, atol=2e-4)
    at_via = int(np.argmin(np.abs(rows[:, 7:] - next_grasp.VIA).max(axis=1)))
    np.testing.assert_allclose(pinch[at_via], [.25, -.12, .44 + LIFT], atol=2e-3)
    fingers = np.array([np.cos(np.deg2rad(20.)), 0., -np.sin(np.deg2rad(20.))])
    np.testing.assert_allclose(next_grasp.APPROACH, -.10 * fingers, atol=1e-3)
    # The last 10 cm go straight along the fingers.
    last = pinch[np.linalg.norm(pinch - target, axis=1) < .099]
    assert np.linalg.norm(np.cross(last - target, fingers), axis=1).max() < 1e-3
    assert np.all(np.diff((last - target) @ fingers) > -1e-6)
    for row in (rows[at_via], rows[-1]):
        kinematics.update(dict(zip(JOINTS, np.r_[LIFT, row])))
        hand = kinematics.pose("right").rotation
        np.testing.assert_allclose(hand[:, 2], fingers, atol=2e-3)  # the fingers point forward, 20 degrees down
        np.testing.assert_allclose(np.abs(hand[:, 1]), [0., 1., 0.], atol=2e-3)  # the jaws open sideways
    # On the way up from home the gripper stays 8 cm short of a table edge at x 0.355 m while lower
    # than 6 cm over that table, and from there on it stays 7 cm over it.
    tips = next_reach.tool_points(kinematics, "right", LIFT, rows, np.add(next_grasp.PINCH, [0., 0., .04]))
    low = tips[:, 2] < .545 + .06
    assert tips[low, 0].max() < .355 - .08 and tips[tips[:, 0] > .355 - .08, 2].min() > .545 + .07
    with pytest.raises(SystemExit, match="cannot make this reach"):
        next_grasp.check_reach([.90, -.20, .85], LIFT)


class FakeGripper:
    calls = []

    def open(self):
        self.calls.append("open")

    def opening(self):
        return 33.

    def grasp(self, force):
        self.calls.append(("grasp", force))
        return True, 18.9, 5.6

    def release(self):
        self.calls.append("release")

    def close(self):
        self.calls.append("close")


REST = ["--checkpoint", "c.pt", "--robot-mapping", "m.json", "--left-url", "ws://l", "--right-url", "ws://r",
        "--hardware", "--execute"]


def fake_run(monkeypatch, session, *words):
    import next_hardware_demo
    FakeGripper.calls = []
    monkeypatch.setattr(umi_gripper, "UmiGripper", FakeGripper)
    monkeypatch.setattr(next_hardware_demo, "main", session)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return next_grasp.main(["run", "--target", ".45", "-.1", ".64", "--output", "runs/x", *words, *REST])


def test_run_reaches_grasps_on_arrival_and_after_the_lift_opens_the_jaws_and_ends_the_session(monkeypatch, capsys):
    import next_hardware_demo
    seen = {}

    def session(argv, console):
        seen["argv"] = argv
        reach = lambda stage, done: console.publish(dict(reach=dict(stage=stage, done=done)))
        reach("reach", False)
        assert FakeGripper.calls == ["open"]
        for _ in range(2):  # arrived: the jaws close, once
            reach("reach", True)
        console.steps.threads[0].join()
        assert FakeGripper.calls == ["open", ("grasp", 5.)] and console.poll() == []
        reach("lift", False)
        reach("lift", True)  # set down again: the jaws open and the session is asked to end
        console.steps.threads[1].join()
        assert console.poll() == ["finish"]
        return 0

    assert fake_run(monkeypatch, session) == 0
    assert FakeGripper.calls == ["open", ("grasp", 5.), "open", "release", "close"]
    argv = seen["argv"]
    reach = argv.index("--reach")
    assert [float(word) for word in argv[reach + 1:reach + 4]] == [.45, -.1, .64]
    via = argv.index("--reach-via")
    assert tuple(float(word) for word in argv[via + 1:via + 8]) == next_grasp.VIA
    said = capsys.readouterr().out
    assert argv[-10:] == REST and "holds the object" in said and "Set down and released" in said
    # The session's own parser takes these words: the lift, and a little more speed than its own.
    parsed = next_hardware_demo.parser().parse_args(argv)
    assert parsed.reach_tool_offset == list(next_grasp.PINCH) and parsed.reach_approach == list(next_grasp.APPROACH)
    assert parsed.reach_lift == .10 and parsed.reach_speed == .07 and parsed.reference_speed == .36


def test_without_the_lift_the_jaws_stay_closed_until_the_session_has_ended(monkeypatch):
    def session(argv, console):
        assert argv[argv.index("--reach-lift") + 1] == "0.0" and argv[argv.index("--reach-speed") + 1] == "0.05"
        console.publish(dict(reach=dict(stage="reach", done=True)))
        console.steps.threads[0].join()
        assert FakeGripper.calls == ["open", ("grasp", 3.)]
        return 0

    assert fake_run(monkeypatch, session, "--pick-up", "0", "--grip-force", "3", "--reach-speed", "0.05") == 0
    assert FakeGripper.calls == ["open", ("grasp", 3.), "open", "release", "close"]


def test_soft_gives_the_session_softer_springs_and_a_narrower_deadband_and_firm_leaves_its_springs(monkeypatch):
    import next_hardware_demo
    seen = []
    session = lambda argv, console: seen.append(next_hardware_demo.parser().parse_args(argv)) or 0
    assert fake_run(monkeypatch, session, "--no-gripper") == 0 and fake_run(monkeypatch, session, "--no-gripper", "--soft") == 0
    firm, soft = seen
    assert firm.joint_stiffness is None and firm.joint_deadband == list(next_grasp.DEADBAND) and firm.rezero_after_arming
    assert soft.joint_stiffness == [12., 12., 10., 10., 3., 3., 3.] and soft.joint_deadband == [3.5, 3.5, 2.2, 2.5, .3, .5, .3]
    # Softer than the session's own on joints 1 to 4, and the deadband above the untouched estimate of 075052.
    from hexfellow_deploy.next.hardware_joint import STIFFNESS_NM_RAD
    assert all(a < b for a, b in zip(soft.joint_stiffness[:4], STIFFNESS_NM_RAD[:4]))
    assert all(band > seen_nm + .5 for band, seen_nm in zip(soft.joint_deadband[:4], (2.7, 2.5, 1.6, 1.9)))


def test_for_the_panel_the_run_arms_itself_when_ready_and_reports_the_reach_and_the_gripper(monkeypatch):
    def session(argv, console):
        console.publish(dict(phase="warming", ready=False))
        assert console.poll() == []
        for _ in range(2):
            console.publish(dict(phase="ready", ready=True))
        assert console.poll() == ["resume"]
        console.publish(dict(phase="following", ready=True, reach=dict(stage="reach", done=True, progress=1.,
                                                                       tool_error_m=.002, bias_nm=None)))
        console.steps.threads[0].join()
        line = json.loads(console.line(dict(state="follow", elapsed_s=30.)))
        assert line["event"] == "status" and line["state"] == "follow" and line["phase"] == "following"
        assert line["reach"] == dict(stage="reach", progress=1., done=True, tool_error_m=.002)
        assert line["gripper"].startswith("Gripper holds the object: 18.9 deg")
        return 0

    assert fake_run(monkeypatch, session, "--panel") == 0


# --- the lift after the grasp

def test_after_the_arrival_the_hand_goes_10_cm_straight_up_and_back_down_and_a_push_then_changes_nothing():
    from test_next_reach import PUSH, run_reach
    engine, corners, rows = run_reach(lift_m=.10, lift_after_s=1., ticks=6000)
    stages = [row["reach"] and row["reach"]["stage"] for row in rows]
    arrived = next(i for i, row in enumerate(rows) if row["reach"] and row["reach"]["done"])
    lift = stages.index("lift")
    assert 95 <= lift - arrived <= 105 and rows[-1]["reach"]["done"]  # one second for the gripper
    grasped = rows[lift]["tool"]
    np.testing.assert_allclose(grasped, corners[-1], atol=1.5e-3)
    path = np.array([row["tool"] for row in rows[lift:]]) - grasped
    assert abs(path[:, 2].max() - .10) < 2e-3 and np.abs(path[:, :2]).max() < 3e-3
    np.testing.assert_allclose(path[-1], 0., atol=1.5e-3)  # set down where it was
    assert not any(row["reach"]["done"] for row in rows[lift:lift + 200])
    # The weight in the hand is not a push: with the feedback off the path is the same.
    pushed = run_reach(lift_m=.10, lift_after_s=1., ticks=6000, push_ticks=(lift + 50, lift + 250), push=.4 * PUSH)[2]
    np.testing.assert_allclose(pushed[lift + 240]["tool"], rows[lift + 240]["tool"], atol=1e-6)
    # Without lift_m the session is as before.
    assert {row["reach"]["stage"] for row in run_reach()[2] if row["reach"]} == {"reach"}


# --- the panel's Grasp page

class FakeChild:
    made = []

    def __init__(self, command, on_event, on_exit=lambda child: None, present=None):
        self.command, self.on_event, self.on_exit, self.present = command, on_event, on_exit, present
        self.alive, self.sent, self.log = True, [], ["The arm cannot do it", "last words"]
        FakeChild.made.append(self)

    def send(self, text):
        self.sent.append(text)

    def hang_up(self):
        self.sent.append("hang up")

    def exit(self):
        self.on_exit(self)
        self.alive = False


@pytest.fixture
def panel(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import next_panel
    FakeChild.made = []
    monkeypatch.setattr(next_panel, "Child", FakeChild)
    monkeypatch.setattr(next_panel, "ROOT", tmp_path)
    for name in ("FACTORY", "VISION_PYTHON", "WEIGHTS"):  # machine-local files: any file will do here
        (tmp_path / name).write_text("")
        monkeypatch.setattr(next_grasp, name, tmp_path / name)
    mapping = ROOT / "robot_resources/config/hardware/hexfellow_gp80_highspeed_both_j6.json"
    args = SimpleNamespace(recordings=tmp_path, mapping=mapping, left_url=None, right_url=None, theta_url=None,
                           settings=dict(checkpoint="checkpoints/m/best.pt"), panel_config=tmp_path / "panel.json")
    made = next_panel.Panel(args, [dict(index=0, data_path="/nowhere/next_data.npz")], None, None)
    monkeypatch.setattr(made.compliance, "checkpoints", lambda: ["checkpoints/m/best.pt"])
    made.grasp.checkpoints = made.compliance.checkpoints
    return made


SEEN = dict(event="camera", problem=None, target=[.452, -.136, .640], boxes=[[.6, 759., 541., 826., 644.]],
            detecting=True, confidence=.6, label="bottle")


def test_the_open_grasp_page_runs_one_camera_process_and_shows_what_it_sees(panel):
    panel.submit(dict(action="grasp-watch"))
    panel.submit(dict(action="grasp-watch"))
    (camera,) = FakeChild.made
    assert camera.command[:2] == [str(next_grasp.VISION_PYTHON), str(panel.grasp.frame.parents[2] / "scripts/next_grasp_camera.py")]
    pose = np.array(json.loads(camera.command[camera.command.index("--pose") + 1]))
    np.testing.assert_allclose(pose[:3, 3], [.115, .045, 1.32], atol=.005)  # the head camera at lift 0.3
    assert json.loads(camera.command[camera.command.index("--offset") + 1]) == list(next_grasp.CAMERA_OFFSET)
    assert camera.present() and panel.activity() is None  # it holds no arm: the other pages stay free
    assert panel.status()["grasp"]["camera"] is None
    camera.on_event(SEEN)
    shown = panel.status()["grasp"]["camera"]
    assert shown["target"] == SEEN["target"] and shown["age_s"] < 1.
    panel.grasp.watched -= 10.  # the page was closed: no more heartbeats, and the next visit starts it again
    assert not camera.present()
    camera.alive = False
    panel.submit(dict(action="grasp-watch"))
    assert len(FakeChild.made) == 2


def test_execute_reaches_for_the_cameras_point_and_the_camera_only_shows_the_picture_meanwhile(panel):
    start = dict(action="grasp", confirmed=True)
    with pytest.raises(ValueError, match="confirm the connection"):
        panel.submit(start)
    panel.connection.urls = dict(left="ws://left", right="ws://right")
    with pytest.raises(ValueError, match="no grasp point"):
        panel.submit(start)
    panel.submit(dict(action="grasp-watch"))
    camera = FakeChild.made[0]
    camera.on_event(dict(SEEN, target=[.90, -.20, .85]))
    with pytest.raises(ValueError, match="cannot make this reach"):
        panel.submit(start)
    camera.on_event(SEEN)
    with pytest.raises(ValueError, match="confirmation"):
        panel.submit(dict(action="grasp"))
    panel.submit(start)
    run = FakeChild.made[1]
    words = run.command
    assert words[1].endswith("scripts/next_grasp.py") and words[2:4] == ["run", "--panel"]
    assert [float(word) for word in words[words.index("--target") + 1:][:3]] == SEEN["target"]
    assert words[words.index("--left-url") + 1] == "ws://left" and "--execute" in words
    assert all(f"--confirm-{name}" in words for name in panel.grasp.CONFIRMATIONS)
    assert camera.sent == ["pause"] and panel.activity() == "grasp" and "--soft" not in words
    assert words[words.index("--max-excursion") + 1] == "0.35"  # the session's own, unless the page says
    with pytest.raises(ValueError, match="Grasp is running"):
        panel.submit(dict(action="compliance", confirmed=True))
    run.on_event(dict(event="status", state="follow", ready=True, reach=dict(stage="lift", progress=.5, done=False)))
    assert panel.status()["grasp"]["status"]["reach"]["stage"] == "lift"
    panel.submit(dict(action="stop"))
    assert run.sent == ["finish"]
    run.exit()  # it never made its folder: the script's own last words are the error
    state = panel.status()["grasp"]
    assert state["phase"] == "error" and state["error"] == "The arm cannot do it last words"
    assert camera.sent == ["pause", "detect"] and panel.activity() is None
    with pytest.raises(ValueError, match="No grasp is running"):
        panel.submit(dict(action="grasp-finish"))
    camera.on_event(SEEN)
    for travel in (.7, .01, "0.5", float("nan")):
        with pytest.raises(ValueError, match="between 0.02 and 0.6 rad"):
            panel.submit(dict(start, travel=travel))
    panel.submit(dict(start, soft=True, travel=.5))  # the page's Soft choice and its largest travel
    words = FakeChild.made[2].command
    assert words[2:5] == ["run", "--panel", "--soft"] and panel.status()["grasp"]["soft"]
    assert words[words.index("--max-excursion") + 1] == "0.5" and panel.status()["grasp"]["travel"] == .5
