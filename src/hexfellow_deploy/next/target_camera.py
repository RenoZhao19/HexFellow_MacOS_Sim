"""Where the object to grasp stands, from the head ZED 2i on USB.

On macOS the ZED is a plain USB camera that sends both raw eyes side by side.
The factory file of this camera (``SN<serial>.conf`` from Stereolabs) rectifies
them; block matching gives depth; the camera's pose on the lift carriage turns
a pixel into a point in the robot base frame.

The object is picked in the image by a detector's box (YOLO, ``detect``) or by a
click. The depth inside the box that agrees with its median is the object's
surface facing the camera; the grasp point is the object's axis, one radius
further along the line of sight.

The depth and the way a box becomes a point follow the grasp application on the
main branch (``apps/grasp_object/hexfellow_demo/uvc_camera.py``): the factory
file's rational lens model, left-right agreement and local texture for a valid
depth, and the coherent surface in the interior of the box.
"""
import json
from configparser import ConfigParser
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
# The head ZED's pose on the lift carriage (rectified left optical frame), fitted on
# 2026-09-30 for serial 32701991. Provisional: held-out error 15 px, 1 to 2 cm at 0.7 m.
HEAD_CALIBRATION = ROOT / "calibration/config/camera/camera_parameters_20261008.json"
LIFT_FRAME = "maver_x4_asm_URDF_link_1"
EYE_SIZE = (1280, 720)
NEAR_M, FAR_M = .35, 2.0
SURFACE_BAND_M = .025  # depth that agrees this closely with the box's median is one surface


def open_camera(size=EYE_SIZE, tries=4):
    """The ZED, opened: the USB camera that gives both eyes side by side, twice the width."""
    for index in range(tries):
        camera = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 2 * size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        ok, frame = camera.read()
        if ok and frame.shape[:2] == (size[1], 2 * size[0]):
            return camera
        camera.release()
    raise RuntimeError(f"No camera gives {2 * size[0]}x{size[1]}: is the ZED on USB 3, and may this "
                       "terminal use the camera (System Settings > Privacy & Security > Camera)?")


def capture(size=EYE_SIZE):
    """One packed left|right frame from the ZED."""
    camera = open_camera(size)
    for _ in range(20):  # the exposure settles over the first frames
        frame = camera.read()[1]
    camera.release()
    return frame


class Stereo:
    """Rectification and depth for one ZED at 1280x720 per eye, from its factory file."""

    def __init__(self, factory_file, size=EYE_SIZE):
        config = ConfigParser(interpolation=None)
        config.read_string(Path(factory_file).read_text(encoding="utf-8-sig"))
        eyes = []
        for eye in ("LEFT", "RIGHT"):
            values = config[f"{eye}_CAM_HD"]
            fx, fy, cx, cy = (float(values[key]) for key in ("fx", "fy", "cx", "cy"))
            # The lens model: this camera's file has it apart, with OpenCV's rational terms k4 to k6.
            lens = config[f"{eye}_DISTO"] if config.has_section(f"{eye}_DISTO") else values
            eyes += [np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]),
                     np.array([float(lens[key]) for key in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")
                               if key in lens])]
        stereo = config["STEREO"]
        # Raw right from raw left: p_right = R p_left + t. The file is in millimetres.
        rotation = cv2.Rodrigues(np.array([float(stereo[key + "_HD"]) for key in ("RX", "CV", "RZ")]))[0]
        offset = np.array([-float(stereo["Baseline"]), float(stereo["TY"]), float(stereo["TZ"])]) / 1000
        R1, R2, P1, P2 = cv2.stereoRectify(*eyes, size, rotation, offset, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)[:4]
        self.size = size
        self.focal, self.centre = P1[0, 0], P1[:2, 2]
        self.focal_baseline = -P2[0, 3]  # pixels x metres
        self.maps = [cv2.initUndistortRectifyMap(K, D, R, P, size, cv2.CV_16SC2)
                     for K, D, R, P in ((eyes[0], eyes[1], R1, P1), (eyes[2], eyes[3], R2, P2))]
        self.least = int(self.focal_baseline / FAR_M)
        count = 16 * int(np.ceil((self.focal_baseline / NEAR_M - self.least) / 16))
        settings = dict(numDisparities=count, blockSize=5, P1=8 * 25, P2=32 * 25, uniquenessRatio=12,
                        speckleWindowSize=70, speckleRange=2, disp12MaxDiff=1)
        # Matched both ways: left to right, and right to left over the mirrored range.
        self.matchers = (cv2.StereoSGBM_create(minDisparity=self.least, **settings),
                         cv2.StereoSGBM_create(minDisparity=1 - self.least - count, **settings))

    def points(self, packed):
        """(rectified left image, its pixels' points in the left optical frame, NaN where there is no depth).

        A depth counts where both matches agree within a pixel and both patches have texture:
        block matching otherwise smears depth across plain surfaces such as a bottle's wall."""
        width, height = self.size
        left, right = (cv2.remap(packed[:, part], *maps, cv2.INTER_LINEAR)
                       for part, maps in zip((slice(0, width), slice(width, 2 * width)), self.maps))
        grey = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (left, right)]
        disparity = self.matchers[0].compute(grey[0], grey[1]).astype(np.float32) / 16
        back = self.matchers[1].compute(grey[1], grey[0]).astype(np.float32) / 16
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        partner = np.clip(np.rint(u - disparity).astype(int), 0, width - 1)
        kernel = np.ones((5, 5), np.uint8)
        texture = [cv2.dilate(image, kernel) - cv2.erode(image, kernel) >= 8 for image in grey]
        valid = ((disparity > self.least) & (np.abs(disparity + back[v, partner]) <= 1.)
                 & texture[0] & texture[1][v, partner])
        depth = np.full(disparity.shape, np.nan, np.float32)
        np.divide(self.focal_baseline, disparity, out=depth, where=valid)
        return left, np.dstack([(u - self.centre[0]) * depth / self.focal,
                                (v - self.centre[1]) * depth / self.focal, depth])


def base_from_optical(kinematics, lift, calibration=HEAD_CALIBRATION):
    """The rectified left optical frame in the robot base at this lift height, 4x4."""
    from hexfellow_deploy.next.reach import JOINTS
    kinematics.update(dict(zip(JOINTS, np.r_[lift, np.zeros(14)])))
    carriage = kinematics.data.oMf[kinematics.model.getFrameId(LIFT_FRAME)].homogeneous
    return carriage @ np.array(json.loads(Path(calibration).read_text())["cameras"]["head"]["T_parent_from_optical"])


def base_points(packed, stereo, pose):
    """(rectified left image, its pixels' points in the base frame) of one packed frame.

    ``pose`` is ``base_from_optical``."""
    image, optical = stereo.points(packed)
    return image, optical @ pose[:3, :3].T + pose[:3, 3]


def detect(image, label, weights, python):
    """YOLO's boxes of ``label`` in ``image``, best first: (boxes [confidence, u0, v0, u1, v1], labels seen).

    ``python`` is the interpreter of the environment that holds ultralytics; the robot's own
    does not, so that its Torch stays as the torque estimator needs it."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png") as file:
        cv2.imwrite(file.name, image)
        output = subprocess.run([str(python), str(ROOT / "scripts/next_grasp_yolo.py"), str(weights), file.name, label],
                                capture_output=True, text=True)
    if output.returncode:
        raise RuntimeError("The detector failed: " + output.stderr.strip()[-500:])
    answer = json.loads(output.stdout.strip().splitlines()[-1])
    return answer["boxes"], answer["seen"]


def table(cloud, near, below):
    """(height, near edge x) of the table under the base-frame point ``near``, metres.

    The height is the most common one within 25 cm of it and under ``below``; the edge
    is where points at that height begin, in the 20 cm wide strip towards the robot."""
    points = cloud[~np.isnan(cloud[..., 2])]
    round_it = points[(np.abs(points[:, 0] - near[0]) < .25) & (np.abs(points[:, 1] - near[1]) < .25)
                      & (points[:, 2] < below) & (points[:, 2] > below - .45)]
    if len(round_it) < 500:
        raise ValueError("Too little depth on the table round the object")
    counts, edges = np.histogram(round_it[:, 2], bins=np.arange(below - .45, below, .01))
    height = float(np.median(round_it[np.abs(round_it[:, 2] - edges[np.argmax(counts)] - .005) < .015, 2]))
    top = points[(np.abs(points[:, 2] - height) < .02) & (np.abs(points[:, 1] - near[1]) < .10)
                 & (points[:, 0] < near[0])]
    return height, float(np.percentile(top[:, 0], 2)) if len(top) > 100 else float(near[0])


def locate(cloud, camera, box):
    """The object in ``box`` (u0, v0, u1, v1) of the left image, from its base-frame points ``cloud``.

    ``camera`` is the camera's base position. Returns dict(target, top, table, edge, radius):
    the point to close the jaws on (the object's axis, half way up), the heights of its top
    and of the table, the table's near edge, and half the object's width. What stands more
    than 2 cm above the table inside the box is the object's side facing the camera; its
    width across the line of sight gives the radius, and the axis is one radius behind the
    middle of that side."""
    u0, v0, u1, v1 = (max(round(edge), 0) for edge in box)
    inside = cloud[v0:v1 + 1, u0:u1 + 1].reshape(-1, 3)
    inside = inside[~np.isnan(inside[:, 2])]
    if len(inside) < 100:
        raise ValueError("Too little depth on the object: it needs visible texture in both eyes")
    # Its upper part is the nearest tenth of the box, for a camera that looks down on it.
    distance = np.linalg.norm(inside - camera, axis=1)
    upper = np.median(inside[distance <= np.percentile(distance, 10)], axis=0)
    height, edge = table(cloud, upper, upper[2] - .03)
    standing = inside[(inside[:, 2] > height + .02) & (np.linalg.norm(inside[:, :2] - upper[:2], axis=1) < .12)]
    if len(standing) < 100:
        raise ValueError("Too little depth on the object above the table")
    top = float(np.percentile(standing[:, 2], 95))
    side = standing[standing[:, 2] < top - .03]  # without its top face, which lies on the axis already
    side = side if len(side) >= 50 else standing
    middle = np.median(side, axis=0)
    sight = (middle[:2] - camera[:2]) / np.linalg.norm(middle[:2] - camera[:2])
    across = (side[:, :2] - middle[:2]) @ [-sight[1], sight[0]]
    radius = float(np.clip(np.diff(np.percentile(across, [3, 97]))[0] / 2, .015, .05))
    return dict(target=np.r_[middle[:2] + radius * sight, (top + height) / 2], top=top, table=height, edge=edge,
                radius=radius)


def annotate(image, target, stereo, pose, boxes=(), text=""):
    """The left image with the detector's boxes and, when found, the grasp point as a red cross."""
    picture = image.copy()
    for confidence, *edges in boxes:
        u0, v0, u1, v1 = (int(edge) for edge in edges)
        cv2.rectangle(picture, (u0, v0), (u1, v1), (0, 200, 255), 2)
        cv2.putText(picture, "%.0f%%" % (100 * confidence), (u0, v0 - 6), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 200, 255), 2)
    if target is not None:
        optical = pose[:3, :3].T @ (target - pose[:3, 3])
        u, v = stereo.focal * optical[:2] / optical[2] + stereo.centre
        cv2.drawMarker(picture, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
    cv2.putText(picture, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1., (0, 0, 255), 2)
    return picture
