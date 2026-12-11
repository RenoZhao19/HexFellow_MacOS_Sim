"""Mac USB ZED stereo capture with measured OpenCV calibration and metric depth."""

from configparser import ConfigParser, Error as ConfigError
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import platform
import plistlib
import select
import struct
import subprocess
from tempfile import TemporaryDirectory
import time

from .perception import DeployYoloCamera, _check_transform, _encode_preview, _image_detection


def factory_stereo_parameters(factory_path, eye_size=(1280, 720)):
    """Read raw optical parameters from this ZED's factory CONF for a native mode."""
    import cv2
    import numpy as np

    modes = {(1280, 720): "HD", (672, 376): "VGA"}
    if tuple(eye_size) not in modes:
        raise ValueError("Factory preview requires native HD or VGA per eye")
    mode = modes[tuple(eye_size)]
    config = ConfigParser(interpolation=None)
    try:
        with Path(factory_path).open(encoding="utf-8-sig") as stream:
            config.read_file(stream)
        parameters = dict(eye_size_wh=list(eye_size))
        for eye in ("left", "right"):
            intrinsics = config[f"{eye.upper()}_CAM_{mode}"]
            distortion = config[f"{eye.upper()}_DISTO"] if config.has_section(f"{eye.upper()}_DISTO") else intrinsics
            keys = ["k1", "k2", "p1", "p2", "k3"]
            if any(key in distortion for key in ("k4", "k5", "k6")):
                keys.extend(("k4", "k5", "k6"))
            fx, fy, cx, cy = (float(intrinsics[k]) for k in ("fx", "fy", "cx", "cy"))
            parameters[f"K_{eye}"] = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
            parameters[f"D_{eye}"] = [float(distortion[k]) for k in keys]
        stereo = config["STEREO"]
        angles = np.array([float(stereo[f"{axis}_{mode}"]) for axis in ("RX", "CV", "RZ")])
        if not np.isfinite(angles).all():
            raise ValueError("Invalid factory stereo rotation")
        parameters["R_right_from_left"] = cv2.Rodrigues(angles)[0].tolist()
        # The factory stores the baseline and the two offsets in millimetres.
        parameters["t_right_from_left_m"] = [-float(stereo["Baseline"]) / 1000,
                                              float(stereo["TY"]) / 1000,
                                              float(stereo["TZ"]) / 1000]
        return parameters
    except (ConfigError, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid {mode} calibration in {factory_path}: {exc}") from exc


class StereoGeometry:
    """Rectify synchronized views and estimate optical Z within a matcher search interval."""
    def __init__(self, parameters, depth_range):
        import cv2
        import numpy as np

        def array(key, shape=None):
            a = np.asarray(parameters[key])
            if a.dtype.kind not in "uif" or not np.isfinite(a).all() or (shape and a.shape != shape):
                raise ValueError(f"Invalid stereo calibration field {key}")
            return a.astype(float)

        size = parameters["eye_size_wh"]
        if (not isinstance(size, list) or len(size) != 2 or
                any(type(n) is not int or not 32 <= n <= 4096 for n in size)):
            raise ValueError("eye_size_wh must be the calibrated native resolution of one eye")
        self.size = tuple(size)
        K1, K2 = array("K_left", (3, 3)), array("K_right", (3, 3))
        D1, D2 = array("D_left"), array("D_right")
        for k, d in ((K1, D1), (K2, D2)):
            if (k[0, 0] <= 0 or k[1, 1] <= 0 or k[0, 1] != 0 or k[1, 0] != 0 or
                    not np.array_equal(k[2], [0, 0, 1]) or d.shape not in ((4,), (5,), (8,))):
                raise ValueError("Expected OpenCV pinhole intrinsics and 4, 5 or 8 distortion coefficients")
        R = array("R_right_from_left", (3, 3))
        T = array("t_right_from_left_m", (3,))
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(R), 1., atol=1e-4):
            raise ValueError("Stereo rotation is not a proper rigid rotation")
        # ZED 2i has a nominal 120 mm horizontal baseline. Catch mm/m and eye-order mistakes.
        if not .10 <= np.linalg.norm(T) <= .14 or T[0] >= 0 or abs(T[0]) <= max(abs(T[1:])):
            raise ValueError("Expected the ZED 2i's left-to-right translation in metres, with negative X")
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, self.size, R, T,
                                                     flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.focal_baseline = -float(P2[0, 3])
        if not (math.isfinite(self.focal_baseline) and self.focal_baseline > 0):
            raise ValueError("Stereo geometry does not support horizontal positive disparity")
        self.left_maps = cv2.initUndistortRectifyMap(K1, D1, R1, P1, self.size, cv2.CV_16SC2)
        self.right_maps = cv2.initUndistortRectifyMap(K2, D2, R2, P2, self.size, cv2.CV_16SC2)
        self.raw_from_rectified = np.eye(4)
        self.raw_from_rectified[:3, :3] = R1.T
        self.intrinsics = P1[:, :3].tolist()
        limits = np.asarray(depth_range)
        if (limits.shape != (2,) or limits.dtype.kind not in "uif" or not np.isfinite(limits).all()
                or not 0 < limits[0] < limits[1]):
            raise ValueError("Expected a positive increasing stereo depth interval in metres")
        self.z_near, self.z_far = limits
        low = max(0, math.floor(self.focal_baseline / self.z_far) - 1)
        count = 16 * math.ceil((self.focal_baseline / self.z_near - low + 2) / 16)
        if count < 16 or low + count + 5 >= size[0]:
            raise ValueError("Depth interval exceeds available stereo image overlap")
        settings = dict(numDisparities=count, blockSize=5, P1=8*25, P2=32*25,
                        uniquenessRatio=12, speckleWindowSize=70, speckleRange=2, disp12MaxDiff=1)
        self.left_match = cv2.StereoSGBM_create(minDisparity=low, **settings)
        self.right_min = -low-count+1
        self.right_match = cv2.StereoSGBM_create(minDisparity=self.right_min, **settings)

    def rectified_left(self, packed):
        import cv2
        import numpy as np
        w, h = self.size
        if packed.shape != (h, 2*w, 4) or packed.dtype != np.uint8:
            raise ValueError("USB frame differs from calibrated side-by-side BGRA geometry")
        return cv2.remap(packed[:, :w], *self.left_maps, cv2.INTER_LINEAR)

    def register(self, packed):
        import cv2
        import numpy as np
        w, h = self.size
        left = self.rectified_left(packed)
        right = cv2.remap(packed[:, w:], *self.right_maps, cv2.INTER_LINEAR)
        gray_left = cv2.cvtColor(left, cv2.COLOR_BGRA2GRAY)
        gray_right = cv2.cvtColor(right, cv2.COLOR_BGRA2GRAY)
        disparity = self.left_match.compute(gray_left, gray_right).astype(np.float32)/16.
        reverse = self.right_match.compute(gray_right, gray_left).astype(np.float32)/16.
        x = np.rint(np.arange(w)[None, :] - disparity).astype(int)
        y = np.arange(h)[:, None]
        matched = np.clip(x, 0, w-1)
        r = reverse[y, matched]
        # Smooth matching can interpolate across textureless bottle walls. Use
        # left-right agreement and observable local texture in each matched patch.
        kernel = np.ones((5, 5), np.uint8)
        contrast_left = cv2.dilate(gray_left, kernel) - cv2.erode(gray_left, kernel)
        contrast_right = cv2.dilate(gray_right, kernel) - cv2.erode(gray_right, kernel)
        valid = ((x >= 0) & (x < w) & (disparity >= self.focal_baseline / self.z_far) &
                 (disparity <= self.focal_baseline / self.z_near) & (r >= self.right_min) &
                 (np.abs(disparity+r) <= 1.) & (contrast_left >= 8) & (contrast_right[y, matched] >= 8))
        depth = np.zeros((h, w), np.float32)
        np.divide(self.focal_baseline, disparity, out=depth, where=valid)
        return cv2.cvtColor(left, cv2.COLOR_BGRA2RGB), depth


class CalibratedStereo(StereoGeometry):
    """Stereo geometry with a measured mount transform and the corresponding lift height."""
    def __init__(self, parameters):
        import numpy as np
        self.device_uid, self.device_name = parameters["device_uid"], parameters["device_name"]
        if (not isinstance(self.device_uid, str) or not self.device_uid.strip() or
                not isinstance(self.device_name, str) or "zed" not in self.device_name.lower()):
            raise ValueError("Identify the physical external ZED by AVFoundation unique ID and name")
        self.lift_m = parameters["lift_m"]
        if type(self.lift_m) not in (int, float) or not math.isfinite(self.lift_m):
            raise ValueError("lift_m must be the measured calibration height")
        base = parameters["T_base_from_left_raw"]
        _check_transform(base)
        super().__init__(parameters, parameters["usable_depth_range_m"])
        self.base_from_rectified = (np.asarray(base) @ self.raw_from_rectified).tolist()


@dataclass(frozen=True)
class CameraDistance:
    depth_m: float
    range_m: float
    pixel_uv: tuple[int, int]
    rectified_xyz_m: tuple[float, float, float]


def _surface_distance(depth, intrinsics, box):
    """Summarize a coherent, textured surface in the interior of a detected object."""
    import numpy as np
    h, w = depth.shape
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and x2-x1 >= 15 and y2-y1 >= 15):
        return None
    # Leave room for background around the silhouette and texture on the lower label.
    x0 = round(x1 + .30*(x2-x1))
    y0 = round(y1 + .25*(y2-y1))
    patch = depth[y0:round(y1 + .80*(y2-y1)), x0:round(x2 - .30*(x2-x1))]
    ys, xs = np.nonzero(np.isfinite(patch) & (patch > 0))
    if xs.size < max(17, .12*patch.size):
        return None
    z = patch[ys, xs]
    agree = np.abs(z - np.median(z)) <= .025
    if np.count_nonzero(agree) < max(17, 2*len(z)/3):
        return None
    z = z[agree].astype(float)
    k = intrinsics
    u, v = xs[agree] + x0, ys[agree] + y0
    x = (u - k[0][2]) * z / k[0][0]
    y = (v - k[1][2]) * z / k[1][1]
    # Pick a real matched pixel on the coherent surface near the center of the box.
    index = np.argmin((u - (x1+x2)/2)**2 + (v - (y1+.55*(y2-y1)))**2)
    return CameraDistance(float(np.median(z)), float(np.median(np.sqrt(x*x+y*y+z*z))),
                          (int(u[index]), int(v[index])),
                          (float(x[index]), float(y[index]), float(z[index])))


@contextmanager
def capture_helper():
    if platform.system() != "Darwin":
        raise RuntimeError("The USB capture helper requires macOS 14+ and Xcode Command Line Tools")
    with TemporaryDirectory(prefix="hexfellow-uvc-") as tmp:
        exe = Path(tmp) / "uvc_capture"
        info = Path(tmp) / "Info.plist"
        info.write_bytes(plistlib.dumps(dict(CFBundleIdentifier="org.eecs106a.hexfellow.zed-capture",
                CFBundleName="HexFellow ZED capture", NSCameraUsageDescription=
                "Show the selected ZED stereo camera for HexFellow object detection.")))
        subprocess.run(["xcrun", "swiftc", "-target", platform.machine() + "-apple-macos14.0",
                        str(Path(__file__).with_name("uvc_capture.swift")),
                        "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist",
                        "-Xlinker", str(info), "-o", str(exe)], check=True)
        yield str(exe)


def list_devices():
    with capture_helper() as exe:
        subprocess.run([exe, "devices"], check=True)
    return 0


def _read_bytes(pipe, size, deadline):
    data = bytearray()
    while len(data) < size:
        remain = deadline - time.monotonic()
        if remain <= 0 or not select.select([pipe], [], [], remain)[0]:
            raise RuntimeError("Timed out receiving AVFoundation capture")
        piece = os.read(pipe.fileno(), min(size-len(data), 1024*1024))
        if not piece:
            raise RuntimeError("AVFoundation capture stopped. Check camera ID, format and macOS permissions")
        data.extend(piece)
    return data


def _next_frame(capture, eye_size):
    import numpy as np
    started = time.monotonic()
    capture.stdin.write(b"frame\n")
    capture.stdin.flush()
    deadline = started + 1.
    size, = struct.unpack("!I", _read_bytes(capture.stdout, 4, deadline))
    if size == 0:
        return started, None
    w, h = eye_size
    if size != 2*w*h*4:
        raise ValueError("AVFoundation transferred an unexpected stereo frame size")
    frame = np.frombuffer(_read_bytes(capture.stdout, size, deadline), np.uint8).reshape(h, w*2, 4)
    return started, frame


class _StereoUsbCamera(DeployYoloCamera):
    def __init__(self, capture, calibration, weights, confidence):
        super().__init__(None, weights, confidence)
        self.capture, self.stereo = capture, calibration

    def _left_frame(self):
        import cv2
        started, frame = _next_frame(self.capture, self.stereo.size)
        if frame is None:
            return None
        left = cv2.cvtColor(self.stereo.rectified_left(frame), cv2.COLOR_BGRA2BGR)
        return started, left


class MacUsbCamera(_StereoUsbCamera):
    def observe(self, label, reference=None, max_distance_m=.035):
        started, frame = _next_frame(self.capture, self.stereo.size)
        if frame is None:
            return None
        rgb, depth = self.stereo.register(frame)
        # AVFoundation accepts only a post-request sample using its session clock.
        return self._observe_rgbd(rgb, depth, self.stereo.intrinsics, self.stereo.base_from_rectified,
                                  started, label, reference, max_distance_m)


class FactoryRangeCamera(_StereoUsbCamera):
    """Camera-frame measurements for display without a robot mount calibration."""
    def observe(self, label, reference=None, max_distance_m=.035):
        raise RuntimeError("A measured camera-to-base transform and lift are required for pickup")

    def preview(self, label, reference=None, max_distance_m=.035):
        self.preview_detection = self.preview_capture_s = None
        started, packed = _next_frame(self.capture, self.stereo.size)
        if packed is None:
            return None, b""
        rgb, depth = self.stereo.register(packed)
        bgr = rgb[:, :, ::-1].copy()
        boxes = [(box, score, _surface_distance(depth, self.stereo.intrinsics, box))
                 for box, score, _ in self._visual_boxes(bgr, label)]
        choice = max(boxes, key=lambda box: box[1], default=None)
        self.preview_detection = _image_detection(label, choice, len(boxes))
        if choice is not None and choice[2] is not None:
            import cv2
            surface = choice[2]
            raw = self.stereo.raw_from_rectified[:3, :3] @ surface.rectified_xyz_m
            self.preview_detection.update(depth_m=surface.depth_m, range_m=surface.range_m,
                                          raw_left_xyz_m=raw.tolist(), pixel_rectified_uv=list(surface.pixel_uv),
                                          eye_size_wh=list(self.stereo.size),
                                          capture_monotonic_s=started)
            cv2.drawMarker(bgr, surface.pixel_uv, (0, 180, 255), cv2.MARKER_CROSS, 13, 2)
        self.preview_capture_s = started
        return None, _encode_preview(bgr, label, boxes, choice)


class UsbImageCamera(DeployYoloCamera):
    def __init__(self, capture, eye_size, weights, confidence):
        super().__init__(None, weights, confidence)
        self.capture, self.eye_size = capture, eye_size

    def observe(self, label, reference=None, max_distance_m=.035):
        raise RuntimeError("2D USB preview only. A calibrated metric camera is required for pickup")

    def _left_frame(self):
        import cv2
        started, frame = _next_frame(self.capture, self.eye_size)
        if frame is None:
            return None
        return started, cv2.cvtColor(frame[:, :self.eye_size[0]], cv2.COLOR_BGRA2BGR)

    def preview(self, label, reference=None, max_distance_m=.035):
        self.preview_detection = self.preview_capture_s = None
        source = self._left_frame()
        if source is None:
            return None, b""
        started, left = source
        boxes = self._visual_boxes(left, label)
        choice = max(boxes, key=lambda box: box[1], default=None)
        self.preview_detection = _image_detection(label, choice, len(boxes))
        self.preview_capture_s = started
        return None, _encode_preview(left, label, boxes, choice, visual_only=True)


@contextmanager
def _open_capture(exe, uid, name, size):
    w, h = size
    with subprocess.Popen([exe, uid, name,
            str(2*w), str(h)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as process:
        try:
            if _read_bytes(process.stdout, 6, time.monotonic()+60.) != b"READY\n":
                raise RuntimeError("Unexpected AVFoundation startup response")
            yield process
        finally:
            process.stdin.close()
            try:
                process.wait(3.)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@contextmanager
def mac_usb_camera(stereo, weights, confidence):
    with capture_helper() as exe, _open_capture(exe, stereo.device_uid, stereo.device_name, stereo.size) as capture:
        with MacUsbCamera(capture, stereo, weights, confidence) as detector:
            yield detector


def _preview_format(devices, device, packed_size):
    matches = []
    for row in devices:
        name, uid, sizes = row.split("\t")
        if device in (name, uid) and "zed" in name.lower():
            matches.append((name, uid, sizes.split(", ")))
    if len(matches) != 1:
        raise ValueError("Select one external ZED by name or unique ID from the devices command")
    name, uid, sizes = matches[0]
    options = ((2560, 720), (1344, 376)) if packed_size is None else (packed_size,)
    for w, h in options:
        if w > 0 and w % 2 == 0 and h > 0 and f"{w}x{h}" in sizes:
            return uid, name, (w//2, h)
    raise ValueError("Choose a native --uvc-size from the devices command. Available: " + ", ".join(sizes))


@contextmanager
def usb_preview_camera(device, packed_size, weights, confidence):
    with capture_helper() as exe:
        devices = subprocess.check_output([exe, "devices"], text=True).splitlines()
        uid, name, eye_size = _preview_format(devices, device, packed_size)
        with _open_capture(exe, uid, name, eye_size) as capture:
            print(f"{name}: {eye_size[0]}x{eye_size[1]} per eye", flush=True)
            with UsbImageCamera(capture, eye_size, weights, confidence) as detector:
                yield detector


@contextmanager
def factory_usb_camera(device, factory_path, weights, confidence):
    with capture_helper() as exe:
        devices = subprocess.check_output([exe, "devices"], text=True).splitlines()
        uid, name, eye_size = _preview_format(devices, device, None)
        parameters = factory_stereo_parameters(factory_path, eye_size)
        # Matcher bounds for display only. Robot-target mode has its own validated limits.
        geometry = StereoGeometry(parameters, (.35, 5.))
        with _open_capture(exe, uid, name, eye_size) as capture:
            print(f"{name}: {eye_size[0]}x{eye_size[1]} per eye, factory stereo", flush=True)
            with FactoryRangeCamera(capture, geometry, weights, confidence) as detector:
                yield detector
