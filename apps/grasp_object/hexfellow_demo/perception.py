"""YOLO surface points from the Maver X4 deployment's registered head RGB-D topic."""

from __future__ import annotations

import json
import math
import mmap
import struct
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Callable, Iterable, Optional, Sequence


Point = tuple[float, float, float]
MAX_JPEG_BYTES = 512 * 1024


@dataclass(frozen=True)
class Observation:
    label: str
    position: Point  # Visible surface, robot base frame, metres
    depth_m: float  # Optical Z in the rectified left optical frame
    confidence: float
    captured_at: float  # Conservative frame receipt time on the controller's monotonic clock


def _check_transform(matrix) -> None:
    """Check the encoder-matched transform shipped with this image."""
    if not isinstance(matrix, list) or len(matrix) != 4:
        raise ValueError("camera_to_base must be a 4 by 4 matrix")
    for row in matrix:
        if (not isinstance(row, list) or len(row) != 4 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in row)):
            raise ValueError("camera_to_base needs four finite numbers in each row")
    if matrix[3] != [0, 0, 0, 1]:
        raise ValueError("camera_to_base last row must be [0, 0, 0, 1]")

    a, b, c = [row[:3] for row in matrix[:3]]
    for i, row in enumerate((a, b, c)):
        for j, other in enumerate((a, b, c)):
            dot = sum(x * y for x, y in zip(row, other))
            if abs(dot - int(i == j)) > 0.001:
                raise ValueError("camera_to_base rotation must be orthonormal")
    cross = (a[1] * b[2] - a[2] * b[1],
             a[2] * b[0] - a[0] * b[2],
             a[0] * b[1] - a[1] * b[0])
    if sum(x * y for x, y in zip(cross, c)) < 0.999:
        raise ValueError("camera_to_base rotation must be right-handed")


def _sample_surface(box: Sequence[float], width: int, height: int,
                    distance_at: Callable[[int, int], float]) -> Optional[tuple[int, int, float]]:
    """Take the median of a 5x5 grid across the middle third of the detection."""
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        return None
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    if x2 - x1 < 15 or y2 - y1 < 15:
        return None
    xs = [round(x1 + (x2 - x1) * (4 + i) / 12) for i in range(5)]
    ys = [round(y1 + (y2 - y1) * (4 + i) / 12) for i in range(5)]
    distances = [distance_at(x, y) for y in ys for x in xs]
    valid = [d for d in distances if math.isfinite(d) and d > 0]
    if len(valid) < 17:
        return None
    depth = median(valid)
    # Require a two-thirds majority of the full grid on one surface.
    if sum(abs(d - depth) <= 0.025 for d in valid) < 17:
        return None
    return xs[2], ys[2], depth


def _select(candidates: Iterable[Observation], label: str, reference: Optional[Point],
            max_distance_m: float) -> Optional[Observation]:
    matching = [obs for obs in candidates if obs.label == label]
    if reference is None:
        return max(matching, key=lambda obs: obs.confidence, default=None)
    if (len(reference) != 3 or not all(math.isfinite(v) for v in reference) or
            not math.isfinite(max_distance_m) or max_distance_m <= 0):
        raise ValueError("verification requires a finite base-frame point and positive tolerance")
    nearby = [obs for obs in matching if math.dist(obs.position, reference) <= max_distance_m]
    return nearby[0] if len(nearby) == 1 else None


class DeployYoloCamera:
    """Read the existing deployment RGBDTopic. Its owner controls the camera.

    Pass the configured camera_encoder_max_skew_s for the physical ZED head camera
    or zero for SimulationCamera, which renders from the same state as its encoders.
    """

    def __init__(self, images, weights: str, confidence: float = 0.6, *,
                 max_encoder_skew_s: float = 0.08):
        if not 0 < confidence <= 1:
            raise ValueError("YOLO confidence threshold must be in (0, 1]")
        if not math.isfinite(max_encoder_skew_s) or max_encoder_skew_s < 0:
            raise ValueError("camera encoder skew must be finite and nonnegative")
        self._images = images
        self.weights = weights
        self.confidence = confidence
        self._skew = max_encoder_skew_s
        self._last_publication = -math.inf
        self._last_live_publication = -math.inf
        self._model = None
        self._render_preview = False
        self._preview_jpeg = b""
        self.preview_capture_s = None
        self.preview_detection = None

    def __enter__(self) -> DeployYoloCamera:
        if self._model is not None:
            raise RuntimeError("detector is already open")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("install ultralytics in the inference environment") from exc
        self._model = YOLO(str(self.weights), task="detect")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._model = None

    def preview(self, label, reference=None, max_distance_m=.035):
        """JPEG and observation from one acquisition. The vision service serializes calls."""
        self._render_preview = True
        self._preview_jpeg = b""
        self.preview_capture_s = None
        self.preview_detection = None
        try:
            obs = self.observe(label, reference, max_distance_m)
            return obs, self._preview_jpeg
        finally:
            self._render_preview = False

    def live_frame(self, label=None):
        """Encode the current left eye. A label requests a display-only YOLO overlay."""
        sample = self._left_frame()
        if sample is None:
            return None
        captured_at, bgr = sample
        boxes = () if label is None else self._visual_boxes(bgr, label)
        return captured_at, _encode_preview(bgr, label, boxes, visual_only=True)

    def _visual_boxes(self, bgr, label):
        imgsz = 960 if bgr.shape[1] >= 960 else 640
        return [(box, score, None) for box, score in self._labeled_boxes(bgr, label, imgsz=imgsz)]

    def _left_frame(self):
        sample = self._fresh_packet(self._last_live_publication)
        if sample is None:
            return None
        packet, captured_at = sample
        self._last_live_publication = packet["published_s"]
        return captured_at, packet["rgb"][:, :, ::-1]

    def observe(self, label: str, reference: Optional[Point] = None,
                max_distance_m: float = 0.035) -> Optional[Observation]:
        """Acquire by class and confidence, or verify one detection near reference."""
        if self._model is None:
            raise RuntimeError("open the detector before calling observe")
        sample = self._fresh_packet(self._last_publication)
        if sample is None:
            return None
        packet, captured_at = sample
        self._last_publication = packet["published_s"]
        return self._observe_rgbd(packet["rgb"], packet["depth_m"], packet["intrinsics"],
                                  packet["robot_fk"]["camera_T_base_from_optical"], captured_at,
                                  label, reference, max_distance_m)

    def _fresh_packet(self, last_publication):
        packet = self._images.get()
        if packet is None:
            return None
        published = packet["published_s"]
        stamp = packet["measured"]["timestamp_s"]
        now = time.monotonic()
        if not 0 < stamp <= published <= now:
            raise ValueError("invalid head camera or encoder timestamp")
        if published <= last_publication:
            return None
        # RGBDTopic does not export the camera receipt time. The upstream encoder
        # match guarantees receipt >= encoder timestamp minus the configured skew.
        captured_at = stamp - self._skew
        if now - captured_at > 0.25:
            return None
        return packet, captured_at

    def _observe_rgbd(self, rgb, depth, k, matrix, captured_at, label, reference, max_distance_m):
        """Detect in a registered, rectified left image and transform its depth to base axes."""
        height, width = depth.shape
        if rgb.shape != (height, width, 3) or not width or not height:
            raise ValueError("head RGB and registered depth dimensions differ")
        _check_transform(matrix)
        if (len(k) != 3 or any(len(row) != 3 for row in k)
                or not all(math.isfinite(v) for row in k for v in row)
                or k[0][0] <= 0 or k[1][1] <= 0 or k[0][1] != 0 or k[1][0] != 0
                or k[2] != [0, 0, 1]):
            raise ValueError("invalid rectified head camera intrinsics")
        # RGBDTopic stores RGB. Ultralytics expects BGR when passed an ndarray.
        bgr = rgb[:, :, ::-1].copy()
        observations = []
        display_boxes = []
        for box, score in self._labeled_boxes(bgr, label):
            if self._render_preview:
                display_boxes.append((box, score, None))
            sample = _sample_surface(box, width, height, lambda x, y: float(depth[y, x]))
            if sample is None:
                continue
            u, v, depth_m = sample
            point = ((u - k[0][2]) * depth_m / k[0][0],
                     (v - k[1][2]) * depth_m / k[1][1], depth_m)
            x, y, z = (sum(a * b for a, b in zip(row[:3], point)) + row[3]
                       for row in matrix[:3])
            if all(math.isfinite(value) for value in (x, y, z)):
                observations.append(Observation(label, (x, y, z), depth_m, score, captured_at))
                if self._render_preview:
                    display_boxes[-1] = (box, score, observations[-1])
        selected = _select(observations, label, reference, max_distance_m)
        if self._render_preview:
            choice = next((item for item in display_boxes if selected is not None and item[2] is selected), None)
            if choice is None and reference is None:
                choice = max(display_boxes, key=lambda item: item[1], default=None)
            self.preview_detection = _image_detection(label, choice, len(display_boxes))
            self._preview_jpeg = _encode_preview(bgr, label, display_boxes, choice)
            self.preview_capture_s = captured_at
        return selected

    def _labeled_boxes(self, bgr, label, *, imgsz=640):
        result = self._model.predict(bgr, conf=self.confidence, imgsz=imgsz, verbose=False)[0]
        if result.boxes is not None:
            boxes = result.boxes.cpu()
            for box, cls, score in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
                if (result.names[int(cls)] == label and self.confidence <= score <= 1
                        and len(box) == 4 and all(map(math.isfinite, box))):
                    yield box, score


def _image_detection(label, choice, count):
    return None if choice is None else dict(label=label, confidence=choice[1], box_xyxy=choice[0], match_count=count)


def _encode_preview(bgr, label=None, boxes=(), choice=None, *, visual_only=False):
    import cv2
    height, width = bgr.shape[:2]
    scale = min(1., 1280 / max(width, height))
    frame = cv2.resize(bgr, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA)
    for item in boxes:
        coords, score, observation = item
        x1, y1, x2, y2 = [int(round(v*scale)) for v in coords]
        chosen = item is choice and (observation is not None or visual_only)
        color = (70, 218, 88) if chosen else (20, 175, 255)
        detail = "2D only" if visual_only else (
            f"{observation.depth_m:.2f} m" if observation is not None else "no depth")
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {score:.0%}  {detail}"
        w, h = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0]
        x = max(0, min(x1, frame.shape[1]-w-6))
        y = max(h+6, y1)
        cv2.rectangle(frame, (x, y-h-6), (x+w+6, y), color, -1)
        cv2.putText(frame, text, (x+3, y-3), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1, cv2.LINE_AA)
    quality = 87
    while True:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("Unable to encode camera preview")
        if encoded.nbytes <= MAX_JPEG_BYTES:
            return encoded.tobytes()
        if quality == 87:
            quality = 72
        else:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (max(1, w//2), max(1, h//2)), interpolation=cv2.INTER_AREA)


@contextmanager
def camera_from_run(run_dir: str | Path, weights: str, *, confidence: float = 0.6,
                    width: int = 640, height: int = 360, max_encoder_skew_s: float = 0.08):
    """Read the running stack's images topic from a separate process.

    The deploy stack normally runs on Python 3.10, where attaching via stdlib
    SharedMemory in an unrelated process registers the owner's segment for
    unlink at exit. Use a read-only mapping and the deployment semaphore here.
    """
    import numpy as np
    import posix_ipc
    from hexfellow_deploy.topics import RGBDTopic

    topics = json.loads((Path(run_dir) / "topics.json").read_text(encoding="utf-8"))
    name = topics["images"]
    if not isinstance(name, str) or not name or "/" in name or name in {".", ".."}:
        raise ValueError("Invalid images topic name in topics.json")
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    header = struct.Struct(">d")  # Timestamp prefix from DASHMNumPyComm

    class ImageReader(RGBDTopic):
        def receive(self, timeout=None):
            try:
                semaphore.acquire(timeout=timeout if posix_ipc.SEMAPHORE_TIMEOUT_SUPPORTED else 0)
            except posix_ipc.BusyError:
                return self.ArrayData(0.0, None)
            try:
                stamp, = header.unpack_from(mapping)
                payload = np.frombuffer(mapping, dtype=self.dtype, offset=header.size).copy()
                return self.ArrayData(stamp, payload)
            finally:
                semaphore.release()

    images = ImageReader(name, width=width, height=height, create=False)
    # RGBDTopic.get handles the full RGB-D wire schema after the atomic copy.
    with ExitStack() as handles:
        try:
            semaphore = posix_ipc.Semaphore(f"/da_{name}_lock")
            handles.callback(semaphore.close)
            segment = posix_ipc.SharedMemory(f"/{name}", read_only=True)
        except posix_ipc.ExistentialError as exc:
            raise RuntimeError(f"Could not attach to running deployment image topic {name}") from exc
        handles.callback(segment.close_fd)
        expected = header.size + math.prod(images.shape) * images.dtype.itemsize
        # Darwin can expose the backing segment rounded up to a VM page.
        sizes = {expected}
        if sys.platform == "darwin":
            sizes.add(math.ceil(expected / mmap.PAGESIZE) * mmap.PAGESIZE)
        if segment.size not in sizes:
            raise ValueError("RGB-D topic size differs from requested image dimensions")
        mapping = handles.enter_context(mmap.mmap(segment.fd, expected, access=mmap.ACCESS_READ))
        with DeployYoloCamera(images, weights, confidence,
                              max_encoder_skew_s=max_encoder_skew_s) as detector:
            yield detector
