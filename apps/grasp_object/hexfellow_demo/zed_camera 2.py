"""Live ZED source on a camera computer with a measured fixed-lift head extrinsic."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from .perception import DeployYoloCamera, _check_transform, _encode_preview


@dataclass(frozen=True)
class HeadCalibration:
    serial: int
    lift_m: float
    T_base_from_rectified_left: list

    @classmethod
    def load(cls, path):
        spec = json.loads(Path(path).read_text())
        if (type(spec.get("serial")) is not int or spec["serial"] <= 0 or
                type(spec.get("lift_m")) not in (int, float) or not math.isfinite(spec["lift_m"])):
            raise ValueError("ZED calibration requires its serial number and measured lift_m")
        _check_transform(spec.get("T_base_from_rectified_left"))
        return cls(spec["serial"], float(spec["lift_m"]), spec["T_base_from_rectified_left"])


class FixedLiftZedCamera(DeployYoloCamera):
    def __init__(self, stream, calibration, weights, confidence):
        super().__init__(None, weights, confidence)
        self.stream = stream
        self.calibration = calibration

    def _next_frame(self):
        # The remote client samples the stationary lift around this capture. Wait
        # for an image acquired after the request, including the SDK capture delay.
        requested = time.monotonic()
        while time.monotonic() - requested < 0.4:
            health = self.stream.health()
            if health["error"]:
                raise RuntimeError(f"ZED capture failed: {health['error']}")
            if health["received_s"] is None or health["received_s"] < requested:
                time.sleep(0.01)
                continue
            status, frame = self.stream.snapshot()
            if status["error"]:
                raise RuntimeError(f"ZED capture failed: {status['error']}")
            if frame is None or frame.received_s < requested:
                return None
            k = frame.intrinsics
            if (k["frame"] != "rectified_left_optical" or
                    frame.rgb.shape[:2] != (k["height"], k["width"])):
                raise ValueError("Unexpected ZED optical frame or resolution")
            return frame
        return None

    def live_frame(self):
        frame = self._next_frame()
        if frame is None:
            return None
        return frame.received_s, _encode_preview(frame.rgb[:, :, ::-1])

    def observe(self, label, reference=None, max_distance_m=0.035):
        frame = self._next_frame()
        if frame is None:
            return None
        k = frame.intrinsics
        matrix = [[k["fx"], 0., k["cx"]], [0., k["fy"], k["cy"]], [0., 0., 1.]]
        return self._observe_rgbd(frame.rgb, frame.depth_m, matrix,
                                  self.calibration.T_base_from_rectified_left,
                                  frame.received_s, label, reference, max_distance_m)


@contextmanager
def fixed_lift_camera(calibration, weights, confidence):
    from hexfellow_deploy.hardware.camera_stream import CameraStream, ZedSource

    class TimedZedSource(ZedSource):
        def read(self):
            frame = super().read()
            before = time.monotonic()
            sdk_now = self.camera.get_timestamp(self.sl.TIME_REFERENCE.CURRENT).get_nanoseconds() / 1e9
            age = sdk_now - frame.device_timestamp_s
            if not math.isfinite(age) or age < 0:
                raise RuntimeError("Invalid ZED image clock")
            # Bound capture time in the server's monotonic clock, rather than
            # treating post-processing/USB receipt as the instant of capture.
            frame.received_s = min(frame.received_s, before - age)
            return frame

    stream = CameraStream(lambda: TimedZedSource({"serial": calibration.serial}), fps=15, stale_s=.25)
    with FixedLiftZedCamera(stream, calibration, weights, confidence) as camera:
        stream.start()
        try:
            yield camera
        finally:
            stream.close()
