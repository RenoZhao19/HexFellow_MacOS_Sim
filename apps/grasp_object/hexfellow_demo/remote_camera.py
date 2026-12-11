"""Request camera frames and depth-backed YOLO observations over loopback or an SSH forward."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import socket
import socketserver
import time
from typing import Callable

from .perception import MAX_JPEG_BYTES, Observation, camera_from_run
from .zed_camera import HeadCalibration, fixed_lift_camera


DEFAULT_PORT = 8769
FRAME = "maver_base"
MAX_BYTES = 4096
MAX_LIFT_DIFFERENCE_M = 0.002


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(map(_number, value))


def _request_fields(message):
    label = message["label"]
    reference = message["reference_m"]
    radius = message["max_distance_m"]
    if (message.get("version") != 1 or not isinstance(label, str) or not 0 < len(label) <= 128
            or (reference is not None and not _point(reference))
            or not _number(radius) or radius <= 0):
        raise ValueError("Invalid camera observation request")
    return label, reference, radius


def _encode(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _read(stream):
    data = stream.readline(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or not data.endswith(b"\n"):
        raise ValueError("Missing or oversized camera message")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("Expected a camera message object")
    return value


def _check_live_label(label):
    if label is not None and (not isinstance(label, str) or not 0 < len(label) <= 128
                              or not label.isprintable() or not label.strip()):
        raise ValueError("Invalid live YOLO label")


def _check_live_jpeg(jpeg):
    if (not isinstance(jpeg, bytes) or not 4 <= len(jpeg) <= MAX_JPEG_BYTES or
            not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9")):
        raise ValueError("Invalid live camera JPEG")


def _reply(camera, request, lift_m, factory_calibration=None, profile_sha256=None):
    started = time.monotonic()
    if request.get("operation") == "live_frame":
        if request.get("version") != 1:
            raise ValueError("Unexpected live camera protocol version")
        label = request.get("label")
        _check_live_label(label)
        image = camera.live_frame() if label is None else camera.live_frame(label)
        jpeg, age = b"", None
        if image is not None:
            captured, jpeg = image
            if not _number(captured) or not 0 <= captured <= time.monotonic():
                raise ValueError("Invalid live camera capture time")
            _check_live_jpeg(jpeg)
            age = max(0., started - captured)
        return dict(version=1, operation="live_frame", label=label, jpeg_bytes=len(jpeg),
                    age_at_request_s=age, profile_sha256=profile_sha256), jpeg

    label, reference, radius = _request_fields(request)
    preview = request.get("preview", False)
    if type(preview) is not bool:
        raise ValueError("Invalid preview selection")
    if preview:
        obs, jpeg = camera.preview(label, reference, radius)
    else:
        obs, jpeg = camera.observe(label, reference, radius), b""
    detection = None
    if obs is not None:
        if not math.isfinite(obs.captured_at) or obs.captured_at > time.monotonic():
            raise ValueError("Invalid source capture time")
        detection = dict(label=obs.label, position_m=obs.position, depth_m=obs.depth_m,
                         confidence=obs.confidence,
                         age_at_request_s=max(0., started - obs.captured_at))
    if len(jpeg) > MAX_JPEG_BYTES:
        raise ValueError("Oversized camera preview")
    preview_age = max(0., started - camera.preview_capture_s) if jpeg else None
    return dict(version=1, frame=FRAME, fixed_lift_m=lift_m, detection=detection,
                factory_calibration=factory_calibration, profile_sha256=profile_sha256,
                visual=camera.preview_detection if jpeg else None,
                jpeg_bytes=len(jpeg), preview_age_at_request_s=preview_age), jpeg


class _Handler(socketserver.StreamRequestHandler):
    timeout = 2.

    def handle(self):
        try:
            data, jpeg = _reply(self.server.camera, _read(self.rfile), self.server.lift_m,
                                getattr(self.server, "factory_calibration", None),
                                getattr(self.server, "profile_sha256", None))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            data, jpeg = {"error": str(exc)[:500]}, b""
        try:
            self.wfile.write(_encode(data))
            if jpeg:
                self.wfile.write(jpeg)
        except (BrokenPipeError, ConnectionResetError):
            pass   # The client has already expired this observation.


@dataclass(frozen=True)
class RemoteCamera:
    """Runner camera. Use an SSH port forward to the server for another host.

    A direct ZED source requires read_lift() -> (Mac monotonic sample time, m).
    The running-deployment source uses its own encoder-matched camera transform.
    """
    port: int = DEFAULT_PORT
    read_lift: Callable[[], tuple[float, float]] | None = None
    max_age_s: float = 1.0
    expected_factory_calibration: str | None = None
    expected_profile_sha256: str | None = None

    def __post_init__(self):
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("Invalid local camera port")
        if not _number(self.max_age_s) or self.max_age_s <= 0:
            raise ValueError("Camera observation maximum age must be positive")

    def with_lift_reader(self, reader):
        return replace(self, read_lift=reader)

    def _height(self):
        if self.read_lift is None:
            return None
        stamp, height = self.read_lift()
        if not _number(height) or not _number(stamp) or not 0 <= time.monotonic() - stamp < .1:
            raise RuntimeError("Missing or stale lift measurement for head camera")
        return height

    def observe(self, label, reference=None, max_distance_m=.035):
        return self._fetch(label, reference, max_distance_m, preview=False)[0]

    def preview(self, label, reference=None, max_distance_m=.035):
        """Return (fresh observation or None, same-frame annotated JPEG or empty bytes).

        Without a fixed-lift encoder reader a preview can still show boxes and optical depth.
        A 2D-only source provides labels and confidence inside the JPEG and no metric observation.
        """
        obs, _, jpeg = self.preview_details(label, reference, max_distance_m)
        return obs, jpeg

    def preview_2d(self, label):
        """Return the selected image label/confidence/raw pixel box and annotated JPEG."""
        _, visual, jpeg = self.preview_details(label)
        return visual, jpeg

    def preview_details(self, label, reference=None, max_distance_m=.035):
        """One capture yielding (metric observation, visual detection, JPEG)."""
        return self._fetch(label, reference, max_distance_m, preview=True)

    def live_frame(self, label=None):
        """Return a fresh JPEG, optionally with 2D boxes for label, or empty bytes."""
        _check_live_label(label)
        request = dict(version=1, operation="live_frame")
        if label is not None:
            request["label"] = label
        started = time.monotonic()
        reply = self._exchange(request, allow_image=True)
        if reply is None:
            return b""
        response, jpeg = reply
        if response.get("version") != 1 or response.get("operation") != "live_frame":
            raise ValueError("Unexpected live camera response")
        if response.get("label") != label:
            raise ValueError("Live YOLO label mismatch. Check the camera service version.")
        if not jpeg:
            return b""
        age = response.get("age_at_request_s")
        if not _number(age) or age < 0:
            raise ValueError("Invalid live camera capture time")
        # Include the complete round trip without comparing clocks between hosts.
        if time.monotonic() - started + age > self.max_age_s:
            return b""
        _check_live_jpeg(jpeg)
        return jpeg

    def _exchange(self, request, *, allow_image):
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=self.max_age_s) as sock:
                sock.sendall(_encode(request))
                with sock.makefile("rb") as stream:
                    response = _read(stream)
                    n = response.get("jpeg_bytes", 0)
                    if type(n) is not int or not 0 <= n <= MAX_JPEG_BYTES or (n and not allow_image):
                        raise ValueError("Invalid preview length")
                    jpeg = stream.read(n) if n else b""
                    if len(jpeg) != n:
                        raise ValueError("Incomplete camera preview")
        except TimeoutError:
            return None
        if "error" in response:
            raise RuntimeError(f"Vision host: {response['error']}")
        if self.expected_profile_sha256 is not None and response.get("profile_sha256") != self.expected_profile_sha256:
            raise RuntimeError("The camera service has a different physical calibration. "
                               "Restart it with the reviewed UVC profile and detect again.")
        return response, jpeg

    def _fetch(self, label, reference, max_distance_m, *, preview):
        request = dict(version=1, label=label, reference_m=reference, max_distance_m=max_distance_m,
                       preview=preview)
        _request_fields(request)
        before = self._height()
        started = time.monotonic()
        reply = self._exchange(request, allow_image=preview)
        if reply is None:
            return None, None, b""
        response, jpeg = reply
        if response.get("version") != 1 or response.get("frame") != FRAME:
            raise ValueError("Unexpected camera protocol or coordinate frame")
        factory = response.get("factory_calibration")
        if self.expected_factory_calibration and factory != self.expected_factory_calibration:
            raise RuntimeError("The camera service on this port is using different settings. "
                               "Restart the camera service to load the selected factory stereo file.")
        if factory is not None and (response["detection"] is not None or response["fixed_lift_m"] is not None):
            raise ValueError("A factory-only stereo source cannot provide a robot-base target")
        if jpeg:
            age = response["preview_age_at_request_s"]
            if not _number(age) or age < 0:
                raise ValueError("Invalid preview capture time")
            if time.monotonic() - started + age > self.max_age_s:
                return None, None, b""
        visual = response.get("visual")
        if visual is not None:
            if (not jpeg or not isinstance(visual, dict) or visual.get("label") != label or
                    not _number(visual.get("confidence")) or not 0 <= visual["confidence"] <= 1 or
                    not isinstance(visual.get("box_xyxy"), list) or len(visual["box_xyxy"]) != 4 or
                    not all(map(_number, visual["box_xyxy"]))):
                raise ValueError("Invalid image detection from camera host")
            depth, distance = visual.get("depth_m"), visual.get("range_m")
            if (depth is not None or distance is not None) and (
                    not _number(depth) or not _number(distance) or not 0 < depth <= distance):
                raise ValueError("Invalid camera-frame depth or range from camera host")
            if "raw_left_xyz_m" in visual:
                raw, pixel = visual["raw_left_xyz_m"], visual.get("pixel_rectified_uv")
                box = visual["box_xyxy"]
                if (not factory or depth is None or not _point(raw) or raw[2] <= 0 or
                        not isinstance(pixel, list) or len(pixel) != 2 or not all(type(p) is int for p in pixel) or
                        not (box[0] <= pixel[0] <= box[2] and box[1] <= pixel[1] <= box[3]) or
                        not _number(visual.get("capture_monotonic_s"))):
                    raise ValueError("Invalid factory stereo surface point in snapshot")
        lift_m = response["fixed_lift_m"]
        if self.expected_profile_sha256 is not None and lift_m is None:
            raise RuntimeError("The selected physical UVC profile requires a calibrated lift height")
        if lift_m is not None:
            if before is None:
                if preview:
                    return None, visual, jpeg
                raise RuntimeError("Direct ZED source requires a measured lift height")
            if not _number(lift_m) or max(abs(before - lift_m), abs(self._height() - lift_m)) > MAX_LIFT_DIFFERENCE_M:
                raise RuntimeError("Measured lift is outside the calibrated ZED height")
        obj = response["detection"]
        if obj is None:
            return None, visual, jpeg
        position, depth = obj["position_m"], obj["depth_m"]
        confidence, age = obj["confidence"], obj["age_at_request_s"]
        if (obj["label"] != label or not _point(position) or not _number(depth) or depth <= 0
                or not _number(confidence) or not 0 <= confidence <= 1 or not _number(age) or age < 0):
            raise ValueError("Invalid depth-backed detection from camera host")
        # Transfer the offset from the server's request to our request, which
        # began earlier. This also charges inference and both network legs.
        captured = started - age
        if time.monotonic() - captured > self.max_age_s:
            return None, None, b""
        if reference is not None and math.dist(position, reference) > max_distance_m:
            return None, visual, jpeg
        return Observation(label, tuple(position), depth, confidence, captured), visual, jpeg


def serve(camera, port, lift_m=None, *, factory_calibration=None, profile_sha256=None):
    # A single handler serializes access to the detector and its frame cursor.
    class VisionServer(socketserver.TCPServer):
        allow_reuse_address = True

    with VisionServer(("127.0.0.1", port), _Handler) as server:
        server.camera, server.lift_m = camera, lift_m
        server.factory_calibration = factory_calibration
        server.profile_sha256 = profile_sha256
        print(f"YOLO observation service listening on 127.0.0.1:{server.server_address[1]}", flush=True)
        server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("devices", help="List Mac external video camera names, IDs and native packed resolutions")
    host = sub.add_parser("serve", help="Run on the ZED computer")
    source = host.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Live hardware deployment directory publishing head RGB-D")
    source.add_argument("--zed-calibration", type=Path, help="Direct ZED USB and measured fixed-lift extrinsic JSON")
    source.add_argument("--uvc-calibration", type=Path, help="Mac ZED USB stereo and fixed-lift calibration JSON")
    source.add_argument("--uvc-device", help="Mac ZED name or ID for USB preview")
    host.add_argument("--uvc-factory-calibration", type=Path,
                      help="ZED factory .conf for camera-frame depth with --uvc-device")
    host.add_argument("--uvc-size", nargs=2, type=int, metavar=("PACKED_WIDTH", "HEIGHT"),
                      help="Exact packed resolution for --uvc-device (default: HD720, then VGA if unavailable)")
    host.add_argument("--weights", required=True, type=Path, help="Local YOLO detection weights")
    host.add_argument("--confidence", type=float, help="Minimum YOLO score (2D USB default 0.25, metric default 0.60)")
    host.add_argument("--max-encoder-skew-s", type=float, default=.08, help="Match the deployment publisher")
    host.add_argument("--width", type=int, default=640, help="Deployment RGB-D topic width")
    host.add_argument("--height", type=int, default=360, help="Deployment RGB-D topic height")
    probe = sub.add_parser("probe", help="Request one observation without operating the robot")
    probe.add_argument("--label", default="bottle")
    probe.add_argument("--lift-m", type=float, help="Measured fixed height for direct ZED camera-only check")
    for cmd in (host, probe):
        cmd.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    try:
        if args.command == "devices":
            from .uvc_camera import list_devices
            return list_devices()
        if args.command == "probe":
            # Manual measurement is available only to this vision-only command.
            reader = None if args.lift_m is None else lambda: (time.monotonic(), args.lift_m)
            camera = RemoteCamera(args.port, reader)
            deadline = time.monotonic() + 8.
            while time.monotonic() < deadline:
                obs = camera.observe(args.label)
                if obs is not None:
                    print(f"{obs.label}  depth {obs.depth_m:.3f} m  base XYZ (m) {obs.position}  confidence {obs.confidence:.2f}")
                    return 0
                time.sleep(.05)
            print("No fresh matching depth-backed observation")
            return 1
        if not args.weights.is_file():
            raise ValueError("Provide a local YOLO detection weights file")
        if args.uvc_size is not None and args.uvc_device is None:
            raise ValueError("--uvc-size applies to --uvc-device. A calibrated source uses its calibrated resolution.")
        if args.uvc_factory_calibration and (not args.uvc_device or args.uvc_size):
            raise ValueError("--uvc-factory-calibration requires --uvc-device and selects the stereo capture resolution")
        if args.confidence is None:
            args.confidence = .25 if args.uvc_device is not None else .6
        lift_m = None
        profile_sha256 = None
        if args.run is not None:
            import yaml
            interface = yaml.safe_load((args.run / "config.yaml").read_text())["interface"]
            if (interface["backend"]["backend"] != "hardware" or
                    interface.get("camera", {}).get("_target_") != "hexfellow_deploy.camera.NativeCamera"):
                raise ValueError("The vision service requires a physical head RGB-D publisher")
            source = camera_from_run(args.run, str(args.weights), confidence=args.confidence,
                                     width=args.width, height=args.height, max_encoder_skew_s=args.max_encoder_skew_s)
        elif args.zed_calibration is not None:
            calib = HeadCalibration.load(args.zed_calibration)
            lift_m = calib.lift_m
            source = fixed_lift_camera(calib, str(args.weights), args.confidence)
        elif args.uvc_calibration is not None:
            from .uvc_camera import CalibratedStereo, mac_usb_camera
            raw_profile = args.uvc_calibration.read_bytes()
            stereo = CalibratedStereo(json.loads(raw_profile))
            profile_sha256 = sha256(raw_profile).hexdigest()
            lift_m = stereo.lift_m
            source = mac_usb_camera(stereo, str(args.weights), args.confidence)
        elif args.uvc_factory_calibration is not None:
            from .uvc_camera import factory_usb_camera
            source = factory_usb_camera(args.uvc_device, args.uvc_factory_calibration,
                                        str(args.weights), args.confidence)
        else:
            from .uvc_camera import usb_preview_camera
            source = usb_preview_camera(args.uvc_device, args.uvc_size, str(args.weights), args.confidence)
        with source as detector:
            serve(detector, args.port, lift_m, factory_calibration=args.uvc_factory_calibration.name
                  if args.uvc_factory_calibration else None, profile_sha256=profile_sha256)
    except KeyboardInterrupt:
        return 130
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f"Camera error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
