"""Grasp Object activity for the Mac panel. Opening the page never opens a device."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import datetime
import json
from math import isfinite
import os
from pathlib import Path
import signal
import socket
import subprocess
from threading import Event, Lock, RLock, Thread
from time import monotonic, sleep

from .controller import State
from .nominal_panel import nominal_mount_observer, nominal_snapshot_position
from .physical_hand import mounted_hand, physical_hand
from .physical_plan import preview_pick, verify_plan_start
from .physical_site import load_plan_site, load_site, local_path, panel_files
from .position_pick import run_position_pick, stationary_lift
from .real_pick import SelectedTarget
from .remote_camera import RemoteCamera


class LocalVision:
    """Use an existing loopback camera service or launch the selected ZED on demand."""

    def __init__(self, root, config):
        self.root = root
        self.config = config
        self.process = None
        self.lock = RLock()
        self.users = 0

    @contextmanager
    def session(self):
        """Share one camera service across a live view and a grasp operation."""
        with self.lock:
            self.users += 1
        try:
            yield
        finally:
            with self.lock:
                self.users -= 1
                if self.users == 0:
                    self.close()

    def ready(self, port):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.2):
                return True
        except OSError:
            return False

    def camera(self, port, cancel):
        with self.lock:
            if cancel.is_set():
                raise RuntimeError("Camera request cancelled")
            return self._camera(port, cancel)

    def _camera(self, port, cancel):
        from hashlib import sha256
        cfg, root = self.config, self.root
        factory = cfg.get("grasp_uvc_factory_calibration") if not cfg.get("grasp_uvc_calibration") else None
        profile = cfg.get("grasp_uvc_calibration")
        digest = sha256(local_path(profile, root).read_bytes()).hexdigest() if profile else None
        client = RemoteCamera(port, expected_factory_calibration=Path(factory).name if factory else None,
                              expected_profile_sha256=digest)
        if self.ready(port):
            return client
        python = root / ".vision-venv/bin/python"
        weights = local_path(cfg.get("grasp_weights", "models/yolo11n.pt"), root)
        if not python.is_file() or not weights.is_file():
            raise ValueError("Install the vision environment and local YOLO weights listed in HARDWARE.md")
        if not self.process or self.process.poll() is not None:
            cmd = [str(python), "-u", "-m", "hexfellow_demo.remote_camera", "serve",
                   "--weights", str(weights), "--port", str(port)]
            if cfg.get("grasp_uvc_calibration"):
                cmd.extend(("--uvc-calibration", str(local_path(cfg["grasp_uvc_calibration"], root))))
            else:
                cmd.extend(("--uvc-device", cfg.get("grasp_uvc_device", "ZED 2i")))
                if factory:
                    cmd.extend(("--uvc-factory-calibration", str(local_path(factory, root))))
            self.log = root / "runs" / datetime.now().strftime("panel_vision_%Y%m%d_%H%M%S_%f.log")
            self.log.parent.mkdir(exist_ok=True)
            with self.log.open("x") as log:
                self.process = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                               env=dict(os.environ, YOLO_CONFIG_DIR=str(root / ".vision-cache")))
        deadline = monotonic() + 60.
        while monotonic() < deadline and not cancel.is_set():
            if self.process.poll() is not None:
                lines = self.log.read_text(errors="replace").strip().splitlines()
                reason = lines[-1] if lines else "Camera service exited"
                raise RuntimeError(f"{reason}. See {self.log}")
            if self.ready(port):
                return client
            sleep(.1)
        raise RuntimeError("Camera startup stopped or timed out. Check Terminal camera access and the ZED USB connection.")

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(5)


class LiveView:
    """Open the shared source on explicit start. Fetch images only for visible clients."""
    def __init__(self, vision):
        self.vision = vision
        self.lock = Lock()
        self.read_lock = Lock()
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="panel-live-camera")
        self.cancel = self.client = None
        self.error = ""
        self.last = None
        self.paused = False

    def status(self):
        with self.lock:
            enabled = self.cancel is not None
            return dict(camera_enabled=enabled, camera_starting=enabled and self.client is None,
                        camera_error=self.error)

    def start(self, port):
        with self.lock:
            if self.cancel is None:
                self.cancel = Event()
                self.error = ""
                self.executor.submit(self._open, port, self.cancel)

    def _open(self, port, cancel):
        try:
            if cancel.is_set():
                return
            with self.vision.session():
                camera = self.vision.camera(port, cancel)
                with self.lock:
                    if cancel.is_set():
                        return
                    self.client = camera
                cancel.wait()
        except Exception as exc:
            with self.lock:
                if self.cancel is cancel:
                    self.cancel = self.client = None
                    self.error = str(exc)

    @contextmanager
    def task_priority(self):
        """Finish any in-flight preview request, then reserve the camera for the task."""
        with self.lock:
            self.paused = True
            self.last = None
        try:
            with self.read_lock:
                pass  # Existing read finishes or times out before task vision starts.
            yield
        finally:
            with self.lock:
                self.paused = False

    def frame(self, label=None):
        with self.read_lock:
            with self.lock:
                client, cancel = self.client, self.cancel
                if self.paused:
                    return b""
                if not client:
                    if self.error:
                        raise RuntimeError(self.error)
                    return b""
                if self.last:
                    stamp, previous_label, jpeg = self.last
                    if previous_label == label and monotonic() - stamp < (.3 if label else .12):
                        return jpeg
            # A single request serves simultaneous viewers. No panel or arm lock
            # is held while the camera provides its next fresh left-eye frame.
            started = monotonic()
            try:
                jpeg = client.live_frame(label) if label else client.live_frame()
            except (OSError, ValueError, RuntimeError) as exc:
                with self.lock:
                    if self.cancel is not cancel or self.paused:
                        return b""
                    self.last = None
                    self.error = str(exc)
                raise RuntimeError(f"Live camera: {exc}") from exc
            with self.lock:
                if self.cancel is not cancel or self.paused:
                    return b""
                self.last, self.error = (started, label, jpeg), ""
                return jpeg

    def stop(self):
        with self.lock:
            if self.cancel is not None:
                self.cancel.set()
            self.cancel = self.client = None
            self.last, self.error = None, ""

    def close(self):
        self.stop()
        self.executor.shutdown(wait=True, cancel_futures=True)


class GraspPanel:
    def __init__(self, root, config, present):
        self.root = root
        self.site_path = local_path(config.get("grasp_site", "physical_site.local.json"), root)
        self.vision = LocalVision(root, config)
        self.live_view = LiveView(self.vision)
        self.present = present
        self.lock = RLock()
        self.cancel, self.finish = Event(), Event()
        self.closing = False
        self.worker = self.preview_site = None
        self.data = dict(phase="idle", label="", compliance=True, observation=None, preview_image=None,
                         plan=None, state=None, error="", message="", can_support=False)

    @staticmethod
    def _has_surface(observation):
        point = observation.get("raw_left_xyz_m")
        depths = (observation.get("depth_m"), observation.get("range_m"))
        return (all(type(v) in (int, float) and isfinite(v) and v > 0 for v in depths)
                and isinstance(point, (list, tuple)) and len(point) == 3
                and all(type(v) in (int, float) and isfinite(v) for v in point) and point[2] > 0)

    def _plan_mode(self, observation):
        if not observation:
            return None
        if observation.get("position") is not None:
            return "measured"
        cfg = self.vision.config
        if cfg.get("grasp_uvc_calibration") or not cfg.get("grasp_uvc_factory_calibration"):
            return None
        if not self._has_surface(observation):
            return None
        if cfg.get("grasp_head_calibration") and (
                observation.get("camera_mount_profile") != cfg["grasp_head_calibration"] or
                observation.get("T_base_from_raw_left") is None):
            return None
        return "urdf_preview"

    def status(self):
        with self.lock:
            phase = self.data["phase"]
            mode = self._plan_mode(self.data["observation"])
            cfg = self.vision.config
            missing = []
            if cfg.get("grasp_uvc_factory_calibration") and not cfg.get("grasp_uvc_calibration"):
                missing.append("Verify the ZED camera-to-base transform and select its profile in panel.json.")
            if not self.site_path.is_file():
                missing.append(f"Save the mounted arm, bottle and gripper settings in {self.site_path.name}.")
            return dict(self.data, **self.live_view.status(), pickup_setup=missing,
                        can_confirm=phase == "detected", plan_mode=mode,
                        can_plan=mode is not None and phase in ("confirmed", "previewed", "unreachable"),
                        can_start=phase == "planned" and self.preview_site is not None)

    def update(self, **values):
        with self.lock:
            self.data.update(values)

    def busy(self):
        with self.lock:
            return self.worker is not None and self.worker.is_alive()

    def stop(self):
        with self.lock:
            if self.busy():
                self.cancel.set()

    def close(self):
        self.begin_shutdown()
        if self.worker:
            self.worker.join()
        self.live_view.close()
        self.vision.close()

    def begin_shutdown(self):
        with self.lock:
            self.closing = True
            self.live_view.stop()
            self.stop()

    def _watch(self, ended):
        while not ended.wait(.1):
            if not self.present():
                self.cancel.set()
                return

    def _begin(self, phase, operation, *args, needs_camera=True):
        self.cancel, self.finish = Event(), Event()
        self.update(phase=phase, message="", error="", state=None, can_support=False)

        def run():
            ended = Event()
            watcher = Thread(target=self._watch, args=(ended,), daemon=True)
            watcher.start()
            try:
                with (self.live_view.task_priority() if needs_camera else nullcontext()), \
                        (self.vision.session() if needs_camera else nullcontext()):
                    operation(*args)
                if self.cancel.is_set():
                    self.update(phase="stopped", message="Pickup activity stopped.")
            except Exception as error:
                self.update(phase="stopped" if self.cancel.is_set() else "error", error=str(error))
            finally:
                self.update(can_support=False)
                ended.set()
                watcher.join()

        self.worker = Thread(target=run, name="grasp-panel")
        self.worker.start()

    def submit(self, action, body, urls):
        with self.lock:
            state = self.status()
            if action == "stop":
                self.stop()
                return
            if action == "supported":
                if not state["can_support"]:
                    raise ValueError("Wait for the lift or arm stop before acknowledging support")
                self.finish.set()
                return
            if self.closing:
                raise ValueError("The panel is shutting down")
            if action == "camera-stop":
                self.live_view.stop()
                return
            if action == "camera-start":
                document, _ = self._document()
                self.live_view.start(document["camera"]["port"])
                return
            if self.busy():
                raise ValueError("A grasp operation is in progress")
            if action == "configure":
                if type(body.get("compliance")) is not bool:
                    raise ValueError("Choose compliance on or off")
                self.update(compliance=body["compliance"])
            elif action == "detect":
                label = body.get("label")
                if not isinstance(label, str) or not 0 < len(label.strip()) <= 100 or not label.isprintable():
                    raise ValueError("Enter a detector class such as bottle")
                self.preview_site = None
                self.update(label=label.strip(), plan=None, observation=None, preview_image=None)
                self._begin("detecting", self._detect, urls)
            elif action == "confirm" and state["can_confirm"]:
                observation = state["observation"]
                if body.get("plan_preview") is True:
                    stamp = body.get("capture_monotonic_s")
                    if (state["plan_mode"] != "urdf_preview" or type(stamp) not in (int, float)
                            or not isfinite(stamp) or stamp != observation.get("capture_monotonic_s")):
                        raise ValueError("The selected stereo snapshot changed. Review the current detection before confirming.")
                    self.update(phase="confirmed")
                    self._begin("planning", self._plan_nominal, dict(observation), urls)
                    return
                if observation.get("position") is not None:
                    message = "Target confirmed."
                elif state["plan_mode"] == "urdf_preview":
                    message = "Target confirmed. Plan trajectory checks this point against the URDF and current arm pose."
                elif observation.get("nominal_position_error"):
                    message = "Stereo target confirmed. " + observation["nominal_position_error"]
                elif observation.get("range_m") is not None:
                    message = "Range confirmed. Restart the camera service and detect again to record a 3D stereo point."
                else:
                    message = "2D target confirmed. Planning requires a depth-backed target in robot-base coordinates."
                self.update(phase="confirmed", message=message)
            elif action == "find-setup" and state["phase"] in ("previewed", "unreachable"):
                plan = state["plan"]
                stamp = plan.get("encoder_monotonic_s", plan.get("measured_at"))
                if (plan.get("verification", {}).get("passed") is not False or
                        type(stamp) not in (float, int) or body.get("plan_stamp") != stamp):
                    raise ValueError("Select the current failed reach before looking for a new setup.")
                self._begin("planning", self._find_setup, state["phase"], dict(plan), needs_camera=False)
            elif action == "plan" and state["can_plan"]:
                if state["plan_mode"] == "urdf_preview":
                    self.update(plan=None)
                    self._begin("planning", self._plan_nominal, dict(state["observation"]), urls)
                else:
                    self._begin("planning", self._plan, urls)
            elif action == "start" and state["can_start"]:
                if not self.present():
                    raise ValueError("Refresh the panel to restore the operator heartbeat before starting")
                required = ("zero_checked", "workspace_clear", "estop_ready", "jaws_empty", "base_parked")
                if any(body.get(key) is not True for key in required):
                    raise ValueError("Confirm the physical setup before starting")
                self._begin("running", self._execute, urls)
            else:
                raise ValueError(f"Cannot {action} in the current grasp phase")

    def _document(self):
        path = self.site_path if self.site_path.is_file() else self.root / "physical_site.example.json"
        return json.loads(path.read_text()), path.parent

    def _detect(self, urls):
        document, base = self._document()
        camera = self.vision.camera(document["camera"]["port"], self.cancel)
        lift_context = nullcontext(None)
        if urls.get("lift") and self.vision.config.get("grasp_uvc_calibration"):
            from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
            _, _, mapping_path, _ = panel_files(document, base)
            lift_context = stationary_lift(urls["lift"], RobotMapping.load(mapping_path),
                                           document.get("pick", {}).get("position_tol_m", .002))
        label = self.data["label"]
        cfg = self.vision.config
        factory = cfg.get("grasp_uvc_factory_calibration") if not cfg.get("grasp_uvc_calibration") else None
        head_profile = cfg.get("grasp_head_calibration") if factory else None
        with lift_context as lift, ExitStack() as session:
            if lift:
                camera = camera.with_lift_reader(lift.read)
            read_mount = None
            mount_error = ""
            if factory and urls.get("lift"):
                try:
                    read_mount = session.enter_context(nominal_mount_observer(
                        self.root, lift_url=urls["lift"], head_profile=head_profile, factory_path=factory))
                except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
                    mount_error = str(exc)
            elif factory:
                mount_error = "Check and confirm the Lift on the Connection page, then detect again."
            deadline = monotonic() + 10.
            snapshot = None
            while monotonic() < deadline and not self.cancel.is_set():
                before = None
                if read_mount:
                    try:
                        before = read_mount()
                    except (OSError, ValueError, RuntimeError) as exc:
                        mount_error = str(exc)
                obs, visual, jpeg = camera.preview_details(label)
                if jpeg:
                    encoded = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
                    self.update(preview_image=encoded)
                if jpeg and visual and (obs is None or obs.label == label):
                    info = dict(visual, position=None, depth_m=visual.get("depth_m")) if obs is None else dict(visual, **{
                        "position": obs.position, "depth_m": obs.depth_m, "confidence": obs.confidence})
                    message = "Check the outlined object before confirming."
                    if info.get("range_m") is not None and obs is None:
                        message = "Stereo measured the selected object in the camera frame."
                    elif factory:
                        message = "Object detected. Reliable stereo depth was unavailable in this snapshot."
                    if cfg.get("grasp_uvc_calibration") and obs is not None:
                        info["camera_profile_sha256"] = camera.expected_profile_sha256
                    if factory and self._has_surface(info):
                        if before is not None:
                            try:
                                if head_profile:
                                    size = info.get("eye_size_wh")
                                    if (not isinstance(size, (list, tuple)) or len(size) != 2 or
                                            any(type(n) is not int or n <= 0 for n in size)):
                                        raise ValueError("Active ZED eye resolution is missing. Restart the vision service.")
                                    after = read_mount(tuple(size))
                                    info.update(camera_mount_profile=head_profile, **after[3])
                                else:
                                    after = read_mount()
                                xyz = nominal_snapshot_position(info, before, after)
                                info.update(nominal_base_xyz_m=xyz, nominal_lift_m=after[1], nominal_lift_url=urls["lift"],
                                            T_base_from_raw_left=after[2].tolist(),
                                            camera_mount_source="head_landmark_candidate" if head_profile else "urdf_mount")
                            except (ImportError, KeyError, OSError, ValueError, RuntimeError) as exc:
                                mount_error = str(exc)
                        if "nominal_base_xyz_m" in info:
                            mount_name = "provisional ZED landmark fit" if head_profile else "URDF mount"
                            message = f"Base XYZ estimated from stereo, the {mount_name} and the stationary lift."
                        else:
                            info["nominal_position_error"] = mount_error or "Lift feedback unavailable."
                            message = f"Camera range measured. Robot-base XYZ unavailable. {info['nominal_position_error']}"
                    snapshot = dict(observation=info, message=message, preview_image=encoded)
                    if not (factory or lift) or self._plan_mode(info) is not None:
                        break
                    # A stereo match can drop out for one frame. Keep the box and
                    # its own image available if another capture cannot resolve depth.
                    deadline = min(deadline, monotonic() + 1.)
                sleep(.05)
        if not self.cancel.is_set():
            if snapshot is None:
                raise RuntimeError(f"No fresh YOLO detection for '{label}'. Use a class supported by the selected weights.")
            self.update(phase="detected", **snapshot)

    def _verify_setup(self, site, urls):
        if site.pick.label != self.data["label"]:
            raise ValueError(f"This site's offsets and grip are configured for '{site.pick.label}'")
        if (urls.get("left"), urls.get("right"), urls.get("lift")) != (site.left_url, site.right_url, site.theta_url):
            raise ValueError("The site endpoints differ from the connection confirmed in the panel")

    def _plan_nominal(self, observation, urls):
        from .nominal_panel import build_panel_preview

        plan = build_panel_preview(self.root, observation, self.cancel, urls=urls, site_path=self.site_path,
                                   head_profile=self.vision.config.get("grasp_head_calibration"))
        if self.cancel.is_set():
            return
        samples = plan.pop("samples")
        stride = max(1, (len(samples) + 98) // 99)
        trace = [row["actual_xyz_m"] for row in samples[:-1:stride]]
        if samples:
            trace.append(samples[-1]["actual_xyz_m"])
        plan.update(kind="urdf_preview", model_trace_m=trace)
        for waypoint in plan["waypoints"]:
            waypoint["xyz"] = waypoint["xyz_m"]
        check = plan["verification"]
        if check["passed"]:
            message = "The modeled arm reached each waypoint in the URDF preview."
        else:
            message = f"The URDF preview stopped at {check['stopped_at']}. {check['reason']}"
        self.update(phase="previewed", plan=plan, message=message)

    def _find_setup(self, phase, plan):
        from .controller import Config
        from .hardware import PinchWorkspace
        from .reach_setup import find_reach_setup

        bounds = plan.get("pinch_workspace")
        workspace = PinchWorkspace(**bounds) if bounds else None
        result = find_reach_setup(plan, config=Config(**plan["pick_config"]),
                                  check_point=workspace.check_point if workspace else None,
                                  cancelled=self.cancel.is_set)
        if not self.cancel.is_set():
            plan["setup_search"] = result
            self.update(phase=phase, plan=plan, message="Setup search complete.")

    def _check_camera_profile(self, camera, record):
        if (self.vision.config.get("grasp_uvc_calibration") and
                camera.expected_profile_sha256 != record.get("camera_profile_sha256")):
            raise ValueError("Camera calibration changed. Detect and plan a fresh pickup.")

    def _plan(self, urls):
        if not self.site_path.is_file():
            raise ValueError(f"Save the measured site settings in {self.site_path}")
        site = load_plan_site(self.site_path)
        self._verify_setup(site, urls)
        document, _ = self._document()
        camera = self.vision.camera(document["camera"]["port"], self.cancel)
        observation = self.data["observation"]
        self._check_camera_profile(camera, observation)
        plan = preview_pick(site, camera, reference=observation["position"], cancel=self.cancel)
        if "camera_profile_sha256" in observation:
            plan["camera_profile_sha256"] = observation["camera_profile_sha256"]
        plan["pick_config"] = asdict(site.pick)
        plan["pinch_workspace"] = asdict(site.settings)
        plan["tcp_offset_m"] = list(site.settings.tcp_offset_m)
        plan["selected_tool"] = site.selected_tool
        for waypoint in plan["waypoints"]:
            waypoint["xyz"] = waypoint["xyz_m"]
        check = plan["verification"]
        if check["passed"] is not True:
            self.preview_site = None
            self.update(phase="unreachable", plan=plan, message=f"Reach failed at {check['stopped_at']}. {check['reason']}")
            return
        self.preview_site = site
        self.update(phase="planned", plan=plan, message="Review the base-frame waypoints before enabling pickup.")

    def _execute(self, urls):
        from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
        from hexfellow_deploy.next.live import LiveTorqueEstimator
        from vendor.umi_gripper_driver.port import find_port

        site = load_site(self.site_path)
        self._verify_setup(site, urls)
        if load_plan_site(self.site_path) != self.preview_site:
            raise ValueError("Site geometry changed after preview. Detect and plan again.")
        site = replace(site, pick=replace(site.pick, enable_compliance=self.data["compliance"]))
        find_port(mounted_hand(site.hand, site.settings.side).uid)
        LiveTorqueEstimator(site.checkpoint, threads=1)
        mapping = RobotMapping.load(site.mapping)
        if not mapping.effective_review.get("mapping_checked"):
            raise ValueError("Physical pickup requires a reviewed arm mapping")
        plan = self.data["plan"]
        calibrated_camera = self.vision.camera(site.camera_port, self.cancel)
        self._check_camera_profile(calibrated_camera, plan)
        camera = SelectedTarget(calibrated_camera, plan["target_m"], site.pick.target_tol_m)
        verify_plan_start(site, camera, plan, cancel=self.cancel)
        output = self.root / "runs" / datetime.now().strftime("panel_pick_%Y%m%d_%H%M%S_%f")
        output.mkdir(parents=True, exist_ok=False)
        (output / "planned.json").write_text(json.dumps(dict(plan=plan, pick=asdict(site.pick)), indent=2))
        with physical_hand(site.hand, site.settings.side, output / "umi", jaws_empty=True, cancel=self.cancel) as hand:
            def announce(state):
                self.update(state=state.value)
                if state is State.DONE:
                    self.update(phase="holding", can_support=True, message="Lift complete. Support the object before release.")

            try:
                result = run_position_pick(settings=site.settings, pick_config=site.pick, camera=camera, gripper=hand,
                    checkpoint=site.checkpoint, force_limits=site.force_limits, mapping_path=site.mapping,
                    left_url=site.left_url, right_url=site.right_url, theta_url=site.theta_url, output=output,
                    cancel=self.cancel, finish=self.finish, confirm_zero_checked=True, confirm_workspace_clear=True,
                    confirm_estop_ready=True, on_state=announce, expected_start_m=plan["waypoints"][0]["xyz_m"],
                    expected_target_m=plan["target_m"], expected_plan=plan)
                (output / "pickup_result.json").write_text(json.dumps(result, indent=2))
            finally:
                if hand.closure_requested and not self.finish.is_set():
                    self.update(phase="holding", can_support=True, message="Arm stopped. Support the object before releasing the hand.")
                    while not self.finish.wait(.1) and hand.driver.state not in ("FAULT", "CLOSED"):
                        pass
        self.update(phase="done", can_support=False, message=f"Pickup complete. Log: {output.name}")
