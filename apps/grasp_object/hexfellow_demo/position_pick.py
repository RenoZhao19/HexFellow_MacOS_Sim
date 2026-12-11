"""Parked real pickup using the team's guarded, dual-X7 SDK POSITION session.

run_position_pick and stationary_lift open devices. The SDK stream owns joint command shaping,
freshness, limits, receipts, brake and release. Its target source runs at the
transport cadence. Camera inference runs independently of that cadence.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from math import dist, hypot, isfinite
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic
from types import SimpleNamespace

from .controller import Feedback, PickController, State
from .approach_orientation import WRIST_TOL_DEG, angular_error_deg, pitch_delta, set_pinch_goal
from .hardware import PinchControl, _point


class FixedLift:
    """Thread-safe latest read of an independently sampled, stationary Theta."""
    def __init__(self, device, mapping, tolerance_m, *, startup_frame_available=None):
        self.device = device
        self.mapping = mapping
        self.tolerance = tolerance_m
        self.startup_frame_available = startup_frame_available
        self.initial = self.sample = self.error = None
        self.stop = Event()
        self.ready = Event()

    def collect(self):
        previous = None
        try:
            while not self.stop.is_set():
                # Discovery can see a single status before periodic reports start.
                # Wait within stationary_lift's startup deadline for a fresh pair.
                if (self.sample is None and self.startup_frame_available is not None
                        and not self.startup_frame_available()):
                    self.stop.wait(.01)
                    continue
                state = self.device.probe()  # SDK position getter consumes the new-data flag.
                self.device._require_healthy(state)
                height = self.mapping.lift_position(state["position_m"], state["position_range_m"])
                if not isfinite(height):
                    raise RuntimeError("Invalid Theta height")
                now = monotonic()
                if self.initial is None:
                    self.initial = height
                if abs(height - self.initial) > self.tolerance:
                    raise RuntimeError("Lift moved away from the parked pickup height")
                # The next fresh sample arrived after the previous read consumed
                # the flag. Its earliest possible host receipt is conservative.
                if previous is not None and (self.sample is not None or now - previous < .1):
                    self.sample = previous, height
                    self.ready.set()
                previous = now
        except Exception as exc:
            self.error = str(exc)
            self.ready.set()

    def read(self):
        if self.error:
            raise RuntimeError(self.error)
        sample = self.sample
        if sample is None or not 0 <= monotonic() - sample[0] < .1:
            raise RuntimeError("Missing or stale Theta encoder")
        return sample


@contextmanager
def stationary_lift(theta_url, mapping, tolerance_m):
    from hexfellow_deploy.robotics.hardware.hexfellow_control_console import (
        EndpointSpec, ThetaConsoleDevice, _load_vendor_sdk, _wait_for_device,
    )
    from hexfellow_deploy.robotics.hardware.readonly_sdk import readonly_api_type

    api_type, command_type, robot_types = _load_vendor_sdk()
    spec = EndpointSpec("theta", "Theta", theta_url, "RtTheta2", 50)
    api = readonly_api_type(api_type)(ws_url=theta_url, control_hz=spec.control_hz,
                                     enable_kcp=False, local_port=0)
    try:
        sdk = _wait_for_device(api, robot_types[spec.expected_robot_type], 5., endpoint_name="theta")
        monitor = FixedLift(ThetaConsoleDevice(spec, sdk, command_type, .15), mapping, tolerance_m,
                            startup_frame_available=sdk.has_new_data)
        thread = Thread(target=monitor.collect, name="pickup-theta", daemon=True)
        thread.start()
        try:
            if not monitor.ready.wait(2.):
                raise RuntimeError("No initial fresh Theta height")
            monitor.read()
            yield monitor
        finally:
            monitor.stop.set()
            thread.join(.5)
    finally:
        api.close()


def check_start_pose(plan, joints, height, mapping_sha256):
    """Match the planned lift and both full joint configurations at the start of a reach."""
    import numpy as np

    if plan["mapping_sha256"] != mapping_sha256:
        raise RuntimeError("Robot mapping changed since planning. Generate a new trajectory.")
    q = np.asarray(joints, dtype=float)
    expected = np.asarray(plan["start_q_rad"], dtype=float)
    # Native POSITION's acquisition-drift threshold and the stationary lift's tolerance.
    if (q.shape != (14,) or expected.shape != (14,) or not np.isfinite(q).all()
            or not np.isfinite(expected).all() or np.max(np.abs(q-expected)) > .005
            or not isfinite(height) or not isfinite(plan["lift_m"]) or abs(height-plan["lift_m"]) > .002):
        raise RuntimeError("Arms or lift moved away from the planned start. Generate a new trajectory.")


def measured_pinch(settings, kinematics, joint_names, joints, height):
    """Custom pinch in base metres from the measured arm joints and lift encoder."""
    import numpy as np
    kinematics.update(dict(zip(joint_names, (height, *joints), strict=True)))
    pose = kinematics.pose(settings.side)
    return settings.check_point(pose.translation + pose.rotation @ np.array(settings.tcp_offset_m))


class PositionArm(PinchControl):
    """Measured TCP and desired pinch target for the exclusively owned POSITION stream."""
    def __init__(self, settings, hand, kinematics, read_force, *, cancelled=lambda: False,
                 expected_start_m=None, start_tol_m=.002):
        super().__init__(settings, hand)
        self.kinematics = kinematics
        self.read_force = read_force
        self.cancelled = cancelled
        self.expected_start = None if expected_start_m is None else settings.check_point(expected_start_m)
        self.start_tol_m = start_tol_m
        self.target = self._tcp = None
        self.required_wrist_rotation = None

    def measure(self, joint_names, joints, height):
        self._tcp = measured_pinch(self.settings, self.kinematics, joint_names, joints, height)
        if self.expected_start is not None:
            if dist(self._tcp, self.expected_start) > self.start_tol_m:
                raise RuntimeError("Arm moved away from the preview start. Generate a new trajectory.")
            self.expected_start = None

    def read(self):
        self._check_cancelled()
        stamp, force = self.read_force()
        if not 0 <= monotonic() - stamp <= .075:
            raise RuntimeError("Stale NEXT force")
        self._force = _point(force)
        stamp, contact = self.gripper.grasp_feedback()
        if type(contact) is not bool or not 0 <= monotonic() - stamp < .1:
            raise RuntimeError("Invalid or stale UMI grip")
        orientation_ready = (self.required_wrist_rotation is None or
                             angular_error_deg(self.kinematics.pose(self.settings.side).rotation,
                                               self.required_wrist_rotation) <= WRIST_TOL_DEG)
        return Feedback(self._tcp, hypot(*self._force), contact, orientation_ready=orientation_ready)

    def _check_cancelled(self):
        if self.cancelled():
            raise RuntimeError("Pickup cancelled by operator")

    def open_gripper(self):
        self._check_cancelled()
        super().open_gripper()

    def close_gripper(self):
        self._check_cancelled()
        super().close_gripper()

    def _target(self, point):
        self._check_cancelled()
        self.target = self.check_point(point)

    def stop(self):
        # Stop advancing the Cartesian reference. The transport owns joint HOLD.
        self.target = None
        self._yield_origin = None
        self.gripper.stop_motion()


class PickupSource:
    """Source callback for run_stream_hardware. Inference never publishes a joint command."""
    def __init__(self, arm, pick_config, camera, lift, monitor, solver, vision, on_state, joint_names,
                 *, expected_target_m=None, expected_plan=None):
        self.expected_plan = expected_plan
        self.arm, self.camera, self.lift = arm, camera, lift
        self.monitor, self.solver = monitor, solver
        self.vision, self.on_state, self.joint_names = vision, on_state, joint_names
        self.controller = PickController(arm, pick_config, expected_target_m=expected_target_m)
        self.frame = self.status = self.sample = self.bounds = None
        self.previous = self.start_pinch = self.start_wrist = self.pose_goals = None
        self.last_state = None
        self.done = False
        self.ready = False
        self.hold_reference = None
        self.last_sampled = None
        self.condition = Condition()
        self.pending = self.computed = self.error = None
        self.stopped = False
        self.follow_started = self.session_started = None
        self.worker = Thread(target=self._run, name="pickup-controller", daemon=True)

    def validate_start_pose(self, states, mapping):
        if self.expected_plan is not None:
            import numpy as np
            joints = np.concatenate([states[s]["q"] for s in ("left", "right")])
            check_start_pose(self.expected_plan, joints, self.lift.read()[1], mapping.sha256)

    def on_session_start(self, acquired, mapping):
        import numpy as np
        self.validate_start_pose(acquired, mapping)
        self.session_started = monotonic()
        self.monitor.on_session_start(acquired, mapping)
        self.bounds = tuple(np.concatenate([acquired[s][key] for s in ("left", "right")])
                            for key in ("low", "high"))

    def on_frame(self, side, row):
        self.monitor.on_frame(side, row)

    def _observation(self):
        ctrl = self.controller
        if ctrl.state not in (State.ACQUIRE, State.VERIFY):
            return None
        if self.frame is None:
            reference = ctrl.target if ctrl.target is not None else ctrl.expected_target_m
            self.frame = self.vision.submit(self.camera.observe, ctrl.config.label,
                                            reference, ctrl.config.target_tol_m)
        if not self.frame.done():
            return None
        result = self.frame.result()
        self.frame = None
        return result

    def _solve(self, q, v, stamp, height):
        import numpy as np
        side = self.arm.settings.side
        if self.start_pinch is None:
            self.solver.start(q, v, stamp)
            self.start_pinch = np.array(self.arm._tcp)
            self.start_wrist = self.arm.kinematics.pose(side).rotation.copy()
            self.pose_goals = {k: p.copy() for k, p in self.solver.goals.items()}
        targets = {s: goal.copy() for s, goal in self.pose_goals.items()}
        delta = pitch_delta(self.controller.config.approach_pitch_deg, self.controller.approach_fraction)
        set_pinch_goal(targets[side], self.pose_goals[side], self.start_pinch, self.arm.target, delta)
        self.arm.required_wrist_rotation = delta @ self.start_wrist
        result = self.solver.core.step(np.r_[height, q], targets, measured_velocity=np.r_[0., v],
                                       state_timestamp=stamp, control_timestamp=monotonic(),
                                       feedback_received=None, feedback_policy="strict")
        if not result.executable or result.diagnostics.fault:
            raise RuntimeError(f"Pickup IK rejected reference: {result.diagnostics.fault or result.diagnostics.status}")
        q_ref = result.positions[1:].copy()
        inactive = slice(7, 14) if side == "left" else slice(0, 7)
        if (not np.isfinite(q_ref).all() or np.any(q_ref < self.bounds[0]) or np.any(q_ref > self.bounds[1])
                or not np.allclose(q_ref[inactive], self.solver.initial_q14[inactive], atol=1e-9, rtol=0)
                or abs(result.positions[0] - self.solver.lift_position) > 1e-9):
            raise RuntimeError("Pickup IK left the reviewed SDK bounds or moved a locked joint")
        return q_ref

    def _advance(self, frames, reference, height, status, stamp):
        import numpy as np
        from hexfellow_deploy.robotics.hardware.position_stream import TargetSample
        self.status = status  # The estimator and arm consume this snapshot on the same thread.
        if not 0 <= monotonic() - stamp < .075:
            raise RuntimeError("Stale arm encoders on pickup worker")
        if self.last_sampled is not None and stamp <= self.last_sampled:
            if stamp < self.last_sampled:
                raise RuntimeError("Arm encoder timestamp went backwards")
            return
        self.last_sampled = stamp
        q = np.r_[frames["left"]["q"], frames["right"]["q"]]
        v = np.r_[frames["left"]["qdot"], frames["right"]["qdot"]]
        self.arm.measure(self.joint_names, q, height)
        if self.done:
            if not self.arm.read().grasped:
                raise RuntimeError("Lost object while waiting for operator support")
            return TargetSample(stamp, self.hold_reference.copy())
        ctrl = self.controller
        outcome = ctrl.step(monotonic(), self._observation())
        if outcome in (State.FAULT, State.STOPPED):
            if self.on_state is not None:
                self.on_state(outcome)
            raise RuntimeError(ctrl.error or outcome.value)
        if outcome is State.DONE:
            self.hold_reference = reference.copy()
            self.done = True
            target = self.hold_reference
        else:
            if self.arm.target is None:
                raise RuntimeError("Missing pickup command")
            target = self._solve(q, v, stamp, height)
        if self.on_state is not None and outcome != self.last_state:
            self.on_state(outcome)
        self.last_state = outcome
        return TargetSample(stamp, target.copy())

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.pending is not None)
                    if self.stopped:
                        return
                    packet, self.pending = self.pending, None
                sample = self._advance(*packet)
                if sample is not None:
                    self.computed = sample
        except BaseException as exc:
            self.error = f"Pickup worker failed: {exc}"

    def close(self):
        with self.condition:
            self.stopped = True
            self.pending = None
            self.condition.notify()
        self.worker.join()

    def on_feedback(self, frames, *, now, reference, state):
        from hexfellow_deploy.robotics.hardware.position_stream import TargetSample
        # The SDK supplies independent snapshots; the monitor's native process
        # handles inference. No IK, hand, network, camera or user callback on this thread.
        self.monitor.on_feedback(frames, now=now, reference=reference, state=state)
        check = self.monitor.latest()
        status = self.monitor.snapshot()
        if check is not None and check.fault:
            raise RuntimeError(check.fault)
        if self.error:
            raise RuntimeError(self.error)
        self.ready = check is not None and bool(status.get("ready"))
        height = self.lift.read()[1]
        stamp = min(f["row"]["received"] for f in frames.values())
        if not 0 <= monotonic() - stamp < .075:
            raise RuntimeError("Stale arm encoders")
        if self.previous == "follow" and state not in ("follow", "finishing"):
            raise RuntimeError("POSITION session left follow during the pickup")
        self.previous = state
        if state != "follow":
            if state in ("hold", "align") and now - self.session_started > 15.:
                raise RuntimeError("Timed out waiting for estimator readiness and stationary arm alignment")
            self.sample = TargetSample(stamp, reference.copy()) if self.ready else None
            return
        if not self.ready:
            raise RuntimeError("NEXT lost readiness during pickup")
        if self.follow_started is None:
            self.follow_started = now
        with self.condition:
            self.pending = frames, reference, height, status, stamp
            self.condition.notify()
        computed = self.computed
        if computed is None:
            # Keep the last issued hold reference while awaiting the first worker solve.
            if now - self.follow_started >= .075:
                raise RuntimeError("Pickup worker did not start within its feedback lease")
            self.sample = TargetSample(stamp, reference.copy())
        elif not 0 <= now - computed.time_s < .075:
            raise RuntimeError("Pickup worker stopped renewing the joint target")
        else:
            self.sample = computed

    def latest(self):
        return self.sample


def run_position_pick(*, settings, pick_config, camera, gripper, checkpoint, force_limits,
                      mapping_path, left_url, right_url, theta_url, output, cancel, finish,
                      confirm_zero_checked, confirm_workspace_clear, confirm_estop_ready, on_state=None,
                      expected_start_m=None, expected_target_m=None, expected_plan=None):
    """Execute one explicitly authorized, parked pickup. Keep HOLD until finish after DONE.

    cancel is the upstream immediate stop event. finish acknowledges support of the
    object and requests the stream's orderly stop. The caller retains the UMI hand.
    """
    import qpsolvers  # Import native dependencies in deployment order.
    from hexfellow_deploy.next.hardware_cartesian import FixedGoalAdmittance, REFERENCE_SPEED_RAD_S
    from hexfellow_deploy.robot.assembly import JOINTS, load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.upstream import PROJECT_ROOT
    from hexfellow_deploy.robotics.hardware.position_stream import run_stream_hardware
    from hexfellow_deploy.robotics.hardware.reference_shaper import ShaperSettings
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
    from .next_force import NextPushForce, next_monitor

    if not all(v is True for v in (confirm_zero_checked, confirm_workspace_clear, confirm_estop_ready)):
        raise ValueError("The physical POSITION session needs the upstream on-site confirmations")
    if cancel.is_set() or finish.is_set():
        raise RuntimeError("Pickup already cancelled or finished")
    mapping = RobotMapping.load(mapping_path)
    if not mapping.effective_review.get("mapping_checked"):
        raise ValueError("The physical POSITION stream requires a reviewed robot mapping")
    root = PROJECT_ROOT
    urdf = root / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
    assembly = load_assembly(root / "configs/robot/maver_gp80.yaml")
    fk = Kinematics(urdf, assembly)
    with stationary_lift(theta_url, mapping, pick_config.position_tol_m) as lift:
        if hasattr(camera, "with_lift_reader"):
            camera = camera.with_lift_reader(lift.read)
        with next_monitor(checkpoint, mapping, output, side=settings.side) as monitor, \
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="pickup-vision") as vision:
            solver = FixedGoalAdmittance(lift.initial, settings.side, profile_directory=Path(output)/"pickup_ik")
            read_force = NextPushForce(lambda: source.status, Kinematics(urdf, assembly), settings.side,
                                       settings.tcp_offset_m, force_limits)
            arm = PositionArm(settings, gripper, fk, read_force, cancelled=cancel.is_set,
                              expected_start_m=expected_start_m, start_tol_m=pick_config.position_tol_m)
            source = PickupSource(arm, pick_config, camera, lift, monitor, solver, vision, on_state, JOINTS,
                                  expected_target_m=expected_target_m, expected_plan=expected_plan)
            resumed = False

            def poll():
                nonlocal resumed
                if finish.is_set():
                    return ["finish"]
                if source.ready and not resumed:
                    resumed = True
                    return ["resume"]
                return []

            config = SimpleNamespace(arms=("left", "right"), pilot=False, execute=True,
                                     left_url=left_url, right_url=right_url, mapping=mapping_path,
                                     expected_mapping_sha256=mapping.sha256,
                                     confirm_zero_checked=True, confirm_workspace_clear=True,
                                     confirm_estop_ready=True, cancelled=cancel.is_set, poll=poll,
                                     settings=ShaperSettings(max_speed_rad_s=REFERENCE_SPEED_RAD_S/.9,
                                                             max_accel_rad_s2=.5))
            stamp, holding = gripper.grasp_feedback()
            if holding is not False or not 0 <= monotonic() - stamp < .1:
                raise RuntimeError("Pickup needs a fresh, empty UMI hand at startup")
            source.worker.start()
            try:
                result = run_stream_hardware(config, source)
            finally:
                source.close()
                gripper.stop_motion()
            if not result["completed"] or not source.done:
                raise RuntimeError(result.get("failure") or "POSITION session ended before pickup completion")
            return result
