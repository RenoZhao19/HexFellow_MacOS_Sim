"""NEXT observation and reference generation, isolated from the SDK send loop.

No device opens here. PositionStreamSource is a nonblocking plug-in for the
existing guarded native POSITION session. Its spawned worker owns Torch, IK,
and diagnostic disk writes; the transport retains ownership and stop authority.
"""
from __future__ import annotations

from collections import deque
import ctypes
import gc
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full
import sys
import time

import numpy as np

SIDES = ("left", "right")
PARTS = {"left": slice(0, 7), "right": slice(7, 14)}
# About 60 ms of 250 Hz telemetry, so a dropped packet does not lose its frames.
RECENT_FRAMES = 16
# Stationary 100 Hz grids that retake the bias after arming.
REZERO_SAMPLES = 100


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def replace_latest(channel, item):
    """Drop backlog rather than blocking the transport on inference or display."""
    try:
        channel.put_nowait(item)
        return
    except Full:
        pass
    try:
        channel.get_nowait()
    except Empty:
        pass
    try:
        channel.put_nowait(item)
    except Full:
        # A multiprocessing feeder can still own the one queued slot.
        pass


class DemoEngine:
    """Single-worker processing state; usable with fake inference/IK in tests."""

    def __init__(self, estimator, sampler, *, mode, arm, lift_position=None,
                 profile_directory=None, gate_on=1., gate_off=.6, controller_factory=None,
                 clock=time.monotonic, stiffness=None, max_translation=None, reference_speed=None,
                 max_force=None, force_deadband=None, rezero_after_arming=False,
                 max_rotation=None, nominal_gain_scale=None, admittance="hand",
                 joint_stiffness=None, joint_deadband=None, max_excursion=None,
                 joint_speed_deadband=None, contact_damping=None, reach=None):
        if admittance not in ("hand", "joint"):
            raise ValueError("admittance must be hand or joint")
        # Both arms may yield only joint by joint; the hand-goal solver moves one.
        joint = mode == "compliance" and admittance == "joint"
        if mode not in ("monitor", "compliance") or arm not in (*SIDES, "both") or (arm == "both" and not joint):
            raise ValueError("Invalid demo mode or arm")
        if not isinstance(rezero_after_arming, bool):
            raise ValueError("rezero_after_arming must be boolean")
        self.estimator, self.sampler = estimator, sampler
        self.mode, self.arm = mode, arm
        self.lift_position, self.profile_directory = lift_position, profile_directory
        self.gate_on, self.gate_off = gate_on, gate_off
        self.clock = clock
        self.controller = None
        # Joint travel grows with the hand travel allowed: 0.15 rad per 2 cm.
        self.excursion = .15*max(1., (.02 if max_translation is None else max_translation)/.02)
        # Model/IK imports and profile construction finish before the parent is
        # allowed to open either physical endpoint.
        if joint:
            if controller_factory is None:
                from .hardware_joint import JointAdmittance
                controller_factory = JointAdmittance
            chosen = dict(stiffness=joint_stiffness, deadband=joint_deadband,
                          speed_deadband=joint_speed_deadband, contact_damping=contact_damping,
                          max_excursion=max_excursion, reference_speed=reference_speed)
            self.controller = controller_factory(
                arm, **{name: value for name, value in chosen.items() if value is not None})
            # The controller keeps its reference inside its own travel limit.
            self.excursion = getattr(self.controller, "max_excursion", self.excursion) + 1e-9
        elif mode == "compliance":
            if controller_factory is None:
                from .hardware_cartesian import FixedGoalAdmittance
                controller_factory = FixedGoalAdmittance
            chosen = dict(stiffness=stiffness, max_translation=max_translation,
                          reference_speed=reference_speed, max_force=max_force,
                          force_deadband=force_deadband, max_rotation=max_rotation,
                          nominal_gain_scale=nominal_gain_scale)
            self.controller = controller_factory(lift_position, selected_arm=arm,
                profile_directory=profile_directory, gate_on=gate_on, gate_off=gate_off,
                **{name: value for name, value in chosen.items() if value is not None})
        # A planned reach, see reach.py: dict(target_m or move_m, approach_m, tool_offset_m,
        # hand_speed, via_rad, bias_nm). target_m is the tool point's goal in base metres; move_m is
        # the same goal given as a displacement from where the tool point is at the first
        # arming, or at via_rad, the selected arm's posture to move to first, joint by joint.
        self.reach, self.plan, self.kinematics, self.reach_target = reach, None, None, None
        self.reach_bias = None  # 7 Nm, what is subtracted from the estimate at this point of the path
        # With lift_m in the reach: lift_after_s (4.5 s) after the arrival, in which a gripper closes,
        # the tool point goes straight up by lift_m and back down. stage 0 is the reach, 1 the lift.
        self.stage, self.arrived_s = 0, 0.
        if reach is not None:
            if not joint or arm == "both" or lift_position is None:
                raise ValueError("A reach needs joint admittance on one arm and the lift position")
            from hexfellow_deploy.robot.assembly import load_assembly
            from hexfellow_deploy.robot.kinematics import Kinematics
            from hexfellow_deploy.robot.upstream import PROJECT_ROOT
            self.kinematics = Kinematics(PROJECT_ROOT/"robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                                         load_assembly(PROJECT_ROOT/"configs/robot/maver_gp80.yaml"))
        self.controller_started = False
        self.controller_warmed = mode == "monitor"
        self.controller_active = False
        self.controller_time = None
        self.generation = None
        self.bias = None
        self.calibration = deque(maxlen=200)
        # Arming puts the reference at the measured posture, the arm then sags by
        # the servo's standing error and the held torque steps (1.3 Nm on right
        # joint 2, 2026-12-07). When asked, feedback waits while the bias is retaken.
        self.rezero_after_arming = rezero_after_arming
        self.settle = None
        self.was_ready = False
        self.goal_q = None
        self.packet_started = None
        # Every grid finished in the current packet, and the one being worked on.
        self.completed = []
        self.attempt = None

    def process(self, packet):
        now, state = packet["now"], packet["state"]
        self.packet_started = self.clock()
        self.completed, self.attempt = [], None
        generation = packet.get("generation", 0)
        if state != "follow" or generation != self.generation:
            self.controller_active = False
            self.goal_q = None
            self.settle = None
            self.plan = None  # arming again plans a new reach from where the arm then is
            self.stage, self.arrived_s = 0, 0.
        self.generation = generation
        for side in SIDES:
            received = self.sampler.frames[side]
            for value in packet.get("recent", {}).get(side, ()):
                if not received or value[0] > received[-1][0]:
                    self.sampler.push(side, value[0], value[1:8], value[8:15], value[15:22])
            row = packet["frames"][side]
            self.sampler.push(side, row["received"], row["q"], row["qdot"], row["tau_motor"])
        last, sample, status = None, None, None
        for _ in range(4):
            item = self.sampler.sample(now)
            if item is None:
                break
            sample = item
            self.attempt = (item, None)
            last = self.estimator.append(time_s=item["time_s"], q=item["q"],
                qdot=item["qdot"], tau_motor=item["tau_motor"])
            self.attempt = (item, last)
            if not last["ready"]:
                self.calibration.clear()
                if self.was_ready and state == "follow":
                    raise ValueError("Estimator history interrupted during active feedback; restart the session")
            if last["ready"] and self.bias is None:
                if np.max(np.abs(item["qdot"])) > .01:
                    self.calibration.clear()
                else:
                    self.calibration.append((item["q"].copy(), last["residual"].copy()))
                    if len(self.calibration) == 200:
                        positions = np.stack([v[0] for v in self.calibration])
                        if np.max(np.ptp(positions, axis=0)) <= .005:
                            self.bias = np.median(np.stack([v[1] for v in self.calibration]), axis=0)
                        else:
                            self.calibration.popleft()
            # Warm the real solver on untouched feedback while still held.
            # A first control solve must never occur on the first active push.
            if self.controller is not None and not self.controller_warmed:
                stationary = np.max(np.abs(item["qdot"])) <= .01
                contiguous = (self.controller_time is not None and
                    np.isclose(item["time_s"]-self.controller_time, .01, atol=1e-5, rtol=0.))
                if stationary and self.controller_started and contiguous:
                    self.controller.step(item["q"], item["qdot"], np.zeros(14), item["time_s"],
                        enabled=False, control_time_s=self.clock())
                    self.controller_time = item["time_s"]
                    self.controller_warmed = True
                elif stationary:
                    self.controller.start(item["q"], item["qdot"], item["time_s"],
                        reacquire=self.controller_started)
                    self.controller_started, self.controller_time = True, item["time_s"]
            # Advance integration once per accepted grid, including catch-up.
            status = self._status_and_target(packet, sample, last)
            self.completed.append(status)
        return status

    def fault_record(self, packet, error):
        """The input whose processing failed, laid out like a completed grid.

        A stop is diagnosed from this row: it holds the measurements the failing
        step received, which no completed row contains.
        """
        record = dict(phase="fault", mode=self.mode, reason=f"{type(error).__name__}: {error}",
            input_time_s=packet["now"], state=packet["state"], generation=packet.get("generation", 0),
            target=packet["reference"], bias_nm=None if self.bias is None else self.bias.copy())
        if self.attempt is not None:
            sample, last = self.attempt
            residual = None if last is None else last["residual"]
            prediction = None if last is None else last["prediction"]
            record.update(time_s=sample["time_s"], q=sample["q"], qdot=sample["qdot"],
                feedback_times=sample.get("feedback_times"), feedback_ages=sample.get("feedback_ages"))
            for side, sl in PARTS.items():
                record[side] = dict(motor=sample["tau_motor"][sl],
                    free=None if prediction is None else prediction[sl],
                    residual=None if residual is None else residual[sl])
        failure = getattr(self.controller, "last_failure", None)
        if failure is not None:
            record["ik_failure"] = failure
        return record

    def _plan_reach(self, q14, goal14, bounds):
        from .reach import Reach
        reach = self.reach
        via = None if reach.get("via_rad") is None else np.asarray(reach["via_rad"], dtype=float)
        if self.reach_target is None:
            base = np.array(q14, dtype=float)
            if via is not None:
                base[PARTS[self.arm]] = via
            self.reach_target = (np.asarray(reach["target_m"], dtype=float) if reach.get("target_m") is not None
                                 else self._tool(base)+np.asarray(reach["move_m"], dtype=float))
        target = self.reach_target
        approach = np.asarray(reach.get("approach_m") or np.zeros(3), dtype=float)
        points = [target] if not approach.any() else [target+approach, target]
        edges = {}
        if all(side in bounds for side in SIDES):
            edges = {name+"14": np.r_[bounds["left"][name], bounds["right"][name]] for name in ("low", "high")}
        return Reach.plan(self.kinematics, self.arm, self.lift_position, q14, goal14, points,
                          tool_offset=reach.get("tool_offset_m") or (0., 0., 0.),
                          hand_speed=reach.get("hand_speed") or .05,
                          joint_speed=.5*self.controller.reference_speed,
                          via=via, via_speed=.65*self.controller.reference_speed, **edges)

    def _plan_lift(self, q14, bounds):
        """Straight up by lift_m and back down, from where the measured tool point is.

        The feedback stays off: the weight of what the hand now holds is not a push."""
        from .reach import Reach
        reach, here = self.reach, self._tool(q14)
        edges = {}
        if all(side in bounds for side in SIDES):
            edges = {name+"14": np.r_[bounds["left"][name], bounds["right"][name]] for name in ("low", "high")}
        plan = Reach.plan(self.kinematics, self.arm, self.lift_position, q14, self.goal_q,
                          [here+[0., 0., float(reach["lift_m"])], here],
                          tool_offset=reach.get("tool_offset_m") or (0., 0., 0.),
                          hand_speed=reach.get("hand_speed") or .05,
                          joint_speed=.65*self.controller.reference_speed, **edges)
        plan.feedback_off = True
        return plan

    def _tool(self, q14):
        """The measured tool point, base metres."""
        from hexfellow_deploy.robot.joints import JOINTS
        self.kinematics.update(dict(zip(JOINTS, np.r_[self.lift_position, q14])))
        pose = self.kinematics.pose(self.arm)
        return pose.translation+pose.rotation@np.asarray(self.reach.get("tool_offset_m") or np.zeros(3), dtype=float)

    def _retake_bias(self, sample, residual):
        """One armed, feedback-off grid; returns its residual against the bias in force.

        The same rule as the startup capture, over one second: every joint of
        both arms at rest and within 0.005 rad. Motion starts the second again.
        Feedback is enabled from the grid after the bias is replaced.
        """
        if np.max(np.abs(sample["qdot"])) > .01:
            self.settle.clear()
        else:
            self.settle.append((sample["q"].copy(), residual.copy()))
            if len(self.settle) == REZERO_SAMPLES:
                if np.max(np.ptp(np.stack([v[0] for v in self.settle]), axis=0)) <= .005:
                    self.bias = np.median(np.stack([v[1] for v in self.settle]), axis=0)
                    self.settle = None
                else:
                    self.settle.popleft()
        return residual-self.bias

    def _status_and_target(self, packet, sample, last):
        now, state = packet["now"], packet["state"]
        ready = bool(last["ready"] and self.bias is not None and self.controller_warmed)
        self.was_ready = self.was_ready or ready
        reference = packet["reference"]
        target = sample["q"].copy() if reference is None else np.array(reference, dtype=float, copy=True)
        if target.shape != (14,) or not np.isfinite(target).all():
            raise ValueError("Both arms must have real finite position references")
        residual, prediction = last["residual"], last["prediction"]
        corrected = None if not ready else residual-self.bias
        control_status = {}
        if self.mode == "compliance" and state == "follow":
            if not ready:
                raise ValueError("Compliance requires complete history and stationary calibration")
            if not self.controller_active:
                if hasattr(self.controller, "set_bounds"):
                    # Joint admittance returns to the reference being held, not to the
                    # measured posture, which rests short of it under gravity.
                    target = self.controller.start(sample["q"], sample["qdot"], sample["time_s"],
                        reacquire=self.controller_started, reference14=target)
                    self.goal_q = target.copy()
                    if self.reach is not None:
                        self.plan = self._plan_reach(sample["q"], target, packet.get("bounds") or {})
                else:
                    target = self.controller.start(sample["q"], sample["qdot"], sample["time_s"],
                        reacquire=self.controller_started)
                    self.goal_q = sample["q"].copy()
                self.controller_active = self.controller_started = True
                self.settle = deque(maxlen=REZERO_SAMPLES) if self.rezero_after_arming else None
            else:
                settling = self.settle is not None
                if settling:
                    corrected = self._retake_bias(sample, residual)
                bounds = packet.get("bounds") or {}
                if hasattr(self.controller, "set_bounds") and all(side in bounds for side in SIDES):
                    self.controller.set_bounds(*(np.r_[bounds["left"][edge], bounds["right"][edge]]
                                                 for edge in ("low", "high")))
                if self.plan is not None and not settling:
                    elapsed = sample["time_s"]-self.controller_time
                    if self.plan.done and self.stage == 0 and self.reach.get("lift_m"):
                        self.arrived_s += elapsed
                        if self.arrived_s >= self.reach.get("lift_after_s", 4.5):
                            self.plan, self.stage = self._plan_lift(sample["q"], bounds), 1
                    self.goal_q = self.controller.goal = self.plan.step(
                        elapsed, self.controller.offset, sample["q"])
                # Motor-minus-free is reaction torque; negate for on-robot load.
                torque = -corrected
                if self.plan is not None and self.reach.get("bias_nm") is not None:
                    # what the untouched arm's estimate is at this point of the path
                    from .reach import bias_at
                    self.reach_bias = bias_at(self.reach["bias_nm"], self.plan.progress)
                    torque[PARTS[self.arm]] -= self.reach_bias
                target, control_status = self.controller.step(sample["q"], sample["qdot"],
                    torque, sample["time_s"], control_time_s=self.clock(),
                    enabled=not settling and not (self.plan is not None and self.plan.feedback_off))
            self.controller_time = sample["time_s"]
            finished = self.clock()
            if not 0 <= finished-sample["time_s"] <= .04:
                # Say where the time went: the next occurrence must identify its cause.
                raise ValueError("Compliance result exceeded the 40 ms feedback completion deadline "
                    f"(sample to packet {1e3*(now-sample['time_s']):.0f} ms, "
                    f"packet delivery {1e3*(self.packet_started-now):.0f} ms, "
                    f"worker compute {1e3*(finished-self.packet_started):.0f} ms)")
            if np.max(np.abs(target-self.goal_q)) > self.excursion:
                raise ValueError(f"Compliant joint reference exceeds the {self.excursion:.2f} rad demo excursion")
        for side in SIDES:
            bounds = packet.get("bounds", {}).get(side)
            if bounds is not None:
                sl = PARTS[side]
                if np.any(target[sl] < bounds["low"]) or np.any(target[sl] > bounds["high"]):
                    raise ValueError(f"{side}: generated reference outside reviewed SDK bounds")
        status = dict(phase=("following" if ready and state == "follow" else "ready" if ready else "warming"),
            mode=self.mode, ready=ready, time_s=sample["time_s"], input_time_s=now,
            generation=packet.get("generation", 0), controller_warmed=self.controller_warmed,
            history_fill=last.get("history_fill", 0), history_required=self.estimator.history,
            estimator_age_s=now-sample["time_s"], calibration_samples=len(self.calibration),
            settling_samples=None if self.settle is None else len(self.settle),
            reason=("Keep both arms stationary and untouched for history + 2 s bias capture" if not ready
                    else "Armed: keep both arms untouched for 1 s while the bias is retaken"
                    if self.settle is not None and state == "follow" else None),
            bias_nm=None if self.bias is None else self.bias.copy(),
            sampling="causal host-receive 100 Hz grid; age <=25 ms; inter-arm skew <=10 ms",
            feedback_times=sample.get("feedback_times"), feedback_ages=sample.get("feedback_ages"),
            q=sample["q"], qdot=sample["qdot"], target=target)
        if self.plan is not None:
            status["reach"] = dict(progress=self.plan.progress, done=self.plan.done,
                                   stage="lift" if self.stage else "reach",
                                   bias_nm=None if self.reach_bias is None else self.reach_bias.tolist(),
                                   tool_error_m=float(np.linalg.norm(self._tool(sample["q"])-self.reach_target)))
        if last.get("motion_direction") is not None:
            # The one model input that is not in this row: it depends on the rows before it.
            status["motion_direction"] = last["motion_direction"]
        for side, sl in PARTS.items():
            status[side] = dict(motor=sample["tau_motor"][sl],
                free=None if prediction is None else prediction[sl],
                residual=None if residual is None else residual[sl],
                raw_norm_nm=None if residual is None else float(np.linalg.norm(residual[sl])),
                corrected_norm_nm=None if corrected is None else float(np.linalg.norm(corrected[sl])),
                gate_active=False, tcp_error_m=None)
            status[side].update(control_status.get(side, {}))
        return status


def prioritise_worker_thread():
    """Ask for periodic real-time scheduling of the calling thread; report the outcome.

    Inference plus IK take about 8 ms of every 10 ms grid, and two grids can
    arrive together. Under ordinary scheduling another program's burst delays
    one step past the 40 ms completion deadline. This changes only this thread,
    needs no privilege, and a refusal leaves ordinary scheduling in place.
    """
    # Loaded modules never become garbage; keep full collections off them.
    gc.collect()
    gc.freeze()
    result = dict(policy="ordinary", realtime_guarantee=False)
    if sys.platform != "darwin":
        return result
    try:
        lib = ctypes.CDLL(None)

        class Timebase(ctypes.Structure):
            _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

        class TimeConstraint(ctypes.Structure):
            _fields_ = [("period", ctypes.c_uint32), ("computation", ctypes.c_uint32),
                        ("constraint", ctypes.c_uint32), ("preemptible", ctypes.c_int)]

        base = Timebase()
        lib.mach_timebase_info(ctypes.byref(base))
        ticks = lambda seconds: int(seconds*1e9*base.denom/base.numer)
        policy = TimeConstraint(ticks(.01), ticks(.006), ticks(.01), 1)
        lib.pthread_self.restype = ctypes.c_void_p
        lib.pthread_mach_thread_np.argtypes = [ctypes.c_void_p]
        lib.pthread_mach_thread_np.restype = ctypes.c_uint32
        lib.thread_policy_set.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        code = lib.thread_policy_set(lib.pthread_mach_thread_np(lib.pthread_self()), 2,
                                     ctypes.byref(policy), 4)
        if code == 0:
            result.update(policy="macos_time_constraint", period_s=.01, computation_s=.006,
                          constraint_s=.01)
        else:
            result["refused"] = f"thread_policy_set returned {code}"
    except (OSError, AttributeError) as error:
        result["refused"] = f"{type(error).__name__}: {error}"
    return result


def _worker(checkpoint, options, incoming, outgoing, stopped):
    try:
        from .live import LiveTorqueEstimator, CausalArmSampler
        estimator = LiveTorqueEstimator(checkpoint, threads=1)
        engine = DemoEngine(estimator, CausalArmSampler(), **options["engine"])
        metadata = dict(estimator.metadata)
        if engine.controller is not None:
            metadata["controller"] = engine.controller.metadata
        metadata["worker_scheduling"] = prioritise_worker_thread()
        outgoing.put(dict(kind="loaded", metadata=metadata))
        with Path(options["trace"]).open("x") as trace:
            while not stopped.is_set():
                try:
                    packet = incoming.get(timeout=.1)
                except Empty:
                    continue
                failure = None
                try:
                    result = engine.process(packet)
                except Exception as error:
                    failure = error
                # One packet can complete two grids; a replay needs every one.
                for status in engine.completed:
                    trace.write(json.dumps(plain(status), allow_nan=False)+"\n")
                if failure is not None:
                    trace.write(json.dumps(plain(engine.fault_record(packet, failure)), allow_nan=False)+"\n")
                    raise failure
                if result is not None:
                    replace_latest(outgoing, dict(kind="sample", data=result))
    except BaseException as error:
        replace_latest(outgoing, dict(kind="fault", reason=f"{type(error).__name__}: {error}"))


class PositionStreamSource:
    """Feed real snapshots to a process and return bounded-age references.

    This class never calls the SDK. A model/IK failure becomes a source fault,
    which the existing POSITION session handles with braking and release.
    """

    def __init__(self, checkpoint, mapping, output, *, mode="monitor", arm="right",
                 lift_position=None, gate_on=1., gate_off=.6, clock=time.monotonic,
                 stiffness=None, max_translation=None, reference_speed=None,
                 max_force=None, force_deadband=None, rezero_after_arming=False,
                 max_rotation=None, nominal_gain_scale=None, admittance="hand",
                 joint_stiffness=None, joint_deadband=None, max_excursion=None,
                 joint_speed_deadband=None, contact_damping=None, reach=None):
        self.mapping, self.clock = mapping, clock
        self.mode, self.arm = mode, arm
        self.context = mp.get_context("spawn")
        self.incoming, self.outgoing = self.context.Queue(1), self.context.Queue(8)
        self.stopped = self.context.Event()
        options = dict(trace=str(Path(output)/"diagnostic_samples.jsonl"), engine=dict(
            mode=mode, arm=arm, lift_position=lift_position,
            profile_directory=str(Path(output)/"controller"), gate_on=gate_on, gate_off=gate_off,
            stiffness=stiffness, max_translation=max_translation, reference_speed=reference_speed,
            max_force=max_force, force_deadband=force_deadband,
            rezero_after_arming=rezero_after_arming, max_rotation=max_rotation,
            nominal_gain_scale=nominal_gain_scale, admittance=admittance,
            joint_stiffness=joint_stiffness, joint_deadband=joint_deadband, max_excursion=max_excursion,
            joint_speed_deadband=joint_speed_deadband, contact_damping=contact_damping, reach=reach))
        self.process = self.context.Process(target=_worker,
            args=(str(checkpoint), options, self.incoming, self.outgoing, self.stopped), daemon=True)
        self.last = self.fault = None
        self.state, self.bounds = "hold", {}
        self.generation, self.changed_at, self.reference = 0, None, None
        self.pending = {side: deque(maxlen=RECENT_FRAMES) for side in SIDES}
        self.recent = {side: deque(maxlen=RECENT_FRAMES) for side in SIDES}
        self.metadata = {}
        self.started = False

    def start(self, timeout=60.):
        self.process.start()
        self.started = True
        deadline = self.clock()+timeout
        while self.clock() < deadline:
            try:
                item = self.outgoing.get(timeout=.1)
            except Empty:
                if not self.process.is_alive():
                    raise RuntimeError("Estimator worker exited during startup")
                continue
            if item["kind"] == "fault":
                raise RuntimeError(item["reason"])
            if item["kind"] == "loaded":
                self.metadata = item["metadata"]
                return
        raise RuntimeError("Estimator worker startup timeout")

    def on_session_start(self, acquired, mapping):
        if mapping.sha256 != self.mapping.sha256:
            raise ValueError("Position and effort mapping revisions differ")
        if set(acquired) != set(SIDES):
            raise ValueError("NEXT demo requires measured feedback from both arms")
        self.bounds = {s: dict(low=acquired[s]["low"].copy(), high=acquired[s]["high"].copy()) for s in SIDES}

    def on_frame(self, side, row):
        """Keep one telemetry frame. Called from the SDK receive thread; only appends.

        The control loop reads about 100 of the 250 frames a second. With those
        alone, a grid that falls between the two arms' frames pairs one arm's
        new frame with the other's previous one, beyond the inter-arm skew limit.
        """
        if row is not None:
            self.pending[side].append(row)

    def _measured(self, side, row, q, qdot):
        effort = row.get("effort_sdk_nm")
        if effort is None:
            raise ValueError(f"{side}: missing measured SDK effort")
        return dict(received=float(row["received"]), device_time=row.get("timestamp"),
            q=np.array(q, copy=True), qdot=np.array(qdot, copy=True),
            tau_motor=self.mapping.arm_effort(side, effort))

    def _remember(self, side, measured):
        recent = self.recent[side]
        if not recent or measured["received"] > recent[-1][0]:
            recent.append(np.r_[measured["received"], measured["q"], measured["qdot"], measured["tau_motor"]])

    def on_feedback(self, frames, *, now, reference, state):
        if state != self.state:
            self.generation += 1
            self.changed_at = self.clock()
        self.state = state
        self.reference = None if reference is None else np.array(reference, dtype=float, copy=True)
        if set(frames) != set(SIDES):
            raise ValueError("Both physical arms are required; missing readings are never zero-filled")
        rows = {}
        for side in SIDES:
            frame, pending = frames[side], self.pending[side]
            rows[side] = self._measured(side, frame["row"], frame["q"], frame["qdot"])
            # Frames since the previous tick, up to the one this tick validated.
            while pending and pending[0]["received"] <= rows[side]["received"]:
                row = pending.popleft()
                if row["received"] < rows[side]["received"]:
                    self._remember(side, self._measured(side, row,
                        *self.mapping.arm_state(side, row["pos"], row["vel"])))
            self._remember(side, rows[side])
        replace_latest(self.incoming, dict(now=float(now), state=state, frames=rows,
            recent={side: np.stack(self.recent[side]) for side in SIDES},
            reference=self.reference, bounds=self.bounds, generation=self.generation))

    def drain(self):
        while True:
            try:
                item = self.outgoing.get_nowait()
            except Empty:
                break
            if item["kind"] == "fault":
                self.fault = item["reason"]
            elif item["kind"] == "sample":
                self.last = item["data"]
        if self.started and not self.process.is_alive() and not self.stopped.is_set():
            self.fault = self.fault or "Estimator worker stopped unexpectedly"

    def latest(self):
        from hexfellow_deploy.robotics.hardware.position_stream import TargetSample
        self.drain()
        if self.last is not None:
            age = self.clock()-self.last["time_s"]
            if self.state == "follow" and not 0 <= age <= .075:
                self.fault = "Estimator/reference future or older than 75 ms; restart required"
            if (self.state == "follow" and self.changed_at is not None
                    and self.last.get("generation", 0) != self.generation
                    and self.clock()-self.changed_at > .075):
                self.fault = "Worker did not acknowledge the new follow state within 75 ms"
        if self.fault:
            return TargetSample(self.clock(), np.zeros(14), self.fault)
        if self.last is None or not self.last["ready"]:
            return None
        # Queued work from a previous follow may not restart an old offset after
        # Space/Enter. While a transition is acknowledged, retain the actually
        # issued POSITION reference. The SDK shaper remains the dispatch owner.
        use_worker = self.state == "follow" and self.last.get("generation", 0) == self.generation
        target = self.last["target"] if use_worker or self.reference is None else self.reference
        return TargetSample(self.last["time_s"], target.copy())

    def snapshot(self):
        self.drain()
        status = {} if self.last is None else dict(self.last)
        if self.last is not None:
            status["estimator_age_s"] = self.clock()-self.last["time_s"]
            if not 0 <= status["estimator_age_s"] <= .075:
                status.update(ready=False, phase="stale", reason="Waiting for fresh model feedback")
        if self.fault:
            status.update(phase="fault", reason=self.fault, ready=False)
        return status

    def close(self):
        self.stopped.set()
        if self.started:
            self.process.join(3.)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(1.)
        for channel in (self.incoming, self.outgoing):
            channel.cancel_join_thread()
            channel.close()
