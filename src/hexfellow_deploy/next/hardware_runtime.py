"""NEXT observation and reference generation, isolated from the SDK send loop.

No device opens here. PositionStreamSource is a nonblocking plug-in for the
existing guarded native POSITION session. Its spawned worker owns Torch, IK,
and diagnostic disk writes; the transport retains ownership and stop authority.
"""
from __future__ import annotations

from collections import deque
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full
import time

import numpy as np

SIDES = ("left", "right")
PARTS = {"left": slice(0, 7), "right": slice(7, 14)}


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
                 clock=time.monotonic):
        if mode not in ("monitor", "compliance") or arm not in SIDES:
            raise ValueError("Invalid demo mode or arm")
        self.estimator, self.sampler = estimator, sampler
        self.mode, self.arm = mode, arm
        self.lift_position, self.profile_directory = lift_position, profile_directory
        self.gate_on, self.gate_off = gate_on, gate_off
        self.clock = clock
        self.controller = None
        # Model/IK imports and profile construction finish before the parent is
        # allowed to open either physical endpoint.
        if mode == "compliance":
            if controller_factory is None:
                from .hardware_cartesian import FixedGoalAdmittance
                controller_factory = FixedGoalAdmittance
            self.controller = controller_factory(lift_position, selected_arm=arm,
                profile_directory=profile_directory, gate_on=gate_on, gate_off=gate_off)
        self.controller_started = False
        self.controller_warmed = mode == "monitor"
        self.controller_active = False
        self.controller_time = None
        self.generation = None
        self.bias = None
        self.calibration = deque(maxlen=200)
        self.previous_state = None
        self.was_ready = False
        self.goal_q = None
        self.last_status = None

    def process(self, packet):
        now, state = packet["now"], packet["state"]
        generation = packet.get("generation", 0)
        if state != "follow" or generation != self.generation:
            self.controller_active = False
            self.goal_q = None
        self.generation = generation
        for side in SIDES:
            row = packet["frames"][side]
            self.sampler.push(side, row["received"], row["q"], row["qdot"], row["tau_motor"])
        last, sample, status = None, None, None
        for _ in range(4):
            item = self.sampler.sample(now)
            if item is None:
                break
            sample = item
            last = self.estimator.append(time_s=item["time_s"], q=item["q"],
                qdot=item["qdot"], tau_motor=item["tau_motor"])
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
        return status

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
                target = self.controller.start(sample["q"], sample["qdot"], sample["time_s"],
                    reacquire=self.controller_started)
                self.goal_q = sample["q"].copy()
                self.controller_active = self.controller_started = True
            else:
                # Motor-minus-free is reaction torque; negate for on-robot load.
                target, control_status = self.controller.step(sample["q"], sample["qdot"],
                    -corrected, sample["time_s"], enabled=True, control_time_s=self.clock())
            self.controller_time = sample["time_s"]
            if not 0 <= self.clock()-sample["time_s"] <= .04:
                raise ValueError("Compliance result exceeded the 40 ms feedback completion deadline")
            if np.max(np.abs(target-self.goal_q)) > .15:
                raise ValueError("Compliant joint reference exceeds the 0.15 rad demo excursion")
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
            reason=None if ready else "Keep both arms stationary and untouched for history + 2 s bias capture",
            bias_nm=None if self.bias is None else self.bias.copy(),
            sampling="causal host-receive 100 Hz grid; age <=25 ms; inter-arm skew <=10 ms",
            feedback_times=sample.get("feedback_times"), feedback_ages=sample.get("feedback_ages"),
            q=sample["q"], qdot=sample["qdot"], target=target)
        for side, sl in PARTS.items():
            status[side] = dict(motor=sample["tau_motor"][sl],
                free=None if prediction is None else prediction[sl],
                residual=None if residual is None else residual[sl],
                raw_norm_nm=None if residual is None else float(np.linalg.norm(residual[sl])),
                corrected_norm_nm=None if corrected is None else float(np.linalg.norm(corrected[sl])),
                gate_active=False, tcp_error_m=None)
            status[side].update(control_status.get(side, {}))
        self.previous_state, self.last_status = state, status
        return status


def _worker(checkpoint, options, incoming, outgoing, stopped):
    try:
        from .live import LiveTorqueEstimator, CausalArmSampler
        estimator = LiveTorqueEstimator(checkpoint, threads=1)
        engine = DemoEngine(estimator, CausalArmSampler(), **options["engine"])
        metadata = dict(estimator.metadata)
        if engine.controller is not None:
            metadata["controller"] = engine.controller.metadata
        outgoing.put(dict(kind="loaded", metadata=metadata))
        with Path(options["trace"]).open("x") as trace:
            while not stopped.is_set():
                try:
                    packet = incoming.get(timeout=.1)
                except Empty:
                    continue
                result = engine.process(packet)
                if result is not None:
                    trace.write(json.dumps(plain(result), allow_nan=False)+"\n")
                    replace_latest(outgoing, dict(kind="sample", data=result))
    except BaseException as error:
        replace_latest(outgoing, dict(kind="fault", reason=f"{type(error).__name__}: {error}"))


class PositionStreamSource:
    """Feed real snapshots to a process and return bounded-age references.

    This class never calls the SDK. A model/IK failure becomes a source fault,
    which the existing POSITION session handles with braking and release.
    """

    def __init__(self, checkpoint, mapping, output, *, mode="monitor", arm="right",
                 lift_position=None, gate_on=1., gate_off=.6, clock=time.monotonic):
        self.mapping, self.clock = mapping, clock
        self.mode, self.arm = mode, arm
        self.context = mp.get_context("spawn")
        self.incoming, self.outgoing = self.context.Queue(1), self.context.Queue(8)
        self.stopped = self.context.Event()
        options = dict(trace=str(Path(output)/"diagnostic_samples.jsonl"), engine=dict(
            mode=mode, arm=arm, lift_position=lift_position,
            profile_directory=str(Path(output)/"controller"), gate_on=gate_on, gate_off=gate_off))
        self.process = self.context.Process(target=_worker,
            args=(str(checkpoint), options, self.incoming, self.outgoing, self.stopped), daemon=True)
        self.last = self.fault = None
        self.state, self.bounds = "hold", {}
        self.generation, self.changed_at, self.reference = 0, None, None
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
            frame, row = frames[side], frames[side]["row"]
            effort = row.get("effort_sdk_nm")
            if effort is None:
                raise ValueError(f"{side}: missing measured SDK effort")
            rows[side] = dict(received=float(row["received"]), device_time=row.get("timestamp"),
                q=np.array(frame["q"], copy=True), qdot=np.array(frame["qdot"], copy=True),
                tau_motor=self.mapping.arm_effort(side, effort))
        replace_latest(self.incoming, dict(now=float(now), state=state, frames=rows,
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
