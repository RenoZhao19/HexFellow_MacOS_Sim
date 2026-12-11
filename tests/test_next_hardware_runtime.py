"""Hardware demo worker/source contracts with no devices or learned accuracy claim."""
from collections import deque
from queue import Queue
import threading

import numpy as np
import pytest

from hexfellow_deploy.next.hardware_runtime import DemoEngine, PositionStreamSource
from hexfellow_deploy.next.live import CausalArmSampler


class FakeEstimator:
    history = 2

    def __init__(self):
        self.last_time = None
        self.fill = 0
        self.calls = []

    def append(self, *, time_s, q, qdot, tau_motor):
        if self.last_time is not None and not np.isclose(time_s-self.last_time, .01, rtol=0, atol=1e-6):
            self.fill = 0
        self.last_time = time_s
        self.fill = min(self.fill+1, self.history)
        self.calls.append(time_s)
        ready = self.fill == self.history
        return dict(ready=ready, history_fill=self.fill, time_s=time_s,
                    prediction=np.zeros(14) if ready else None,
                    residual=np.asarray(tau_motor).copy() if ready else None)


class FakeController:
    instances = []
    shift = 0.

    def __init__(self, *args, **kwargs):
        self.selected_arm = kwargs["selected_arm"]
        self.starts, self.steps = [], []
        self.instances.append(self)

    def start(self, q, qdot, time_s, *, reacquire=False):
        self.starts.append((q.copy(), qdot.copy(), time_s, reacquire))
        return q.copy()

    def step(self, q, qdot, torque, time_s, *, enabled, control_time_s):
        self.steps.append(dict(q=q.copy(), qdot=qdot.copy(), torque=torque.copy(),
                               time_s=time_s, enabled=enabled, control_time_s=control_time_s))
        target = q.copy()
        if enabled:
            target[0 if self.selected_arm == "left" else 7] += self.shift
        return target, {side: dict(gate_active=bool(enabled), tcp_error_m=0.) for side in ("left", "right")}


@pytest.fixture(autouse=True)
def reset_fake_controller():
    FakeController.instances = []
    FakeController.shift = 0.


class ClockedEngine(DemoEngine):
    """Use deterministic host completion times without sleeping or hardware."""
    def process(self, sample):
        self.test_now = sample["now"]
        return super().process(sample)


def engine(mode="compliance"):
    obj = ClockedEngine(FakeEstimator(), CausalArmSampler(), mode=mode, arm="right",
                        lift_position=.3, controller_factory=FakeController)
    obj.test_now = 0.
    obj.clock = lambda: obj.test_now
    return obj


def packet(tick, *, state="hold", torque=None, qdot=None, q=None):
    torque = np.zeros(14) if torque is None else np.asarray(torque)
    velocity = np.zeros(14) if qdot is None else np.asarray(qdot)
    position = np.zeros(14) if q is None else np.asarray(q)
    return dict(now=tick*.01+.001, state=state, reference=np.zeros(14),
                frames={side: dict(received=tick*.01-.001, q=position[sl],
                                   qdot=velocity[sl], tau_motor=torque[sl])
                        for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14)))})


def warm(obj, bias=None, start=1, length=205):
    status = None
    for tick in range(start, start+length):
        status = obj.process(packet(tick, torque=bias))
    assert status["ready"]
    return status


def test_bias_is_frozen_and_signed_residual_controls_opposite_direction():
    obj = engine()
    bias = np.linspace(-.2, .3, 14)
    initial = warm(obj, bias)
    np.testing.assert_allclose(initial["bias_nm"], bias)
    delta = np.r_[np.zeros(7), np.arange(1., 8.)*.1]
    obj.process(packet(206, state="follow", torque=bias+delta))
    result = obj.process(packet(207, state="follow", torque=bias+delta))
    np.testing.assert_allclose(result["bias_nm"], bias)
    np.testing.assert_allclose(result["right"]["residual"], (bias+delta)[7:])
    assert result["right"]["raw_norm_nm"] == pytest.approx(np.linalg.norm((bias+delta)[7:]))
    assert result["right"]["corrected_norm_nm"] == pytest.approx(np.linalg.norm(delta[7:]))
    assert result["left"]["corrected_norm_nm"] == pytest.approx(0.)
    controller = obj.controller
    np.testing.assert_allclose(controller.steps[-1]["torque"], -delta)
    assert controller.steps[-1]["enabled"]
    assert controller.steps[-1]["time_s"] == pytest.approx(2.07)
    # A long sustained external effort never gets adapted away as a new bias.
    for tick in range(208, 430):
        result = obj.process(packet(tick, state="follow", torque=bias+delta))
    np.testing.assert_allclose(result["bias_nm"], bias)
    assert result["right"]["corrected_norm_nm"] == pytest.approx(np.linalg.norm(delta[7:]))


def rezeroing_engine():
    obj = ClockedEngine(FakeEstimator(), CausalArmSampler(), mode="compliance", arm="right",
                        lift_position=.3, controller_factory=FakeController, rezero_after_arming=True)
    obj.test_now, obj.clock = 0., lambda: obj.test_now
    return obj


def test_bias_is_retaken_after_arming_before_feedback_is_enabled():
    # Arming moves the reference to the measured posture; the arm sags by the
    # servo's standing error and the held torque steps (1.3 Nm, 2026-12-07).
    obj = rezeroing_engine()
    bias = np.linspace(-.2, .3, 14)
    warm(obj, bias)
    step = np.r_[np.zeros(7), 0., 1.3, np.zeros(5)]
    obj.process(packet(206, state="follow", torque=bias+step))  # Goal capture.
    controller = obj.controller
    for tick in range(207, 306):
        status = obj.process(packet(tick, state="follow", torque=bias+step))
        assert not controller.steps[-1]["enabled"]
        assert "bias is retaken" in status["reason"] and status["phase"] == "following"
        np.testing.assert_allclose(status["bias_nm"], bias)
    status = obj.process(packet(306, state="follow", torque=bias+step))  # The 100th grid.
    np.testing.assert_allclose(status["bias_nm"], bias+step)
    assert not controller.steps[-1]["enabled"] and status["settling_samples"] is None
    push = np.r_[np.zeros(7), 2., np.zeros(6)]
    status = obj.process(packet(307, state="follow", torque=bias+step+push))
    assert controller.steps[-1]["enabled"] and status["reason"] is None
    np.testing.assert_allclose(controller.steps[-1]["torque"], -push, atol=1e-12)
    assert status["right"]["corrected_norm_nm"] == pytest.approx(2.)
    # After that the bias is frozen again: a sustained push is never absorbed.
    for tick in range(308, 530):
        status = obj.process(packet(tick, state="follow", torque=bias+step+push))
    np.testing.assert_allclose(status["bias_nm"], bias+step)
    assert status["right"]["corrected_norm_nm"] == pytest.approx(2.)


def test_motion_after_arming_restarts_the_second_and_hold_abandons_it():
    obj = rezeroing_engine()
    warm(obj)
    obj.process(packet(206, state="follow"))
    for tick in range(207, 280):
        obj.process(packet(tick, state="follow"))
    status = obj.process(packet(280, state="follow", qdot=np.ones(14)*.03))
    assert status["settling_samples"] == 0
    for tick in range(281, 380):
        status = obj.process(packet(tick, state="follow", torque=np.ones(14)*.5))
    assert status["settling_samples"] == 99 and not obj.controller.steps[-1]["enabled"]
    # A drifting posture is not rest either, whatever the reported speed.
    for tick in range(380, 500):
        status = obj.process(packet(tick, state="follow", q=np.ones(14)*tick*.0001))
    assert status["settling_samples"] is not None
    np.testing.assert_allclose(status["bias_nm"], 0.)
    # Space: the unfinished capture is dropped; the next Enter starts a new one.
    status = obj.process(packet(500, state="hold"))
    assert status["settling_samples"] is None and status["reason"] is None
    np.testing.assert_allclose(status["bias_nm"], 0.)


def test_monitor_holds_reference_without_running_force_feedback():
    obj = engine("monitor")
    warm(obj)
    commanded = np.linspace(-.02, .02, 14)
    sample = packet(206, state="follow", torque=np.ones(14)*3)
    sample["reference"] = commanded
    result = obj.process(sample)
    np.testing.assert_array_equal(result["target"], commanded)
    assert not any(row["enabled"] for controller in FakeController.instances for row in controller.steps)
    assert result["right"]["raw_norm_nm"] == pytest.approx(3*np.sqrt(7))


def test_follow_starts_once_and_controller_steps_each_consumed_grid():
    obj = engine()
    warm(obj)
    obj.process(packet(206, state="follow"))
    controller = obj.controller
    starts = len(controller.starts)
    before = len(controller.steps)
    # At 2.081 s the worker drains both 2.07 and 2.08 grids using causal frames.
    obj.process(packet(208, state="follow"))
    assert obj.controller is controller
    assert len(controller.starts) == starts
    assert len(controller.steps) == before+2
    assert [row["time_s"] for row in controller.steps[-2:]] == pytest.approx([2.07, 2.08])


def test_every_grid_of_a_packet_is_kept_for_the_trace():
    obj = engine()
    warm(obj)
    obj.process(packet(206, state="follow"))
    assert len(obj.completed) == 1
    last = obj.process(packet(208, state="follow"))
    assert [row["time_s"] for row in obj.completed] == pytest.approx([2.07, 2.08])
    assert obj.completed[-1] is last


def test_failed_step_records_the_measurements_it_received():
    class Rejecting(FakeController):
        def step(self, q, qdot, torque, time_s, *, enabled, control_time_s):
            if enabled and time_s > 2.075:
                self.last_failure = dict(summary=" [right joint 6: A against B]", conflicts=[{}])
                raise RuntimeError("Owned IK rejected reference")
            return super().step(q, qdot, torque, time_s, enabled=enabled, control_time_s=control_time_s)

    obj = ClockedEngine(FakeEstimator(), CausalArmSampler(), mode="compliance", arm="right",
                        lift_position=.3, controller_factory=Rejecting)
    obj.test_now, obj.clock = 0., lambda: obj.test_now
    warm(obj)
    obj.process(packet(206, state="follow"))
    position, torque = np.linspace(.01, .14, 14), np.linspace(1., 14., 14)
    failing = packet(208, state="follow", q=position, torque=torque)
    with pytest.raises(RuntimeError, match="rejected") as raised:
        obj.process(failing)
    # The 2.07 s grid finished; the 2.08 s grid is the one that failed.
    assert [row["time_s"] for row in obj.completed] == pytest.approx([2.07])
    record = obj.fault_record(failing, raised.value)
    assert record["phase"] == "fault" and "rejected" in record["reason"]
    assert record["time_s"] == pytest.approx(2.08)
    np.testing.assert_allclose(record["q"], position)
    np.testing.assert_allclose(np.r_[record["left"]["residual"], record["right"]["residual"]], torque)
    assert record["ik_failure"]["conflicts"] and record["bias_nm"] is not None


def test_controller_constructs_and_warms_before_readiness_and_follow():
    obj = engine()
    assert obj.controller is not None
    assert not obj.controller_warmed
    first = obj.process(packet(1))
    assert not first["ready"]
    assert len(obj.controller.starts) == 1
    assert not obj.controller.steps
    second = obj.process(packet(2))
    assert second["controller_warmed"]
    assert not second["ready"]  # Stationary effort calibration still pending.
    assert len(obj.controller.steps) == 1
    assert not obj.controller.steps[0]["enabled"]
    warm(obj, start=3)
    before = len(obj.controller.steps)
    obj.process(packet(208, state="follow"))
    assert obj.controller.starts[-1][-1]  # Reacquire the measured fixed goal.
    assert len(obj.controller.steps) == before  # First follow only acquires.


def test_slow_controller_completion_cannot_publish_active_target():
    obj = engine()
    warm(obj)
    obj.clock = lambda: obj.test_now + .05
    with pytest.raises(ValueError, match="40 ms"):
        obj.process(packet(206, state="follow"))


def test_motion_restarts_stationary_bias_capture():
    obj = engine("monitor")
    for tick in range(1, 130):
        status = obj.process(packet(tick))
    assert status["calibration_samples"] > 100
    status = obj.process(packet(130, qdot=np.ones(14)*.03))
    assert not status["ready"]
    assert status["calibration_samples"] == 0
    for tick in range(131, 320):
        status = obj.process(packet(tick))
    assert not status["ready"]
    for tick in range(320, 332):
        status = obj.process(packet(tick))
    assert status["ready"]


def test_position_drift_prevents_bias_capture_even_with_zero_reported_velocity():
    obj = engine("monitor")
    for tick in range(1, 240):
        status = obj.process(packet(tick, q=np.ones(14)*tick*.0001))
    assert not status["ready"]
    assert obj.bias is None


def test_active_history_gap_faults_instead_of_reusing_old_prediction():
    obj = engine()
    warm(obj)
    obj.process(packet(206, state="follow"))
    with pytest.raises(ValueError, match="history interrupted"):
        obj.process(packet(220, state="follow"))


def test_hold_history_gap_rewarms_without_recalibrating_frozen_bias():
    obj = engine("monitor")
    bias = np.ones(14)*.25
    warm(obj, bias)
    gap = obj.process(packet(220, torque=np.ones(14)*2))
    assert not gap["ready"]
    np.testing.assert_allclose(gap["bias_nm"], bias)
    after = obj.process(packet(221, torque=np.ones(14)*2))
    assert after["ready"]
    np.testing.assert_allclose(after["bias_nm"], bias)


def test_compliance_refuses_follow_before_ready_and_rejects_reviewed_bound_violation():
    obj = engine()
    with pytest.raises(ValueError, match="history|calibration"):
        obj.process(packet(1, state="follow"))
    obj = engine()
    warm(obj)
    FakeController.shift = .05
    obj.process(packet(206, state="follow"))
    sample = packet(207, state="follow")
    sample["bounds"] = {side: dict(low=np.full(7, -.01), high=np.full(7, .01))
                        for side in ("left", "right")}
    with pytest.raises(ValueError, match="bounds"):
        obj.process(sample)


class Mapping:
    sha256 = "test-mapping"

    def __init__(self):
        self.seen = []

    def arm_state(self, side, position, velocity):
        return np.array(position, dtype=float), np.array(velocity, dtype=float)

    def arm_effort(self, side, value):
        self.seen.append((side, np.array(value, copy=True)))
        return np.asarray(value)[::-1]*(1 if side == "left" else -1)


def source():
    # Exercise the adapter independently of process creation and any SDK import.
    obj = PositionStreamSource.__new__(PositionStreamSource)
    obj.mapping, obj.clock = Mapping(), lambda: 1.
    obj.mode, obj.arm = "monitor", "right"
    obj.incoming, obj.outgoing = Queue(1), Queue(8)
    obj.stopped = threading.Event()
    obj.last = obj.fault = None
    obj.state, obj.bounds, obj.metadata = "hold", {}, {}
    obj.generation, obj.changed_at, obj.reference = 0, None, None
    obj.pending, obj.recent = [{side: deque(maxlen=16) for side in ("left", "right")} for _ in range(2)]
    obj.started = False
    return obj


def feedback():
    return {side: dict(q=np.full(7, i+.1), qdot=np.full(7, i+.2), row=dict(
        received=.99, timestamp={"s": 0, "ns": 990000000}, effort_sdk_nm=np.arange(7)+i))
        for i, side in enumerate(("left", "right"))}


def test_source_maps_effort_for_each_arm_and_preserves_measured_positions():
    obj = source()
    frames = feedback()
    obj.on_feedback(frames, now=1., reference=np.zeros(14), state="hold")
    data = obj.incoming.get_nowait()
    assert [row[0] for row in obj.mapping.seen] == ["left", "right"]
    np.testing.assert_array_equal(data["frames"]["left"]["tau_motor"], np.arange(7)[::-1])
    np.testing.assert_array_equal(data["frames"]["right"]["tau_motor"], -(np.arange(7)+1)[::-1])
    np.testing.assert_array_equal(data["frames"]["left"]["q"], frames["left"]["q"])
    frames["left"]["q"][:] = 999
    assert np.all(data["frames"]["left"]["q"] == .1)


def test_source_missing_effort_or_arm_fails_without_zero_fill():
    obj = source()
    frames = feedback()
    frames["left"]["row"]["effort_sdk_nm"] = None
    with pytest.raises(ValueError, match="missing measured"):
        obj.on_feedback(frames, now=1., reference=None, state="hold")
    assert obj.incoming.empty()
    with pytest.raises(ValueError, match="Both physical"):
        obj.on_feedback({"right": frames["right"]}, now=1., reference=None, state="hold")


def test_reference_requires_readiness_and_active_age_limit_is_latched():
    obj = source()
    assert obj.latest() is None
    obj.last = dict(time_s=.98, ready=False, target=np.ones(14))
    assert obj.latest() is None
    obj.last["ready"] = True
    obj.state = "follow"
    sample = obj.latest()
    np.testing.assert_array_equal(sample.positions, np.ones(14))
    obj.clock = lambda: 1.06
    expired = obj.latest()
    assert expired.fault and "75 ms" in expired.fault
    obj.last["time_s"] = 1.06
    assert obj.latest().fault  # Fresh results cannot clear the latched fault.
    assert obj.snapshot()["phase"] == "fault"


def test_future_result_faults_and_stale_snapshot_is_not_ready():
    obj = source()
    obj.state = "follow"
    obj.last = dict(time_s=1.01, ready=True, target=np.ones(14))
    assert "future" in obj.latest().fault
    obj = source()
    obj.last = dict(time_s=.9, ready=True, target=np.ones(14), phase="ready")
    result = obj.snapshot()
    assert not result["ready"]
    assert result["phase"] == "stale"


@pytest.mark.parametrize("age,fresh", [(-.001, False), (0., True), (.074, True), (.076, False)])
def test_snapshot_marks_aged_evidence_stale_without_changing_bias_or_last_result(age, fresh):
    obj = source()
    bias = np.linspace(.1, .4, 14)
    obj.last = dict(time_s=1.-age, ready=True, phase="ready", reason=None,
                    target=np.zeros(14), bias_nm=bias.copy())
    snapshot = obj.snapshot()
    assert snapshot["estimator_age_s"] == pytest.approx(age)
    assert snapshot["ready"] is fresh
    assert snapshot["phase"] == ("ready" if fresh else "stale")
    assert snapshot["reason"] == (None if fresh else "Waiting for fresh model feedback")
    np.testing.assert_array_equal(snapshot["bias_nm"], bias)
    # A display snapshot does not rewrite the timestamp or history evidence.
    assert obj.last["ready"] and obj.last["phase"] == "ready"
    assert obj.last["time_s"] == 1.-age


def test_generation_fence_holds_actual_issued_reference_until_worker_acknowledges():
    obj = source()
    previous_worker_target = np.ones(14)*.04
    issued_reference = np.ones(14)*.02
    obj.last = dict(time_s=.99, ready=True, generation=0, target=previous_worker_target)
    obj.on_feedback(feedback(), now=1., reference=issued_reference, state="follow")
    assert obj.generation == 1
    assert obj.incoming.get_nowait()["generation"] == 1
    pending = obj.latest()
    np.testing.assert_array_equal(pending.positions, issued_reference)
    assert pending.time_s == .99  # Transition must not make old inference fresh.
    obj.last["generation"] = 1
    np.testing.assert_array_equal(obj.latest().positions, previous_worker_target)
    obj.on_feedback(feedback(), now=1., reference=issued_reference, state="hold")
    assert obj.generation == 2
    np.testing.assert_array_equal(obj.latest().positions, issued_reference)


def test_fresh_old_generation_cannot_mask_follow_ack_deadline():
    obj = source()
    obj.last = dict(time_s=.99, ready=True, generation=0, target=np.ones(14)*.04)
    obj.on_feedback(feedback(), now=1., reference=np.zeros(14), state="follow")
    obj.clock = lambda: 1.08
    obj.last["time_s"] = 1.07  # Fresh samples from old hold do not acknowledge follow.
    assert "acknowledge" in obj.latest().fault


def test_worker_fault_takes_precedence_over_a_queued_ready_sample():
    obj = source()
    obj.outgoing.put(dict(kind="sample", data=dict(time_s=.99, ready=True, target=np.ones(14))))
    obj.outgoing.put(dict(kind="fault", reason="inference failed"))
    assert obj.latest().fault == "inference failed"
    assert not obj.snapshot()["ready"]


def test_session_start_requires_both_arms_and_detaches_bounds():
    obj = source()
    one = dict(low=np.full(7, -1.), high=np.ones(7))
    with pytest.raises(ValueError, match="both arms"):
        obj.on_session_start({"left": one}, obj.mapping)
    obj.on_session_start({"left": one, "right": one}, obj.mapping)
    one["low"][:] = -99
    assert np.all(obj.bounds["left"]["low"] == -1)
    mismatched_mapping = Mapping()
    mismatched_mapping.sha256 = "different-mapping"
    with pytest.raises(ValueError, match="mapping revisions"):
        obj.on_session_start({"left": one, "right": one}, mismatched_mapping)


def telemetry_run(*, every_frame, drop=0, period=.0125, seconds=20.):
    """250 Hz frames, the right arm 0.36 ms after the left, read by a slower control loop."""
    obj, worker = source(), engine("monitor")
    frames = {"left": 0., "right": .00036}
    newest, fills, now, tick = {}, [], .1, 0
    while now < seconds:
        now, tick = now+period, tick+1
        for side in frames:
            while frames[side] <= now:
                newest[side] = dict(received=frames[side], pos=np.zeros(7), vel=np.zeros(7), effort_sdk_nm=np.ones(7))
                if every_frame:
                    obj.on_frame(side, newest[side])
                frames[side] += .004
        obj.on_feedback({side: dict(row=row, q=row["pos"], qdot=row["vel"]) for side, row in newest.items()},
                        now=now, reference=None, state="hold")
        if drop and tick % drop == 0:
            obj.incoming.get_nowait()  # The worker never sees this packet.
            continue
        status = worker.process(obj.incoming.get_nowait())
        if status is not None:
            fills.append(status["history_fill"])
    return np.array(fills), worker.estimator.calls


# The second case is the timing of an executing session.
@pytest.mark.parametrize("period", [.0125, .0107])
def test_control_loop_rate_does_not_interrupt_the_model_history(period):
    fills, calls = telemetry_run(every_frame=True, period=period)
    np.testing.assert_allclose(np.diff(calls), .01, atol=1e-6)
    assert np.all(fills[2:] == FakeEstimator.history)
    # The reason for on_frame: only the frames the loop reads leave gaps.
    _, calls = telemetry_run(every_frame=False, period=period)
    assert np.sum(np.diff(calls) > .011) > 100


def test_dropped_worker_packet_does_not_lose_its_frames():
    _, calls = telemetry_run(every_frame=True, drop=7)
    np.testing.assert_allclose(np.diff(calls), .01, atol=1e-6)


def test_frames_are_kept_once_in_order_and_never_past_the_validated_one():
    obj = source()
    def row(received, value):
        return dict(received=received, pos=np.full(7, value), vel=np.full(7, -value), effort_sdk_nm=np.ones(7))
    obj.on_frame("left", None)
    for received in (.980, .984, .988, .992):
        obj.on_frame("left", row(received, received))
    frames = feedback()
    frames["left"] = dict(row=row(.988, .988), q=np.full(7, .988), qdot=np.full(7, -.988))
    obj.on_feedback(frames, now=.995, reference=None, state="hold")
    data = obj.incoming.get_nowait()
    np.testing.assert_allclose(data["recent"]["left"][:, 0], [.980, .984, .988])
    np.testing.assert_allclose(data["recent"]["left"][:, 1:8], data["recent"]["left"][:, :1].repeat(7, 1))
    assert data["frames"]["left"]["received"] == .988
    obj.on_frame("left", row(.996, .996))
    frames["left"] = dict(row=row(.996, .996), q=np.full(7, .996), qdot=np.full(7, -.996))
    obj.on_feedback(frames, now=1., reference=None, state="hold")
    np.testing.assert_allclose(obj.incoming.get_nowait()["recent"]["left"][:, 0], [.980, .984, .988, .992, .996])
    bad = row(.998, .998)
    bad["effort_sdk_nm"] = None
    obj.on_frame("left", bad)
    frames["left"] = dict(row=row(1., 1.), q=np.ones(7), qdot=-np.ones(7))
    with pytest.raises(ValueError, match="missing measured"):
        obj.on_feedback(frames, now=1.001, reference=None, state="hold")


def test_worker_priority_request_reports_what_the_system_granted():
    import sys
    import threading
    from hexfellow_deploy.next.hardware_runtime import prioritise_worker_thread
    seen = {}
    # A throwaway thread, so the test runner keeps ordinary scheduling.
    thread = threading.Thread(target=lambda: seen.update(prioritise_worker_thread()))
    thread.start()
    thread.join()
    assert seen["realtime_guarantee"] is False
    if sys.platform == "darwin":
        assert seen["policy"] == "macos_time_constraint" and "refused" not in seen
    else:
        assert seen == dict(policy="ordinary", realtime_guarantee=False)
