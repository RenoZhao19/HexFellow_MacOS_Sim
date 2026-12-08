"""Hardware demo worker/source contracts with no devices or learned accuracy claim."""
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
