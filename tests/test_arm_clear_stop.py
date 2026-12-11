"""The operator-requested timeout clearing against a simulated controller. No socket is opened."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

pb = pytest.importorskip('hex_device.generated.public_api_down_pb2')
from hexfellow_deploy.robotics.hardware import manual_release
from hexfellow_deploy.robotics.hardware.arm_clear_stop import (ClearStopGate, clear_session, clear_stop_api_type,
                                                               CLEAR_TIMEOUT_S)
from test_arm_calibration import calibrate, initialize, keep_alive, targets


def stop(category=5, clearable=True):
    return dict(reason='reported', category=category, is_remotely_clearable=clearable)


def clear(value=True):
    packet = pb.APIDown()
    packet.arm_command.arm_shared_command.clear_parking_stop = value
    return packet


def enter_stop():
    packet = pb.APIDown()
    packet.arm_command.arm_shared_command.enter_parking_stop.SetInParent()
    return packet


class Arm:
    """One stopped controller. ``effects`` are applied by the clear command, ``before`` just ahead of it."""

    def __init__(self, before=None, **effects):
        self.now, self.holder, self.parking = 100., 0, stop()
        self.pos, self.vel = np.array([.02, 1.55, -1.53, .02, 0., .32, 0.]), np.zeros(7)
        self.motors, self.stopped, self.alive, self.frozen = ['normal']*7, False, True, None
        self.before, self.effects = before or {}, effects or dict(parking=None)
        self.gate, self.wire, self.events = ClearStopGate(), [], []

    def read(self):
        return dict(received=self.now if self.frozen is None else self.frozen, pos=self.pos.tolist(), vel=self.vel.tolist(),
                    parking_stop=self.parking, motor_states=self.motors, calibrated=True,
                    session_holder=self.holder, mine=7, initialized=False)

    def send(self):
        for name, value in self.before.items():
            setattr(self, name, value)
        # What the SDK would send along with it must not get out either.
        for packet in (initialize(True), calibrate(), keep_alive(), clear(), clear(), targets('brake', True)):
            if self.gate.filter(packet) is not None:
                self.wire.append(packet)
                for name, value in self.effects.items():
                    setattr(self, name, value)

    def sleep(self, seconds):
        self.now += seconds

    def run(self):
        error = clear_session(SimpleNamespace(), self, self.gate, self.send, lambda: self.stopped,
                              lambda: self.now if self.alive else 0., lambda event, **details: self.events.append((event, details)),
                              clock=lambda: self.now, sleep=self.sleep)
        self.names = [name for name, _ in self.events]
        return error


@pytest.fixture(autouse=True)
def identity(monkeypatch):
    names = tuple(f'joint_{i}' for i in range(1, 8))
    monkeypatch.setattr(manual_release, '_device_identity', lambda device: (names, np.full(7, -3.), np.full(7, 3.)))


def test_sends_one_clear_command_and_nothing_else():
    arm = Arm()
    assert arm.run() is None
    assert arm.wire == [clear()]
    assert arm.names == ['clearing', 'cleared'] and dict(arm.events)['cleared'] == dict(max_change_rad=0.)


# E-stop button, motor fault, battery, gamepad, unknown, limit switch, BMS, broadcast E-stop
@pytest.mark.parametrize('category', [0, 1, 2, 3, 4, 6, 7, 8, -1])
def test_every_other_stop_is_left_alone(category):
    arm = Arm()
    arm.parking = stop(category)
    assert 'Only a communication timeout' in arm.run() and arm.wire == []


@pytest.mark.parametrize('state', [
    dict(parking=None), dict(parking=stop(clearable=False)), dict(holder=3), dict(vel=np.full(7, .2)),
    dict(motors=['normal']*6+['error']), dict(motors=None), dict(stopped=True),
    dict(alive=False), dict(frozen=99.)])
def test_an_arm_that_is_not_free_healthy_and_at_rest_gets_nothing(state):
    for when in ('from the start', 'after the checks'):
        arm = Arm(before=state if when == 'after the checks' else None)
        if when == 'from the start':
            for name, value in state.items():
                setattr(arm, name, value)
        assert arm.run() and arm.wire == [] and not arm.gate.sent and 'cleared' not in arm.names


def test_an_arm_that_timed_out_past_a_limit_is_cleared_so_it_can_be_released():
    arm = Arm()
    arm.pos = arm.pos.copy()
    arm.pos[1] = -3.04  # the identity fixture's limits are +-3 rad
    assert arm.run() is None
    assert arm.wire == [clear()] and arm.names == ['clearing', 'cleared']


def test_an_estop_pressed_after_the_checks_is_not_cleared():
    arm = Arm(before=dict(parking=stop(0, False)))
    assert 'Only a communication timeout' in arm.run() and arm.wire == []


@pytest.mark.parametrize('effects,reason', [
    (dict(parking=stop()), 'Still stopped'),
    (dict(parking=stop(0)), 'another stop'),
    (dict(parking=None, motors=['error']*7), 'motor_states'),
    (dict(parking=None, pos=np.array([.02, 1.60, -1.53, .02, 0., .32, 0.])), r'J2 by \+2.86 deg'),
    (dict(parking=None, vel=np.full(7, .3)), 'moved'),
])
def test_anything_but_a_quiet_clear_is_reported(effects, reason):
    arm = Arm(**effects)
    with pytest.raises(AssertionError, match=reason):
        raise AssertionError(arm.run())
    assert len(arm.wire) == 1 and 'cleared' not in arm.names


def test_feedback_that_never_returns_is_not_a_clear():
    arm = Arm(parking=None, frozen=99.)
    assert 'Still stopped' in arm.run()
    assert arm.now-100. == pytest.approx(CLEAR_TIMEOUT_S, abs=.1)


def test_the_gate_is_closed_before_and_after():
    arm = Arm()
    blocked = (clear(), clear(False), enter_stop(), initialize(True), initialize(False), calibrate(), keep_alive(),
               targets('torque', 0.), targets('position', 1), targets('brake', True))
    assert all(arm.gate.filter(packet) is None for packet in blocked)
    arm.run()
    assert all(arm.gate.filter(packet) is None for packet in blocked)
    gate = ClearStopGate()
    gate.open(lambda: None)
    assert all(gate.filter(packet) is None for packet in blocked[1:]) and not gate.sent


def test_the_connection_runs_no_sdk_task():
    class Base:
        sent = []
        async def _send_down_message(self, data): self.sent.append(data)
        async def _device_periodic_runner(self, device_id): raise AssertionError('SDK periodic task ran')
    gate = ClearStopGate()
    api = clear_stop_api_type(Base, gate)()
    asyncio.run(api._device_periodic_runner(1))
    asyncio.run(api._send_down_message(clear()))
    assert Base.sent == []
    gate.open(lambda: None)
    asyncio.run(api._send_down_message(clear()))
    assert Base.sent == [clear()]
