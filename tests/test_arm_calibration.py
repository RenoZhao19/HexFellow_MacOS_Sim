"""The operator-requested arm calibration against a simulated controller. No socket is opened."""
from types import SimpleNamespace

import numpy as np
import pytest

pb = pytest.importorskip('hex_device.generated.public_api_down_pb2')
from hexfellow_deploy.robotics.hardware import manual_release
from hexfellow_deploy.robotics.hardware.arm_calibration import CalibrationGate, calibration_session
from hexfellow_deploy.robotics.hardware.manual_release import ZeroTorqueGate, release_session

COMMANDS = SimpleNamespace(TORQUE='torque', BRAKE='brake')


def targets(mode, value):
    packet = pb.APIDown()
    for _ in range(7):
        setattr(packet.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets.targets.add(), mode, value)
    return packet


def keep_alive():
    packet = pb.APIDown()
    packet.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets.SetInParent()
    return packet


def calibrate():
    packet = pb.APIDown()
    packet.arm_command.arm_exclusive_command.calibrate = True
    return packet


def initialize(value):
    packet = pb.APIDown()
    packet.arm_command.arm_exclusive_command.api_control_initialize = value
    return packet


class Arm:
    """One controller and the SDK's periodic sender, advanced by every sleep."""

    def __init__(self, gate_type=CalibrationGate, calibrated=False, needs=3, **faults):
        self.now, self.calibrated, self.needs, self.faults = 100., calibrated, needs, faults
        self.pos, self.vel = np.array([.02, 1.55, -1.53, .02, 0., .32, 0.]), np.zeros(7)
        self.holder, self.command, self.init, self.wire, self.events = 0, None, None, [], []
        self.parking, self.stop, self.alive = None, False, True
        self.gate = gate_type(self.heartbeat, lambda: self.stop, lambda: self.now)

    # SDK device
    def start(self): self.init = True
    def stop_(self): self.init = False
    def command_timeout_check(self, on): assert on
    def motor_command(self, kind, values): self.command = targets(kind, values[0])

    # telemetry
    def read(self):
        return dict(received=self.now, pos=self.pos.tolist(), vel=self.vel.tolist(), parking_stop=self.parking,
                    motor_states=['normal']*7, calibrated=self.calibrated, session_holder=self.holder, mine=7,
                    initialized=self.holder == 7)

    def heartbeat(self):
        return self.now if self.alive else 0.

    def send(self, packet):
        allowed = self.gate.filter(packet)
        if allowed is None:
            return
        exclusive = allowed.arm_command.arm_exclusive_command
        kind = exclusive.WhichOneof('exclusive_command')
        if kind == 'api_control_initialize':
            self.holder = 7 if exclusive.api_control_initialize else 0
        elif kind == 'calibrate':
            count = self.wire.count('calibrate')+1
            if self.needs is not None and count >= self.needs:
                self.calibrated = True
            for name, value in self.faults.items():
                setattr(self, name, value)
        else:
            modes = {t.WhichOneof('target') for t in exclusive.arm_api_control_command.motor_targets.targets}
            kind = modes.pop() if modes else 'empty'
        self.wire.append(kind)

    def sleep(self, seconds):
        self.now += seconds
        if self.init is not None:
            self.send(initialize(self.init))
            self.init = None
        if self.holder != 7:
            return
        self.send(calibrate() if not self.calibrated else keep_alive() if self.command is None else self.command)

    def run(self, session=calibration_session):
        device = SimpleNamespace(start=self.start, stop=self.stop_, command_timeout_check=self.command_timeout_check,
                                 motor_command=self.motor_command)
        def record(event, **details):
            self.events.append((event, details))
        error = session(device, self, self.gate, COMMANDS, lambda: self.stop, self.heartbeat, record,
                        clock=lambda: self.now, sleep=self.sleep)
        self.names = [name for name, _ in self.events if name != 'sample']
        return error


@pytest.fixture(autouse=True)
def identity(monkeypatch):
    names = tuple(f'joint_{i}' for i in range(1, 8))
    monkeypatch.setattr(manual_release, '_device_identity', lambda device: (names, np.full(7, -3.), np.full(7, 3.)))


def test_calibrates_without_a_motor_target_then_brakes_and_releases():
    arm = Arm()
    assert arm.run() is None
    assert arm.names == ['initializing', 'active', 'calibrated', 'stopping', 'stopped']
    assert arm.wire[0] == 'api_control_initialize' and arm.wire[-1] == 'api_control_initialize' and arm.holder == 0
    assert arm.wire.count('calibrate') == arm.needs
    assert set(arm.wire) == {'api_control_initialize', 'calibrate', 'empty', 'brake'}
    assert dict(arm.events)['calibrated'] == dict(max_change_rad=0.)


def test_a_calibrated_arm_is_left_alone():
    arm = Arm(calibrated=True)
    assert 'already calibrated' in arm.run()
    assert arm.wire == [] and 'stopping' not in arm.names


@pytest.mark.parametrize('state', [dict(holder=3), dict(parking='stop'), dict(vel=np.full(7, .2))])
def test_an_arm_that_is_not_free_healthy_and_at_rest_gets_nothing(state):
    arm = Arm()
    for name, value in state.items():
        setattr(arm, name, value)
    assert arm.run() and arm.wire == []


@pytest.mark.parametrize('faults,reason', [
    (dict(pos=np.array([.02, 1.55, -1.53, .02, 0., .35, 0.])), r'J6 by \+1.72 deg'),
    (dict(pos=np.zeros(7)), 'mechanical zero'),
    (dict(stop=True), 'stopped|Stopped'),
    (dict(alive=False), 'heartbeat|watchdog'),
    (dict(parking='limit'), 'parking_stop'),
])
def test_motion_stop_and_faults_end_it_at_once(faults, reason):
    arm = Arm(needs=None, **faults)
    with pytest.raises(AssertionError, match=reason):
        raise AssertionError(arm.run())
    assert arm.wire.count('calibrate') == 1
    # The SDK keeps asking to calibrate; the arm is braked instead.
    assert 'brake' in arm.wire and arm.wire[-1] == 'api_control_initialize'
    assert arm.names[-2:] == ['stopping', 'stopped'] and 'calibrated' not in arm.names


def test_a_changed_reading_is_reported_even_when_the_controller_is_satisfied():
    arm = Arm(needs=1, pos=np.zeros(7))
    assert 'calibrated=True' in arm.run() and 'calibrated' not in arm.names


def test_it_gives_up():
    arm = Arm(needs=None)
    assert 'Still not calibrated' in arm.run()
    assert arm.names[-1] == 'stopped' and arm.holder == 0


def test_the_gate_passes_nothing_else():
    arm = Arm()
    gate = arm.gate
    assert gate.filter(calibrate()) is None  # before control is taken
    for packet in (targets('torque', 0.), targets('position', 1), initialize(True)):
        gate.phase, gate.owned, gate.deadline, gate.fault = 'active', True, 1e9, None
        assert gate.filter(packet) is None and gate.phase == 'stopping' and gate.fault


def test_every_other_session_still_blocks_calibration():
    arm = Arm(gate_type=ZeroTorqueGate)
    assert 'calibrated=False' in arm.run(release_session)
    assert arm.wire == []
    arm = Arm(gate_type=ZeroTorqueGate, calibrated=True)
    arm.gate.phase, arm.gate.owned, arm.gate.deadline = 'active', True, 1e9
    assert arm.gate.filter(calibrate()) is None and arm.gate.phase == 'stopping'


def test_release_is_unchanged_by_sharing_its_start_and_stop():
    arm = Arm(gate_type=ZeroTorqueGate, calibrated=True)
    sleep = arm.sleep
    def until(seconds):
        sleep(seconds)
        arm.stop = arm.now > 101.
    arm.sleep = until
    arm.run(release_session)
    assert 'torque' in arm.wire and 'brake' in arm.wire and 'calibrate' not in arm.wire
    assert arm.wire[-1] == 'api_control_initialize' and arm.names[-1] == 'stopped' and arm.holder == 0


def released_until(arm, time_s):
    sleep = arm.sleep
    def until(seconds):
        sleep(seconds)
        arm.stop = arm.now > time_s
    arm.sleep = until
    return arm.run(release_session)


def test_an_arm_stopped_past_a_limit_can_still_be_released_to_carry_it_back():
    arm = Arm(gate_type=ZeroTorqueGate, calibrated=True)
    arm.pos[1] = -3.04  # the identity fixture's limits are +-3 rad
    assert released_until(arm, 101.) is None
    assert arm.names == ['precheck', 'outside_limits', 'initializing', 'active', 'stopping', 'stopped']
    assert dict(arm.events)['outside_limits'] == dict(sdk_positions=arm.pos.tolist(), lower_rad=[-3.]*7, upper_rad=[3.]*7)
    assert set(arm.wire) == {'api_control_initialize', 'empty', 'torque', 'brake'} and arm.holder == 0
    # Nothing else about the start is relaxed there.
    for fault in (dict(vel=np.full(7, .1)), dict(holder=3), dict(calibrated=False)):
        arm = Arm(gate_type=ZeroTorqueGate, calibrated=True)
        arm.pos[1] = -3.04
        for name, value in fault.items():
            setattr(arm, name, value)
        assert released_until(arm, 101.) and arm.wire == []


def test_an_arm_within_its_limits_is_released_without_a_limit_report():
    arm = Arm(gate_type=ZeroTorqueGate, calibrated=True)
    assert released_until(arm, 101.) is None and 'outside_limits' not in arm.names


def test_an_uncalibrated_arm_past_a_limit_is_calibrated_where_it_is():
    arm = Arm()
    arm.pos[1] = -3.04
    assert arm.run() is None
    assert arm.names == ['initializing', 'active', 'calibrated', 'stopping', 'stopped'] and arm.holder == 0
    assert set(arm.wire) == {'api_control_initialize', 'calibrate', 'empty', 'brake'}
    # A reading that changes while it calibrates still stops it.
    arm = Arm(pos=np.array([.02, -3.10, -1.53, .02, 0., .32, 0.]))
    arm.pos[1] = -3.04
    assert 'moved' in arm.run() and arm.names[-1] == 'stopped'
