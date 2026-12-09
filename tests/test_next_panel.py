"""Control panel logic with fake processes. No socket, robot or serial port is opened."""
import io
import json
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import next_panel
from hexfellow_deploy.robotics.hardware import arm_checks
from hexfellow_deploy.robotics.hardware.manual_release import ZeroTorqueGate

MAPPING = ROOT/'robot_resources/config/hardware/hexfellow_gp80_highspeed_both_j6.json'
URLS = dict(left='ws://left', right='ws://right', lift='ws://lift')
TELEOP = dict(action='teleop', arms='both', max_speed=.3, max_accel=.5, align_j6_deg=25, align_j7_deg=10, confirmed=True)


class FakeChild:
    def __init__(self, command, on_event, on_exit=lambda child: None, present=None):
        self.command, self.on_event, self.on_exit, self.present = command, on_event, on_exit, present
        self.alive, self.sent, self.log = True, [], ['last words']
        FakeChild.last = self

    def send(self, text):
        self.sent.append(text)

    def exit(self):
        self.on_exit(self)
        self.alive = False


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.setattr(next_panel, 'Child', FakeChild)
    monkeypatch.setattr(next_panel, 'ROOT', tmp_path)
    args = SimpleNamespace(recordings=tmp_path, mapping=MAPPING, left_url=None, right_url=None, theta_url=None,
                           settings={}, panel_config=tmp_path/'panel.json')
    return next_panel.Panel(args, [dict(index=0, data_path='/nowhere/next_data.npz')], None, None)


def connect(panel, **urls):
    panel.connection.urls = urls or dict(URLS)
    panel.use(panel.connection.urls)


def test_discovery_output_is_read_per_interface():
    assert next_panel.parse_interfaces(
        'lo0: flags=8049<UP,RUNNING> mtu 1\n\tinet6 fe80::1%lo0\nen7: flags=8863<UP,RUNNING> mtu 1500\n'
        '\tinet6 fe80::18%en7 scopeid 0x1b\n\tstatus: active\nen0: flags=8863<UP> mtu 1500\n\tstatus: inactive\n'
    ) == dict(en7=dict(active=True, ipv6=True), en0=dict(active=False, ipv6=False))
    browse = ('Timestamp     A/R    Flags  if Domain               Service Type         Instance Name\n'
              '15:54:13.503  Add        3  27 local.               _hexfellow._tcp.     hexfellow-arm\n'
              '15:54:13.503  Add        3  14 local.               _hexfellow._tcp.     hexfellow-wifi\n'
              '15:54:13.503  Add        2  27 local.               _hexfellow._tcp.     hexfellow-gone\n'
              '15:54:13.900  Rmv        0  27 local.               _hexfellow._tcp.     hexfellow-gone\n')
    assert next_panel.parse_browse(browse, 27) == ['hexfellow-arm']
    resolve = ('Timestamp     A/R  Flags         IF  Hostname                  Address                                      TTL\n'
               '15:54:15.871  Add  40000002      27  hexfellow-arm.local.      FE80:0000:0000:0000:0200:00FF:FE00:0001%en7  120\n')
    assert next_panel.parse_resolve(resolve, 27) == 'fe80::200:ff:fe00:1'
    assert next_panel.parse_resolve(resolve, 14) is None


def test_a_command_that_never_ends_still_gives_its_output():
    assert next_panel.run_text(['sh', '-c', 'echo found; sleep 5'], .5) == 'found\n'
    with pytest.raises(ValueError):
        next_panel.run_text(['no-such-program'], 1.)


def test_endpoints_are_validated_and_scoped():
    assert next_panel.endpoint(dict(address='fe80::1%en7 ', port='9439'), 'left') == dict(address='fe80::1', port=9439)
    for bad in (dict(address='$(reboot)', port=1), dict(address='fe80::1', port=0), dict(address='fe80::1'), {}):
        with pytest.raises(ValueError, match='left arm'):
            next_panel.endpoint(bad, 'left')
    interface, index = next_panel.socket.if_nameindex()[0][::-1]
    assert next_panel.endpoint_url(dict(address='fe80::1', port=9439), interface) == f'ws://[fe80::1%{index}]:9439'
    assert next_panel.endpoint_url(dict(address='10.0.0.2', port=8439), interface) == 'ws://10.0.0.2:8439'


def check(panel, monkeypatch, refused=(), **devices):
    """Run a connection check in which ``refused`` roles have no open port."""
    class Probe(FakeChild):
        def __init__(self, command, on_event, *args):
            super().__init__(command, on_event)
            self.ended = threading.Event()
            for role, ok in devices.items():
                if f'--{role}' in command:
                    on_event(dict(event='endpoint', name=role, ok=ok))
            self.ended.set()
            self.alive = False
    monkeypatch.setattr(next_panel, 'Child', Probe)
    monkeypatch.setattr(next_panel.socket, 'if_nametoindex', lambda name: 27)
    ports = dict(right=8439, left=9439, lift=8438)
    monkeypatch.setattr(next_panel, 'check_ping', lambda *args: dict(ok=True, ms=1.))
    monkeypatch.setattr(next_panel, 'check_port', lambda address, port, interface: dict(
        ok=port not in [ports[role] for role in refused]))
    panel.submit(dict(action='check', interface='en7', endpoints={
        role: dict(address='fe80::1', port=port) for role, port in ports.items()}))
    panel.connection.worker.join(5)


def test_connection_is_usable_only_after_check_and_confirmation(panel, monkeypatch):
    with pytest.raises(ValueError, match='connection check'):
        panel.submit(dict(action='confirm'))
    with pytest.raises(ValueError, match='Connection'):
        panel.record('check', 0, False)
    check(panel, monkeypatch, left=True, right=True, lift=True)
    assert panel.args.left_url is None
    panel.submit(dict(action='confirm'))
    assert panel.args.left_url == 'ws://[fe80::1%27]:9439'
    assert panel.args.right_url == 'ws://[fe80::1%27]:8439'
    assert panel.args.theta_url == 'ws://[fe80::1%27]:8438'
    saved = json.loads((panel.args.panel_config).read_text())
    assert saved['interface'] == 'en7' and saved['endpoints']['left'] == dict(address='fe80::1', port=9439)
    # A new check withdraws the confirmation; a failed one cannot be confirmed.
    check(panel, monkeypatch, refused=('left',), right=True, lift=True)
    assert panel.args.left_url is None and 'left arm' in panel.connection.status()['error']
    with pytest.raises(ValueError):
        panel.submit(dict(action='confirm'))


@pytest.mark.parametrize('settings,asked', [
    (dict(arm_host='hexfellow-a', lift_host='hexfellow-l'), None),
    (dict(arm_host='hexfellow-a'), ['b', 'l']),
    ({}, ['a', 'b', 'l'])])
def test_scan_does_not_tell_controllers_apart_by_their_ports(panel, monkeypatch, settings, asked):
    """On the robot the arm, base and lift controllers all listen on 8439 and 9439."""
    hosts, roles = dict(a='fe80::a', b='fe80::b', l='fe80::c'), dict(a='arms', b=None, l='lift')
    urls = {f'ws://[{address}%27]:8439': name for name, address in hosts.items()}
    monkeypatch.setattr(next_panel.socket, 'if_nametoindex', lambda name: 27)
    monkeypatch.setattr(next_panel, 'check_port', lambda *args: dict(ok=True, ms=1.))
    def run_text(command, timeout_s):
        if command[1] == '-B':
            return ''.join(f'1 Add 3 27 local. _hexfellow._tcp. hexfellow-{name}\n' for name in hosts)
        return f'1 Add 4 27 {command[3]}. {hosts[command[3][10]]}%en7 120\n'
    monkeypatch.setattr(next_panel, 'run_text', run_text)
    seen = []
    class Identify(FakeChild):
        def __init__(self, command, on_event, *args):
            super().__init__(command, on_event)
            for url in command[command.index('identify')+1:]:
                seen.append(urls[url])
                on_event(dict(event='controller', url=url, role=roles[urls[url]]))
            self.ended = threading.Event()
            self.ended.set()
    monkeypatch.setattr(next_panel, 'Child', Identify)
    panel.connection.settings.update(settings)
    panel.submit(dict(action='scan', interface='en7'))
    panel.connection.worker.join(5)
    state = panel.connection.state
    assert state['error'] is None and seen == (asked or [])
    assert {role: value['address'] for role, value in state['endpoints'].items()} == dict(
        left='fe80::a', right='fe80::a', lift='fe80::c')


def test_without_the_lift_only_the_arms_can_be_used(panel, monkeypatch):
    check(panel, monkeypatch, refused=('lift',), left=True, right=True)
    panel.submit(dict(action='confirm'))
    with pytest.raises(ValueError, match='lift'):
        panel.record('check', 0, False)
    with pytest.raises(ValueError, match='lift'):
        panel.submit(dict(action='home', pose='mechanical', confirmed=True))
    monkeypatch.setattr(next_panel, 'Child', FakeChild)
    panel.submit(TELEOP)
    assert panel.activity() == 'teleop'


def test_left_and_right_must_differ(panel, monkeypatch):
    monkeypatch.setattr(next_panel.socket, 'if_nametoindex', lambda name: 27)
    one = dict(address='fe80::1', port=8439)
    with pytest.raises(ValueError, match='different'):
        panel.submit(dict(action='check', interface='en7', endpoints=dict(left=one, right=one)))


@pytest.mark.parametrize('body', [dict(action='zero', side='left'), dict(action='calibrate', side='left'),
                                  dict(action='clear-stop', side='left'),
                                  dict(action='home', pose='mechanical'), TELEOP])
def test_motion_needs_confirmation_and_a_connection(panel, body):
    with pytest.raises(ValueError, match='Connection'):
        panel.submit(dict(body, confirmed=True))
    connect(panel)
    for confirmed in (False, None, 'yes', 1):
        with pytest.raises(ValueError, match='confirmation'):
            panel.submit(dict(body, confirmed=confirmed))
    assert panel.activity() is None


def test_one_activity_at_a_time_and_stop_is_never_refused(panel):
    connect(panel)
    panel.submit(dict(action='zero', side='right', confirmed=True))
    child = FakeChild.last
    assert child.command[child.command.index('--side')+1] == 'right'
    assert child.command[child.command.index('--url')+1] == 'ws://right'
    for body in (TELEOP, dict(action='home', pose='mechanical', confirmed=True), dict(action='scan', interface='en7'),
                 dict(action='zero', side='left', confirmed=True)):
        with pytest.raises(ValueError, match='Arm check is running'):
            panel.submit(body)
    with pytest.raises(ValueError, match='Arm check is running'):
        panel.record('check', 0, False)
    panel.submit(dict(action='stop'))
    assert child.sent == ['stop']
    child.exit()
    panel.submit(TELEOP)
    panel.submit(dict(action='stop'))
    assert FakeChild.last.sent == ['finish']


def test_zero_check_tells_locked_refused_and_lost_apart(panel):
    connect(panel)
    def run(*events):
        panel.submit(dict(action='zero', side='left', confirmed=True))
        for event, details in events:
            FakeChild.last.on_event(dict(event=event, **details))
        state = panel.zero.status()
        FakeChild.last.exit()
        return state, panel.zero.status()
    q = [.01]*7
    during, after = run(('initializing', {}), ('active', {}), ('sample', dict(position_rad=q)), ('stopping', {}),
                        ('stopped', dict(stop_confirmed=True, error=None)), ('done', dict(error=None, acquired=True)))
    assert (after['phase'], after['position_rad'], after['error']) == ('stopped', q, None)
    _, after = run(('fault', dict(error='release precheck: calibrated=False')),
                   ('done', dict(error='release precheck: calibrated=False', acquired=False)))
    assert (after['phase'], after['error']) == ('refused', 'release precheck: calibrated=False')
    during, after = run(('active', {}), ('unconfirmed', dict(error='STOP NOT CONFIRMED')))
    assert during['phase'] == 'unconfirmed' and after['phase'] == 'lost'
    # A crash without any event must not look like a locked arm.
    assert run()[1]['phase'] == 'lost'


def test_calibration_runs_on_request_and_updates_the_check(panel):
    connect(panel)
    panel.connection.state['checks'] = {side: dict(device=dict(ok=True, calibrated=False)) for side in ('left', 'right')}
    with pytest.raises(ValueError, match='left or the right'):
        panel.submit(dict(action='calibrate', side='both', confirmed=True))
    panel.submit(dict(action='calibrate', side='left', confirmed=True))
    child = FakeChild.last
    assert 'calibrate' in child.command and 'release' not in child.command and 'ws://left' in child.command
    with pytest.raises(ValueError, match='Arm check is running'):
        panel.submit(dict(action='zero', side='left', confirmed=True))
    for event in (dict(event='active'), dict(event='calibrated', max_change_rad=.001), dict(event='stopped', error=None)):
        child.on_event(event)
    child.exit()
    state = panel.status()
    assert (state['zero']['phase'], state['zero']['task'], state['zero']['max_change_rad']) == ('stopped', 'calibrate', .001)
    assert [state['connection']['checks'][side]['device']['calibrated'] for side in ('left', 'right')] == [True, False]
    # The next release starts from a clean state.
    panel.submit(dict(action='zero', side='left', confirmed=True))
    assert 'release' in FakeChild.last.command and 'max_change_rad' not in panel.zero.status()


def test_clearing_a_timeout_updates_only_that_arm(panel):
    connect(panel)
    stop = dict(reason='API communication timeout', category=5, is_remotely_clearable=True)
    def run(*events):
        panel.connection.state['checks'] = {side: dict(device=dict(ok=True, parking_stop=stop)) for side in ('left', 'right')}
        panel.submit(dict(action='clear-stop', side='left', confirmed=True))
        for event, details in events:
            FakeChild.last.on_event(dict(event=event, **details))
        FakeChild.last.exit()
        state = panel.status()
        return state['zero'], [state['connection']['checks'][side]['device']['parking_stop'] for side in ('left', 'right')]
    zero, stops = run(('clearing', {}), ('cleared', dict(max_change_rad=.001)), ('done', dict(error=None, sent=True)))
    assert 'clear-stop' in FakeChild.last.command and 'ws://left' in FakeChild.last.command
    assert (zero['phase'], zero['error'], stops) == ('cleared', None, [None, stop])
    zero, stops = run(('fault', dict(error='category 0')), ('done', dict(error='category 0', sent=False)))
    assert (zero['phase'], zero['error'], stops) == ('refused', 'category 0', [stop, stop])
    zero, _ = run(('clearing', {}), ('fault', dict(error='Still stopped')), ('done', dict(error='Still stopped', sent=True)))
    assert zero['phase'] == 'not_cleared'
    zero, _ = run(('clearing', {}))  # a crash
    assert (zero['phase'], zero['error']) == ('not_cleared', 'last words')


def test_teleop_command_and_result(panel, tmp_path):
    connect(panel)
    panel.submit(dict(TELEOP, arms='left', max_speed=.2))
    child = FakeChild.last
    command = child.command
    sys.path.insert(0, str(ROOT/'leader_tools'))
    from run_leader_hardware import build_parser
    parsed = build_parser().parse_args(command[2:])
    assert (parsed.arms, parsed.left_url, parsed.right_url, parsed.max_speed) == ('left', 'ws://left', None, .2)
    assert (parsed.align_j6_deg, parsed.align_j7_deg) == (25, 10)
    assert parsed.execute and parsed.confirm_zero_checked and parsed.confirm_workspace_clear and parsed.confirm_estop_ready
    motion = dict(peak_speed=[.1]*14)
    child.on_event(dict(event='status', state='follow', motion=motion))
    child.on_event(dict(event='status', state='hold', motion=None))
    assert panel.teleop.status()['phase'] == 'hold' and panel.teleop.status()['status']['motion'] == motion
    panel.submit(dict(action='teleop-resume'))
    panel.submit(dict(action='teleop-cancel'))
    assert child.sent == ['resume', 'cancel']

    def finish(result):
        panel.teleop.state['phase'] = 'follow'
        Path(parsed.output).mkdir(parents=True, exist_ok=True)
        (Path(parsed.output)/'result.json').write_text(json.dumps(result))
        child.exit()
        return panel.teleop.status()
    cancelled = dict(completed=False, failure='HardwareSafetyError: POSITION replay cancelled by operator', stop_errors=[])
    assert finish(cancelled)['phase'] == 'stopped'
    # The same text with an unconfirmed release is a fault the operator must see.
    state = finish(dict(cancelled, stop_errors=['left: release not confirmed']))
    assert state['phase'] == 'error' and 'E-stop' in state['error']
    assert finish(dict(completed=True, failure=None, stop_errors=[]))['error'] is None
    assert finish(dict(completed=False, failure='tracking', stop_errors=[]))['phase'] == 'error'
    with pytest.raises(ValueError, match='not running'):
        panel.submit(dict(action='teleop-hold'))


def test_teleop_that_dies_without_a_result_is_reported(panel):
    connect(panel)
    panel.submit(TELEOP)
    FakeChild.last.exit()
    state = panel.teleop.status()
    assert state['phase'] == 'error' and 'E-stop' in state['error'] and 'last words' in state['error']


@pytest.mark.parametrize('name,value', [('max_speed', 1.5), ('max_accel', 9), ('max_speed', 'nan'), ('max_accel', None),
                                        ('align_j6_deg', 40), ('align_j7_deg', 40), ('arms', 'base')])
def test_teleop_settings_outside_the_limits_start_nothing(panel, name, value):
    connect(panel)
    with pytest.raises(ValueError):
        panel.submit(dict(TELEOP, **{name: value}))
    assert panel.activity() is None


def recorded(panel, session='20261207_170000_000000', take='take_001', **values):
    directory = panel.takes.root/session/take
    directory.mkdir(parents=True)
    (directory/'take.json').write_text(json.dumps(dict(dict(
        name=take, started_at='2026-12-07T17:00:00', duration_s=60., eligible=True, empty=False, reason=None), **values)))
    return f'{session}/{take}'


def test_recording_is_separate_from_teleop(panel):
    connect(panel)
    with pytest.raises(ValueError, match='not running'):
        panel.submit(dict(action='record-start'))
    panel.submit(TELEOP)
    child = FakeChild.last
    from run_leader_hardware import build_parser
    parsed = build_parser().parse_args(child.command[2:])
    assert parsed.record.parent == panel.takes.root and parsed.seconds is None
    assert not panel.takes.root.exists()  # starting teleop records nothing
    for action in ('record-start', 'record-stop', 'teleop-hold'):
        panel.submit(dict(action=action))
    assert child.sent == ['record-start', 'record-stop', 'hold']
    # A saved take is listed while teleop goes on.
    name = recorded(panel)
    child.on_event(dict(event='status', state='follow', recording=dict(saved=1)))
    assert [row['id'] for row in panel.status()['takes']['rows']] == [name] and panel.activity() == 'teleop'
    with pytest.raises(ValueError, match='Teleop is running'):
        panel.submit(dict(action='export', take=name, split='train', confirmed=True))
    # The take that Stop teleop closes has no status line of its own.
    recorded(panel, take='take_002', duration_s=30.)
    child.exit()
    assert len(panel.status()['takes']['rows']) == 2


def test_one_arm_cannot_record(panel):
    connect(panel)
    panel.submit(dict(TELEOP, arms='left'))
    assert '--record' not in FakeChild.last.command
    with pytest.raises(ValueError, match='both arms'):
        panel.submit(dict(action='record-start'))


def test_a_take_is_exported_once_and_only_after_confirmation(panel, monkeypatch):
    from hexfellow_deploy.next import events
    exported = []
    def export(path, split):
        exported.append((path, split))
        (path/'training').mkdir()
        (path/'training/manifest.json').write_text(json.dumps(dict(split_role=split)))
    monkeypatch.setattr(events, 'export_training', export)
    good, failed = recorded(panel), recorded(panel, take='take_002', eligible=False, reason='left: tracking error')
    recorded(panel, take='take_003', empty=True)
    panel.takes.refresh()
    assert {row['id'] for row in panel.status()['takes']['rows']} == {good, failed}
    request = dict(action='export', take=good, split='validation', confirmed=True)
    for bad in (dict(confirmed=None), dict(take=failed), dict(take='../../elsewhere'), dict(split='test'), dict(take=None)):
        with pytest.raises(ValueError):
            panel.submit(dict(request, **bad))
    panel.submit(request)
    panel.takes.worker.join(5)
    assert exported == [(panel.takes.root/good, 'validation')]
    assert panel.status()['takes']['totals']['validation'] == dict(takes=1, seconds=60.)
    with pytest.raises(ValueError, match='cannot be exported'):
        panel.submit(request)


def test_a_failed_export_is_reported(panel):
    name = recorded(panel)  # no recording behind the summary
    panel.takes.refresh()
    panel.submit(dict(action='export', take=name, split='train', confirmed=True))
    panel.takes.worker.join(5)
    state = panel.status()
    assert name in state['takes']['error'] and state['takes']['rows'][0]['split'] is None and state['activity'] is None


def test_a_regenerated_gallery_needs_a_new_check(panel):
    new = [dict(index=3, data_path='/elsewhere/next_data.npz')]
    panel.recorder.checked, panel.recorder.state = dict(index=0), dict(phase='ready_to_record', index=0)
    connect(panel)
    panel.submit(TELEOP)
    assert not panel.reload(new) and panel.recorder.checked
    FakeChild.last.exit()
    panel.recorder.state = dict(phase='recorded', index=0)
    assert not panel.reload(new)
    panel.recorder.state = dict(phase='ready_to_record', index=0)
    assert panel.reload(new)
    assert list(panel.recorder.entries) == [3] and panel.recorder.checked is None
    with pytest.raises(ValueError, match='Check the selected'):
        panel.record('record', 3, True)


def test_live_control_needs_an_open_page(panel):
    assert not panel.present()
    panel.seen = time.monotonic()
    assert panel.present()
    panel.seen -= next_panel.OPERATOR_TIMEOUT_S+.1
    assert not panel.present()


def test_mechanical_zero_is_seven_zero_sdk_angles(panel):
    from hexfellow_deploy.robotics.hardware.next_position import sdk_positions
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
    mapping = RobotMapping.load(MAPPING)
    for side, part in (('left', slice(0, 7)), ('right', slice(7, 14))):
        np.testing.assert_allclose(sdk_positions(mapping, side, panel.poses['mechanical'][part]), 0., atol=1e-12)
    assert 'leader' not in panel.poses  # no captured leader reference in this root


@pytest.mark.parametrize('collides', [False, True])
def test_home_screens_and_checks_before_it_moves(panel, monkeypatch, collides):
    connect(panel)
    home, goal = panel.home, panel.poses['mechanical']
    steps = []
    poses = iter([goal+.3, goal+.004])
    monkeypatch.setattr(home, 'reviewed_mapping', lambda: None)
    monkeypatch.setattr(home, 'measure', lambda *args: steps.append('measure') or (next(poses), .3))
    def screen(plant, q, heights, cancelled):
        steps.append('screen')
        np.testing.assert_allclose([q[0], q[-1]], [goal+.3, goal])
        np.testing.assert_allclose(heights, [.297, .3, .303])
        if collides:
            raise ValueError('contact')
    monkeypatch.setattr(next_panel, 'screen_poses', screen)
    def arms(directory, t, q, metadata, execute=False):
        steps.append((directory.name, execute, metadata.get('setup_only')))
        assert np.max(abs(np.diff(q, axis=0)))*100 <= math.radians(5.)+1e-9
    monkeypatch.setattr(home, 'arms', arms)
    panel.submit(dict(action='home', pose='mechanical', confirmed=True))
    home.worker.join(5)
    if collides:
        assert steps == ['measure', 'screen'] and home.status()['phase'] == 'error'
    else:
        assert steps == ['measure', 'screen', ('check', False, None), ('home', True, True), 'measure']
        assert home.status()['phase'] == 'done'
        assert home.status()['offset_deg'] == pytest.approx(math.degrees(.004))


def test_home_already_there_sends_nothing(panel, monkeypatch):
    connect(panel)
    monkeypatch.setattr(panel.home, 'reviewed_mapping', lambda: None)
    monkeypatch.setattr(panel.home, 'measure', lambda *args: (panel.poses['mechanical']+.005, .3))
    monkeypatch.setattr(panel.home, 'arms', lambda *args, **kwargs: pytest.fail('moved'))
    panel.submit(dict(action='home', pose='mechanical', confirmed=True))
    panel.home.worker.join(5)
    assert panel.home.status()['phase'] == 'done'


def test_real_child_gets_heartbeats_only_while_the_page_is_open(monkeypatch):
    script = ("import sys\nprint('plain text', flush=True)\n"
              "for line in sys.stdin:\n print('{\"event\": \"got\", \"line\": \"%s\"}' % line.strip(), flush=True)\n"
              "print('{\"event\": \"eof\"}', flush=True)\n")
    events, present, exits = [], [False], []
    child = next_panel.Child([sys.executable, '-c', script], events.append, exits.append, lambda: present[0])
    time.sleep(.6)
    assert events == []
    present[0] = True
    deadline = time.monotonic()+5
    while not events and time.monotonic() < deadline:
        time.sleep(.02)
    assert events[0] == dict(event='got', line='alive')
    assert child.alive
    child.hang_up()
    assert child.ended.wait(5)
    assert events[-1] == dict(event='eof') and exits == [child] and list(child.log) == ['plain text']
    child.send('late')  # a finished process is not an error


# --- the released arm's own process ---

def operator(text='', now=100.):
    clock = [now]
    return arm_checks.Operator(io.StringIO(text), lambda: clock[0]), clock


def test_release_stops_on_command_and_on_a_closed_pipe():
    for text in ('alive\nstop\nalive\n', 'alive\n', ''):
        person, _ = operator(text)
        person.listen()
        assert person.stopped.is_set()


def test_release_heartbeat_follows_the_panel():
    person, clock = operator()
    gate = ZeroTorqueGate(person.heartbeat, person.stopped.is_set, lambda: clock[0])
    pb = pytest.importorskip('hex_device.generated.public_api_down_pb2')
    def zero_torque():
        packet = pb.APIDown()
        for _ in range(7):
            packet.arm_command.arm_exclusive_command.arm_api_control_command.motor_targets.targets.add().torque = 0.
        allowed = gate.filter(packet)
        return allowed is packet
    gate.phase, gate.owned, gate.deadline = 'active', True, math.inf
    assert zero_torque()
    clock[0] += .9
    assert zero_torque()
    clock[0] += .2  # more than a second without the panel: braked, for good
    assert not zero_torque() and gate.phase == 'stopping'
    person.alive_at = clock[0]
    assert not zero_torque()


def test_a_lost_reader_never_raises_into_the_brake_sequence():
    class Broken:
        def write(self, text):
            raise BrokenPipeError
    lost = threading.Event()
    arm_checks.Events(Broken(), lost)('stopping', value=np.zeros(2))
    assert lost.is_set()
    stream = io.StringIO()
    arm_checks.Events(stream, lost)('sample', position_rad=np.zeros(2))
    assert json.loads(stream.getvalue()) == dict(event='sample', position_rad=[0., 0.])


@pytest.mark.parametrize('command', ['release', 'calibrate', 'clear-stop'])
def test_live_commands_need_the_support_confirmation(command):
    with pytest.raises(SystemExit):
        arm_checks.main([command, '--side', 'left', '--url', 'ws://left'])
