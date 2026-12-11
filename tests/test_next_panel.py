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


def test_endpoints_are_validated_and_scoped(monkeypatch):
    assert next_panel.endpoint(dict(address='fe80::1%en7 ', port='9439'), 'left') == dict(address='fe80::1', port=9439)
    for bad in (dict(address='$(reboot)', port=1), dict(address='fe80::1', port=0), dict(address='fe80::1'), {}):
        with pytest.raises(ValueError, match='left arm'):
            next_panel.endpoint(bad, 'left')
    interface, index = 'en7', 27
    def interface_index(name):
        assert name == interface
        return index
    monkeypatch.setattr(next_panel.socket, 'if_nametoindex', interface_index)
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


def test_an_arm_released_past_a_limit_reports_its_limits_for_that_release_only(panel):
    connect(panel)
    panel.submit(dict(action='zero', side='left', confirmed=True))
    low, high, q = [-1.2]*7, [2.]*7, [0., -1.23, 0., 0., 0., 0., 0.]
    FakeChild.last.on_event(dict(event='outside_limits', sdk_positions=q, lower_rad=low, upper_rad=high))
    state = panel.zero.status()
    assert (state['limits_rad'], state['position_rad'], state['error']) == ([low, high], q, None)
    FakeChild.last.on_event(dict(event='active'))
    FakeChild.last.on_event(dict(event='sample', position_rad=[0.]*7))
    assert panel.zero.status()['position_rad'] == [0.]*7 and panel.zero.status()['limits_rad'] == [low, high]
    FakeChild.last.on_event(dict(event='stopped', error=None))
    FakeChild.last.exit()
    panel.submit(dict(action='zero', side='left', confirmed=True))
    assert 'limits_rad' not in panel.zero.status()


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


def test_a_deleted_take_leaves_the_list_and_the_training_data_but_not_the_disk(panel):
    kept = recorded(panel)
    gone = recorded(panel, take='take_002', duration_s=30.)
    other = recorded(panel, session='20261207_180000_000000')
    for name in (gone, other):  # exported takes can be deleted too
        (panel.takes.root/name/'training').mkdir()
        (panel.takes.root/name/'training/manifest.json').write_text(json.dumps(dict(split_role='train')))
    (panel.takes.root/gone/'next_raw').mkdir()
    (panel.takes.root/gone/'next_raw/events.jsonl.gz').write_bytes(b'recording')
    panel.takes.refresh()
    assert panel.status()['takes']['totals']['train'] == dict(takes=2, seconds=90.)
    request = dict(action='delete-take', take=gone, confirmed=True)
    for bad in (dict(confirmed=None), dict(take='../../elsewhere'), dict(take=None), dict(take='20261207_170000_000000')):
        with pytest.raises(ValueError):
            panel.submit(dict(request, **bad))
    assert (panel.takes.root/gone).is_dir()
    panel.submit(request)
    state = panel.status()['takes']
    assert [row['id'] for row in state['rows']] == [other, kept]
    assert state['totals']['train'] == dict(takes=1, seconds=60.)
    removed = panel.takes.root.with_name(panel.takes.root.name+'_removed')
    assert state['removed'] == 'runs/next_teleop_removed'
    # The recording is kept, where training does not look for it.
    assert (removed/gone/'next_raw/events.jsonl.gz').read_bytes() == b'recording'
    assert not (panel.takes.root/gone).exists()
    assert [path.parent.parent.name for path in panel.takes.root.rglob('training/manifest.json')] == ['take_001']
    with pytest.raises(ValueError, match='not found'):
        panel.submit(request)
    # The last take of a session takes the session folder with it.
    panel.submit(dict(request, take=other))
    assert not (panel.takes.root/other).parent.exists() and (removed/other/'take.json').is_file()
    # A take of the same name recorded and deleted later does not replace the first.
    recorded(panel, take='take_002')
    panel.takes.refresh()
    panel.submit(request)
    assert len(list((removed/gone).parent.glob('take_002*'))) == 2
    assert [row['id'] for row in panel.status()['takes']['rows']] == [kept]


def test_takes_are_not_deleted_while_teleop_runs(panel):
    connect(panel)
    name = recorded(panel)
    panel.takes.refresh()
    panel.submit(TELEOP)
    with pytest.raises(ValueError, match='Teleop is running'):
        panel.submit(dict(action='delete-take', take=name, confirmed=True))
    assert (panel.takes.root/name).is_dir()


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


# --- trajectory folder chosen on the page ----------------------------------------

def gallery(directory, *names, completed=True):
    directory.mkdir(parents=True)
    episodes = [dict(index=index, name=name, data_path=str(directory/'data'/'next_data.npz'))
                for index, name in enumerate(names)]
    (directory/'preview_manifest.json').write_text(json.dumps(dict(completed=completed, episodes=episodes)))
    return episodes


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(next_panel, 'Child', FakeChild)
    monkeypatch.setattr(next_panel, 'ROOT', tmp_path)
    entries = gallery(tmp_path/'runs/sweeps_preview', 'a', 'b')
    gallery(tmp_path/'runs/multi_preview', 'c')
    gallery(tmp_path/'runs/unfinished_preview', 'd', completed=False)
    gallery(tmp_path/'old_gallery', 'e')
    args = SimpleNamespace(output=tmp_path/'runs/sweeps_preview', recordings=tmp_path/'somewhere/else', mapping=MAPPING,
                           left_url=None, right_url=None, theta_url=None, settings={},
                           panel_config=tmp_path/'panel.json')
    return next_panel.Panel(args, entries, None, None)


def test_trajectory_folders_are_listed_with_where_their_recordings_go(folders):
    rows = {row['name']: row for row in folders.galleries.choices()}
    assert list(rows) == ['multi_preview', 'old_gallery', 'sweeps_preview']  # the unfinished one is left out
    assert rows['sweeps_preview']['current'] and rows['sweeps_preview']['episodes'] == 2
    # The launch folder keeps the launch's recordings; another one gets its own, beside it.
    assert rows['sweeps_preview']['recordings'] == 'somewhere/else'
    assert rows['multi_preview']['recordings'] == 'runs/multi_hardware'
    assert rows['old_gallery']['recordings'] == 'old_gallery_hardware'


def test_choosing_a_folder_switches_trajectories_recordings_and_the_next_launch(folders, tmp_path):
    folders.recorder.checked, folders.recorder.state = dict(index=0), dict(phase='ready_to_record', index=0)
    folders.submit(dict(action='gallery', path='runs/multi_preview'))
    assert folders.args.output == (tmp_path/'runs/multi_preview').resolve()
    assert folders.args.recordings == (tmp_path/'runs/multi_hardware').resolve()
    assert [row['name'] for row in folders.recorder.entries.values()] == ['c']
    # A check made in the other folder does not carry over.
    assert folders.recorder.checked is None and folders.recorder.status()['phase'] == 'idle'
    assert json.loads((tmp_path/'panel.json').read_text()) == dict(output='runs/multi_preview', recordings='runs/multi_hardware')
    assert [row['name'] for row in folders.galleries.choices() if row['current']] == ['multi_preview']
    # Back at the launch folder the recordings go where the launch said.
    folders.submit(dict(action='gallery', path='runs/sweeps_preview'))
    assert folders.args.recordings == (tmp_path/'somewhere/else').resolve()


@pytest.mark.parametrize('path', ['runs/unfinished_preview', 'runs/missing', '../outside', '/etc', None])
def test_only_a_listed_folder_can_be_chosen(folders, path, tmp_path):
    with pytest.raises(ValueError, match='listed trajectory folders'):
        folders.submit(dict(action='gallery', path=path))
    assert folders.args.output == tmp_path/'runs/sweeps_preview' and not (tmp_path/'panel.json').exists()


def test_a_folder_is_not_switched_under_a_running_or_unreviewed_recording(folders, tmp_path):
    connect(folders)
    folders.submit(TELEOP)
    with pytest.raises(ValueError, match='Teleop is running'):
        folders.submit(dict(action='gallery', path='runs/multi_preview'))
    FakeChild.last.exit()
    folders.recorder.state = dict(phase='recorded', index=0)
    with pytest.raises(ValueError, match='waiting for review'):
        folders.submit(dict(action='gallery', path='runs/multi_preview'))
    assert folders.args.output == tmp_path/'runs/sweeps_preview'


def test_without_a_folder_one_can_be_chosen_and_home_builds_its_model(tmp_path, monkeypatch):
    monkeypatch.setattr(next_panel, 'Child', FakeChild)
    monkeypatch.setattr(next_panel, 'ROOT', tmp_path)
    gallery(tmp_path/'runs/multi_preview', 'c')
    args = SimpleNamespace(output=None, recordings=tmp_path/'runs/hardware_recordings', mapping=MAPPING,
                           left_url=None, right_url=None, theta_url=None, settings={},
                           panel_config=tmp_path/'panel.json')
    panel = next_panel.Panel(args, [], None, None)
    built = []
    monkeypatch.setattr(next_panel, 'build_screening_model', lambda: built.append(1) or 'model')
    assert panel.home.screening_plant() == panel.home.screening_plant() == 'model' and built == [1]
    rows = panel.galleries.choices()
    assert [(row['name'], row['current'], row['recordings']) for row in rows] == [
        ('multi_preview', False, 'runs/multi_hardware')]
    panel.submit(dict(action='gallery', path='runs/multi_preview'))
    assert args.output == (tmp_path/'runs/multi_preview').resolve()
    assert args.recordings == (tmp_path/'runs/multi_hardware').resolve()
    # A folder's own saved model replaces the built one.
    assert panel.home.screening_plant() == tmp_path/'runs/multi_preview/data/plant.mjb'


def test_the_built_screening_model_is_the_collection_plant():
    pytest.importorskip('mujoco')
    from hexfellow_deploy.robot.joints import JOINTS
    from next_preview_recording import screen_poses
    model = next_panel.build_screening_model()
    names = {model.joint(index).name for index in range(model.njnt)}
    assert set(JOINTS) | {f'{side}_jaw_{finger}' for side in ('left', 'right') for finger in ('positive', 'negative')} <= names
    # The base, which screening does not set, stays at the origin as in every collection.
    initial = model.key_qpos[model.key('initial').id]
    assert all(initial[model.joint(name).qposadr[0]] == 0 for name in ('mobile_base_x', 'mobile_base_y', 'mobile_base_yaw'))
    zero = next_panel.zero_poses(MAPPING)['mechanical']
    screen_poses(model, zero[None], [.2], lambda: False)
    folded = zero.copy()
    folded[1] = 2.  # left J2 swung into the body
    with pytest.raises(ValueError, match='contact'):
        screen_poses(model, folded[None], [.2], lambda: False)


def test_a_pose_hold_survives_switching_folders(folders, tmp_path):
    (tmp_path/'somewhere/else').mkdir(parents=True)
    (tmp_path/'somewhere/else/position_pose_hold.txt').write_text('Verify the left arm pose')
    folders.submit(dict(action='gallery', path='runs/multi_preview'))
    assert folders.recorder.pose_hold() == 'Verify the left arm pose' == folders.home.pose_hold()


# --- compliance ---------------------------------------------------------------------

COMPLIANCE = dict(action='compliance', arm='both', checkpoint='checkpoints/model_a/best.pt', seconds=120, confirmed=True,
                  joint_stiffness=[30, 30, 20, 20, 3, 3, 3], joint_deadband=[3, 3, 2, 2, .3, .3, .3],
                  joint_speed_deadband=[5, 5, 5, 5, 1.5, 1.5, 1.5], contact_damping=4, max_excursion=.35,
                  reference_speed=.3, rezero=True)


def save_model(folder, schema=3, train=('sweeps/000_record/replay/training/episode_0000.npz',)):
    """A checkpoint the hardware estimator takes (schema 3 or 5), or one it refuses (4), as folder/best.pt."""
    import torch
    from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES, SUITE_SCHEMAS
    from hexfellow_deploy.next.model import IndependentArmTorqueEstimator
    architecture, order = SUITE_SCHEMAS[schema]
    folder.mkdir(parents=True)
    torch.save(dict(schema_version=schema, model_architecture=architecture, feature_order=list(order), n_joints=14,
                    joint_names=list(HEXFELLOW_JOINT_NAMES), history=4, sample_interval_s=.01,
                    target='tau_motor', target_units='Nm', epoch=1, motion_direction_threshold_rad_s=.003,
                    model_state_dict=IndependentArmTorqueEstimator(features_per_joint=len(order)).state_dict(),
                    input_mean=torch.zeros(14*len(order)), input_scale=torch.ones(14*len(order)),
                    dataset_splits=dict(train=[dict(path=path, sha256='') for path in train])), folder/'best.pt')
    return folder/'best.pt'


@pytest.fixture
def model(panel, tmp_path):
    save_model(tmp_path/'checkpoints/model_a')
    connect(panel)
    return panel


def test_the_model_list_is_what_the_estimator_runs_with_inputs_and_training_data(panel, tmp_path):
    from hexfellow_deploy.next.live import LiveTorqueEstimator
    take = 'data/teleop/20261210_205305_189512_take_006/training/episode_0000.npz'
    script = 'sweeps/000_record/replay/training/episode_0000.npz'
    save_model(tmp_path/'checkpoints/qv_script')
    save_model(tmp_path/'checkpoints/qv_dir_mixed', schema=5, train=(script, take))
    save_model(tmp_path/'checkpoints/qv_dir_teleop', schema=5, train=(take,))
    save_model(tmp_path/'checkpoints/_marked', schema=3)            # runs, but its folder says it does not
    save_model(tmp_path/'checkpoints/qv_te_unmarked', schema=4)     # does not run, and nobody marked it
    (tmp_path/'checkpoints/not_a_model').mkdir()
    (tmp_path/'checkpoints/not_a_model/best.pt').write_bytes(b'model')
    save_model(tmp_path/'runs/elsewhere')                           # only checkpoints/ is a model folder
    listed = panel.status()['compliance']
    assert listed['models'] == [
        dict(path='checkpoints/qv_dir_mixed/best.pt', name='qv_dir_mixed', inputs='qv_dir', data='script+teleop'),
        dict(path='checkpoints/qv_dir_teleop/best.pt', name='qv_dir_teleop', inputs='qv_dir', data='teleop'),
        dict(path='checkpoints/qv_script/best.pt', name='qv_script', inputs='qv', data='script')]
    assert listed['checkpoints'] == [row['path'] for row in listed['models']]
    # Every listed model is one a session can load, with the inputs the list names.
    for row in listed['models']:
        estimator = LiveTorqueEstimator(tmp_path/row['path'])
        assert estimator.provenance['inputs'] == row['inputs'] and estimator.provenance['training_data'] == row['data']
        assert estimator.feature_order == dict(qv=['q', 'qdot'], qv_dir=['q', 'qdot', 'last_motion_direction'])[row['inputs']]
    # A model that is not listed cannot be started, whatever the request says.
    connect(panel)
    for hidden in ('checkpoints/_marked/best.pt', 'checkpoints/qv_te_unmarked/best.pt', 'runs/elsewhere/best.pt'):
        with pytest.raises(ValueError, match='listed models'):
            panel.submit(dict(action='monitor', checkpoint=hidden, seconds=60))
    # A model trained since appears without restarting the panel.
    save_model(tmp_path/'checkpoints/qv_new')
    panel.compliance.listed_at = -math.inf
    assert 'checkpoints/qv_new/best.pt' in panel.status()['compliance']['checkpoints']


def demo_arguments(command):
    import next_hardware_demo
    assert command[1] == str(ROOT/'scripts/panel_compliance.py') or command[1].endswith('scripts/panel_compliance.py')
    return next_hardware_demo.parser().parse_args(command[2:])


def test_monitor_observes_without_confirmation_or_ownership(model, tmp_path):
    assert model.status()['compliance']['checkpoints'] == ['checkpoints/model_a/best.pt']
    model.submit(dict(action='monitor', checkpoint='checkpoints/model_a/best.pt', seconds=60))
    parsed = demo_arguments(FakeChild.last.command)
    assert parsed.hardware and parsed.mode == 'monitor' and not parsed.execute and parsed.no_browser and parsed.port == 0
    assert (parsed.left_url, parsed.right_url, parsed.seconds) == ('ws://left', 'ws://right', 60.)
    assert not any(getattr(parsed, 'confirm_'+name) for name in ('zero_checked', 'fixed_support', 'estimator_checked'))
    assert model.activity() == 'compliance' and model.status()['compliance']['phase'] == 'starting'
    assert json.loads((tmp_path/'panel.json').read_text())['checkpoint'] == 'checkpoints/model_a/best.pt'
    with pytest.raises(ValueError, match='Compliance is running'):
        model.submit(TELEOP)
    model.stop()
    assert FakeChild.last.sent == ['finish']


def test_compliance_command_and_result(model, tmp_path):
    with pytest.raises(ValueError, match='confirmation'):
        model.submit(dict(COMPLIANCE, confirmed=False))
    model.submit(COMPLIANCE)
    child = FakeChild.last
    parsed = demo_arguments(child.command)
    assert parsed.hardware and parsed.execute and (parsed.mode, parsed.arm, parsed.admittance) == ('compliance', 'both', 'joint')
    assert all(getattr(parsed, 'confirm_'+name) for name in (
        'zero_checked', 'workspace_clear', 'estop_ready', 'fixed_support', 'estimator_checked'))
    assert parsed.joint_deadband == COMPLIANCE['joint_deadband'] and parsed.joint_speed_deadband[0] == 5.
    assert (parsed.contact_damping, parsed.max_excursion, parsed.reference_speed) == (4., .35, .3)
    assert parsed.rezero_after_arming and parsed.checkpoint == tmp_path/'checkpoints/model_a/best.pt'
    # Yielding starts only on request, and only once the estimator is ready.
    child.on_event(dict(event='status', state='hold', ready=False, motion=None))
    with pytest.raises(ValueError, match='not ready'):
        model.submit(dict(action='compliance-resume'))
    child.on_event(dict(event='status', state='hold', ready=True, motion=None))
    model.submit(dict(action='compliance-resume'))
    model.submit(dict(action='compliance-hold'))
    assert child.sent == ['resume', 'hold'] and model.status()['compliance']['phase'] == 'hold'

    def finish(result, asked=None):
        model.compliance.asked = False
        if asked:
            model.submit(dict(action='compliance-'+asked))
        Path(parsed.output).mkdir(parents=True, exist_ok=True)
        (Path(parsed.output)/'result.json').write_text(json.dumps(result))
        child.exit()
        child.alive = True
        return model.compliance.status()
    brake = dict(completed=False, failure='HardwareSafetyError: POSITION stream cancelled by operator', stop_errors=[])
    assert finish(brake, 'cancel')['phase'] == 'stopped'
    assert finish(dict(completed=True, failure=None, stop_errors=[]), 'finish')['error'] is None
    state = finish(dict(completed=False, failure='HardwareSafetyError: left: measured speed outside playback envelope'))
    assert state['phase'] == 'error' and 'measured speed' in state['error']
    state = finish(dict(brake, stop_errors=['left: release not confirmed']), 'cancel')
    assert state['phase'] == 'error' and 'E-stop' in state['error']
    child.alive = False
    with pytest.raises(ValueError, match='not running'):
        model.submit(dict(action='compliance-hold'))


def test_compliance_that_dies_without_a_result_is_reported(model):
    model.submit(COMPLIANCE)
    FakeChild.last.exit()
    state = model.compliance.status()
    assert state['phase'] == 'error' and 'E-stop' in state['error'] and 'last words' in state['error']


@pytest.mark.parametrize('name,value', [
    ('arm', 'elbow'), ('checkpoint', 'checkpoints/other/best.pt'), ('checkpoint', '../best.pt'), ('seconds', 5), ('seconds', 900),
    ('seconds', 'nan'), ('contact_damping', 20), ('max_excursion', 1.), ('reference_speed', .5),
    ('joint_stiffness', [30]*6), ('joint_stiffness', [0]*7), ('joint_deadband', [3, 3, 2, 2, .3, .3, -1]),
    ('joint_speed_deadband', 'x'), ('joint_deadband', [3, 3, 2, 2, .3, .3, None])])
def test_compliance_settings_outside_the_limits_start_nothing(model, name, value, tmp_path):
    with pytest.raises(ValueError):
        model.submit(dict(COMPLIANCE, **{name: value}))
    assert model.activity() is None and not (tmp_path/'runs/next_compliance').exists()


def test_compliance_needs_a_connection(panel, tmp_path):
    save_model(tmp_path/'checkpoints/model_a')
    for body in (COMPLIANCE, dict(action='monitor', checkpoint='checkpoints/model_a/best.pt', seconds=60)):
        with pytest.raises(ValueError, match='Connection page'):
            panel.submit(body)


def compliance_console(text=''):
    sys.path.insert(0, str(ROOT/'leader_tools'))
    import panel_compliance
    return panel_compliance.ComplianceConsole(io.StringIO(text), io.StringIO(), clock=lambda: 100.)


def test_compliance_console_arms_nothing_by_itself_and_reports_the_estimate():
    console = compliance_console()
    assert console.poll() == []  # teleoperation's console starts armed; this one waits for the operator
    console.command('resume')
    console.command('cancel')
    assert console.poll() == ['resume'] and console.cancelled()
    bias = [0.]*7+[1., 1., 1., 1., 0., 0., 0.]
    console.publish(dict(phase='following', ready=True, mode='compliance', execute=True, reason=None, bias_nm=bias,
                         dashboard='http://127.0.0.1:5000',
                         left=dict(residual=None), right=dict(residual=[3., 1., 1., 1., 0., 0., 0.],
                             filtered_torque_nm=[-2.]*7, deadband_nm=[3.]*7, offset=[.01]*7,
                             torque_beyond_deadband_nm=[0.]*7, gate_active=True, limited=False)))
    line = json.loads(console.line(dict(state='follow', reason=None, elapsed_s=4., tracking_error_rad=dict(right=.01),
                                        limited=[], leashed=['RJ2'])))
    assert (line['event'], line['state'], line['phase'], line['ready'], line['execute']) == ('status', 'follow', 'following', True, True)
    # Torque on the robot from outside is minus (measured - predicted - bias).
    assert line['arms']['right']['external_nm'][:2] == [-2., 0.] and line['arms']['left']['external_nm'] is None
    assert line['arms']['right']['yielding'] and line['arms']['right']['offset_rad'][0] == .01
    assert line['leashed'] == ['RJ2'] and line['dashboard'].endswith(':5000') and not line['panel_lost']
    held = json.loads(console.line(dict(state='hold', reason='operator', elapsed_s=5.)))
    assert held['hold_reason'] == 'operator' and line['hold_reason'] is None


# --- teleop with force feedback -------------------------------------------------------

def test_teleop_with_force_feedback_passes_the_model_and_gain(model, tmp_path):
    model.submit(dict(TELEOP, feedback=True, checkpoint='checkpoints/model_a/best.pt', feedback_gain=.15))
    child = FakeChild.last
    sys.path.insert(0, str(ROOT/'leader_tools'))
    from run_leader_hardware import build_parser
    parsed = build_parser().parse_args(child.command[2:])
    assert parsed.feedback and parsed.arms == 'both' and parsed.feedback_gain == .15
    assert parsed.checkpoint == tmp_path/'checkpoints/model_a/best.pt'
    assert json.loads((tmp_path/'panel.json').read_text())['checkpoint'] == 'checkpoints/model_a/best.pt'
    model.submit(dict(action='teleop-feedback', gain=.2))
    model.submit(dict(action='teleop-feedback', enabled=False))
    assert child.sent == ['feedback-gain 0.2', 'feedback-off']
    with pytest.raises(ValueError, match='gain'):
        model.submit(dict(action='teleop-feedback', gain=.9))


@pytest.mark.parametrize('extra,message', [(dict(arms='left'), 'both arms'), (dict(checkpoint='checkpoints/other/best.pt'), 'model'),
                                           (dict(feedback_gain=.6), 'gain'), (dict(feedback_gain='x'), 'gain')])
def test_force_feedback_needs_both_arms_a_listed_model_and_a_gain_in_range(model, extra, message):
    with pytest.raises(ValueError, match=message):
        model.submit({**TELEOP, 'feedback': True, 'checkpoint': 'checkpoints/model_a/best.pt', 'feedback_gain': .1, **extra})
    assert model.activity() is None


def test_teleop_without_feedback_has_no_feedback_controls(model):
    model.submit(TELEOP)
    assert '--feedback' not in FakeChild.last.command
    with pytest.raises(ValueError, match='force feedback'):
        model.submit(dict(action='teleop-feedback', enabled=True))
