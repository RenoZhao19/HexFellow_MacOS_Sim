"""Local control panel: connection check, trajectory recording, leader teleoperation,
which can record NEXT takes of its own, and the NEXT monitor and compliance demo.

Pages are served on 127.0.0.1. One hardware activity runs at a time. Trajectory
recording and returning to the zero pose run in this process, as before. Endpoint
checks, the arm release, calibration and timeout clearing, teleoperation and compliance
run in processes of their own, which stop the robot when this one goes away.
"""
from collections import deque
from contextlib import suppress
from datetime import datetime
import hashlib
import html
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

import numpy as np

from next_preview_recording import Recorder, START_TOLERANCE_RAD, approach, screen_poses

ROOT = Path(__file__).resolve().parents[1]
PAGES = Path(__file__).resolve().parent/'panel'
SETTINGS = ROOT/'configs/local/panel.json'
ROLES = ('right', 'left', 'lift')
ROLE_NAMES = {'right': 'right arm', 'left': 'left arm', 'lift': 'lift'}
DEFAULT_PORTS = {'right': 8439, 'left': 9439, 'lift': 8439}
SERVICE = '_hexfellow._tcp'
# Live control (a limp arm or a following robot) needs an open panel page.
OPERATOR_TIMEOUT_S = 3.
ACTIVITIES = {'connection': 'Connection check', 'zero': 'Arm check', 'trajectory': 'Trajectory', 'home': 'Return to zero',
              'grasp': 'Grasp',
              'teleop': 'Teleop', 'compliance': 'Compliance', 'export': 'Export'}


def load_settings(path=None):
    path = path or SETTINGS
    return json.loads(path.read_text()) if path.is_file() else {}


def save_settings(path, settings):
    path = path or SETTINGS
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(settings, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


# --- network discovery -------------------------------------------------------

def run_text(command, timeout_s):
    """Output of a command, including one such as dns-sd that never ends by itself."""
    try:
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout_s,
                              stdin=subprocess.DEVNULL).stdout.decode(errors='replace')
    except subprocess.TimeoutExpired as late:
        return (late.stdout or b'').decode(errors='replace')
    except OSError as error:
        raise ValueError(f'Cannot run {command[0]}: {error}') from error


def parse_interfaces(text):
    """Interfaces that can carry an IPv6 link, from ifconfig, with their link status."""
    result = {}
    for block in re.split(r'\n(?=\S)', text):
        name = block.split(':', 1)[0].strip()
        if re.fullmatch(r'(en|eth|enp|eno|enx)\w*', name):
            status = re.search(r'^\s*status: (\w+)', block, re.M)
            result[name] = dict(active=status[1] == 'active' if status else 'RUNNING' in block,
                                ipv6=bool(re.search(r'inet6 fe80', block)))
    return result


def parse_browse(text, index):
    """Service instances announced on one interface index."""
    found = []
    for line in text.splitlines():
        row = re.match(r'\s*\S+\s+(Add|Rmv)\s+\S+\s+(\d+)\s+\S+\s+\S+\s+(\S.*?)\s*$', line)
        if row and int(row[2]) == index:
            if row[1] == 'Add' and row[3] not in found:
                found.append(row[3])
            elif row[1] == 'Rmv' and row[3] in found:
                found.remove(row[3])
    return found


def parse_resolve(text, index):
    for line in text.splitlines():
        row = re.match(r'\s*\S+\s+Add\s+\S+\s+(\d+)\s+\S+\s+([0-9A-Fa-f:]+)(?:%\S+)?\s', line)
        if row and int(row[1]) == index:
            with suppress(ValueError):
                address = ipaddress.ip_address(row[2])
                if not address.is_unspecified:
                    return address.compressed
    return None


def scoped(address, interface):
    return f'{address}%{interface}' if ipaddress.ip_address(address).is_link_local and ':' in address else address


def check_port(address, port, interface, timeout_s=2.):
    target = scoped(address, interface)
    started = time.monotonic()
    try:
        with socket.create_connection((target, port), timeout=timeout_s):
            return dict(ok=True, ms=(time.monotonic()-started)*1000)
    except OSError as error:
        return dict(ok=False, error=str(error))


def check_ping(address, interface):
    program = 'ping6' if ':' in address and sys.platform == 'darwin' else 'ping'
    with suppress(ValueError):
        times = re.findall(r'time=([\d.]+)', run_text([program, '-c', '2', scoped(address, interface)], 4.))
        if times:
            return dict(ok=True, ms=min(map(float, times)))
    return dict(ok=False)


def endpoint(value, role):
    """A validated address and port, as typed on the page."""
    try:
        address = ipaddress.ip_address(str(value['address']).strip().split('%')[0]).compressed
        port = int(value['port'])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f'Invalid address or port for the {ROLE_NAMES[role]}') from None
    if not 1 <= port <= 65535:
        raise ValueError(f'Invalid port for the {ROLE_NAMES[role]}')
    return dict(address=address, port=port)


def endpoint_url(value, interface):
    from hexfellow_deploy.robotics.hardware.x7_joint_console import build_scoped_websocket_url
    link_local = scoped(value['address'], 'x') != value['address']
    return build_scoped_websocket_url(value['address'], value['port'], interface if link_local else None)


# --- hardware processes ------------------------------------------------------

def environment():
    path = os.pathsep.join(filter(None, (str(ROOT/'src'), os.environ.get('PYTHONPATH'))))
    return dict(os.environ, PYTHONPATH=path, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                NO_PROXY='*', no_proxy='*')


class Child:
    """A hardware process: JSON events from its stdout, command lines to its stdin.

    It has its own process group, so Ctrl-C in the panel's terminal reaches only
    the panel. Closing stdin makes it stop the robot; it is never killed.
    """

    def __init__(self, command, on_event, on_exit=lambda child: None, present=None):
        self.on_event, self.on_exit, self.present = on_event, on_exit, present
        self.log = deque(maxlen=40)
        self.lock = threading.Lock()
        self.ended, self.drained = threading.Event(), threading.Event()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=ROOT,
                                        env=environment(), start_new_session=True)
        threading.Thread(target=self._read, name='panel-child-output', daemon=True).start()
        threading.Thread(target=self._wait, name='panel-child-exit', daemon=True).start()
        if present is not None:
            threading.Thread(target=self._beat, name='panel-child-heartbeat', daemon=True).start()

    @property
    def alive(self):
        return not self.ended.is_set()

    def send(self, text):
        with self.lock, suppress(OSError, ValueError):
            self.process.stdin.write(text+'\n')
            self.process.stdin.flush()

    def hang_up(self):
        with self.lock, suppress(OSError, ValueError):
            self.process.stdin.close()

    def _read(self):
        for line in self.process.stdout:
            event = None
            if line.startswith('{"event"'):
                with suppress(ValueError):
                    event = json.loads(line)
            if event is not None:
                self.on_event(event)
            elif line.strip():
                self.log.append(line.rstrip())
        self.drained.set()

    def _wait(self):
        self.process.wait()
        # The last lines may still be in the pipe; a grandchild can keep it open.
        self.drained.wait(1.)
        try:
            self.on_exit(self)
        finally:
            self.ended.set()

    def _beat(self):
        while not self.ended.wait(.1):
            if self.present():
                self.send('alive')


class Connection:
    """Find the robot on the cable, check each endpoint, and let the operator confirm them."""

    def __init__(self, args, confirmed):
        self.args = args
        self.settings = getattr(args, 'settings', None) or {}
        self.path = getattr(args, 'panel_config', None)
        self.on_confirm = confirmed
        self.lock = threading.Lock()
        self.worker = None
        saved = self.settings.get('endpoints', {})
        self.interface = self.settings.get('interface', '')
        self.leader_port = self.settings.get('leader_port', '/dev/cu.usbserial-FTAAMPJG')
        self.state = dict(phase='idle', devices=[], checks={}, error=None, warning=None, endpoints={
            role: saved.get(role, dict(address='', port=DEFAULT_PORTS[role])) for role in ROLES})
        self.checked = None
        self.interfaces, self.listed_at = {}, -math.inf
        # Endpoints given on the command line were chosen by the operator at launch.
        self.urls = {}
        if getattr(args, 'left_url', None):
            self.urls = dict(left=args.left_url, right=args.right_url, lift=args.theta_url)

    def busy(self):
        return bool(self.worker and self.worker.is_alive())

    def status(self):
        with self.lock:
            if time.monotonic()-self.listed_at > 3.:
                self.listed_at = time.monotonic()
                with suppress(ValueError):
                    self.interfaces = parse_interfaces(run_text(['ifconfig'], 2.))
            return dict(self.state, interface=self.interface, interfaces=self.interfaces, urls=dict(self.urls),
                        confirmed=bool(self.urls), checked=self.checked is not None, leader_port=self.leader_port,
                        leader_ports=sorted(map(str, Path('/dev').glob('cu.usbserial*')))
                        + sorted(map(str, Path('/dev').glob('ttyUSB*'))))

    def set_state(self, **values):
        with self.lock:
            self.state.update(values)

    def start(self, work, phase):
        def run():
            try:
                work()
                self.set_state(phase='idle')
            except Exception as error:
                self.set_state(phase='idle', error=str(error))
        self.set_state(phase=phase, error=None, warning=None)
        self.worker = threading.Thread(target=run, name='panel-connection', daemon=True)
        self.worker.start()

    def choose_interface(self, name):
        if not re.fullmatch(r'[A-Za-z0-9]{1,15}', str(name)):
            raise ValueError('Select a network interface')
        self.interface = name
        try:
            return socket.if_nametoindex(name)
        except OSError:
            raise ValueError(f'No network interface {name}') from None

    def scan(self, interface):
        index = self.choose_interface(interface)
        self.start(lambda: self._scan(interface, index), 'scanning')

    def _scan(self, interface, index):
        names = parse_browse(run_text(['dns-sd', '-B', SERVICE], 2.5), index)
        if not names:
            self.set_state(devices=[])
            raise ValueError(f'No HexFellow controller on {interface}; check the cable and the robot power')
        devices = []
        for name in names:
            address = parse_resolve(run_text(['dns-sd', '-G', 'v6', f'{name}.local'], 1.5), index)
            devices.append(dict(name=name, address=address, role=self.known(name)))
        self.identify([device for device in devices if device['address']], interface)
        found = {}
        for device in devices:
            if device['address'] and device['role'] == 'arms':
                found.update(left=device['address'], right=device['address'])
            elif device['address'] and device['role'] == 'lift':
                found['lift'] = device['address']
        with self.lock:
            endpoints = {role: dict(value, address=found.get(role, value['address']))
                         for role, value in self.state['endpoints'].items()}
            self.state.update(devices=devices, endpoints=endpoints)

    def known(self, name):
        return {self.settings.get('arm_host'): 'arms', self.settings.get('lift_host'): 'lift'}.get(name)

    def identify(self, devices, interface):
        """Ask the unknown controllers what they are, unless the saved ones are all here.

        Every controller, the base included, listens on both arm ports, so an open
        port says nothing about the device behind it.
        """
        missing = {'arms', 'lift'}-{device['role'] for device in devices}
        unknown = {endpoint_url(dict(address=device['address'], port=DEFAULT_PORTS['right']), interface): device
                   for device in devices if device['role'] is None}
        if not missing or not unknown:
            return

        def received(event):
            if event.get('url') in unknown and event['role'] in missing:
                unknown[event['url']]['role'] = event['role']
        child = Child([sys.executable, '-m', 'hexfellow_deploy.robotics.hardware.arm_checks', 'identify', *unknown],
                      received)
        if not child.ended.wait(10.+5.*len(unknown)):
            child.hang_up()
            raise ValueError('Identifying the controllers timed out; type the addresses')

    def check(self, interface, endpoints):
        self.choose_interface(interface)
        chosen = {role: endpoint(endpoints.get(role) or {}, role) for role in ROLES
                  if role != 'lift' or str((endpoints.get(role) or {}).get('address', '')).strip()}
        if (chosen['left']['address'], chosen['left']['port']) == (chosen['right']['address'], chosen['right']['port']):
            raise ValueError('The left and right arm need different endpoints')
        urls = {role: endpoint_url(value, interface) for role, value in chosen.items()}
        with self.lock:
            self.checked, self.urls = None, {}
            self.state['endpoints'] = dict(self.state['endpoints'], **chosen)
            if 'lift' not in chosen:
                self.state['endpoints']['lift'] = dict(address='', port=DEFAULT_PORTS['lift'])
            self.state['checks'] = {}
        self.on_confirm({})
        self.start(lambda: self._check(interface, chosen, urls), 'checking')

    def _check(self, interface, chosen, urls):
        checks = {}
        for role, value in chosen.items():
            checks[role] = dict(ping=check_ping(value['address'], interface),
                                port=check_port(value['address'], value['port'], interface), device=None)
            self.set_state(checks={name: dict(row) for name, row in checks.items()})
        reachable = {role: urls[role] for role in chosen if checks[role]['port']['ok']}
        if reachable:
            def received(event):
                if event.get('name') in checks:
                    checks[event['name']]['device'] = event
                    self.set_state(checks={name: dict(row) for name, row in checks.items()})
            command = [sys.executable, '-m', 'hexfellow_deploy.robotics.hardware.arm_checks', 'probe']
            for role, url in reachable.items():
                command += [f'--{role}', url]
            child = Child(command, received)
            if not child.ended.wait(40.):
                child.hang_up()
                raise ValueError('Identifying the devices timed out')
        failed = [role for role in chosen if not (checks[role]['device'] or {}).get('ok')]
        if any(role != 'lift' for role in failed):
            raise ValueError('Connection check failed: '+', '.join(ROLE_NAMES[role] for role in failed))
        with self.lock:
            self.checked = dict(interface=interface, endpoints={role: chosen[role] for role in chosen if role not in failed},
                                urls={role: urls[role] for role in chosen if role not in failed})
            if 'lift' not in self.checked['urls']:
                self.state['warning'] = 'No lift: zero check and teleop are available, Trajectory and Return to zero are not'

    def confirm(self):
        with self.lock:
            if self.checked is None:
                raise ValueError('Pass the connection check first')
            self.urls = dict(self.checked['urls'])
            # The name of a checked controller recognises it in the next scan.
            for device in self.state['devices']:
                for key, role in (('arm_host', 'right'), ('lift_host', 'lift')):
                    if device['address'] and device['address'] == self.checked['endpoints'].get(role, {}).get('address'):
                        self.settings[key] = device['name']
            self.settings.update(interface=self.checked['interface'],
                                 endpoints=dict(self.settings.get('endpoints', {}), **self.checked['endpoints']))
        save_settings(self.path, self.settings)
        self.on_confirm(self.urls)

    def update_device(self, side, **values):
        """Keep the last check's row current; everything that moves checks again by itself."""
        with self.lock:
            row = self.state['checks'].get(side)
            if row and row.get('device'):
                self.state['checks'] = dict(self.state['checks'], **{
                    side: dict(row, device=dict(row['device'], **values))})

    def choose_leader(self, port):
        if not re.fullmatch(r'/dev/(cu|tty)[\w.-]+', str(port)):
            raise ValueError('Invalid leader serial port')
        self.leader_port = self.settings['leader_port'] = port
        save_settings(self.path, self.settings)


class ZeroCheck:
    """One arm at a time: limp, for comparing its straight pose with seven zero angles, calibrating,
    or clearing a communication timeout."""

    def __init__(self, present, update_device):
        self.present, self.update_device = present, update_device
        self.child = None
        self.state = dict(phase='idle', task=None, side=None, position_rad=None, error=None)
        self.lock = threading.Lock()

    def busy(self):
        return self.child is not None and self.child.alive

    def status(self):
        with self.lock:
            return dict(self.state)

    def start(self, task, side, url):
        with self.lock:
            self.state = dict(phase='connecting', task=task, side=side, position_rad=None, error=None)
        self.child = Child([sys.executable, '-m', 'hexfellow_deploy.robotics.hardware.arm_checks', task,
                            '--side', side, '--url', url, '--confirm-supported'],
                           self.received, self.exited, self.present)

    def received(self, event):
        with self.lock:
            kind = event['event']
            if kind == 'sample':
                self.state.update(position_rad=event['position_rad'])
                if self.state['phase'] in ('connecting', 'initializing'):
                    self.state['phase'] = 'active'
            elif kind in ('initializing', 'active', 'stopping', 'stopped', 'unconfirmed'):
                self.state['phase'] = kind
            elif kind == 'outside_limits':
                # The arm was released past a limit; the page shows how far each joint still is.
                self.state['limits_rad'] = [event['lower_rad'], event['upper_rad']]
                self.state['position_rad'] = event['sdk_positions']
            elif kind == 'calibrated':
                self.state['max_change_rad'] = event['max_change_rad']
                self.update_device(self.state['side'], calibrated=True)
            elif kind in ('clearing', 'cleared'):
                self.state['phase'] = kind
                if kind == 'cleared':
                    self.state['max_change_rad'] = event['max_change_rad']
                    self.update_device(self.state['side'], parking_stop=None)
            elif kind == 'done':
                self.state['done'] = event
            if event.get('error'):
                self.state['error'] = event['error']

    def exited(self, child):
        with self.lock:
            done = self.state.get('done')
            if self.state['phase'] in ('stopped', 'cleared'):
                return
            if self.state['task'] == 'clear-stop':
                # The arm was never taken, so there is no brake to confirm.
                self.state['phase'] = 'refused' if done is not None and not done['sent'] else 'not_cleared'
                self.state['error'] = self.state['error'] or ' '.join(list(child.log)[-2:])
                return
            # Nothing was acquired, so the arm never left its own position hold.
            if done is not None and not done['acquired']:
                self.state['phase'] = 'refused'
            else:
                self.state['phase'] = 'lost'
                self.state['error'] = self.state['error'] or ' '.join(list(child.log)[-2:])

    def stop(self):
        if self.busy():
            self.child.send('stop')


class Home(Recorder):
    """Move both arms slowly from where they are to a named zero pose."""

    def __init__(self, args, plant, poses):
        super().__init__(args, [], None, None)
        self.plant, self.poses = plant, poses
        self.model = None

    def screening_plant(self):
        """The trajectory folder's saved model, or without a folder the same robot built from its assets."""
        if self.plant is not None:
            return self.plant
        if self.model is None:
            self.model = build_screening_model()
        return self.model

    def start(self, pose):
        if pose not in self.poses:
            raise ValueError('Unknown zero pose')
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError('Another operation is running')
            self.cancel.clear()
            self.state = dict(phase='measuring', pose=pose, error=None)
            self.worker = threading.Thread(target=self.run, args=('home', pose), name='panel-home')
            self.worker.start()

    def perform(self, action, pose):
        if reason := self.pose_hold():
            raise ValueError(reason)
        goal = self.poses[pose]
        mapping = self.reviewed_mapping()
        directory = self.args.recordings/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_home_{pose}')
        still = dict(t=np.array([0., .01]), q=np.array([goal, goal]))
        initial, height = self.measure(directory/'before', still, mapping)
        offset = float(np.max(abs(initial-goal)))
        if offset > START_TOLERANCE_RAD:
            t, q = approach(initial, goal)
            self.set_state(phase='screening', seconds=float(t[-1]), offset_deg=math.degrees(offset))
            screen_poses(self.screening_plant(), np.vstack((q[::4], q[-1])), height+np.array([-.003, 0., .003]), self.cancel.is_set)
            # The read-only SDK validates the whole path before anything moves.
            self.arms(directory/'check', t, q, {})
            self.set_state(phase='moving', moving_since=time.time())
            self.arms(directory/'home', t, q, dict(home=pose, setup_only=True), execute=True)
            initial, _ = self.measure(directory/'after', still, mapping)
            offset = float(np.max(abs(initial-goal)))
        self.set_state(phase='done', offset_deg=math.degrees(offset))


def session_error(output, child, asked):
    """Why a POSITION stream session ended, from its result.json; None if it ended as asked."""
    result = None
    with suppress(OSError, ValueError):
        result = json.loads((Path(output)/'result.json').read_text())
    if result is None:
        return ('The control process died without confirming the brake. Check the arms; E-stop if needed. '
                + ' '.join(list(child.log)[-2:]))
    error = '; '.join(filter(None, [result.get('failure'), *(result.get('stop_errors') or [])])) or None
    if result.get('stop_errors'):
        error = 'Brake or release not confirmed. Check the arms; E-stop if needed. '+error
    # Braking on request is how the operator ended it, not a fault.
    if asked and not result.get('stop_errors') and 'cancelled by operator' in (result.get('failure') or ''):
        error = None
    return error


class Teleop:
    """One leader session at a time, run by leader_tools/panel_teleop.py.

    With force feedback the leader is pushed with the outside torque a NEXT model
    estimates on the robot (leader_tools/force_feedback.py); both arms must follow.
    """

    LIMITS = dict(max_speed=(.01, 1.), max_accel=(.05, 4.), align_j6_deg=(1., 30.), align_j7_deg=(1., 30.))
    GAIN = (0., .5)

    def __init__(self, args, present, takes, checkpoints=lambda: [], remember=lambda **values: None):
        self.args, self.present, self.takes = args, present, takes
        self.checkpoints, self.remember = checkpoints, remember
        self.child = None
        self.lock = threading.Lock()
        self.state = dict(phase='idle', status=None, error=None, output=None)
        self.asked = False

    def busy(self):
        return self.child is not None and self.child.alive

    def status(self):
        with self.lock:
            return dict(self.state)

    def settings(self, body):
        arms = body.get('arms', 'both')
        if arms not in ('both', 'left', 'right'):
            raise ValueError('Select the left arm, the right arm or both')
        values = {}
        for name, (low, high) in self.LIMITS.items():
            try:
                values[name] = float(body[name])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f'Invalid {name}') from None
            if not low <= values[name] <= high:
                raise ValueError(f'{name} must be between {low:g} and {high:g}')
        feedback = body.get('feedback') is True
        if feedback:
            if arms != 'both':
                raise ValueError('Force feedback needs both arms: the estimator measures both')
            if body.get('checkpoint') not in self.checkpoints():
                raise ValueError('Select one of the listed models for force feedback')
            values['feedback_gain'] = self.gain(body.get('feedback_gain'))
            values['checkpoint'] = body['checkpoint']
        return dict(arms=arms, feedback=feedback, **values)

    def gain(self, value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError('Invalid feedback gain') from None
        if not (math.isfinite(value) and self.GAIN[0] <= value <= self.GAIN[1]):
            raise ValueError(f'The feedback gain must be between {self.GAIN[0]:g} and {self.GAIN[1]:g}')
        return value

    def start(self, body, urls, leader_port):
        settings = self.settings(body)
        stamp = f'{datetime.now():%Y%m%d_%H%M%S_%f}'
        output = ROOT/'runs/leader_arm'/f'hardware_panel_{settings["arms"]}_{stamp}'
        command = [sys.executable, str(ROOT/'leader_tools/panel_teleop.py'), '--execute', '--arms', settings['arms'],
                   '--robot-mapping', str(self.args.mapping), '--output', str(output), '--port', leader_port,
                   '--max-speed', str(settings['max_speed']), '--max-accel', str(settings['max_accel']),
                   '--align-j6-deg', str(settings['align_j6_deg']),
                   '--align-j7-deg', str(settings['align_j7_deg']),
                   '--confirm-zero-checked', '--confirm-workspace-clear', '--confirm-estop-ready']
        for side in ('left', 'right'):
            if settings['arms'] in ('both', side):
                command += [f'--{side}-url', urls[side]]
        if settings['arms'] == 'both':
            # Allows takes; nothing is written before the first one starts.
            command += ['--record', str(self.takes.root/stamp)]
        if settings['feedback']:
            command += ['--feedback', '--checkpoint', str(ROOT/settings['checkpoint']),
                        '--feedback-gain', repr(settings['feedback_gain'])]
            self.remember(checkpoint=settings['checkpoint'])
        with self.lock:
            self.asked = False
            self.state = dict(phase='starting', status=None, error=None, output=str(output), settings=settings)
        self.child = Child(command, self.received, self.exited, self.present)

    def received(self, event):
        if event['event'] == 'status':
            with self.lock:
                previous = (self.state.get('status') or {}).get('motion')
                event['motion'] = event.get('motion') or previous
                before = ((self.state.get('status') or {}).get('recording') or {}).get('saved', 0)
                self.state.update(phase=event['state'], status=event, received=time.time())
            if ((event.get('recording') or {}).get('saved', 0)) != before:
                self.takes.refresh()

    def exited(self, child):
        with self.lock:
            error = session_error(self.state['output'], child, self.asked)
            self.state.update(phase='error' if error else 'stopped', error=error)
        self.takes.refresh()

    def record(self, name):
        if name == 'record-start' and self.busy() and self.state['settings']['arms'] != 'both':
            raise ValueError('Recording needs both arms')
        self.command(name)

    def command(self, name):
        if not self.busy():
            raise ValueError('Teleop is not running')
        if name == 'cancel':
            self.asked = True
        self.child.send(name)

    def feedback(self, body):
        """Switch force feedback on or off, or change its gain, during a session started with it."""
        if not self.busy() or not (self.state.get('settings') or {}).get('feedback'):
            raise ValueError('Teleop is not running with force feedback')
        if 'gain' in body:
            self.child.send(f'feedback-gain {self.gain(body["gain"])!r}')
        if 'enabled' in body:
            self.child.send('feedback-on' if body['enabled'] is True else 'feedback-off')


class Compliance:
    """One NEXT session at a time, run by scripts/panel_compliance.py.

    ``monitor`` only observes: it takes no arm and sends nothing, and shows the torque
    the model estimates from outside. ``compliance`` holds both arms in POSITION and lets
    the selected one yield to that torque, joint by joint (next_hardware_demo.py).
    """

    NUMBERS = ('seconds', 'contact_damping', 'max_excursion', 'reference_speed')
    VECTORS = ('joint_stiffness', 'joint_deadband', 'joint_speed_deadband')
    CONFIRMATIONS = ('zero-checked', 'workspace-clear', 'estop-ready', 'fixed-support', 'estimator-checked')
    SECONDS = (10., 600.)

    def __init__(self, args, present, settings, remember):
        self.args, self.present, self.settings, self.remember = args, present, settings, remember
        self.child = None
        self.lock = threading.Lock()
        self.state = dict(phase='idle', status=None, error=None, output=None)
        self.asked = False
        self.found, self.listed_at, self.described = [], -math.inf, {}

    def busy(self):
        return self.child is not None and self.child.alive

    def models(self):
        """The models in checkpoints/ that the hardware estimator runs, with their inputs and training data.

        One folder each, checkpoints/<name>/best.pt. A folder whose name starts with "_" holds a
        model the estimator does not run (scripts/next_checkpoints.py --mark names them) and is
        not listed; neither is a file whose own record the estimator would refuse.
        """
        if time.monotonic()-self.listed_at > 3.:
            from hexfellow_deploy.next.live import checkpoint_summary
            found, described = [], {}
            for path in sorted(ROOT.glob('checkpoints/*/best.pt')):
                if path.parent.name.startswith('_'):
                    continue
                with suppress(OSError):
                    stat = path.stat()
                    key = (str(path), stat.st_mtime_ns, stat.st_size)
                    summary = described[key] = (self.described[key] if key in self.described
                                                else checkpoint_summary(path))
                    if summary is not None:
                        found.append(dict(path=shown(path), name=path.parent.name,
                                          inputs=summary['inputs'], data=summary['data']))
            self.found, self.described, self.listed_at = found, described, time.monotonic()
        return self.found

    def checkpoints(self):
        return [model['path'] for model in self.models()]

    def status(self):
        models = self.models()
        with self.lock:
            return dict(self.state, models=models, checkpoints=[model['path'] for model in models],
                        checkpoint=self.settings.get('checkpoint'))

    def command(self, body, urls, output):
        """The child's arguments, checked by the demo script's own parser before anything starts."""
        mode = body.get('mode')
        if mode not in ('monitor', 'compliance'):
            raise ValueError('Select monitor or compliance')
        checkpoint = body.get('checkpoint')
        if checkpoint not in self.checkpoints():
            raise ValueError('Select one of the listed models')

        def number(value, name):
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f'Invalid {name}') from None
            if not math.isfinite(value):
                raise ValueError(f'Invalid {name}')
            return repr(value)
        seconds = number(body.get('seconds'), 'seconds')
        if not self.SECONDS[0] <= float(seconds) <= self.SECONDS[1]:
            raise ValueError(f'seconds must be between {self.SECONDS[0]:g} and {self.SECONDS[1]:g}')
        command = ['--hardware', '--mode', mode, '--checkpoint', str(ROOT/checkpoint),
                   '--robot-mapping', str(self.args.mapping), '--left-url', urls['left'], '--right-url', urls['right'],
                   '--seconds', seconds, '--port', '0', '--no-browser', '--output', str(output)]
        if mode == 'compliance':
            command += ['--execute', '--admittance', 'joint', '--arm', str(body.get('arm')),
                        *(f'--confirm-{name}' for name in self.CONFIRMATIONS)]
            for name in self.NUMBERS[1:]:
                command += ['--'+name.replace('_', '-'), number(body.get(name), name)]
            for name in self.VECTORS:
                values = body.get(name)
                if not isinstance(values, list) or len(values) != 7:
                    raise ValueError(f'{name} needs seven values, joints 1 to 7')
                command += ['--'+name.replace('_', '-'), *(number(value, name) for value in values)]
            if body.get('rezero') is not False:
                command.append('--rezero-after-arming')
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import next_hardware_demo as demo
        parser = demo.parser()

        def refuse(message):
            raise ValueError(message)
        parser.error = refuse
        demo.validate(parser, parser.parse_args(command))
        return command

    def start(self, body, urls):
        stamp = f'{datetime.now():%Y%m%d_%H%M%S_%f}'
        mode = body.get('mode')
        label = f'{mode}_{body.get("arm")}' if mode == 'compliance' else str(mode)
        output = ROOT/'runs/next_compliance'/f'panel_{stamp}_{label}'
        command = self.command(body, urls, output)
        output.parent.mkdir(parents=True, exist_ok=True)
        self.remember(checkpoint=body['checkpoint'])
        with self.lock:
            self.asked = False
            self.state = dict(phase='starting', status=None, error=None, output=shown(output), mode=mode,
                              arm=body.get('arm') if mode == 'compliance' else None)
        self.child = Child([sys.executable, str(ROOT/'scripts/panel_compliance.py'), *command],
                           self.received, self.exited, self.present)

    def received(self, event):
        if event['event'] == 'status':
            with self.lock:
                previous = (self.state.get('status') or {}).get('motion')
                event['motion'] = event.get('motion') or previous
                self.state.update(phase=event['state'], status=event, received=time.time())

    def exited(self, child):
        with self.lock:
            error = session_error(ROOT/self.state['output'], child, self.asked)
            self.state.update(phase='error' if error else 'stopped', error=error)

    def send(self, name):
        if not self.busy():
            raise ValueError('Compliance is not running')
        if name == 'resume':
            with self.lock:
                status = self.state.get('status') or {}
            if not status.get('ready'):
                raise ValueError('The estimator is not ready: keep both arms still and untouched')
        if name == 'cancel':
            self.asked = True
        self.child.send(name)


class Grasp:
    """The Grasp page: the head camera with the detector's boxes, and one run of scripts/next_grasp.py.

    The camera process (scripts/next_grasp_camera.py, in the detector's own environment) runs
    while the page is open; it holds no arm. ``start`` reaches for the grasp point it last
    gave, with the model last chosen on the Compliance page: the arm starts hanging at home,
    yields to a push on the way, the jaws close, the hand lifts the bottle and sets it down.
    """

    CONFIRMATIONS = Compliance.CONFIRMATIONS
    FRESH_S = 3.

    def __init__(self, args, present, settings, checkpoints):
        self.args, self.present, self.settings, self.checkpoints = args, present, settings, checkpoints
        self.child = self.camera = None
        self.lock = threading.Lock()
        self.state = dict(phase='idle', status=None, error=None, output=None)
        self.view, self.watched, self.asked = None, -math.inf, False
        self.opening = threading.Lock()
        self.frame = ROOT/'runs/next_grasp/panel_live.jpg'

    def busy(self):
        return self.child is not None and self.child.alive

    def tools(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import next_grasp
        return next_grasp

    def watch(self):
        """The page is open: keep the camera running. It stops 5 s after the last call."""
        self.watched = time.monotonic()
        with self.opening:
            if self.camera is None or not self.camera.alive:
                self.open_camera()

    def open_camera(self):
        tools = self.tools()
        missing = [shown(path) for path in (tools.FACTORY, tools.VISION_PYTHON, tools.WEIGHTS) if not path.exists()]
        if missing:
            raise ValueError(f'{", ".join(missing)} missing: see docs/NEXT_GRASP.md')
        import next_reach
        from hexfellow_deploy.next import target_camera
        pose = target_camera.base_from_optical(next_reach.kinematics(), tools.LIFT)
        self.frame.parent.mkdir(parents=True, exist_ok=True)
        self.frame.unlink(missing_ok=True)
        replay = [word for word in os.environ.get('NEXT_GRASP_IMAGES', '').split(':') if word]
        with self.lock:
            self.view = None
        self.camera = Child([str(tools.VISION_PYTHON), str(ROOT/'scripts/next_grasp_camera.py'),
                             '--factory', str(tools.FACTORY), '--pose', json.dumps(pose.tolist()),
                             '--weights', str(tools.WEIGHTS), '--frame', str(self.frame),
                             '--offset', json.dumps(list(tools.CAMERA_OFFSET)), *(['--images', *replay] if replay else [])],
                            self.saw, self.camera_exited, lambda: time.monotonic()-self.watched < 4.)
        if self.busy():
            self.camera.send('pause')

    def saw(self, event):
        with self.lock:
            self.view = dict(event, received=time.monotonic())

    def camera_exited(self, child):
        with self.lock:
            if not (self.view or {}).get('problem') and time.monotonic()-self.watched < 4.:
                self.view = dict(problem='The camera process stopped. '+' '.join(list(child.log)[-2:]), target=None,
                                 boxes=[], received=time.monotonic())

    def status(self):
        with self.lock:
            view = None if self.view is None else dict(
                {key: value for key, value in self.view.items() if key != 'received'},
                age_s=time.monotonic()-self.view['received'])
            return dict(self.state, camera=view, checkpoint=self.settings.get('checkpoint'))

    def start(self, urls, soft=False, travel=None):
        # How far a push may move a joint off the path, rad: the session's own 0.35 unless the page says.
        travel = .35 if travel is None else travel
        if type(travel) not in (int, float) or not .02 <= travel <= .6:
            raise ValueError('The largest travel must be between 0.02 and 0.6 rad')
        with self.lock:
            view = self.view or {}
        if view.get('target') is None or time.monotonic()-view['received'] > self.FRESH_S:
            raise ValueError('The camera has no grasp point right now')
        checkpoint = self.settings.get('checkpoint')
        if checkpoint not in self.checkpoints():
            raise ValueError('Choose a model on the Compliance page first')
        tools = self.tools()
        try:  # an unreachable point stops here, before any process starts
            tools.check_reach(view['target'], tools.LIFT, tools.PICK_UP)
        except SystemExit as refusal:
            raise ValueError(str(refusal)) from None
        output = ROOT/'runs/next_grasp'/f'panel_{datetime.now():%Y%m%d_%H%M%S_%f}'
        output.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.asked = False
            self.state = dict(phase='starting', status=None, error=None, output=shown(output), target=view['target'],
                              soft=soft, travel=travel)
        if self.camera is not None:
            self.camera.send('pause')  # picture only while the arm moves
        self.child = Child([sys.executable, str(ROOT/'scripts/next_grasp.py'), 'run', '--panel', *(['--soft'] if soft else []),
                            '--target', *(repr(float(x)) for x in view['target']), '--output', str(output),
                            '--checkpoint', str(ROOT/checkpoint), '--robot-mapping', str(self.args.mapping),
                            '--left-url', urls['left'], '--right-url', urls['right'], '--hardware', '--execute',
                            *(f'--confirm-{name}' for name in self.CONFIRMATIONS),
                            '--max-excursion', repr(float(travel)), '--seconds', '150', '--port', '0', '--no-browser'],
                           self.received, self.exited, self.present)

    def received(self, event):
        if event['event'] == 'status':
            with self.lock:
                self.state.update(phase=event['state'], status=event)

    def exited(self, child):
        output = ROOT/self.state['output']
        with self.lock:
            # Before the session has a folder nothing was connected: the script's own words say why.
            error = (session_error(output, child, self.asked) if output.exists()
                     else ' '.join(list(child.log)[-2:]) or 'The run did not start')
            self.state.update(phase='error' if error else 'stopped', error=error)
        if self.camera is not None:
            self.camera.send('detect')

    def send(self, name):
        if not self.busy():
            raise ValueError('No grasp is running')
        if name == 'cancel':
            self.asked = True
        self.child.send(name)

    def close(self):
        if self.camera is not None:
            self.camera.hang_up()


class Takes:
    """Teleoperation takes on disk. A take trains nothing until it is confirmed and exported."""

    SHOWN = 30

    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()
        self.worker = None
        self.rows, self.exporting, self.error = [], None, None
        self.refresh()

    @property
    def removed(self):
        """Where deleted takes go. Outside ``root``: training reads every exported take under it."""
        return self.root.with_name(self.root.name+'_removed')

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def refresh(self):
        rows = []
        for path in sorted(self.root.glob('*/take_*/take.json'), reverse=True):
            with suppress(OSError, ValueError, KeyError):
                take = json.loads(path.read_text())
                if take['empty']:
                    continue
                split = None
                with suppress(OSError, ValueError, KeyError):
                    split = json.loads((path.parent/'training/manifest.json').read_text())['split_role']
                rows.append(dict(id=f'{path.parent.parent.name}/{path.parent.name}', split=split, **{
                    key: take[key] for key in ('started_at', 'duration_s', 'eligible', 'reason')}))
        with self.lock:
            self.rows = rows

    def status(self):
        with self.lock:
            totals = {split: dict(takes=len(rows), seconds=sum(row['duration_s'] for row in rows))
                      for split in ('train', 'validation')
                      for rows in [[row for row in self.rows if row['split'] == split]]}
            return dict(rows=self.rows[:self.SHOWN], count=len(self.rows), totals=totals, root=os.path.relpath(self.root, ROOT),
                        removed=os.path.relpath(self.removed, ROOT),
                        exporting=self.exporting if self.busy() else None, error=self.error)

    def export(self, name, split):
        row = next((row for row in self.rows if row['id'] == name), None)
        if row is None or not row['eligible'] or row['split']:
            raise ValueError('This take cannot be exported')
        if split not in ('train', 'validation'):
            raise ValueError('Select train or validation')
        self.exporting, self.error = name, None
        self.worker = threading.Thread(target=self._export, args=(name, split), name='panel-export', daemon=True)
        self.worker.start()

    def _export(self, name, split):
        try:
            from hexfellow_deploy.next.events import export_training
            export_training(self.root/name, split)
        except Exception as error:
            self.error = f'{name}: {error}'
        self.refresh()

    def delete(self, name):
        """Take a take out of the list and out of the training data, exported or not.

        Its folder moves to ``removed`` and is not erased: a recording on the robot cannot be
        made again, and this is one click on a web page.
        """
        if next((row for row in self.rows if row['id'] == name), None) is None:
            raise ValueError('This take was not found')
        source, target = self.root/name, self.removed/name
        if target.exists():
            target = target.with_name(f'{target.name}_{datetime.now():%Y%m%d_%H%M%S_%f}')
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        with suppress(OSError):
            source.parent.rmdir()  # the session folder, once its last take has gone
        self.error = None
        self.refresh()


def read_gallery(directory):
    manifest = json.loads((directory/'preview_manifest.json').read_text())
    if not manifest.get('completed'):
        raise ValueError('The preview is incomplete')
    return manifest['episodes']


def shown(path):
    """A path as the pages show it: relative to the repository when it is inside."""
    with suppress(ValueError):
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    return str(path)


class Galleries:
    """The trajectory folder the Trajectory page shows and records from.

    Folders are the completed previews in the repository, in runs/ and beside the
    one the panel was launched with. Recordings of the launch folder go where the
    launch said; those of another folder go beside it, to ``<name>_hardware`` for
    a folder called ``<name>_preview``.
    """

    def __init__(self, args):
        self.args = args
        # Started without a folder, every folder records beside itself.
        output = getattr(args, 'output', None)
        self.launch = output.resolve() if output else None, Path(args.recordings).resolve()
        args.hold_directories = [args.recordings]

    def recordings(self, directory):
        if directory == self.launch[0]:
            return self.launch[1]
        return directory.with_name(directory.name.removesuffix('_preview')+'_hardware')

    def choices(self):
        output = getattr(self.args, 'output', None)
        current, found = output.resolve() if output else None, {}
        for base in (ROOT.resolve(), ROOT.resolve()/'runs', *(path.parent for path in (self.launch[0], current) if path)):
            for manifest in base.glob('*/preview_manifest.json'):
                found[manifest.parent.resolve()] = None
        if current:
            found[current] = None
        rows = []
        for directory in sorted(found, key=lambda path: path.name):
            try:
                episodes = len(read_gallery(directory))
            except (OSError, ValueError, KeyError, TypeError):
                if directory != current:
                    continue
                episodes = None
            rows.append(dict(path=shown(directory), name=directory.name, episodes=episodes,
                             recordings=shown(self.recordings(directory)), current=directory == current))
        return rows

    def find(self, path):
        """The folder and episodes of one of the choices; nothing else on disk can be named."""
        row = next((row for row in self.choices() if row['path'] == path), None)
        if row is None or row['episodes'] is None:
            raise ValueError('Select one of the listed trajectory folders')
        directory = (ROOT/path).resolve()
        return directory, read_gallery(directory)

    def use(self, directory):
        self.args.output, self.args.recordings = directory, self.recordings(directory)
        if self.args.recordings not in self.args.hold_directories:
            self.args.hold_directories.append(self.args.recordings)


def build_screening_model():
    """The simulated robot that collections save as plant.mjb, built from this checkout's assets.

    Screening sets the lift, the arms and the jaws itself; everything else, the base
    included, is at the origin as in every collection, so contacts are the same.
    """
    import tempfile
    from hexfellow_deploy.benchmark.run import scene_for_run
    from hexfellow_deploy.robot.joints import JOINTS
    from hexfellow_deploy.sim.scene import build_scene
    from hexfellow_deploy.sim.scene_config import load_scene

    with tempfile.TemporaryDirectory() as directory:
        return build_scene(load_scene(scene_for_run(directory, np.zeros(len(JOINTS)), .01)),
                           Path(directory)/'plant.xml').model


def zero_poses(mapping_path):
    """Model joint angles of each zero pose, left J1..J7 then right J1..J7."""
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping

    poses = {}
    with suppress(OSError, ValueError, KeyError):
        degrees = [json.loads((ROOT/f'configs/local/leader_arm/{side}_mapping_draft.json').read_text())
                   ['reference_joint_deg'] for side in ('left', 'right')]
        pose = np.radians(np.array(degrees, dtype=float).reshape(14))
        if np.isfinite(pose).all():
            poses['leader'] = pose
    mapping = RobotMapping.load(mapping_path)
    poses['mechanical'] = np.concatenate([mapping.arm_state(side, np.zeros(7), np.zeros(7))[0]
                                          for side in ('left', 'right')])
    return poses


class Panel:
    """The pages' state and actions. Only one activity may hold the robot."""

    def __init__(self, args, entries, sample, load):
        self.args = args
        self.lock = threading.RLock()
        self.seen = 0.
        self.recorder = Recorder(args, entries, sample, load)
        self.connection = Connection(args, self.use)
        plant = next((Path(row['data_path']).parent/'plant.mjb' for row in entries), None)
        self.poses = zero_poses(args.mapping)
        self.home = Home(args, plant, self.poses)
        self.zero = ZeroCheck(self.present, self.connection.update_device)
        self.takes = Takes(ROOT/'runs/next_teleop')
        self.galleries = Galleries(args)
        self.compliance = Compliance(args, self.present, self.connection.settings, self.remember)
        self.teleop = Teleop(args, self.present, self.takes, self.compliance.checkpoints, self.remember)
        self.grasp = Grasp(args, self.present, self.connection.settings, self.compliance.checkpoints)

    def remember(self, **values):
        self.connection.settings.update(values)
        save_settings(self.connection.path, self.connection.settings)

    def reload(self, entries):
        """Use a regenerated gallery, unless the robot is busy with the current one."""
        with self.lock:
            if self.activity():
                return False
            return self.recorder.reload(entries)

    def choose_gallery(self, path):
        """Show and record from another trajectory folder. Nothing moves."""
        with self.lock:
            self.require_idle()
            directory, entries = self.galleries.find(path)
            if not self.recorder.reload(entries):
                raise ValueError('A recording is waiting for review; export it or check a trajectory again first')
            self.galleries.use(directory)
            plant = next((Path(row['data_path']).parent/'plant.mjb' for row in entries), None)
            self.home.plant = plant or self.home.plant
            # The next launch opens the same folder.
            settings = self.connection.settings
            settings.update(output=shown(directory), recordings=shown(self.args.recordings))
            save_settings(self.connection.path, settings)

    def present(self):
        return time.monotonic()-self.seen <= OPERATOR_TIMEOUT_S

    def use(self, urls):
        self.args.left_url, self.args.right_url, self.args.theta_url = (urls.get(x) for x in ('left', 'right', 'lift'))

    def activity(self):
        if self.recorder.worker and self.recorder.worker.is_alive():
            return 'trajectory'
        if self.home.worker and self.home.worker.is_alive():
            return 'home'
        if self.takes.busy():
            return 'export'
        return next((name for name in ('connection', 'zero', 'teleop', 'compliance', 'grasp')
                     if getattr(self, name).busy()), None)

    def status(self):
        return dict(activity=self.activity(), connection=self.connection.status(), zero=self.zero.status(),
                    home=self.home.status(), teleop=self.teleop.status(), takes=self.takes.status(),
                    compliance=self.compliance.status(), grasp=self.grasp.status(),
                    poses={name: np.degrees(pose).round(1).tolist() for name, pose in self.poses.items()})

    def require_idle(self):
        if current := self.activity():
            raise ValueError(f'{ACTIVITIES[current]} is running; stop it first')

    def require_connection(self, *roles):
        urls = self.connection.urls
        if any(role not in urls for role in ('left', 'right')):
            raise ValueError('Check and confirm the connection on the Connection page first')
        if any(role not in urls for role in roles):
            raise ValueError('The lift is not connected; confirm it on the Connection page')
        return urls

    def record(self, action, index, confirmed):
        with self.lock:
            if action != 'stop':
                self.require_idle()
                if action != 'export':
                    self.require_connection('lift')
            self.recorder.submit(action, index, confirmed)

    def stop(self):
        """Stop whatever is running. Never refused."""
        for part in (self.teleop, self.compliance, self.grasp):
            if part.busy():
                part.child.send('finish')
        self.zero.stop()
        self.recorder.cancel.set()
        self.home.cancel.set()

    def submit(self, body):
        action = body['action']
        if action == 'stop':
            return self.stop()
        if action in ('teleop-finish', 'teleop-cancel', 'teleop-hold', 'teleop-resume'):
            return self.teleop.command(action.removeprefix('teleop-'))
        if action in ('record-start', 'record-stop'):
            return self.teleop.record(action)
        if action == 'teleop-feedback':
            return self.teleop.feedback(body)
        if action in ('compliance-finish', 'compliance-cancel', 'compliance-hold', 'compliance-resume'):
            return self.compliance.send(action.removeprefix('compliance-'))
        if action == 'grasp-watch':  # the camera only: it holds no arm, so it runs beside anything
            return self.grasp.watch()
        if action in ('grasp-finish', 'grasp-cancel'):
            return self.grasp.send(action.removeprefix('grasp-'))
        with self.lock:
            self.require_idle()
            if action == 'scan':
                self.connection.scan(body.get('interface'))
            elif action == 'check':
                self.connection.check(body.get('interface'), body.get('endpoints') or {})
            elif action == 'confirm':
                self.connection.confirm()
            elif action == 'leader-port':
                self.connection.choose_leader(body.get('port'))
            elif action == 'gallery':
                self.choose_gallery(body.get('path'))
            elif action == 'export':
                if body.get('confirmed') is not True:
                    raise ValueError('Operator confirmation is required')
                self.takes.export(body.get('take'), body.get('split'))
            elif action == 'delete-take':
                if body.get('confirmed') is not True:
                    raise ValueError('Operator confirmation is required')
                self.takes.delete(body.get('take'))
            elif action == 'monitor':
                # Observation only: no arm is taken and nothing is sent, so no confirmation.
                self.seen = time.monotonic()
                self.compliance.start(dict(body, mode='monitor'), self.require_connection())
            elif action in ('zero', 'calibrate', 'clear-stop', 'home', 'teleop', 'compliance', 'grasp'):
                if body.get('confirmed') is not True:
                    raise ValueError('Operator confirmation is required')
                # A page must be open before anything that depends on it moves.
                self.seen = time.monotonic()
                if action in ('zero', 'calibrate', 'clear-stop'):
                    side = body.get('side')
                    if side not in ('left', 'right'):
                        raise ValueError('Select the left or the right arm')
                    self.zero.start('release' if action == 'zero' else action, side, self.require_connection()[side])
                elif action == 'home':
                    self.require_connection('lift')
                    if self.home.plant is None:
                        raise ValueError('No simulation model for collision screening')
                    self.home.start(body.get('pose'))
                elif action == 'compliance':
                    self.compliance.start(dict(body, mode='compliance'), self.require_connection())
                elif action == 'grasp':
                    self.grasp.start(self.require_connection(), soft=body.get('soft') is True,
                                     travel=body.get('travel'))
                else:
                    self.teleop.start(body, self.require_connection(), self.connection.leader_port)
            else:
                raise ValueError('Unknown action')

    def close(self):
        self.stop()
        for part in (self.zero, self.teleop, self.compliance, self.grasp):
            if part.busy():
                part.child.hang_up()
        self.grasp.close()
        for part in (self.recorder, self.home):
            if part.worker:
                part.worker.join()
        for part, name in ((self.zero, 'Arm check'), (self.teleop, 'Teleop'), (self.compliance, 'Compliance'),
                           (self.grasp, 'Grasp')):
            if part.busy() and not part.child.ended.wait(10.):
                print(f'{name} process {part.child.process.pid} is still confirming the brake. Check the arms; E-stop if needed.', flush=True)


def serve(args, gallery, sample, load):
    import qpsolvers  # Load native numerical libraries before MuJoCo/Pinocchio.
    sys.path.insert(0, str(ROOT/'src'))
    os.environ.update(NO_PROXY='*', no_proxy='*')
    # Without a trajectory folder only the Trajectory page has nothing to show.
    args.output = args.output.resolve() if args.output else None
    entries = read_gallery(args.output) if args.output else []
    panel = Panel(args, entries, sample, load) if args.recordings else None
    token = secrets.token_urlsafe(24)
    files = {'/preview_manifest.json': args.output/'preview_manifest.json'} if args.output else {}
    served = args.output
    # Read once: a page must match the running server, also while its files are edited.
    texts = {path.name: path.read_text() for path in PAGES.iterdir() if path.suffix in ('.html', '.css', '.js')}
    controls = Path(__file__).with_name('next_preview_recording.html').read_text()

    def chooser():
        rows = panel.galleries.choices()
        options = ''.join(
            f'<option value="{html.escape(row["path"], quote=True)}"{" selected" if row["current"] else ""}>'
            f'{html.escape(row["name"])} · {row["episodes"] if row["episodes"] is not None else "?"} trajectories</option>'
            for row in rows)
        if args.output is None:
            return texts['gallery.html'].replace(
                '__OPTIONS__', '<option value="" selected disabled>None chosen</option>'+options).replace(
                'Recordings go to __RECORDINGS__', 'Each folder records beside itself')
        return texts['gallery.html'].replace('__OPTIONS__', options).replace(
            '__RECORDINGS__', html.escape(shown(args.recordings)))

    def trajectory():
        # The folder is the one chosen on the page, and it is read on every load, so a
        # regenerated gallery shows up.
        nonlocal entries, served
        directory = args.output
        if directory is None:
            note = ('Choose the trajectory folder to record from.' if panel.galleries.choices() else
                    'No completed trajectory folder is in this checkout; make one as in '
                    'docs/NEXT_TRAJECTORY_PREVIEW.md to record trajectories.')
            return ('<!doctype html><html lang="en"><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width, initial-scale=1">'
                    f'<title>HexFellow · Trajectory</title><body>{texts["shell.html"]}'
                    f'<main class="panel"><h1>Trajectory</h1>{chooser()}<p class="quiet">{note} '
                    'Connection, Teleop and Compliance need none.</p></main>')
        if directory != served:
            # Chosen on the page: the recorder holds the new folder's trajectories, and
            # the videos of the folder shown before are no longer served.
            files.clear()
            files['/preview_manifest.json'] = directory/'preview_manifest.json'
            entries, served = list(panel.recorder.entries.values()), directory
        with suppress(OSError, ValueError, KeyError):
            latest = read_gallery(directory)
            if latest != entries and (panel is None or panel.reload(latest)):
                entries = latest
        # Every folder names its clips episode_000.mp4 and so on. Each gets addresses of
        # its own, or the browser shows the clip it cached from the folder shown before.
        prefix = '/media/'+hashlib.sha256(str(directory).encode()).hexdigest()[:12]+'/'
        rows = []
        for entry in entries:
            row = dict(entry)
            for field in ('video', 'poster'):
                name = Path(entry[field]).name
                files[prefix+name] = directory/name
                row[field] = prefix+name
            rows.append(row)
        if panel is None:
            return gallery(directory, rows, write=False)
        page = gallery(directory, rows, controls=controls, write=False)
        return page.replace('<main>', texts['shell.html']+'<main>'+chooser(), 1)

    def page(name):
        return texts[f'{name}.html'].replace('__SHELL__', texts['shell.html'])

    pages = {'/trajectory': trajectory}
    if panel is None:
        pages['/'] = trajectory
    else:
        pages.update({'/': lambda: page('connection'), '/connection': lambda: page('connection'),
                      '/teleop': lambda: page('teleop'), '/compliance': lambda: page('compliance'),
                      '/grasp': lambda: page('grasp')})

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path):
            return str(files.get(urlsplit(path).path, ROOT/'.unserved'))

        def log_request(self, code='-', size='-'):
            # The pages poll several times a second; only failures are worth a line.
            if not str(getattr(code, 'value', code)).startswith(('2', '3')):
                super().log_request(code, size)

        def guarded(self):
            return self.headers.get('Host') == address

        def send_data(self, data, mime, status=200):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, data, status=200):
            self.send_data(json.dumps(data, default=float).encode(), 'application/json', status)

        def do_GET(self):
            path = urlsplit(self.path).path
            if not self.guarded():
                self.send_error(403)
            elif path in pages:
                self.send_data(pages[path]().replace('__RECORDING_TOKEN__', token).encode(), 'text/html; charset=utf-8')
            elif path in ('/panel.css', '/panel.js') and panel:
                mime = 'text/css' if path.endswith('.css') else 'text/javascript'
                self.send_data(texts[path[1:]].encode(), mime+'; charset=utf-8')
            elif path == '/api/panel' and panel:
                if self.headers.get('X-NEXT-Token') == token:
                    panel.seen = time.monotonic()
                self.send_json(panel.status())
            elif path == '/api/recording' and panel:
                self.send_json(panel.recorder.status())
            elif path == '/grasp/frame.jpg' and panel:
                try:
                    self.send_data(panel.grasp.frame.read_bytes(), 'image/jpeg')
                except OSError:
                    self.send_error(404)
            elif path in files:
                super().do_GET()
            else:
                self.send_error(404)

        def do_POST(self):
            if (not self.guarded() or not panel or self.path not in ('/api/recording', '/api/panel')
                    or self.headers.get('Origin') != 'http://'+address
                    or self.headers.get('X-NEXT-Token') != token):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 4096:
                    raise ValueError('Invalid request length')
                body = json.loads(self.rfile.read(size))
                if self.path == '/api/panel':
                    panel.submit(body)
                else:
                    panel.record(body['action'], int(body['index']), body.get('confirmed'))
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self.send_json({'error': str(error)}, 400)
            else:
                self.send_json(panel.status() if self.path == '/api/panel' else panel.recorder.status(), 202)

    def interrupt(*_):
        raise KeyboardInterrupt

    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        address = f'127.0.0.1:{server.server_port}'
        print(f'http://{address}/', flush=True)
        # A closed terminal stops the robot the same way as Ctrl-C.
        for name in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(name, interrupt)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if panel:
                panel.close()
