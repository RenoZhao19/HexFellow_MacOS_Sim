"""Hardware recording of the trajectories in a NEXT gallery. Served by next_panel."""
from contextlib import contextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import math
import threading

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEED_SCALE = 1.
START_TOLERANCE_RAD = .01
RECORD_ENTRY_TOLERANCE_RAD = .045
LIFT_TOLERANCE_M = .003


def same_planner(recorded, current):
    """Whether a preview was planned by the planner in use now, with the same parameters.

    The planner is known by its file name and content hash. The folder it sits in is not
    compared: it is the checkout that made the preview, and a gallery is also opened from
    other checkouts and computers, where the same planner has another path.
    """
    if not recorded or not current:
        return recorded == current
    plan = lambda entry: dict(entry, planner_source=Path(entry.get('planner_source', '')).name)
    return plan(recorded) == plan(current)


def approach(start, goal):
    """Blend both arm references on the same clock at up to 5 deg/s per joint."""
    delta = goal-start
    ticks = math.ceil(100 * 1.875 * max(abs(delta)) / math.radians(5))
    u = np.linspace(0., 1., ticks+1)
    blend = u**3 * (10 + u*(-15 + 6*u))
    q = np.concatenate((start + blend[:, None]*delta, np.repeat(goal[None, :], 200, axis=0)))
    return np.arange(len(q))/100, q


def recording_plan(start, times, q):
    """Hold control from the measured pose into the original episode."""
    setup_t, setup_q = approach(start, q[0])
    entry_s = len(setup_t)/100
    return (np.concatenate((setup_t, times + entry_s)),
            np.concatenate((setup_q, q)), len(setup_t), entry_s)


def screen_poses(plant, positions, heights, cancelled):
    """Refuse joint positions with contact or near a joint limit; plant is a model or its .mjb path."""
    import mujoco
    from hexfellow_deploy.robot.joints import JOINTS

    model = plant if isinstance(plant, mujoco.MjModel) else mujoco.MjModel.from_binary_path(str(plant))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    ids = [model.joint(name).id for name in JOINTS[1:]]
    address = model.jnt_qposadr[ids]
    limits = model.jnt_range[ids]
    if min((positions-limits[:, 0]).min(), (limits[:, 1]-positions).min()) < .05:
        raise ValueError('The trajectory enters the model joint limit margin')
    lift = int(model.joint(JOINTS[0]).qposadr[0])
    jaws = [int(model.joint(f'{side}_jaw_{finger}').qposadr[0])
            for side in ('left', 'right') for finger in ('positive', 'negative')]
    for height in heights:
        if cancelled():
            raise RuntimeError('Stopped')
        data.qpos[lift] = height
        for left, right in ((0., 0.), (.04, .04), (.04, 0.), (0., .04)):
            data.qpos[jaws] = [left, left, right, right]
            for position in positions:
                data.qpos[address] = position
                mujoco.mj_fwdPosition(model, data)
                if data.ncon:
                    raise ValueError(f'Simulation screening found contact (lift at {height:.3f} m)')


class Recorder:
    def __init__(self, args, entries, sample, load):
        self.args = args
        self.entries = {row['index']: row for row in entries}
        self.sample = sample
        self.load = load
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.worker = None
        self.state = {'phase': 'idle'}
        self.checked = None
        self.raw = None

    def status(self):
        with self.lock:
            return dict(self.state)

    def reload(self, entries):
        with self.lock:
            # A recording waiting for review still belongs to the old entries.
            if (self.worker and self.worker.is_alive()) or self.state['phase'] == 'recorded':
                return False
            self.entries = {row['index']: row for row in entries}
            self.checked, self.raw, self.state = None, None, {'phase': 'idle'}
            return True

    def submit(self, action, episode, confirmed):
        with self.lock:
            if action == 'stop':
                if self.worker and self.worker.is_alive():
                    self.cancel.set()
                return
            if self.worker and self.worker.is_alive():
                raise ValueError('Another operation is running')
            if episode not in self.entries:
                raise ValueError('The selected trajectory was not found')
            if action not in {'check', 'align', 'record', 'export'}:
                raise ValueError('Unknown action')
            if action != 'check' and confirmed is not True:
                raise ValueError('Operator confirmation is required')
            if action in {'align', 'record'}:
                if reason := self.pose_hold():
                    raise ValueError(reason)
                if self.checked is None or self.checked['index'] != episode:
                    raise ValueError('Check the selected trajectory first')
                phases = {'align': 'ready_to_align', 'record': 'ready_to_record'}
                if self.state['phase'] != phases[action]:
                    raise ValueError('Not allowed from the current pose or check state')
            if action == 'export' and (not self.raw or self.raw[0] != episode):
                raise ValueError('There is no recording to review')
            self.cancel.clear()
            phase = {'check': 'checking', 'align': 'aligning', 'record': 'recording', 'export': 'exporting'}[action]
            self.state = dict(self.state, phase=phase, index=episode, error=None, detail=None)
            self.worker = threading.Thread(target=self.run, args=(action, episode), name='next-position')
            self.worker.start()

    def set_state(self, **state):
        with self.lock:
            self.state.update(state)

    def pose_hold(self):
        # A hold left in a recordings folder used earlier in this launch still applies
        # after the Trajectory page switched to another folder.
        for directory in dict.fromkeys((self.args.recordings, *getattr(self.args, 'hold_directories', ()))):
            path = directory/'position_pose_hold.txt'
            if path.is_file() and (reason := path.read_text().strip()):
                return reason
        return ''

    def prepare(self, index):
        entry = self.entries[index]
        if entry.get('mode') != 'planned' or abs(entry['duration_s']-entry['source_duration_s']) > 1e-6:
            raise ValueError('Recording needs a full planned preview')
        path = Path(entry['data_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['data_sha256']:
            raise ValueError('The preview source changed; regenerate the preview')
        recorded_plan = entry.get('planner') or {}
        flip_j5 = bool(recorded_plan.get('j5_offset_rad'))
        rows, provenance = self.sample(path, self.load(path), speed=SPEED_SCALE, flip_j5=flip_j5,
                                       preserve_tool_axes=bool(recorded_plan.get('preserve_tool_axes_after_j5')))
        if not same_planner(entry['planner'], provenance):
            raise ValueError('The planner or trajectory parameters changed; regenerate the preview')
        if flip_j5:
            frozen = self.args.output/Path(entry['position_plan']).name
            raw = frozen.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry['position_plan_sha256']:
                raise ValueError('The saved position plan changed; regenerate the preview')
            with np.load(BytesIO(raw), allow_pickle=False) as samples:
                if any(not np.array_equal(samples[key], rows[field]) for key, field in (
                        ('time_s','time_s'), ('q_target','q_cmd'), ('joint_names','joint_names'), ('lift_m','lift_m'))):
                    raise ValueError('The saved position plan differs from the current planner')
        if np.ptp(rows['lift_m']) > 1e-8:
            raise ValueError('Only trajectories with a fixed lift are supported')
        return {'index': index, 'plant': path.parent/'plant.mjb', 't': rows['time_s'],
                'q': rows['q_cmd'], 'lift': float(rows['lift_m'][0]), 'provenance': provenance}

    def arms(self, directory, times, q, metadata, *, execute=False):
        from hexfellow_deploy.robotics.hardware.next_position import run_hardware

        if execute and self.cancel.is_set():
            raise RuntimeError('Stopped')
        directory.mkdir(parents=True, exist_ok=False)
        config = SimpleNamespace(output=directory, mapping=self.args.mapping, pilot=False,
                                 probe=not execute, execute=execute, left_url=self.args.left_url,
                                 right_url=self.args.right_url, confirm_zero_checked=execute,
                                 confirm_workspace_clear=execute, confirm_estop_ready=execute,
                                 cancelled=self.cancel.is_set, replay_limits=getattr(self.args, 'replay_limits', None))
        if execute:
            from hexfellow_deploy.robot.joints import JOINTS
            np.savez_compressed(directory/'position_plan.npz', time_s=times, q_target=q,
                                joint_names=np.array(JOINTS[1:]))
        report = run_hardware(config, times, q, metadata)
        (directory/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        # A run cut short only by host timing keeps its earlier frames for review.
        if not report['completed'] and not (execute and report.get('recorded_until_fault')):
            raise RuntimeError(report.get('failure') or 'The POSITION run did not complete')
        return report

    @contextmanager
    def lift_device(self, *, move=False):
        from hexfellow_deploy.robotics.hardware.hexfellow_control_console import (
            EndpointSpec, ThetaConsoleDevice, _load_vendor_sdk, _wait_for_device,
        )
        from hexfellow_deploy.robotics.hardware.readonly_sdk import readonly_api_type

        api_type, command_type, types = _load_vendor_sdk()
        if not move:
            api_type = readonly_api_type(api_type)
        spec = EndpointSpec('theta', 'Theta', self.args.theta_url, 'RtTheta2', 50)
        api = api_type(ws_url=spec.url, control_hz=spec.control_hz, enable_kcp=False, local_port=0)
        try:
            sdk = _wait_for_device(api, types[spec.expected_robot_type], 5., endpoint_name='theta')
            lift = ThetaConsoleDevice(spec, sdk, command_type, 5.)
            try:
                yield lift
            finally:
                lift.release()
        finally:
            api.close()

    @staticmethod
    def lift_height(device, mapping):
        snapshot = device.probe()
        device._require_healthy(snapshot)
        return mapping.lift_position(snapshot['position_m'], snapshot['position_range_m'])

    def move_lift(self, target, mapping):
        from hexfellow_deploy.robotics.hardware.hexfellow_control_console import THETA_MAX_STEP_M

        with self.lift_device(move=True) as lift:
            lift.acquire(cancelled=self.cancel.is_set)
            state = lift.status()
            sdk_goal = mapping.lift_command(target, state['position_range_m'])
            sdk_start = float(state['position_m'])
            steps = math.ceil(abs(sdk_goal-sdk_start)/(THETA_MAX_STEP_M*.9))
            for value in np.linspace(sdk_start, sdk_goal, steps+1)[1:]:
                if self.cancel.is_set():
                    raise RuntimeError('Stopped')
                lift.execute(lift.preview_move(float(value)), cancelled=self.cancel.is_set)
            return self.lift_height(lift, mapping)

    def measure(self, directory, plan, mapping):
        report = self.arms(directory, plan['t'], plan['q'], {})
        sides = [report['arms'][side] for side in ('left', 'right')]
        if any(not arm['calibrated'] or arm['session_holder'] for arm in sides):
            raise ValueError('Both arms must be calibrated and free of other control sessions')
        with self.lift_device() as lift:
            height = self.lift_height(lift, mapping)
        return np.concatenate([arm['model_q_rad'] for arm in sides]), height

    def readiness(self, plan, q, height):
        arm_error = float(np.max(abs(q-plan['q'][0])))
        lift_error = abs(height-plan['lift'])
        ready = arm_error <= RECORD_ENTRY_TOLERANCE_RAD and lift_error <= LIFT_TOLERANCE_M
        hold = self.pose_hold()
        self.set_state(phase='pose_hold' if hold else 'ready_to_record' if ready else 'ready_to_align',
                       detail=hold or None,
                       arm_error_deg=math.degrees(arm_error), lift_mm=height*1000,
                       target_lift_mm=plan['lift']*1000, replay_s=float(plan['t'][-1]),
                       entry_tolerance_deg=math.degrees(RECORD_ENTRY_TOLERANCE_RAD))

    def run(self, action, index):
        try:
            self.perform(action, index)
        except Exception as error:
            self.checked = None
            self.set_state(phase='stopped' if self.cancel.is_set() else 'error', error=str(error))

    def reviewed_mapping(self):
        from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping

        mapping = RobotMapping.load(self.args.mapping)
        if not mapping.effective_review.get('mapping_checked') or not mapping.data.get('next_position_mapping_review'):
            raise ValueError('A POSITION mapping verified on this machine is required')
        return mapping

    def perform(self, action, index):
        if action == 'export':
            from hexfellow_deploy.next.events import export_training
            _, recording, split = self.raw
            quality = export_training(recording, split)
            self.set_state(phase='exported', export_path=str(recording/'training'), aligned_samples=sum(
                item['samples'] for item in quality['episodes']))
            return

        mapping = self.reviewed_mapping()
        directory = self.args.recordings / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + f'_{index:03d}_{action}')
        plan = self.prepare(index) if action == 'check' else self.checked
        if plan.get('mapping_sha256', mapping.sha256) != mapping.sha256:
            raise ValueError('The mapping changed; check again')
        plan['mapping_sha256'] = mapping.sha256
        initial, height = self.measure(directory/'before', plan, mapping)
        heights = plan['lift'] + np.array([-LIFT_TOLERANCE_M, 0., LIFT_TOLERANCE_M])
        if action == 'check':
            screen_poses(plan['plant'], np.vstack((plan['q'][::4], plan['q'][-1])), heights, self.cancel.is_set)
            self.checked = plan
            self.readiness(plan, initial, height)
            return
        if reason := self.pose_hold():
            raise ValueError(reason)
        notes = {'preview': self.entries[index]['name'], 'planner': plan['provenance'],
                 'lift_plan_m': plan['lift'], 'lift_measured_m': height}
        if action == 'align':
            t, q = approach(initial, plan['q'][0])
            # Screen the lift alone at the measured arm posture, then both arm paths at goal lift.
            scan = np.linspace(height, plan['lift'], max(2, math.ceil(abs(height-plan['lift'])/.002)+1))
            screen_poses(plan['plant'], initial[None, :], scan, self.cancel.is_set)
            screen_poses(plan['plant'], np.vstack((q[::4], q[-1])), heights, self.cancel.is_set)
            # The read-only SDK validates the entire approach before anything moves.
            self.arms(directory/'check_approach', t, q, {})
            if abs(height-plan['lift']) > LIFT_TOLERANCE_M:
                self.set_state(detail='Moving the lift')
                height = self.move_lift(plan['lift'], mapping)
            if abs(height-plan['lift']) > LIFT_TOLERANCE_M:
                raise ValueError('The lift did not reach the planned height')
            self.set_state(detail='Moving both arms')
            if np.max(abs(initial-plan['q'][0])) > START_TOLERANCE_RAD:
                self.arms(directory/'approach', t, q, dict(notes, setup_only=True), execute=True)
            settled, height = self.measure(directory/'after', plan, mapping)
            self.set_state(detail=None)
            self.readiness(plan, settled, height)
            return
        entry_error = float(np.max(abs(initial-plan['q'][0])))
        if (entry_error > RECORD_ENTRY_TOLERANCE_RAD
                or abs(height-plan['lift']) > LIFT_TOLERANCE_M):
            raise ValueError('The arms are too far from the start; check and align again')
        entry = self.entries[index]
        source_manifest = Path(entry.get('source_manifest') or '')
        split = source_manifest.parent.name
        if split not in ('train', 'validation', 'test'):
            manifest = json.loads(source_manifest.read_text()) if source_manifest.is_file() else {}
            split = manifest.get('split_role')
        if split not in ('train', 'validation', 'test'):
            raise ValueError('The preview has no train / validation / test split')
        times, q, record_from_index, entry_s = recording_plan(initial, plan['t'], plan['q'])
        screen_poses(plan['plant'], np.vstack((q[:record_from_index:4], q[record_from_index])),
                     heights, self.cancel.is_set)
        recording = directory/'replay'
        report = self.arms(recording, times, q, dict(notes, speed_scale=SPEED_SCALE,
                  record_from_index=record_from_index, episode_start_s=entry_s,
                  initial_entry_error_deg=math.degrees(entry_error)), execute=True)
        self.raw = (index, recording, split)
        # The arms are braked mid-plan after a fault; the next recording needs a new check.
        self.set_state(phase='recorded', raw_path=str(recording/'next_raw'), execution=report.get('execution'),
                       fault=None if report['completed'] else report.get('failure') or 'The POSITION run did not complete')
