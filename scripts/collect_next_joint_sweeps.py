"""Simulation-only, independently excited joints for NEXT Appendix A.3.

Plans C3 septic segments through each joint's collision-free one-dimensional
range about nominal posture, then executes via the existing MIT SimulationPlant.
No hardware imports, direct state writes during execution, or truth model labels.
Collision range scanning uses a separate offline MjData; training targets are
recorded actuator torques from the actual integrated plant.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def smooth(u):
    x = np.clip(u, 0., 1.)
    return (x**4*(35-84*x+70*x*x-20*x**3),
            140*x**3*(1-x)**3,
            420*x*x*(1-x)**2*(1-2*x))


def duration(delta, speed, acceleration=.6, jerk=3.):
    # Exact/conservative maxima of derivatives of septic smoothstep on [0,1].
    d = float(np.max(np.abs(delta)))
    return np.ceil(max(1., 2.1875*d/speed, (7.514*d/acceleration)**.5,
                       (52.5*d/jerk)**(1/3)) * 100.) / 100.


def make_plan(q0, index, low, high, speed, extent, seed):
    rng = np.random.default_rng(seed)
    endpoints = [q0[index] + extent*(low-q0[index]),
                 q0[index] + extent*(high-q0[index])]
    if rng.integers(2):
        endpoints.reverse()
    segments, start, previous = [], 2., q0.copy()
    for value in [*endpoints, q0[index]]:
        target = q0.copy()
        target[index] = value
        seconds = duration(target-previous, speed)
        segments.append(dict(start_s=start, duration_s=seconds,
                             initial=previous.tolist(), target=target.tolist()))
        start += seconds + .5
        previous = target
    return dict(segments=segments, duration_s=start+1.5, joint_index=index,
                speed_rad_s=speed, extent=extent, seed=seed)


def sample(plan, t):
    q = np.array(plan['segments'][0]['initial'])
    v, a = np.zeros_like(q), np.zeros_like(q)
    for seg in plan['segments']:
        if t < seg['start_s']:
            break
        q0, q1 = np.array(seg['initial']), np.array(seg['target'])
        d = seg['duration_s']
        if t >= seg['start_s']+d:
            q, v, a = q1, np.zeros_like(q), np.zeros_like(q)
        else:
            s, ds, dds = smooth((t-seg['start_s'])/d)
            return q0+(q1-q0)*s, (q1-q0)*ds/d, (q1-q0)*dds/d**2
    return q, v, a


def flip_j5(q):
    """J5 half-turn with mirrored J6/J7: the recorded hardware posture.

    Same convention as preview_next_trajectories --flip-j5 --preserve-tool-axes,
    but applied before the range scan, so a J5 sweep stays inside its limits.
    """
    q = np.array(q, dtype=float)
    for j in (5, 12):
        q[j] += -np.pi if q[j] >= 0 else np.pi
        q[j+1:j+3] *= -1
    return q


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else float(x))+'\n')


def scan_ranges(plant, q0, lower, upper):
    """Connected collision-free slices, not a full configuration-space certificate."""
    data = plant.mj.MjData(plant.model)
    data.qpos[:] = plant.data.qpos
    indices = plant.next_qpos_indices
    ranges = []
    for j in range(14):
        endpoints = []
        for bound in (lower[j+1]+.15, upper[j+1]-.15):
            last = q0[j+1]
            for value in np.linspace(last, bound, max(2, int(abs(bound-last)/.025)+1)):
                data.qpos[indices] = q0[1:]
                data.qpos[indices[j]] = value
                plant.mj.mj_forward(plant.model, data)
                if any(c.dist < .005 for c in data.contact):
                    break
                last = value
            endpoints.append(float(q0[j+1]+.9*(last-q0[j+1])))
        ranges.append(endpoints)
    return np.array(ranges)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['train', 'validation', 'test'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--joints', type=int, nargs='+', default=list(range(14)))
    p.add_argument('--speeds', type=float, nargs='+', default=[.25, .65])
    p.add_argument('--reference-velocity', choices=['zero', 'trajectory'], default='zero')
    p.add_argument('--feedforward', choices=['zero', 'gravity'], default='gravity')
    p.add_argument('--extent', type=float, default=.9)
    p.add_argument('--flip-j5', action='store_true', help='Sweep about the hardware wrist posture')
    p.add_argument('--spec', type=Path, help='JSON rows of joint, speed_index, speed, low, high. '
                   'Replaces --joints/--speeds/--extent; ranges are clipped to the collision scan')
    args = p.parse_args()
    spec = json.loads(args.spec.read_text()) if args.spec else None
    if spec is not None:
        args.joints, args.speeds, args.extent = [], [row['speed'] for row in spec], 1.
        if any(row['joint'] not in range(14) or not row['low'] < row['high'] for row in spec):
            p.error('Invalid --spec row')
    if not 0 < args.extent <= 1 or any(j not in range(14) for j in args.joints):
        p.error('Require extent in (0,1] and joint indices 0..13')
    if any(not np.isfinite(s) or not 0 < s <= .8 for s in args.speeds):
        p.error('Speeds must be positive and <=0.8 rad/s')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    from hexfellow_deploy.benchmark.run import (initial_state, scene_for_run,
        experiment_profile, load_motion_profile, ContactAudit, JOINTS)
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.next.direct import DirectJointReference
    from hexfellow_deploy.simulation import SimulationPlant
    from collect_next_test import inspect_episode

    profile_path = experiment_profile(args.output, version='v1', hz=100, fast=False,
                                      tuning={}, dynamics=False)
    profile = load_motion_profile(profile_path)
    config_path = args.output/'controller.yaml'
    config_path.write_text(yaml.safe_dump(dict(motion_profile=str(profile_path),
        measured_pose_tracking=False, arm_velocity_limit_rad_s='profile',
        lift_velocity_limit_m_s=.025)))
    kinematics = Kinematics(ROOT/'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf',
                            load_assembly(ROOT/'configs/robot/maver_gp80.yaml'))
    core = UMIPinkIK(kinematics, config_path).core
    q0 = flip_j5(initial_state('nominal')) if args.flip_j5 else initial_state('nominal')
    lower, upper = core.model.lowerPositionLimit, core.model.upperPositionLimit
    manifest = dict(kind='next_free_motion_test_suite', schema_version=1,
        split_role=args.split, seed=args.seed, completed=False, episodes=[],
        scope='Simulated direct joint-space MIT reference, fixed nominal posture; no IK remapping')
    ranges = None
    failures = []
    groups = ([(row['joint'], [(row['speed_index'], row['speed'], (row['low'], row['high']))]) for row in spec]
              if spec is not None else [(j, [(k, v, None) for k, v in enumerate(args.speeds)]) for j in args.joints])
    for j, sweeps in groups:
        for k, speed, bounds in sweeps:
            name = f'joint_{j:02d}_speed_{k}'
            out = args.output/name
            out.mkdir()
            plant = SimulationPlant(scene_for_run(out, q0, .01), out/'plant', profile=profile,
                effort_limits=profile.mit_servo.torque_limit_nm, realtime=False)
            direct = DirectJointReference(core.model, profile, core.gravity_model, q0,
                velocity_mode=args.reference_velocity, feedforward=args.feedforward)
            plant.next_events.update_metadata(controller_mode='direct_mit', qp_enabled=False,
                reference_velocity=args.reference_velocity, feedforward=args.feedforward,
                source='script_joint_sweeps', seed=args.seed+31*j+k,
                profile_sha256=profile.sha256, initial_q=q0.tolist())
            audit = ContactAudit(plant.physics_audit, plant.model)
            plant.physics_audit = audit
            if ranges is None:
                ranges = scan_ranges(plant, q0, lower, upper)
                json_write(args.output/'planned_ranges.json', dict(joint_names=list(JOINTS[1:]),
                    nominal=q0[1:], ranges=ranges, urdf_lower=lower[1:], urdf_upper=upper[1:],
                    note='Connected 1D collision-enabled slices at nominal posture, 0.025 rad scan, '
                         '0.15 rad limit margin and 10% retreat; not all joint combinations.'))
            low, high = ranges[j]
            if bounds is not None:
                low, high = max(low, bounds[0]), min(high, bounds[1])
                if not low <= q0[j+1] <= high:
                    raise ValueError(f'{name}: the range excludes the nominal posture')
            plan = make_plan(q0, j+1, low, high, speed, args.extent, args.seed+31*j+k)
            json_write(out/'plan.json', plan)
            limit_v = np.array(profile.arm_velocity_rad_s)
            ref_margin, measured_margin = float('inf'), float('inf')
            ref_ratio, measured_ratio = 0., 0.
            failure = None
            plant.acquire()
            try:
                for step in range(int(round(plan['duration_s']*100))):
                    measured = plant.read()
                    now = float(measured['timestamp_s'])
                    q = np.array([measured['joint_positions'][n] for n in JOINTS])
                    qd, vd, ad = sample(plan, now)
                    measured_v = np.array([measured['joint_velocities'][n] for n in JOINTS])
                    mit = direct.command(now, qd, vd, ad, q, measured_v)
                    plant.submit(step, dict(joint_positions=dict(zip(JOINTS, qd)),
                        base_velocity_body=[0.,0.,0.], gripper_open=dict(left=None,right=None)), mit, q_target=qd[1:])
                    plant.advance(.01)
                    if plant.acknowledgement(step) is None:
                        raise RuntimeError('Command was not applied')
                    row = plant.next_recorder.samples[-1]
                    ref_margin = min(ref_margin, float(np.min(np.minimum(qd[1:]-lower[1:], upper[1:]-qd[1:]))))
                    measured_margin = min(measured_margin, float(np.min(np.minimum(row['q']-lower[1:], upper[1:]-row['q']))))
                    ref_ratio = max(ref_ratio, float(np.max(abs(vd[1:])/limit_v)))
                    measured_ratio = max(measured_ratio, float(np.max(abs(row['qdot'])/limit_v)))
                    if audit.steps or audit.saturated_steps or measured_margin < 0 or measured_ratio > 1.0001:
                        raise RuntimeError('Contact, saturation, or joint-limit violation; episode rejected')
            except Exception as error:
                failure = str(error)
                plant.next_events.event('fault', time_s=float(plant.data.time), reason=failure)
                failures.append(name)
            finally:
                plant.close()
            checks = dict(reference_position_margin_rad=ref_margin, measured_position_margin_rad=measured_margin,
                reference_velocity_ratio=ref_ratio, measured_velocity_ratio=measured_ratio)
            json_write(out/'summary.json', dict(completed=failure is None, failure=failure,
                                                contacts=audit.report(), constraint_checks=checks))
            json_write(out/'metadata.json', dict(motion_start_s=2., motion_end_s=plan['duration_s']-2.))
            details, reasons = inspect_episode(out, 1 if failure else 0)
            manifest['episodes'].append(dict(name=name, data_path=f'{name}/plant/next_data.npz',
                summary_path=f'{name}/summary.json', accepted=not reasons, rejection_reasons=reasons,
                **details))
            manifest['accepted_duration_s'] = sum(e['duration_s'] for e in manifest['episodes'] if e['accepted'])
            json_write(args.output/'manifest.json', manifest)
            print(name, f"{details['duration_s']:.2f}s", reasons or 'accepted', flush=True)
    manifest['completed'] = not failures and all(e['accepted'] for e in manifest['episodes'])
    json_write(args.output/'manifest.json', manifest)
    if not manifest['completed']:
        raise RuntimeError('Rejected episodes retained. Inspect manifest before use.')

if __name__ == '__main__':
    main()
