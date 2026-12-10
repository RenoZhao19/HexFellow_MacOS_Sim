"""Simulate given joint-space plans and write a NEXT collection for the preview page.

Each plan holds point-to-point segments in the format of collect_next_joint_sweeps,
whose sampler the preview and the hardware replay use. Any number of joints may move
in a segment. Simulation only: no hardware imports, no IK. An episode with contact,
torque saturation or a joint-limit violation is rejected.

The plans file maps each split to its episodes:
    {"train": [{"name": "multi_000", "segments": [{"start_s", "duration_s", "initial", "target"}, ...],
                "duration_s": 60.0}], "validation": [...], "test": [...]}
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from collect_next_joint_sweeps import json_write, sample  # noqa: E402

SPLITS = ('train', 'validation', 'test')


def check_plan(plan):
    """Segments must join up, in order, with the lift fixed and the arms ending where they began."""
    segments = plan['segments']
    if not segments:
        raise ValueError('A plan needs at least one segment')
    previous, end = np.array(segments[0]['initial'], dtype=float), 0.
    home = previous
    for segment in segments:
        initial, target = np.array(segment['initial'], dtype=float), np.array(segment['target'], dtype=float)
        if initial.shape != (15,) or target.shape != (15,) or not np.isfinite([initial, target]).all():
            raise ValueError('A segment needs 15 finite joint positions, lift first')
        if not np.array_equal(initial, previous):
            raise ValueError('A segment does not start where the last one ended')
        if segment['start_s'] < end or segment['duration_s'] <= 0:
            raise ValueError('Segments overlap')
        if target[0] != home[0]:
            raise ValueError('The lift must stay fixed')
        previous, end = target, segment['start_s']+segment['duration_s']
    if not np.array_equal(previous, home):
        raise ValueError('A plan must end at its starting posture')
    if plan['duration_s'] < end:
        raise ValueError('The plan is shorter than its segments')


def simulate(out, plan, core, profile, settings):
    """Follow one plan in the simulated plant. Returns the failure, or None."""
    from hexfellow_deploy.benchmark.run import scene_for_run, ContactAudit, JOINTS
    from hexfellow_deploy.next.direct import DirectJointReference
    from hexfellow_deploy.simulation import SimulationPlant

    out.mkdir()
    json_write(out/'plan.json', plan)
    q0 = np.array(plan['segments'][0]['initial'])
    lower, upper = core.model.lowerPositionLimit[1:], core.model.upperPositionLimit[1:]
    plant = SimulationPlant(scene_for_run(out, q0, .01), out/'plant', profile=profile,
                            effort_limits=profile.mit_servo.torque_limit_nm, realtime=False)
    direct = DirectJointReference(core.model, profile, core.gravity_model, q0, **settings)
    plant.next_events.update_metadata(controller_mode='direct_mit', qp_enabled=False, source='script_plans',
                                      profile_sha256=profile.sha256, initial_q=q0.tolist(),
                                      reference_velocity=settings['velocity_mode'],
                                      feedforward=settings['feedforward'])
    audit = ContactAudit(plant.physics_audit, plant.model)
    plant.physics_audit = audit
    limit = np.array(profile.arm_velocity_rad_s)
    margins, ratios, failure = np.full(2, np.inf), np.zeros(2), None
    plant.acquire()
    try:
        for step in range(int(round(plan['duration_s']*100))):
            measured = plant.read()
            now = float(measured['timestamp_s'])
            q = np.array([measured['joint_positions'][n] for n in JOINTS])
            v = np.array([measured['joint_velocities'][n] for n in JOINTS])
            qd, vd, ad = sample(plan, now)
            mit = direct.command(now, qd, vd, ad, q, v)
            plant.submit(step, dict(joint_positions=dict(zip(JOINTS, qd)), base_velocity_body=[0., 0., 0.],
                                    gripper_open=dict(left=None, right=None)), mit, q_target=qd[1:])
            plant.advance(.01)
            if plant.acknowledgement(step) is None:
                raise RuntimeError('Command was not applied')
            row = plant.next_recorder.samples[-1]
            margins = np.minimum(margins, [np.minimum(x-lower, upper-x).min() for x in (qd[1:], row['q'])])
            ratios = np.maximum(ratios, [(abs(x)/limit).max() for x in (vd[1:], row['qdot'])])
            if audit.steps or audit.saturated_steps or margins[1] < 0 or ratios[1] > 1.0001:
                raise RuntimeError('Contact, saturation, or joint-limit violation; episode rejected')
    except Exception as error:
        failure = str(error)
        plant.next_events.event('fault', time_s=float(plant.data.time), reason=failure)
    finally:
        plant.close()
    json_write(out/'summary.json', dict(
        completed=failure is None, failure=failure, contacts=audit.report(),
        constraint_checks=dict(reference_position_margin_rad=margins[0], measured_position_margin_rad=margins[1],
                               reference_velocity_ratio=ratios[0], measured_velocity_ratio=ratios[1])))
    last = plan['segments'][-1]
    json_write(out/'metadata.json', dict(motion_start_s=plan['segments'][0]['start_s'],
                                         motion_end_s=last['start_s']+last['duration_s']))
    return failure


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--plans', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New collection folder')
    args = p.parse_args()
    plans = json.loads(args.plans.read_text())
    if not plans or set(plans)-set(SPLITS) or not all(plans.values()):
        p.error('Plans need episodes under train, validation or test')
    for split, rows in plans.items():
        if len({row['name'] for row in rows}) != len(rows):
            p.error(f'Episode names repeat in {split}')
        for row in rows:
            try:
                check_plan(row)
            except ValueError as error:
                p.error(f"{split}/{row['name']}: {error}")

    from hexfellow_deploy.benchmark.run import experiment_profile, load_motion_profile
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    from collect_next_test import inspect_episode

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    profile_path = experiment_profile(args.output, version='v1', hz=100, fast=False, tuning={}, dynamics=False)
    profile = load_motion_profile(profile_path)
    config = args.output/'controller.yaml'
    config.write_text(yaml.safe_dump(dict(motion_profile=str(profile_path), measured_pose_tracking=False,
                                          arm_velocity_limit_rad_s='profile', lift_velocity_limit_m_s=.025)))
    core = UMIPinkIK(Kinematics(ROOT/'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf',
                                load_assembly(ROOT/'configs/robot/maver_gp80.yaml')), config).core
    settings = dict(velocity_mode='zero', feedforward='gravity')
    seconds = {}
    for split, rows in plans.items():
        folder = args.output/split
        folder.mkdir()
        manifest = dict(kind='next_free_motion_test_suite', schema_version=1, split_role=split, completed=False,
                        episodes=[], scope='Simulated direct joint-space MIT reference; no IK')
        for row in rows:
            name = row['name']
            failure = simulate(folder/name, row, core, profile, settings)
            details, reasons = inspect_episode(folder/name, 1 if failure else 0)
            manifest['episodes'].append(dict(name=name, data_path=f'{name}/plant/next_data.npz',
                                             summary_path=f'{name}/summary.json', accepted=not reasons,
                                             rejection_reasons=reasons, **details))
            json_write(folder/'manifest.json', manifest)
            print(f'{split}/{name}', f"{details['duration_s']:.2f}s", reasons or 'accepted', flush=True)
        manifest['completed'] = all(e['accepted'] for e in manifest['episodes'])
        seconds[split] = sum(e['duration_s'] for e in manifest['episodes'] if e['accepted'])
        json_write(folder/'manifest.json', manifest)
        if not manifest['completed']:
            raise RuntimeError(f'Rejected episodes retained in {folder}. Inspect its manifest before use.')
    json_write(args.output/'collection.json', dict(completed=True, split_seconds=seconds))


if __name__ == '__main__':
    main()
