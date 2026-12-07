"""Prepare or play one frozen NEXT joint-space episode via HexFellow POSITION."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from hexfellow_deploy.robot.joints import JOINTS


def prepare(path, pilot, speed):
    # Preserve the collector's native module load order.
    import qpsolvers  # noqa: F401
    from collect_next_varied import ExcitationTrajectory
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics

    content = path.read_bytes()
    spec = json.loads(content)
    model = Kinematics(ROOT/'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf',
                       load_assembly(ROOT/'configs/robot/maver_gp80.yaml')).model
    trajectory = ExcitationTrajectory(model, spec['initial_joint_state'], spec)
    if pilot:
        # First complete rest-to-rest transition, isolated to left J7. Return
        # through the same curve. The actuator runner anchors this to measured q.
        times = np.arange(1001)/100
        plan_times = 1 + np.minimum(times, 10-times)
        motion = np.array([trajectory.joint_sample(t)[0][7] for t in plan_times])
        motion -= motion[0]
        amplitude = max(abs(motion))
        if amplitude < 1e-5:
            raise ValueError('This episode has no left J7 motion in its first transition')
        positions = np.zeros((len(times), 14))
        positions[:, 6] = motion*min(1., .020/amplitude)
    else:
        ticks = int(np.ceil(trajectory.duration_s*100/speed))
        times = np.arange(ticks+1)/100
        positions = np.array([trajectory.joint_sample(min(t*speed, 60.))[0][1:] for t in times])
    return times, positions, dict(source=str(path.resolve()), source_sha256=hashlib.sha256(content).hexdigest(),
                                   pilot=pilot, relative_to_measured=pilot, lift_plan_m=spec['initial_joint_state'][0],
                                   speed_scale=None if pilot else speed, joints=list(JOINTS[1:]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pilot', action='store_true', help='Left J7 only, anchored at its current pose, <=0.020 rad')
    p.add_argument('--speed-scale', default=1., type=float)
    p.add_argument('--export-split', choices=['train', 'validation', 'test'],
                   help='After successful full execution, export to output/aligned; hardware review is still required for training')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--probe', action='store_true', help='Read arm state and validate the plan without ownership')
    mode.add_argument('--execute', action='store_true', help='Request the arm API sessions and play the plan')
    p.add_argument('--left-url')
    p.add_argument('--right-url')
    p.add_argument('--mapping', type=Path, help='Locally verified model/SDK joint mapping')
    p.add_argument('--confirm-zero-checked', action='store_true')
    p.add_argument('--confirm-workspace-clear', action='store_true')
    p.add_argument('--confirm-estop-ready', action='store_true')
    args = p.parse_args()
    if args.export_split and args.pilot:
        p.error('Pilot recordings are commissioning evidence and cannot be exported for training')
    if not np.isfinite(args.speed_scale) or not .1 <= args.speed_scale <= 1:
        p.error('--speed-scale must be between 0.1 and 1')
    if args.execute and not all((args.confirm_zero_checked, args.confirm_workspace_clear, args.confirm_estop_ready)):
        p.error('Live replay requires on-site zero/mapping, workspace and base E-stop confirmations')
    if args.execute or args.probe:
        if not args.left_url or (not args.pilot and not args.right_url):
            p.error('Supply the actual arm endpoint URL(s)')
        if not args.mapping:
            p.error('Supply the model to SDK joint mapping')
    times, positions, metadata = prepare(args.spec, args.pilot, args.speed_scale)
    report = dict(metadata, rows=len(times), duration_s=float(times[-1]),
                  first_position_rad=positions[0].tolist(),
                  min_position_rad=positions.min(axis=0).tolist(),
                  max_position_rad=positions.max(axis=0).tolist(),
                  peak_speed_rad_s=float(np.max(abs(np.diff(positions,axis=0)))*100),
                  moved_joints=[j for j, span in zip(JOINTS[1:], np.ptp(positions,axis=0)) if span > 1e-9])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(args.output/'position_plan.npz', time_s=times, q_target=positions,
                        joint_names=np.array(JOINTS[1:]))
    print(json.dumps(report),flush=True)
    if args.execute or args.probe:
        from hexfellow_deploy.robotics.hardware.next_position import run_hardware
        result = run_hardware(args, times, positions, metadata)
        export_failed = False
        if args.execute and args.export_split and result['completed']:
            from hexfellow_deploy.next.export import export_recordings
            try:
                quality = export_recordings([args.output/'next_raw'], args.output/'aligned',
                                           split=args.export_split)
                export_failed = not quality['export_complete']
                result['export'] = dict(completed=not export_failed,
                    output=str(args.output/'aligned'), episodes=len(quality['episodes']),
                    invalid_rows=quality['invalid_rows'],
                    training_admitted=quality['training_admitted'],
                    review_required=True)
            except Exception as error:
                # Motion completion and data admission are separate outcomes.
                # Raw evidence is retained even when export fails.
                export_failed = True
                result['export'] = dict(completed=False, training_admitted=False,
                    output=str(args.output/'aligned'), error=f'{type(error).__name__}: {error}')
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        return 2 if export_failed else (0 if result['completed'] else 1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
