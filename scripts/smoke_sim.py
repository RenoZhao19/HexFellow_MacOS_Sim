#!/usr/bin/env python3
"""Run and check the shared controller in simulation, without opening devices."""
import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def run_cli(start_method, output, duration):
    # Configure before importing runtime components or constructing IPC objects.
    if start_method != 'default':
        mp.set_start_method(start_method)
    sys.argv = ['hexfellow-deploy', '--no-camera', '--duration-s', str(duration),
                '--action', str(ROOT/'tests/fixtures/paired_pose.json'),
                '--set', 'interface.control.startup_carry=false',
                '--set', 'interface.dashboard.port=0', '--output', str(output)]
    from hexfellow_deploy.cli import main
    main()


def validate_reports(output):
    report = json.loads((output/'run.json').read_text())
    control = json.loads((output/'control_final.json').read_text())
    if report.get('status') != 'completed_budget' or report.get('fault'):
        raise RuntimeError(f'Simulation did not complete cleanly: {report}')
    if not report.get('shutdown_reports_present'):
        raise RuntimeError('Simulation did not confirm controller and backend shutdown')
    if report.get('backend') != 'simulation' or report.get('policy_calls') != 0:
        raise RuntimeError('Smoke run must use simulation with no policy calls')
    if control.get('generated', 0) < 1 or control.get('accepted', 0) < 1:
        raise RuntimeError(f'No actuator references were generated and accepted: {control}')
    return {'status': report['status'], 'ticks': report['ticks'],
            'generated': control['generated'], 'accepted': control['accepted'],
            'output': str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-method', choices=['default', 'spawn'], default='default')
    parser.add_argument('--output', type=Path,
                        default=ROOT/'runs'/f'smoke_{time.strftime("%Y%m%d_%H%M%S")}')
    parser.add_argument('--duration-s', type=float, default=3.)
    parser.add_argument('--timeout-s', type=float, default=180.)
    parser.add_argument('--run-cli', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ('duration_s', 'timeout_s'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f'{name.replace("_", "-")} must be finite and positive')
    output = args.output.resolve()
    if args.run_cli:
        run_cli(args.start_method, output, args.duration_s)
        return
    if output.exists():
        parser.error(f'Output already exists; choose a new directory: {output}')
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    command = [sys.executable, str(Path(__file__).resolve()), '--run-cli',
               '--start-method', args.start_method, '--output', str(output),
               '--duration-s', str(args.duration_s)]
    process = subprocess.Popen(command, cwd=ROOT, env=environment, start_new_session=True)
    try:
        code = process.wait(timeout=args.timeout_s)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        # The controller and simulator are children of this separate process group.
        # Give their ordinary stop path a chance before terminating the whole group.
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=15.)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    if code:
        raise SystemExit(code)
    print(json.dumps(validate_reports(output), indent=2))


if __name__ == '__main__':
    main()
