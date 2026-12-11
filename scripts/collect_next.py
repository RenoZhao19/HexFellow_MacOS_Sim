""" This code is collecting a short simulated NEXT training episode.

Runs a smooth out-and-back motion for both arms through the existing
controller and MuJoCo physics. Duration depends on path size and speed.

With the NEXT recorder imported, saves synchronized joint positions,
velocities, applied position targets, and motor torques at 100 Hz to:
    runs/next_motion_<timestamp>/plant/next_data.npz

Remember to check the run report for contacts and faults before using the data.
make sure the data is accurate
"""
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / "runs" / datetime.now().strftime("next_motion_%Y%m%d_%H%M%S")

subprocess.run(
    [
        sys.executable,
        "-m", "hexfellow_deploy.benchmark.run",
        "--plant", "mit", "--solver", "direct",
        "--trajectory", "joint_curve",
        "--dual",
        "--distance", "0.25",
        "--speed", "0.05",
        "--hz", "100",
        "--derivatives",
        "--output", str(output),
    ],
    cwd=ROOT,
    env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
    check=True,
)

print("Results:", output)
print("NEXT recording:", output / "plant" / "next_data.npz")