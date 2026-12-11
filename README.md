# HexFellow

One control panel for the team's HexFellow robot: connection checks, leader
teleoperation with optional force feedback, NEXT torque monitoring, joint-space
compliance, and trajectory recording. The panel uses Frank's POSITION control
path. MuJoCo and IK tools are also included.

## Set up once

The hardware workflow below targets **Apple Silicon Macs running macOS 14 or
newer**. Install [Xcode Command Line Tools](https://developer.apple.com/xcode/resources/)
and [uv](https://docs.astral.sh/uv/getting-started/installation/), then use a native
terminal, not Rosetta.

```bash
git clone https://github.com/RenoZhao19/HexFellow_MacOS_Sim.git
cd HexFellow_MacOS_Sim
bash scripts/setup_panel.sh --deployment eecs206a
```

This installs the dependencies and copies the team's robot mapping, leader
calibration and NEXT checkpoint into local folders. Existing local files are
preserved. The bundled profile is for **this team's robot and leader only**;
copying it does not verify joint zero or authorize motion. For another robot, run
setup without `--deployment` and provide its verified mapping and checkpoint.

## Run the panel

From the repository folder:

```bash
bash scripts/panel.sh
```

Open **[http://127.0.0.1:8765/](http://127.0.0.1:8765/)** and leave the terminal running.
No trajectory gallery is needed for Connection, Teleop or Compliance.

1. **Connection:** connect the robot's Ethernet cable, select its interface, then
   **Scan → Check → Confirm**. The interface differs by laptop; do not copy
   someone else's `en7` or `en14` setting.
2. **Compliance → Start monitor:** select the checkpoint and keep both arms
   untouched until **Ready**. This reads feedback without commanding movement.
   **Open the torque display** shows estimated joint torque in Nm, not measured
   Cartesian force.
3. **Start compliance:** after the panel's on-site checks, this holds both arms.
   Select the yielding arm, wait for **Ready**, then **Start yielding**. If bias
   capture is enabled, keep the arms untouched until it finishes. Push and release
   the selected arm to observe its joint-space yield and return.
4. **Stop** ends the session; **Brake now** requests the immediate stop path. Keep
   the physical E-stop accessible during commanded motion.

For **Teleop**, select the leader's USB port and verify its calibration before
starting. Optional **Force feedback** sends the robot's estimated external torque
back to the leader; it requires both arms, a compatible model and the
[leader feedback checks](docs/LEADER_FORCE_FEEDBACK.md#commissioning-order).
Keep it off for initial teleop checks. This is separate from follower compliance.

The **Grasp Object** tab uses the pickup app in [apps/grasp_object](apps/grasp_object/README.md). Click **Start camera** for the live ZED view or **Detect with YOLO** for a labeled snapshot. Follow the [hardware guide](apps/grasp_object/HARDWARE.md) for depth calibration and physical pickup.

The **Trajectory** page needs a completed local preview only when selecting and
recording scripted trajectories. Missing files are shown in the panel; they do
not block the Connection page.

## Update or troubleshoot

Stop the panel and robot-control sessions before updating:

```bash
git switch main
git pull --ff-only origin main
bash scripts/setup_panel.sh --deployment eecs206a
bash scripts/panel.sh
```

For an offline setup report, run `bash scripts/setup_panel.sh --check`.
It opens no robot connections. If a live session fails, retain its terminal
message and output folder under `runs/`; do not bypass its fault checks.
Local settings live in `configs/local/panel.json`, models in `runs/*/best.pt`.
Do not commit laptop settings or replace another teammate's calibration.

## More workflows

| Task | Guide |
| --- | --- |
| Panel controls, recording and stopping | [Control panel](docs/CONTROL_PANEL.md) |
| Team deployment files | [EECS deployment](deployments/eecs206a/README.md) |
| Leader calibration and hardware teleop | [Hardware teleoperation](docs/LEADER_HARDWARE_TELEOP.md) |
| Leader force feedback, gains and limits | [Leader force feedback](docs/LEADER_FORCE_FEEDBACK.md) |
| NEXT estimator, bias correction and controller limits | [Hardware demos](docs/NEXT_HARDWARE_DEMOS.md) |
| Preview and record a planned trajectory | [Trajectory previews](docs/NEXT_TRAJECTORY_PREVIEW.md) |
| Simulator and mouse-driven IK | [Mac setup](docs/MACOS.md), [standalone runtime](docs/STANDALONE.md) |
| Architecture and tests | [Detailed reference](docs/DETAILED_README.md), [CI](.github/workflows/simulation.yml) |

Software tests do not establish physical torque accuracy or qualify a new laptop's
real-time behavior. Verify feedback and the bounded demo on each machine.

Based on [ZiWang1105/hexfellow-deploy-106](https://github.com/ZiWang1105/hexfellow-deploy-106)
and [gong208/hexfellow_FACTR2](https://github.com/gong208/hexfellow_FACTR2).
Source lineage, assets and license notices are preserved in [NOTICE.md](NOTICE.md).
