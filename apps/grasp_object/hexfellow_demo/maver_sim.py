"""Simulate the Maver X4 pickup and optionally show a replay of its measured motion."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from .controller import Config, PickController, State
from .hardware import MaverSettings, MaverX4Arm
from .perception import Observation
from .umi_sim import software_hand


class _ReadTopic:
    """Single-process equivalent of a latest-value topic for this offline run."""

    def __init__(self, read):
        self._read = read

    def get(self, timeout=None):
        return self._read()


class _ControlOwner:
    def __init__(self, manual, plant):
        self.manual = manual
        self.plant = plant
        self.request_id = 0
        self.request_error = None
        self.stamp = monotonic()

    def put(self, request, timeout=None):
        self.request_id = request["id"]
        try:
            self.manual.receive(request, self.plant.read(), monotonic())
            self.request_error = None
        except ValueError as exc:
            self.request_error = str(exc)
        return True

    def status(self):
        return dict(phase="running", published_s=monotonic(), request_id=self.request_id,
                    request_error=self.request_error, manual_tcp=self.manual.report())

    def feedback(self):
        # The IK/physics plant has a deterministic clock. The panel checks the
        # monotonic arrival time of the latest simulated encoder sample.
        return {"measured": dict(self.plant.read(), timestamp_s=self.stamp)}


def _plot(trace, side, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    figure = Figure(figsize=(9.5, 5.7), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    t = [row[0] for row in trace]
    start = trace[0][2]
    colors = {State.YIELD: "#f5ddaf", State.REJOIN: "#cee4de"}
    for axis, dimension, title in zip(axes, (1, 2), ("Lateral motion (base Y)", "Vertical motion (base Z)")):
        measured = [1000 * (row[2][dimension] - start[dimension]) for row in trace]
        planned = [1000 * (row[3][dimension] - start[dimension]) for row in trace]
        axis.plot(t, measured, color="#153d58", lw=2.8, label="Measured TCP")
        axis.plot(t, planned, color="#bd4118", ls="--", lw=1.8, label="Planned reference")
        first = 0
        for i in range(1, len(trace) + 1):
            if i == len(trace) or trace[i][1] != trace[first][1]:
                state = trace[first][1]
                if state in colors:
                    axis.axvspan(t[first], t[min(i, len(t) - 1)], color=colors[state], zorder=0)
                first = i
        axis.set(title=title, ylabel="From start (mm)", xlim=(t[0], t[-1]))
        axis.grid(axis="y", color="#d4dde1", lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("Simulation time (s)")
    handles, _ = axes[0].get_legend_handles_labels()
    handles += [Patch(facecolor=colors[s], label=label)
                for s, label in ((State.YIELD, "Yield to push"), (State.REJOIN, "Return to paused point"))]
    axes[0].legend(handles=handles, loc="upper right", fontsize=9)
    outcome = trace[-1][1].value
    figure.suptitle(f"Maver X4 {side} arm  |  Simulated bottle pickup  |  {outcome}", fontsize=16)
    figure.savefig(path, dpi=160)
    print(f"Saved {path}")


def _pinch_in_base(plant, side, tcp_offset):
    """Simulated pad centre for the contact model and replay."""
    root = plant.data.body("maver_x4_asm_maver_x4_base_link")
    tool = plant.data.site(side + "_tcp")
    world = tool.xpos + tool.xmat.reshape(3, 3) @ tcp_offset
    return tuple(root.xmat.reshape(3, 3).T @ (world - root.xpos))


def _drive(plant, executor, bottle, side, tcp_offset, frames, distance):
    from .drive import drive_to_table

    def record(state, remaining):
        if frames is not None:
            frames.append(dict(time_s=float(plant.data.time), qpos=plant.data.qpos.copy(),
                               state=state, drive_remaining_m=remaining, table_demo=True,
                               bottle=bottle.position_base(), pinch=_pinch_in_base(plant, side, tcp_offset),
                               jaw_deg=17., reference=None, paused=None))

    print(f"Driving {distance:.2f} m toward the table with the arms held.", flush=True)
    return drive_to_table(plant, executor, distance_m=distance, on_sample=record)


def run(side, tcp_offset, output, umi_driver, plot=None, replay=None, *, table=False):
    import qpsolvers  # Upstream requires its shared libraries before Pinocchio.
    from hexfellow_deploy.benchmark.run import initial_state, scene_for_run
    from hexfellow_deploy.control.executor import PoseExecutor
    from hexfellow_deploy.manual_tcp import ManualTCPControl
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.upstream import PROJECT_ROOT
    from hexfellow_deploy.robotics.control.motion_profile import load_motion_profile
    from hexfellow_deploy.simulation import SimulationPlant

    profile = load_motion_profile("x7-gp80-general-trajectory-sim-v2")
    fk = Kinematics(PROJECT_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
                    load_assembly(PROJECT_ROOT / "configs/robot/maver_gp80.yaml"))
    dt = 0.01  # Native 100 Hz simulation profile.
    executor = PoseExecutor(fk, dt, controller_config=PROJECT_ROOT / "configs/controller/x7_general_trajectory_sim.yaml")
    drive_distance = 0.85
    if table:
        from .table_scene import TableBottle, TablePayload, make_table_scene
        from .table_camera import TableCamera
        scene = make_table_scene(output, initial_state(), dt, side, dock_x_m=drive_distance)
    else:
        scene = scene_for_run(output, initial_state(), dt)
    plant = SimulationPlant(scene, output / "plant", profile=profile,
                            effort_limits=profile.mit_servo.torque_limit_nm, realtime=False)
    with ExitStack() as cleanup:
        cleanup.callback(plant.close)
        plant.acquire()
        frames = [] if replay is not None else None
        bottle = None
        first_sequence = 0
        if table:
            bottle = TableBottle(plant, side, tcp_offset)
            neck_at_start = bottle.position_world()
            first_sequence = _drive(plant, executor, bottle, side, tcp_offset, frames, drive_distance)
            if not bottle.on_table() or dist(bottle.position_world(), neck_at_start) > 0.002:
                raise RuntimeError("The bottle moved off its starting spot during the drive")
            camera = TableCamera(plant, fk)
            payload = TablePayload(executor, side, tcp_offset)
        print("Starting the UMI software board and zeroing its simulated load cells.", flush=True)
        hand = cleanup.enter_context(software_hand(umi_driver, side, output))
        owner = _ControlOwner(ManualTCPControl(executor, dt), plant)
        topics = {"request": owner, "status": _ReadTopic(owner.status),
                  "feedback": _ReadTopic(owner.feedback)}
        force = (0., 0., 0.)
        arm = MaverX4Arm(topics, fk, hand, lambda: (monotonic(), force),
                         MaverSettings(side, tcp_offset, (-1., -1., 0.3), (1., 1., 1.8),
                                       0.004, 0.04, 0.06))
        arm.enable()
        start = arm.read().position
        if table:
            hand.bottle = bottle.position_base()
            pregrasp = (-0.060, -0.028 if side == "right" else 0.028, 0.006)
            config = Config(pregrasp_offset=pregrasp, lift_height_m=0.065, speed_m_s=0.045)
            push_start, push_end = 1.35, 2.25
        else:
            hand.bottle = (start[0] + 0.012, start[1], start[2] - 0.012)
            config = Config(pregrasp_offset=(0., 0., 0.025), lift_height_m=0.035)
            push_start, push_end = 0.3, 0.9
        ctrl = PickController(arm, config)
        print(f"Starting pinch XYZ in base (m): {tuple(round(v, 5) for v in start)}", flush=True)
        print(f"{side} X7, tool offset {tcp_offset} m. The arm push is a simulated force signal.", flush=True)
        last = None
        pause = None
        trace = []
        pick_start = plant.data.time
        camera_period_s = 0.25
        next_capture = pick_start + camera_period_s
        target_depth = None
        for index in range(first_sequence, first_sequence + 2000):
            started = monotonic()
            t = plant.read()["timestamp_s"]
            owner.stamp = started
            force = (0., 8., 0.) if push_start <= t - pick_start < push_end else (0., 0., 0.)
            hand.pinch = _pinch_in_base(plant, side, tcp_offset)
            if table:
                hand.bottle = bottle.position_base()
            elif hand.grasped:
                hand.bottle = hand.pinch
            obs = None
            if ctrl.state in (State.ACQUIRE, State.VERIFY):
                if not table:
                    obs = Observation("bottle", hand.bottle, 0.6, 1.0, started)
                elif t >= next_capture:
                    obs = camera.observe(started)
                    next_capture = t + camera_period_s
                if obs is not None:
                    target_depth = obs.depth_m
            else:
                next_capture = t + camera_period_s
            state = ctrl.step(monotonic(), obs)
            if state is State.YIELD and last is not State.YIELD:
                pause = ctrl.reference
            if frames is not None:
                frames.append(dict(time_s=t, qpos=plant.data.qpos.copy(), state=state.value,
                                   bottle=hand.bottle, pinch=hand.pinch, reference=ctrl.reference,
                                   paused=pause, jaw_deg=hand.opening_deg(), table_demo=table,
                                   target_depth_m=target_depth))
            if plot is not None:
                trace.append((t, state, hand.pinch, ctrl.reference or start))
            if state != last:
                msg = ""
                if obs is not None and state in (State.FOLLOW, State.GRASP):
                    msg = (f"  {obs.label}, depth {obs.depth_m:.3f} m, grasp XYZ in base (m): "
                           f"{tuple(round(v, 5) for v in obs.position)}")
                if state is State.YIELD:
                    msg = f"  paused reference XYZ (m): {tuple(round(v, 5) for v in pause)}"
                if pause and (state is State.REJOIN or last is State.REJOIN):
                    msg = f"  distance to paused reference {1000 * dist(hand.pinch, pause):.2f} mm"
                if state is State.DONE:
                    msg = f"  measured pinch XYZ (m): {tuple(round(v, 5) for v in hand.pinch)}"
                print(f"{t:5.2f} s  {state.value}{msg}", flush=True)
                last = state
            if state in ctrl.terminal_states:
                if ctrl.error:
                    print(ctrl.error)
                if plot is not None:
                    _plot(trace, side, plot)
                if state is not State.DONE:
                    return 1
                if table and not bottle.lifted(config.lift_height_m - 0.006):
                    raise RuntimeError("The physical bottle did not clear the table by the requested lift")
                if table:
                    if plant.physics_audit.contact_steps:
                        raise RuntimeError("The robot contacted the table during the demonstration")
                    print(f"Bottle lifted {1000 * bottle.rise_m:.1f} mm, clear of the tabletop.", flush=True)
                break
            measured = plant.read()
            owner.manual.step(measured, monotonic())
            if table:
                payload.select(hand.grasped)
            command, _ = executor.tick(measured)
            plant.submit(index, command, executor.ik.last_result.mit)
            if table:
                bottle.advance(plant, dt, hand.grasped)
            else:
                plant.advance(dt)
            if plant.acknowledgement(index) is None:
                raise RuntimeError("Simulation plant did not apply the MIT reference")
            sleep(max(0., started + dt - monotonic()))
        else:
            ctrl.stop()
            if plot is not None and trace:
                trace.append((plant.read()["timestamp_s"], ctrl.state, hand.pinch, ctrl.reference or start))
                _plot(trace, side, plot)
            raise RuntimeError("Native simulation exceeded 20 simulated seconds")
    if replay is not None:
        replay(plant.model, frames, side=side)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", action="store_true", help="Drive to a table, park, then pick up its bottle")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--tcp-offset", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        default=(0., 0., 0.02), help="Nominal TCP to simulated pinch center, in TCP axes (m)")
    parser.add_argument("--plot", type=Path, help="Save a plot of the measured and planned pickup motion")
    parser.add_argument("--view", action="store_true", help="Open the interactive replay (use mjpython on macOS)")
    parser.add_argument("--video", type=Path, help="Save the MuJoCo replay as an MP4")
    bundled_driver = Path(__file__).resolve().parent.parent / "vendor" / "umi_gripper_driver.zip"
    parser.add_argument("--umi-driver", type=Path, default=bundled_driver,
                        help="UMI driver ZIP for the software board (default: bundled driver)")
    args = parser.parse_args()
    def replay(model, frames, *, side):
        if args.video:
            from .replay_video import write_replay_video

            write_replay_video(model, frames, args.video, side=side)
        if args.view:
            from .viewer import show_replay

            show_replay(model, frames, side=side)

    with TemporaryDirectory(prefix="hexfellow-pickup-sim-") as path:
        return run(args.side, tuple(args.tcp_offset), Path(path), args.umi_driver,
                   args.plot, replay if args.video or args.view else None, table=args.table)


if __name__ == "__main__":
    raise SystemExit(main())
