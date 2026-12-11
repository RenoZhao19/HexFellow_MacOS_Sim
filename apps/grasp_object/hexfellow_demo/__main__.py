"""Run a repeatable simulation or inspect one real camera observation."""

import argparse
from math import dist

from .controller import PickController, State
from .simulation import SimArm, SimCamera


def xyz(position):
    return "(" + ", ".join(f"{value:.3f}" for value in position) + ") m"


def simulate(push: bool) -> int:
    arm = SimArm()
    camera = SimCamera(arm)
    controller = PickController(arm)
    print("Simulated bottle pickup | TCP coordinates in the robot base frame")
    print(f" 0.00 s  acquire   Starting TCP {xyz(arm.position)}")
    paused = None
    while arm.time_s < 60:
        # Push laterally for 0.8 s during the first approach segment.
        arm.advance(0.02, push_n=10.0 if push and 1 <= arm.time_s < 1.8 else 0.0)
        before = controller.state
        obs = None
        if before in (State.ACQUIRE, State.VERIFY):
            obs = camera.observe(controller.config.label, controller.target)
        state = controller.step(arm.time_s, obs)
        if before != state:
            if state is State.FOLLOW and before is State.ACQUIRE:
                detail = f"Detected {obs.label}, depth {obs.depth_m:.3f} m, base {xyz(obs.position)}"
            elif state is State.YIELD:
                paused = controller.reference
                detail = f"Push confirmed. Saved TCP reference {xyz(paused)}"
            elif state is State.REJOIN:
                detail = f"Push cleared. Returning from {dist(arm.position, paused)*1000:.1f} mm away"
            elif state is State.FOLLOW and before is State.REJOIN:
                detail = f"Resumed approach. Measured return error {dist(arm.position, paused)*1000:.2f} mm"
            elif state is State.VERIFY:
                detail = "Approach complete. Checking bottle position"
            elif state is State.GRASP:
                detail = "Bottle verified. Closing gripper"
            elif state is State.LIFT:
                detail = "Grasp confirmed. Lifting"
            elif state is State.DONE:
                detail = f"Holding bottle at {xyz(arm.bottle_position)}"
            else:
                detail = controller.error
            print(f"{arm.time_s:5.2f} s  {state.value:8}  {detail}")
        if state in controller.terminal_states:
            return 0 if state is State.DONE else 1
    controller.stop()
    print("Simulation timed out")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode")
    sim = modes.add_parser("simulate", help="Run the offline demo (default)")
    sim.add_argument("--no-push", action="store_true", help="Run an uninterrupted pickup")
    vision = modes.add_parser("camera", help="Read one YOLO detection from a running deployment")
    vision.add_argument("--run", required=True, help="Deployment run directory containing topics.json")
    vision.add_argument("--weights", required=True, help="Path to trained detection weights")
    vision.add_argument("--label", default="bottle")
    vision.add_argument("--width", type=int, default=640)
    vision.add_argument("--height", type=int, default=360)
    vision.add_argument("--max-encoder-skew-s", type=float, default=0.08)
    args = parser.parse_args()
    if args.mode == "camera":
        try:
            from .perception import camera_from_run

            with camera_from_run(args.run, args.weights, width=args.width, height=args.height,
                                 max_encoder_skew_s=args.max_encoder_skew_s) as camera:
                obs = camera.observe(args.label)
        except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"Camera error: {exc}\n")
        if obs is None:
            print(f"No valid depth-backed {args.label} detection")
            return 1
        print(f"{obs.label}  confidence {obs.confidence:.2f}  depth {obs.depth_m:.3f} m  "
              f"base {xyz(obs.position)}")
        return 0
    return simulate(push=not getattr(args, "no_push", False))


if __name__ == "__main__":
    raise SystemExit(main())
