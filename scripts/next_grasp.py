#!/usr/bin/env python3
"""See the bottle, reach for it from home with the compliant reach, close the jaws on it.

  next_grasp.py camera            where the head camera sees the object; no robot, no gripper
  next_grasp.py gripper open      the gripper alone: open | grasp | release | read
  next_grasp.py run [options]     the whole thing

``run`` finds the target, opens the gripper and starts ``next_hardware_demo.py`` with a
reach to that target; every option it does not know goes to that script unchanged (its
confirmations too). The arm starts hanging at home, moves joint by joint to a posture
with the hand raised in front of the chest and the fingers pointing forward, 20 degrees
down; goes in a straight line to 10 cm short of the object, then straight in along the
fingers. A push on the way moves the arm aside; released, it returns to the path. When the reach has arrived the jaws close until both fingertips
press on the object; the hand then lifts it 10 cm straight up, sets it down where it
stood, the jaws open and the session ends.

``run --panel`` is the same run for the control panel's Grasp page: commands on stdin,
JSON status on stdout, armed as soon as the estimator is ready (scripts/next_panel.py).
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "leader_tools"), str(ROOT / "scripts")]

# Right arm, model radians: fingers pointing forward (+x) and 20 degrees down, jaws opening
# sideways (along y); the pinch point is then at (0.25, -0.12, 0.44 + lift) m, in front of
# the chest. Found by IK for the largest joint margins (0.40 rad) among the postures the
# arm reaches from home without the gripper going past x 0.26 m below 6 cm over a table
# 0.545 m high: the table's edge is at x 0.355 m. From it, straight lines with this hand
# orientation reach about x 0.38 to 0.54, y -0.35 to -0.05, z 0.62 to 0.76 m at lift 0.3.
VIA = (-2.2359, 1.7066, -1.2012, 1.7777, 0.2346, -0.0447, -0.3286)
# The UMI gripper's pinch point from the model TCP, in TCP axes, metres (its CAD on the
# wrist bracket: (-55.7, 0.0, 126.8) mm in the tool frame, whose TCP is 130 mm out).
PINCH = (-.0557, 0., -.0032)
APPROACH = (-.094, 0., .034)  # the last 10 cm go straight along the fingers
# Added to the camera's grasp point, base metres. On 2026-12-11 the hand arrived 3 cm to the
# left of the bottle (the camera's pose on the lift is a provisional fit): 3 cm to the right.
CAMERA_OFFSET = (0., -.03, 0.)
LIFT = .3  # the lift's height in the demo, model metres
PICK_UP = .10  # after the grasp: straight up by this much and back down, metres
# A little faster than the session's own 0.05 m/s along the lines and 0.30 rad/s joint reference.
HAND_SPEED, REFERENCE_SPEED = .07, .36
# Joint torque a push must exceed, Nm: the session's own, widened on joints 1, 2, 4 and 6 for the
# estimate's error along this reach (the runs of 2026-12-11).
DEADBAND = (6., 6., 1.5, 3.5, .3, .5, .3)
# --soft, not yet tried on the robot: a push of about 4 Nm on joints 1 and 2 moves the arm, and it
# moves 2.5 times as far per Nm. With the panel's model the untouched estimate along this reach
# stayed below 2.7, 2.5, 1.6 and 1.9 Nm on joints 1 to 4 (runs/next_grasp_20261211_075052), 0.6 to
# 1 Nm under this deadband. The session's own springs are 30, 30, 20, 20, 3, 3, 3 Nm/rad.
SOFT_STIFFNESS = (12., 12., 10., 10., 3., 3., 3.)
SOFT_DEADBAND = (3.5, 3.5, 2.2, 2.5, .3, .5, .3)
FACTORY = ROOT / "configs/local/SN32701991.conf"
# YOLO lives in its own environment, so that the robot's Torch stays as it is:
#   uv venv --python .venv/bin/python configs/local/vision-venv
#   uv pip install --python configs/local/vision-venv/bin/python ultralytics==8.4.233
#   curl -L -o configs/local/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
VISION_PYTHON = ROOT / "configs/local/vision-venv/bin/python"
WEIGHTS = ROOT / "configs/local/yolo11n.pt"


def see(args):
    """The grasp point in the base frame, and the annotated left image."""
    import cv2
    import next_reach
    from hexfellow_deploy.next import target_camera as camera
    if not args.factory.is_file():
        raise SystemExit(f"{args.factory} is missing: the ZED's factory calibration. Fetch it once with\n"
                         f"  curl -o {args.factory} 'https://calib.stereolabs.com/?SN=32701991'")
    stereo = camera.Stereo(args.factory)
    pose = camera.base_from_optical(next_reach.kinematics(), args.lift_position)
    packed = cv2.imread(str(args.image)) if args.image else camera.capture()
    image, cloud = camera.base_points(packed, stereo, pose)
    if args.click:
        import matplotlib.pyplot as plt
        plt.imshow(image[:, :, ::-1])
        plt.title("Click the object's top left corner, then its bottom right one")
        corners = plt.ginput(2, timeout=0)
        plt.close()
        if len(corners) < 2:
            raise SystemExit("Two corners are needed")
        boxes, seen, how = [(1., *corners[0], *corners[1])], [], "your clicks"
    else:
        boxes, seen = camera.detect(image, args.label, WEIGHTS, VISION_PYTHON)
        how = f"YOLO's {args.label} box" + (f" ({100 * boxes[0][0]:.0f}%)" if boxes else "")
    found, problem = None, f"YOLO sees no {args.label}" + (f"; it sees {', '.join(seen)}" if seen else "")
    for box in boxes:  # the best box first
        try:
            found = camera.locate(cloud, pose[:3, 3], box[1:])
            break
        except ValueError as error:
            problem = str(error)
    target = None if found is None else found["target"] + np.array(args.offset)
    stem = args.output.parent / args.output.name
    stem.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(f"{stem}_raw.png", packed)
    cv2.imwrite(f"{stem}_camera.png", camera.annotate(
        image, None if found is None else found["target"], stereo, pose, boxes,
        "" if target is None else "x %.3f  y %.3f  z %.3f m" % tuple(target)))
    if found is None:
        raise SystemExit(f"{problem}. See {stem}_camera.png; --click picks the object by hand")
    print(f"Picked by {how}")
    print(f"Object: {1000 * (found['top'] - found['table']):.0f} mm tall, {2000 * found['radius']:.0f} mm wide, on a "
          f"table {found['table']:.3f} m high whose edge is at x {found['edge']:.3f} m")
    print(f"Grasp point x {target[0]:.3f}  y {target[1]:.3f}  z {target[2]:.3f} m (base frame)"
          + ("" if not any(args.offset) else f", offset {tuple(args.offset)} included"))
    print(f"Check it in {stem}_camera.png: the red cross must sit on the object")
    return target


def check_reach(target, lift, pick_up=0., hand_speed=HAND_SPEED, reference_speed=REFERENCE_SPEED):
    """Plan the reach from home now, and the lift after it, so that an unreachable target stops here."""
    import next_reach
    from hexfellow_deploy.next.reach import Reach
    target, kinematics = np.asarray(target, dtype=float), next_reach.kinematics()
    # The session keeps the arm this far inside its joint limits; the left arm is not planned.
    edges = [np.full(14, sign * 9.) for sign in (-1, 1)]
    for edge, limit, sign in zip(edges, (kinematics.model.lowerPositionLimit, kinematics.model.upperPositionLimit), (1, -1)):
        edge[7:] = limit[kinematics.arm_indices["right"]] + sign * next_reach.MARGIN_RAD
    # The session's own speeds (hardware_runtime._plan_reach), for an honest duration.
    how = dict(tool_offset=PINCH, low14=edges[0], high14=edges[1], hand_speed=hand_speed,
               joint_speed=.5 * reference_speed)
    try:
        plan = Reach.plan(kinematics, "right", lift, next_reach.HOME, next_reach.HOME,
                          [target + APPROACH, target], via=VIA, via_speed=.65 * reference_speed, **how)
        rows = len(plan.increments)
        if pick_up:
            there = next_reach.HOME.copy()
            there[7:] += plan.increments[-1]
            rows += len(Reach.plan(kinematics, "right", lift, there, there,
                                   [target + [0., 0., pick_up], target],
                                   **dict(how, joint_speed=.65 * reference_speed)).increments)
    except ValueError as error:
        raise SystemExit(f"The arm cannot make this reach: {error}\n"
                         "At lift 0.3 it reaches about x 0.38-0.54, y -0.35 to -0.05, z 0.62-0.76 m")
    print(f"Reach planned: {.01 * rows:.0f} s of motion from home", flush=True)


def session_defaults(rest):
    """The robot's addresses and model from configs/local/panel.json, where not given."""
    missing = [option for option in ("--checkpoint", "--robot-mapping", "--left-url", "--right-url")
               if option not in rest]
    if not missing:
        return []
    from hexfellow_deploy.robotics.hardware.x7_joint_console import build_scoped_websocket_url as url
    panel = json.loads((ROOT / "configs/local/panel.json").read_text())
    ends = panel["endpoints"]
    known = {"--checkpoint": panel["checkpoint"], "--robot-mapping": panel["mapping"],
             "--left-url": url(ends["left"]["address"], ends["left"]["port"], panel["interface"]),
             "--right-url": url(ends["right"]["address"], ends["right"]["port"], panel["interface"])}
    return [word for option in missing for word in (option, str(known[option]))]


def gripper_steps(gripper, force, say, finish):
    """A console's ``publish``: closes the jaws when the reach has arrived and, when the lift
    has set the object down again, opens them and ends the session. Each once, off the control loop."""
    started, threads = set(), []

    def act(stage):
        if stage == "reach":
            time.sleep(1.)  # the arm settles on the target first
            held, opening, newtons = gripper.grasp(force)
            say(f"Gripper {'holds the object' if held else 'closed on nothing'}: {opening:.1f} deg, {newtons:.1f} N")
        else:
            gripper.open()
            gripper.release()
            say("Set down and released")
            finish()

    def publish(state):
        reach = state.get("reach") or {}
        if reach.get("done") and reach.get("stage") not in started:
            started.add(reach.get("stage"))
            threads.append(threading.Thread(target=act, args=(reach.get("stage"),), daemon=True))
            threads[-1].start()
    publish.started, publish.threads = started, threads
    return publish


def run(args, rest):
    import next_hardware_demo
    from hexfellow_deploy.next.umi_gripper import UmiGripper
    target = np.array(args.target) if args.target else see(args)
    speeds = {name: float(rest[rest.index(name) + 1]) if name in rest else default
              for name, default in (("--reach-speed", HAND_SPEED), ("--reference-speed", REFERENCE_SPEED))}
    check_reach(target, args.lift_position, args.pick_up, *speeds.values())
    gripper = None if args.no_gripper else UmiGripper()
    if gripper is not None:
        gripper.open()
        print(f"Gripper open at {gripper.opening():.0f} deg", flush=True)
    if args.panel:
        from panel_compliance import ComplianceConsole as Base
    else:
        from run_leader_hardware import Console as Base

    class GraspConsole(Base):
        """The session's console, with the gripper's two steps; the panel's also arms by itself."""
        said, armed = None, False

        def say(self, text):
            self.said = text
            print(text + ("" if args.panel else ". Q ends the session"), flush=True)

        def publish(self, state):
            if args.panel:
                super().publish(state)
                if state.get("ready") and not self.armed:
                    self.armed = True
                    self.events.put("resume")  # the page's Execute is the operator's go
            if gripper is not None:
                self.steps(state)

        def line(self, status):
            reach = self.published.get("reach") or {}
            return json.dumps(dict(json.loads(super().line(status)), gripper=self.said,
                                   reach={key: reach.get(key) for key in ("stage", "progress", "done", "tool_error_m")}))

    console = GraspConsole()
    if gripper is not None:
        console.steps = gripper_steps(gripper, args.grip_force, console.say, lambda: console.events.put("finish"))
    argv = [*session_defaults(rest), "--mode", "compliance", "--arm", "right",
            "--lift-position", str(args.lift_position), "--output", str(args.output),
            "--reach", *map(str, target), "--reach-via", *map(str, VIA),
            "--reach-approach", *map(str, APPROACH), "--reach-tool-offset", *map(str, PINCH),
            "--reach-lift", str(args.pick_up),
            *(word for name, value in speeds.items() if name not in rest for word in (name, str(value))),
            *(() if "--joint-deadband" in rest
              else ("--joint-deadband", *map(str, SOFT_DEADBAND if args.soft else DEADBAND))),
            *(("--joint-stiffness", *map(str, SOFT_STIFFNESS)) if args.soft and "--joint-stiffness" not in rest else ()),
            *(() if "--rezero-after-arming" in rest else ("--rezero-after-arming",)), *rest]
    try:
        return next_hardware_demo.main(argv, console=console)
    finally:
        if gripper is not None:
            if "lift" not in console.steps.started:  # still closed on the object, or never closed
                if sys.stdin.isatty():
                    input("Hold the object, then Enter opens the gripper ")
                gripper.open()
                gripper.release()
            gripper.close()


def bench(args):
    from hexfellow_deploy.next.umi_gripper import UmiGripper
    gripper = UmiGripper()
    try:
        if args.action == "open":
            gripper.open()
        elif args.action == "grasp":
            gripper.open()
            input("Jaws open. Put the object between them, then Enter closes on it ")
            held, opening, force = gripper.grasp(args.grip_force)
            print(f"{'Holds the object' if held else 'Closed on nothing'}: {opening:.1f} deg, {force:.1f} N")
            input("Hold the object, then Enter opens the gripper ")
            gripper.open()
            gripper.release()
        elif args.action == "release":
            gripper.release()
        if args.action in ("open", "read"):
            gripper.tare()
            print(f"Opening {gripper.opening():.1f} deg, fingertip force {gripper.force():+.2f} N")
    finally:
        gripper.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    look, whole = commands.add_parser("camera"), commands.add_parser("run")
    for command in (look, whole):
        command.add_argument("--lift-position", type=float, default=LIFT, help="The lift's height, model metres")
        command.add_argument("--factory", type=Path, default=FACTORY, help="The ZED's factory SN<serial>.conf")
        command.add_argument("--label", default="bottle", help="The object class YOLO looks for")
        command.add_argument("--click", action="store_true",
                             help="Pick the object by clicking two corners of it in the image, in place of YOLO")
        command.add_argument("--image", type=Path, help="A saved *_raw.png in place of the live camera")
        command.add_argument("--offset", type=float, nargs=3, default=CAMERA_OFFSET, metavar=("DX", "DY", "DZ"),
                             help="Added to the grasp point the camera gives, base metres (y is to the robot's "
                                  "left); default %(default)s")
        command.add_argument("--output", type=Path,
                             default=ROOT / "runs" / ("next_grasp_" + time.strftime("%Y%m%d_%H%M%S")))
    whole.add_argument("--target", type=float, nargs=3, metavar=("X", "Y", "Z"),
                       help="The grasp point in base metres, in place of the camera")
    whole.add_argument("--no-gripper", action="store_true", help="Reach only")
    whole.add_argument("--pick-up", type=float, default=PICK_UP, metavar="M",
                       help="After the grasp: straight up by this much and back down, metres; 0 keeps holding")
    whole.add_argument("--soft", action="store_true",
                       help="Softer springs and a narrower deadband on the way: a lighter push moves the arm further")
    whole.add_argument("--panel", action="store_true",
                       help="For the control panel: commands on stdin, JSON status on stdout, armed when ready")
    hand = commands.add_parser("gripper")
    hand.add_argument("action", choices=("open", "grasp", "release", "read"))
    for command in (whole, hand):
        command.add_argument("--grip-force", type=float, default=5.,
                             help="Mean fingertip force at which the jaws stop closing, newtons")
    args, rest = parser.parse_known_args(argv)
    if args.command == "run":
        return run(args, rest)
    if rest:
        parser.error(f"unknown options: {' '.join(rest)}")
    if args.command == "camera":
        see(args)
    else:
        bench(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
