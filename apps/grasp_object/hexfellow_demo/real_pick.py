"""Run one parked physical pickup using the Mac panel's native POSITION path."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha256
from importlib.util import find_spec
import json
from math import dist
from pathlib import Path
from select import select
import signal
import sys
from threading import Event, Thread
from time import monotonic, sleep

from .controller import State
from .physical_hand import mounted_hand, physical_hand
from .physical_site import load_site, panel_files


def check(path):
    """Inspect installed software, saved files and USB identities without opening a device."""
    from vendor.umi_gripper_driver.facts import GRIPPERS
    from vendor.umi_gripper_driver.port import find_port

    problems = []

    def inspect(name, fn):
        try:
            print(f"OK   {name}: {fn()}")
        except Exception as exc:
            problems.append(name)
            print(f"NEED {name}: {exc}")

    def check_inputs():
        from hexfellow_deploy.next.live import LiveTorqueEstimator
        from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping

        _, _, mapping_path, checkpoint = panel_files(json.loads(path.read_text()), path.parent)
        mapping = RobotMapping.load(mapping_path)
        if not mapping.effective_review.get("mapping_checked"):
            raise ValueError("arm joint mapping has no review")
        model = LiveTorqueEstimator(checkpoint, threads=1)
        return f"reviewed {mapping_path.name}, {checkpoint.parent.name}, {model.metadata['model_architecture']}"

    def settings():
        site = load_site(path)
        return f"{site.settings.side} pinch and workspace, {mounted_hand(site.hand, site.settings.side).name} mount"

    def ports():
        try:
            site = load_site(path)
        except ValueError:
            site = None
        if site is not None:
            hand = mounted_hand(site.hand, site.settings.side)
            return f"{hand.name} {find_port(hand.uid)}"
        attached = []
        for uid, info in GRIPPERS.items():
            try:
                attached.append(f"{info.name} {find_port(uid)}")
            except FileNotFoundError:
                continue
        if not attached:
            raise RuntimeError("no known UMI gripper enumerated on USB")
        return ", ".join(attached)

    def modules():
        missing = [m for m in ("hex_device", "torch", "qpsolvers", "pinocchio") if find_spec(m) is None]
        if missing:
            raise ImportError("missing from this interpreter: " + ", ".join(missing))
        return sys.executable

    inspect("panel environment", modules)
    inspect("site measurements and UMI mounting", settings)
    inspect("panel mapping and NEXT checkpoint", check_inputs)
    inspect("UMI USB inventory", ports)
    print("Offline/USB inventory only. Camera frames, arm telemetry and measured grasp accuracy require a live probe.")
    return 1 if problems else 0


class Operator:
    """Line-based terminal controls. A support acknowledgement is valid only after completion/stop."""
    def __init__(self):
        self.cancel = Event()
        self.finish = Event()
        self.allow_support = Event()
        self.closed = Event()

    def listen(self):
        while not self.closed.is_set():
            if not select([sys.stdin], [], [], .1)[0]:
                continue
            line = sys.stdin.readline()
            if not line:
                self.cancel.set()
                self.closed.set()
                return
            event = line.strip().upper()
            if event == "STOP":
                self.cancel.set()
            elif event == "SUPPORTED" and self.allow_support.is_set():
                self.finish.set()

    def announce(self, state):
        print(f"{monotonic():.3f}  {state.value}", flush=True)
        if state is State.DONE:
            self.allow_support.set()
            print("Lift complete. Support the bottle now, then type SUPPORTED and Enter to release.", flush=True)


@dataclass(frozen=True)
class SelectedTarget:
    """Keep the operator's selected 3-D target through acquisition and final verification."""
    camera: object
    position: tuple
    tolerance_m: float

    def with_lift_reader(self, reader):
        return replace(self, camera=self.camera.with_lift_reader(reader))

    def observe(self, label, reference=None, max_distance_m=.035):
        reference = self.position if reference is None else reference
        obs = self.camera.observe(label, reference, min(max_distance_m, self.tolerance_m))
        if obs is not None and dist(obs.position, self.position) <= self.tolerance_m:
            return obs
        return None


def preflight_target(camera, site):
    cfg = site.pick
    deadline = monotonic() + cfg.vision_timeout_s
    while monotonic() < deadline:
        obs = camera.observe(cfg.label, max_distance_m=cfg.target_tol_m)
        if cfg.accepts_observation(obs, monotonic()):
            points = cfg.approach_points(obs.position)
            for point in points:
                site.settings.check_point(point)
            return obs, points[1]
        sleep(.05)
    raise RuntimeError(f"No fresh depth-backed {cfg.label} above the configured confidence")


@contextmanager
def terminal():
    operator = Operator()
    old_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda *_: operator.cancel.set())
    thread = Thread(target=operator.listen, name="pickup-operator", daemon=True)
    thread.start()
    try:
        yield operator
    finally:
        operator.closed.set()
        thread.join(.3)
        signal.signal(signal.SIGINT, old_sigint)


def execute(site_path, output, compliance=None):
    from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
    from .position_pick import run_position_pick
    from .physical_plan import preview_pick, verify_plan_start
    from .remote_camera import RemoteCamera
    from vendor.umi_gripper_driver.port import find_port

    site = load_site(site_path)
    if compliance is not None:
        site = replace(site, pick=replace(site.pick, enable_compliance=compliance == "on"))
    facts = mounted_hand(site.hand, site.settings.side)
    find_port(facts.uid)
    if not sys.stdin.isatty():
        raise RuntimeError("Use an interactive terminal for on-site start, stop and object release")
    # Verify the physical model contract before enabling the hand or acquiring the arms.
    from hexfellow_deploy.next.live import LiveTorqueEstimator
    LiveTorqueEstimator(site.checkpoint, threads=1)
    mapping = RobotMapping.load(site.mapping)
    if not mapping.effective_review.get("mapping_checked"):
        raise ValueError("Physical pickup requires the reviewed POSITION joint mapping")
    _, panel, _, _ = panel_files(json.loads(site_path.read_text()), site_path.parent)
    profile_path = panel.get("grasp_uvc_calibration")
    digest = None
    if profile_path:
        path = Path(__file__).resolve().parents[1] / Path(profile_path).expanduser()
        digest = sha256(path.read_bytes()).hexdigest()
    camera = RemoteCamera(port=site.camera_port, expected_profile_sha256=digest)
    print("Checking the stationary lift and a real bottle detection before opening the gripper.", flush=True)
    plan = preview_pick(site, camera)
    check = plan["verification"]
    if not check["passed"]:
        raise RuntimeError(f"Reach failed at {check['stopped_at']}. {check['reason']}")
    camera = SelectedTarget(camera, plan["target_m"], site.pick.target_tol_m)
    print(f"Detected {plan['label']}, depth {plan['depth_m']:.3f} m. Surface XYZ {plan['target_m']}, "
          f"planned pinch XYZ {plan['waypoints'][2]['xyz_m']} (base frame, metres).")
    print(f"Selected {site.settings.side} X7 and {facts.name}. The base must already be parked.")
    print("Check bottle XYZ against its measured location, arm zeros, clear reach/lift, empty jaws, "
          "and reachable arm and gripper power stops. Stop other panel motion sessions.")
    if input("Type START to run the empty-jaw contact check and enable physical pickup: ").strip() != "START":
        print("Start cancelled.")
        return 1
    verify_plan_start(site, camera, plan)
    output.mkdir(parents=True, exist_ok=False)
    (output / "planned.json").write_text(json.dumps(plan, indent=2) + "\n")
    print("Press Ctrl-C during empty-jaw startup. During the arm session, STOP then Enter also cancels.", flush=True)
    with physical_hand(site.hand, site.settings.side, output / "umi", jaws_empty=True) as hand, terminal() as operator:
        try:
            result = run_position_pick(
                settings=site.settings, pick_config=site.pick, camera=camera, gripper=hand,
                checkpoint=site.checkpoint, force_limits=site.force_limits, mapping_path=site.mapping,
                left_url=site.left_url, right_url=site.right_url, theta_url=site.theta_url,
                output=output, cancel=operator.cancel, finish=operator.finish,
                confirm_zero_checked=True, confirm_workspace_clear=True, confirm_estop_ready=True,
                on_state=operator.announce, expected_plan=plan, expected_target_m=plan["target_m"],
                expected_start_m=plan["waypoints"][0]["xyz_m"],
            )
            (output / "pickup_result.json").write_text(json.dumps(result, indent=2) + "\n")
        finally:
            if hand.closure_requested and not operator.finish.is_set():
                print("Arm session stopped. Support the object, then type SUPPORTED to release the UMI hand. "
                      "The driver's contact timeout and faults can also release it.", flush=True)
                operator.allow_support.set()
                while not operator.finish.wait(.1) and not operator.closed.is_set():
                    if hand.driver.state in ("FAULT", "CLOSED"):
                        print(f"UMI driver is {hand.driver.state}.", flush=True)
                        break
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("check", "execute"):
        sub = modes.add_parser(name, help=("Inspect local prerequisites without motor commands" if name == "check"
                                          else "Run one physical pickup from a parked base"))
        sub.add_argument("--site", required=True, type=Path)
        if name == "execute":
            sub.add_argument("--output", type=Path, help="New run directory for arm and gripper logs")
            sub.add_argument("--compliance", choices=("on", "off"), help="Yield and return, or stop on confirmed contact")
    args = parser.parse_args(argv)
    try:
        if args.mode == "check":
            return check(args.site)
        out = args.output or Path("runs") / datetime.now().strftime("physical_pick_%Y%m%d_%H%M%S_%f")
        return execute(args.site, out, args.compliance)
    except KeyboardInterrupt:
        return 130
    except (ImportError, RuntimeError, OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        print(f"Physical pickup: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
