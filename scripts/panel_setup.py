"""Offline setup checks and non-overwriting deployment installation.

No HexDeviceApi is instantiated here. Passing these checks establishes local
software compatibility, not a robot connection or a hardware qualification.
"""
from __future__ import annotations

import argparse
import importlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
NATIVE_MODULES = ("qpsolvers", "hppfcl", "_hexfellow_collision_kernel", "mujoco", "pinocchio")
PANEL_PACKAGES = {
    "hex-device": ("hex_device", "1.4.10"),
    "dynamixel-sdk": ("dynamixel_sdk", "4.1.0"),
    "pyserial": ("serial", "3.5"),
    "torch": ("torch", "2.14.1"),
}


def native_check(root: Path) -> None:
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("Expected Python 3.10 in .venv; rename the old environment and rerun setup.")
    if sys.platform == "darwin" and platform.machine() != "arm64":
        raise RuntimeError("Expected a native Apple Silicon Python environment.")
    package = importlib.import_module("hexfellow_deploy")
    expected = (root / "src" / "hexfellow_deploy").resolve()
    if not package.__file__ or Path(package.__file__).resolve().parent != expected:
        raise RuntimeError("The editable package points to another checkout; rerun setup_panel.sh.")
    for module in NATIVE_MODULES:
        importlib.import_module(module)


def deployment_files(root: Path, name: str) -> list[tuple[Path, Path]]:
    """Validate all paths before copying anything, including existing symlinks."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid deployment name; use a directory name such as eecs206a.")
    root = root.resolve()
    bundle = root / "deployments" / name
    if not bundle.is_dir() or bundle.is_symlink():
        raise ValueError(f"Unknown deployment: {name}")
    result = []
    for folder in ("configs", "runs"):
        source_root = bundle / folder
        if not source_root.is_dir() or source_root.is_symlink():
            raise ValueError(f"Deployment is missing an ordinary {folder}/ directory: {name}")
        for source in sorted(source_root.rglob("*")):
            if source.is_symlink():
                raise ValueError(f"Deployment symlinks are not supported: {source}")
            if source.is_dir():
                continue
            relative = source.relative_to(bundle)
            target = root / relative
            # Reject even internal symlinks: preserving an existing local file
            # must not indirectly write through a redirected calibration folder.
            for component in (target, *target.parents):
                if component == root:
                    break
                if component.is_symlink():
                    raise ValueError(f"Refusing a symlink in deployment destination: {component}")
                if component != target and component.exists() and not component.is_dir():
                    raise ValueError(f"Deployment destination parent is not a directory: {component}")
            if target.exists() and not target.is_file():
                raise ValueError(f"Deployment destination is not a file: {target}")
            result.append((source, target))
    return result


def install_deployment(root: Path, name: str) -> tuple[int, int]:
    files = deployment_files(root, name)
    copied = kept = 0
    for source, target in files:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive creation preserves existing settings and checkpoints,
            # including when this command is run a second time.
            with target.open("xb") as destination, source.open("rb") as incoming:
                shutil.copyfileobj(incoming, destination)
        except FileExistsError:
            kept += 1
        else:
            copied += 1
    return copied, kept


def configured_path(root: Path, value: object, key: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"panel.json {key} must be a nonempty path string")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def check_panel_assets(root: Path, report=print) -> int:
    config = root / "configs" / "local" / "panel.json"
    if not config.exists():
        report("INFO No local panel settings yet; the Connection page can still open.")
        report("     For this team's robot: bash scripts/setup_panel.sh --deployment eecs206a")
        return 0
    try:
        settings = json.loads(config.read_text())
        if not isinstance(settings, dict):
            raise ValueError("panel.json must contain a JSON object")
    except (OSError, ValueError) as error:
        report(f"FAIL {config}: {error}")
        return 1
    errors = 0
    for key in ("mapping", "checkpoint"):
        if key not in settings:
            report(f"INFO No {key} configured; associated hardware pages need one before use.")
            continue
        try:
            path = configured_path(root, settings[key], key)
            if not path.is_file():
                raise FileNotFoundError(f"Missing {key}: {path}")
            if key == "mapping":
                from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping

                mapping = RobotMapping.load(path)
                report(f"OK   mapping: {path} (sha256 {mapping.sha256})")
            else:
                from hexfellow_deploy.next.live import LiveTorqueEstimator

                model = LiveTorqueEstimator(path)
                report(f"OK   checkpoint: {path}")
                report(f"     {model.model_architecture}; history {model.history_required}; "
                       f"{model.sample_interval_s:g} s; sha256 {model.checkpoint_sha256}")
        except Exception as error:
            report(f"FAIL {key}: {error}")
            errors += 1
    if settings.get("output"):
        try:
            gallery = configured_path(root, settings["output"], "output") / "preview_manifest.json"
            if not gallery.is_file():
                report(f"INFO Optional trajectory gallery is absent: {gallery}")
                report("     Connection, teleoperation and compliance do not require that gallery.")
        except ValueError as error:
            report(f"FAIL {error}")
            errors += 1
    interface = settings.get("interface")
    if interface:
        report(f"INFO Saved Ethernet interface: {interface}; select this laptop's adapter in Connection.")
    return errors


def doctor(root: Path, report=print) -> int:
    report("Local panel checks (no robot connection or commands)")
    errors = 0
    try:
        native_check(root)
        report("OK   Python 3.10, this checkout's editable package and native simulator imports")
    except Exception as error:
        report(f"FAIL Native environment: {error}")
        errors += 1
    for distribution, (module, expected) in PANEL_PACKAGES.items():
        try:
            importlib.import_module(module)
            actual = metadata.version(distribution)
            # Official CPU wheels carry +cpu; they have the same release API.
            if actual.split("+", 1)[0] != expected:
                raise RuntimeError(f"expected {expected}, found {actual}; rerun setup_panel.sh")
            report(f"OK   {distribution} {actual}")
        except Exception as error:
            report(f"FAIL {distribution}: {error}")
            errors += 1
    try:
        from hexfellow_deploy.robotics.hardware.x7_sdk_smoke import _load_vendor_sdk

        _load_vendor_sdk()  # Imports/types only; deliberately no API construction.
        report("OK   hardware SDK API contract")
    except Exception as error:
        report(f"FAIL hardware SDK API contract: {error}")
        errors += 1
    errors += check_panel_assets(root, report)
    if sys.platform != "darwin":
        report("INFO Linux local checks do not validate the macOS Ethernet discovery workflow.")
    if errors:
        report(f"{errors} local check(s) failed. Fix those before starting the affected pages.")
    else:
        report("Local checks passed. Physical torque accuracy and motion remain unverified here.")
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--native-check", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--deployment", metavar="NAME")
    args = parser.parse_args()
    if args.check:
        return doctor(ROOT)
    try:
        if args.native_check:
            native_check(ROOT)
        else:
            copied, kept = install_deployment(ROOT, args.deployment)
            print(f"Deployment {args.deployment}: copied {copied} files; preserved {kept} existing files.")
            print("Calibration and review flags are unchanged. No hardware has been connected or armed.")
    except Exception as error:
        print(f"Setup: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
