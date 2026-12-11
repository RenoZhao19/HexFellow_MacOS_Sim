"""Offline CLI contracts with synthetic weights; never connects robot hardware."""
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES
from hexfellow_deploy.next.model import IndependentArmTorqueEstimator


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts/next_hardware_demo.py"
spec = importlib.util.spec_from_file_location("next_hardware_demo_cli_under_test", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def synthetic_checkpoint(path, schema=3):
    """Zero output is deliberately nonphysical: useful only for pipeline tests."""
    model = IndependentArmTorqueEstimator()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    data = dict(schema_version=schema, model_architecture="independent_arms_lstm",
                feature_order=["q", "qdot"], n_joints=14,
                joint_names=list(HEXFELLOW_JOINT_NAMES), history=4,
                sample_interval_s=.01, target="tau_motor", target_units="Nm",
                model_state_dict=model.state_dict(), input_mean=torch.zeros(28),
                input_scale=torch.ones(28), epoch=0,
                test_fixture="SYNTHETIC ZERO WEIGHTS: NOT FOR ROBOT USE")
    torch.save(data, path)
    return path


def stationary_recording(path, seconds=4.):
    times = np.arange(round(seconds * 100) + 1) * .01
    rows = dict(time_s=times, q=np.zeros((len(times), 14)),
                qdot=np.zeros((len(times), 14)),
                tau_motor=np.tile(np.r_[np.full(7, .2), np.full(7, .4)], (len(times), 1)),
                joint_names=np.array(HEXFELLOW_JOINT_NAMES), valid_mask=np.ones(len(times), dtype=bool))
    np.savez(path, **rows)
    return rows


def replay_diagnostics(result, samples):
    """Expose timing evidence when the real-time smoke run never gets ready."""
    stamps = [row["time_s"] for row in samples if "time_s" in row]
    gaps = np.diff(stamps)
    contiguous = longest = int(bool(stamps))
    for gap in gaps:
        contiguous = contiguous + 1 if np.isclose(gap, .01, rtol=0, atol=1e-6) else 1
        longest = max(longest, contiguous)
    history = [row.get("history_fill", 0) for row in samples]
    return json.dumps(dict(
        processed_grids=len(samples),
        phase_counts=dict(Counter(str(row.get("phase")) for row in samples)),
        reason_counts=dict(Counter(str(row.get("reason")) for row in samples)),
        longest_contiguous_grid_run=longest,
        max_grid_gap_s=float(max(gaps, default=0.)),
        history_resets=sum(after < before for before, after in zip(history, history[1:])),
        max_calibration_samples=max((row.get("calibration_samples", 0) for row in samples), default=0),
        max_estimator_age_s=max((row.get("estimator_age_s", 0.) for row in samples), default=0.),
        worker_scheduling=result.get("model_contract", {}).get("worker_scheduling"),
        final_estimator=result.get("final_estimator"),
    ), indent=2)


def guarded_environment(directory):
    """Fail if an offline command loads a device SDK or connects off loopback."""
    directory.mkdir(parents=True, exist_ok=True)
    audit = directory / "guard.jsonl"
    (directory / "sitecustomize.py").write_text('''
import importlib.abc, json, os, socket, sys
AUDIT = os.environ["NEXT_OFFLINE_AUDIT"]
def log(kind, value=None):
    with open(AUDIT, "a") as stream:
        stream.write(json.dumps(dict(kind=kind, value=value, pid=os.getpid()))+"\\n")
class NoDeviceSDK(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"hex_device", "dynamixel_sdk", "serial"}:
            log("blocked_sdk", fullname)
            raise RuntimeError("Offline test attempted a device SDK import: "+fullname)
sys.meta_path.insert(0, NoDeviceSDK())
def protect(original):
    def guarded(self, address, *args):
        if self.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            log("blocked_connection", str(address))
            raise RuntimeError("Offline test attempted a non-loopback connection")
        return original(self, address, *args)
    return guarded
socket.socket.connect = protect(socket.socket.connect)
socket.socket.connect_ex = protect(socket.socket.connect_ex)
log("guard_installed")
''')
    env = os.environ.copy()
    env["PYTHONPATH"] = str(directory) + os.pathsep + str(ROOT / "src")
    env["NEXT_OFFLINE_AUDIT"] = str(audit)
    env["OMP_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = "1"
    return env, audit


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return synthetic_checkpoint(tmp_path_factory.mktemp("offline_checkpoint") / "SYNTHETIC_NOT_FOR_ROBOT.pt")


@pytest.mark.parametrize("route", [[], ["--check", "--hardware"], ["--check", "--replay", "some.npz"]])
def test_route_required_and_mutually_exclusive(route, checkpoint):
    with pytest.raises(SystemExit) as error:
        cli.parser().parse_args(["--checkpoint", str(checkpoint), *route])
    assert error.value.code == 2


@pytest.mark.parametrize("flags, message", [
    (["--check", "--execute"], "only valid with --hardware"),
    (["--replay", "some.npz", "--execute"], "only valid with --hardware"),
    (["--hardware"], "Both real arm URLs"),
    (["--replay", "missing.npz"], "existing NPZ recording"),
    (["--hardware", "--left-url", "left", "--right-url", "right", "--robot-mapping", "map.json",
      "--execute", "--confirm-zero-checked", "--confirm-workspace-clear", "--confirm-estop-ready",
      "--mode", "compliance", "--lift-position", ".4"], "fixed-support and estimator-checked"),
    (["--hardware", "--left-url", "left", "--right-url", "right", "--robot-mapping", "map.json", "--execute"], "existing zero-checked"),
    (["--replay", "some.npz", "--mode", "compliance", "--admittance", "hand"], "actual fixed --lift-position"),
    (["--check", "--admittance", "hand", "--reference-speed", "0.2"], "--reference-speed must be within"),
    (["--check", "--reference-speed", "0.41"], "--reference-speed must be within"),
    (["--check", "--max-excursion", "0.7"], "--max-excursion must be within"),
    (["--check", "--contact-damping", "0.5"], "--contact-damping must be within"),
    (["--check", "--joint-deadband", "1", "1", "1", "1", "1", "1", "-1"], "--joint-deadband needs seven values"),
    (["--check", "--joint-stiffness", "30", "30", "20", "20", "3", "3", "0"], "--joint-stiffness needs seven values"),
    (["--check", "--joint-speed-deadband", "15", "15", "15", "10", "1", "1", "nan"], "--joint-speed-deadband needs seven values"),
    (["--check", "--arm", "both"], "--arm both needs"),
    (["--check", "--arm", "both", "--mode", "compliance", "--admittance", "hand"], "--arm both needs"),
    (["--check", "--seconds", "nan"], "finite and positive"),
    (["--check", "--seconds", "0"], "finite and positive"),
    (["--check", "--gate-on", ".5", "--gate-off", ".6"], "gate-on > gate-off"),
    (["--check", "--port", "65536"], "port must be"),
    (["--check", "--stiffness", "2001"], "--stiffness must be within"),
    (["--check", "--max-force", "41"], "--max-force must be within"),
    (["--check", "--max-rotation", "0.06"], "--max-rotation must be within"),
    (["--check", "--nominal-gain-scale", "0.2"], "--nominal-gain-scale must be within"),
    (["--check", "--max-force", "20", "--force-deadband", "20"], "below --max-force"),
    (["--check", "--force-deadband", "nan"], "--force-deadband must be within"),
])
def test_invalid_options_reject_before_startup(flags, message, checkpoint, capsys):
    parser = cli.parser()
    args = parser.parse_args(["--checkpoint", str(checkpoint), *flags])
    with pytest.raises(SystemExit) as error:
        cli.validate(parser, args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_missing_checkpoint_rejected(tmp_path, capsys):
    parser = cli.parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--check"])
    args = parser.parse_args(["--check", "--checkpoint", str(tmp_path / "missing.pt")])
    with pytest.raises(SystemExit):
        cli.validate(parser, args)
    assert "existing model file" in capsys.readouterr().err


@pytest.mark.parametrize("mutation", ["joint_order", "shape", "nan", "duplicate_time", "mask_false", "mask_shape", "mask_nan", "mask_two", "missing_torque"])
def test_invalid_replay_rejected_before_any_observation(tmp_path, mutation):
    path = tmp_path / "invalid.npz"
    rows = stationary_recording(path, seconds=.02)
    if mutation == "joint_order":
        rows["joint_names"] = rows["joint_names"][::-1]
    elif mutation == "shape":
        rows["q"] = rows["q"][:, :7]
    elif mutation == "nan":
        rows["tau_motor"][0, 0] = np.nan
    elif mutation == "duplicate_time":
        rows["time_s"][1] = rows["time_s"][0]
    elif mutation == "mask_false":
        rows["valid_mask"][1] = False
    elif mutation == "mask_shape":
        rows["valid_mask"] = np.ones((3, 1), dtype=bool)
    elif mutation in ("mask_nan", "mask_two"):
        rows["valid_mask"] = np.ones(3)
        rows["valid_mask"][1] = np.nan if mutation == "mask_nan" else 2.
    else:
        del rows["tau_motor"]
    np.savez(path, **rows)
    class NoObservations:
        def on_feedback(self, *args, **kwargs):
            pytest.fail("Malformed replay reached the worker")
    with pytest.raises((ValueError, KeyError)):
        cli.replay(SimpleNamespace(replay=path, seconds=4), NoObservations(), None, None)


def test_check_rejects_invalid_schema_without_loading_hardware(tmp_path):
    checkpoint = synthetic_checkpoint(tmp_path / "invalid.pt", schema=2)
    env, audit = guarded_environment(tmp_path / "guard")
    result = subprocess.run([sys.executable, str(SCRIPT), "--check", "--checkpoint", str(checkpoint)],
                            cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode != 0
    assert "schema" in result.stderr.lower()
    assert all(json.loads(row)["kind"] == "guard_installed" for row in audit.read_text().splitlines())


def test_real_offline_check_and_spawned_replay(tmp_path, checkpoint):
    env, audit = guarded_environment(tmp_path / "guard")
    check = subprocess.run([sys.executable, str(SCRIPT), "--check", "--checkpoint", str(checkpoint)],
                           cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)
    assert check.returncode == 0, check.stderr
    assert "Checkpoint contract valid" in check.stdout
    recording, output = tmp_path / "stationary.npz", tmp_path / "replay_output"
    # Allow a valid 2 s bias window after worker startup and host scheduling
    # stalls, without relaxing the runtime's freshness or gap checks.
    stationary_recording(recording, seconds=8.)
    replay = subprocess.run([sys.executable, str(SCRIPT), "--replay", str(recording),
                             "--checkpoint", str(checkpoint), "--seconds", "8", "--no-browser",
                             "--port", "0", "--output", str(output)],
                            cwd=ROOT, env=env, text=True, capture_output=True, timeout=45)
    assert replay.returncode == 0, replay.stdout + replay.stderr
    assert "Read-only torque dashboard: http://127.0.0.1:" in replay.stdout
    result = json.loads((output / "result.json").read_text())
    assert result["completed"] and result["mode"] == "offline_replay"
    assert result["motion_commands"] == 0
    assert not result["actual_hardware"] and not result["execution_requested"]
    assert result["samples"] == 800
    samples = [json.loads(row) for row in (output / "diagnostic_samples.jsonl").read_text().splitlines()]
    ready = [row for row in samples if row["ready"]]
    assert ready, "Stationary 8 s replay never completed 2 s bias capture:\n" + replay_diagnostics(result, samples)
    # Readiness must have occurred during replay. Once input stops, a queued
    # snapshot may age out before finalization on a shared CI host; that must
    # remain visibly stale rather than pretending the last estimate is fresh.
    final = result["final_estimator"]
    if final["phase"] == "stale":
        assert final["ready"] is False
        assert not 0 <= final["estimator_age_s"] <= .075
        assert final["reason"] == "Waiting for fresh model feedback"
    else:
        assert final["ready"], "Replay ended without ready or correctly stale evidence:\n" + replay_diagnostics(result, samples)
        assert final["phase"] == "ready"
        assert 0 <= final["estimator_age_s"] <= .075
    expected_bias = np.r_[np.full(7, .2), np.full(7, .4)]
    np.testing.assert_allclose(ready[-1]["bias_nm"], expected_bias, rtol=0, atol=1e-12)
    np.testing.assert_allclose(final["bias_nm"], expected_bias, rtol=0, atol=1e-12)
    for side, effort in (("left", .2), ("right", .4)):
        assert ready[-1][side]["raw_norm_nm"] == pytest.approx(np.sqrt(7) * effort)
        assert ready[-1][side]["corrected_norm_nm"] == pytest.approx(0., abs=1e-12)
        np.testing.assert_array_equal(ready[-1][side]["free"], np.zeros(7))
        np.testing.assert_allclose(ready[-1][side]["residual"], np.full(7, effort), rtol=0, atol=1e-12)
    guards = [json.loads(row) for row in audit.read_text().splitlines()]
    assert len({row["pid"] for row in guards}) >= 3  # Check, replay, spawned estimator.
    assert all(row["kind"] == "guard_installed" for row in guards)


def test_joint_admittance_is_the_default_and_needs_no_lift_coordinate(checkpoint):
    parser = cli.parser()
    args = parser.parse_args(["--checkpoint", str(checkpoint), "--check", "--mode", "compliance", "--arm", "both"])
    cli.validate(parser, args)
    assert args.admittance == "joint" and args.reference_speed == .30 and args.lift_position is None
    hand = parser.parse_args(["--checkpoint", str(checkpoint), "--check", "--admittance", "hand"])
    cli.validate(parser, hand)
    assert hand.reference_speed == .135
