"""Offline CLI contracts with synthetic weights; never connects robot hardware."""
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
import torch

from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES
from hexfellow_deploy.next.hardware_runtime import DemoEngine
from hexfellow_deploy.next.live import CausalArmSampler, GRID_TOLERANCE_S, LiveTorqueEstimator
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


def assert_fixture_inference(row):
    for side, effort in (("left", .2), ("right", .4)):
        np.testing.assert_array_equal(row[side]["free"], np.zeros(7))
        np.testing.assert_allclose(row[side]["residual"], np.full(7, effort), rtol=0, atol=1e-12)
        assert row[side]["raw_norm_nm"] == pytest.approx(np.sqrt(7) * effort)


def assert_fixture_ready(row):
    assert row["ready"]
    assert_fixture_inference(row)
    expected_bias = np.r_[np.full(7, .2), np.full(7, .4)]
    np.testing.assert_allclose(row["bias_nm"], expected_bias, rtol=0, atol=1e-12)
    for side in ("left", "right"):
        assert row[side]["corrected_norm_nm"] == pytest.approx(0., abs=1e-12)


def assert_unqualified_capture_trace(samples, history):
    """A host timing shortfall must explain every unready calibration counter."""
    assert samples
    previous = None
    contiguous = longest = 0
    for row in samples:
        stamp = row["time_s"]
        contiguous = (contiguous + 1 if previous is not None and
                      np.isclose(stamp-previous, .01, rtol=0, atol=GRID_TOLERANCE_S) else 1)
        previous, longest = stamp, max(longest, contiguous)
        assert row["history_fill"] == min(contiguous, history)
        expected_capture = max(0, contiguous-history+1)
        assert row["calibration_samples"] == expected_capture
        assert expected_capture < 200  # A valid capture must never be accepted as unqualified.
        assert row["phase"] == "warming" and not row["ready"]
        assert row["bias_nm"] is None
        for side in ("left", "right"):
            assert row[side]["corrected_norm_nm"] is None
            assert not row[side]["gate_active"]
    assert longest < history+199
    return longest


@pytest.mark.parametrize("interrupt_capture", [False, True], ids=["continuous", "gap_before_bias"])
def test_real_checkpoint_record_time_capture_requires_200_contiguous_predictions(checkpoint, interrupt_capture):
    """Functional integration on recorded time; no host timing qualification.

    The checkpoint loader, LSTMs, causal sampler and production engine are real.
    Only the clock/input packets are deterministic; no hardware can be reached.
    """
    estimator = LiveTorqueEstimator(checkpoint, threads=1)
    now = [0.]
    engine = DemoEngine(estimator, CausalArmSampler(), mode="monitor", arm="right", clock=lambda: now[0])
    effort = np.r_[np.full(7, .2), np.full(7, .4)]

    def process(tick):
        now[0] = tick*.01+.001
        status = engine.process(dict(now=now[0], state="shadow", reference=None, frames={
            side: dict(received=tick*.01-.001, q=np.zeros(7), qdot=np.zeros(7), tau_motor=effort[sl])
            for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14)))}))
        assert status is not None
        return status

    first_tick = 1
    if interrupt_capture:
        # Begin calibration, then omit enough recorded time to break history.
        uncalibrated = []
        for tick in range(1, 104):
            status = process(tick)
            uncalibrated.append(status)
            assert not status["ready"]
        assert status["calibration_samples"] == 100
        assert assert_unqualified_capture_trace(uncalibrated, estimator.history) == 103
        first_tick = 110
    for offset in range(estimator.history+199):
        status = process(first_tick+offset)
        expected_capture = max(0, offset-estimator.history+2)
        assert status["history_fill"] == min(offset+1, estimator.history)
        assert status["calibration_samples"] == expected_capture
        if expected_capture < 200:
            assert not status["ready"]
            assert status["bias_nm"] is None
            assert all(status[side]["corrected_norm_nm"] is None for side in ("left", "right"))
        else:
            assert_fixture_ready(status)
        if expected_capture:
            assert_fixture_inference(status)
    assert status["calibration_samples"] == 200
    assert_fixture_ready(status)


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
    # Real wall-clock replay tests process startup, inference and honest timing
    # refusal. Deterministic recorded-time integration above requires readiness;
    # a shared runner is not assumed capable of an uninterrupted 100 Hz window.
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
    assert samples, "Spawned worker produced no trace"
    assert all(row["phase"] != "fault" for row in samples)
    inferred = [row for row in samples if row["left"]["free"] is not None and row["right"]["free"] is not None]
    assert inferred, "Spawned worker never performed real model inference:\n" + replay_diagnostics(result, samples)
    for row in inferred:
        assert_fixture_inference(row)
    ready = [row for row in samples if row["ready"]]
    qualification = dict(actual_hardware=False, hardware_qualified=False,
                         observed_ready=bool(ready),
                         qualification="Functional evidence only; sustained 100 Hz and physical performance unverified.",
                         evidence=json.loads(replay_diagnostics(result, samples)))
    if ready:
        for row in ready:
            assert_fixture_ready(row)
        qualification["host_timing"] = "stationary_capture_observed_for_this_fixture"
    else:
        longest = assert_unqualified_capture_trace(samples, result["model_contract"]["history"])
        qualification["host_timing"] = "UNQUALIFIED_contiguous_capture_shortfall"
        warnings.warn(f"Real-time replay host UNQUALIFIED: longest contiguous run {longest} grids; "
                      "no 200-prediction stationary capture. Real inference and refusal checks passed; "
                      "this is not a real-time performance pass.", RuntimeWarning, stacklevel=1)
    (output / "replay_qualification.json").write_text(json.dumps(qualification, indent=2)+"\n")
    # Ending input can leave a correctly stale snapshot, or a fresh history
    # warm-up after a gap. Neither may be displayed as ready or actuate a gate.
    final = result["final_estimator"]
    assert final["phase"] in {"ready", "warming", "stale"}
    if final["phase"] == "stale":
        assert final["ready"] is False
        assert not 0 <= final["estimator_age_s"] <= .075
        assert final["reason"] == "Waiting for fresh model feedback"
    elif final["phase"] == "warming":
        assert final["ready"] is False
        assert 0 <= final["estimator_age_s"] <= .075
        assert final["reason"] == "Keep both arms stationary and untouched for history + 2 s bias capture"
        if ready:
            assert final["history_fill"] < final["history_required"]
    else:
        assert ready and final["ready"]
        assert 0 <= final["estimator_age_s"] <= .075
    if ready:
        np.testing.assert_allclose(final["bias_nm"], np.r_[np.full(7, .2), np.full(7, .4)], rtol=0, atol=1e-12)
    else:
        assert final["ready"] is False and final["bias_nm"] is None
        for side in ("left", "right"):
            assert final[side]["corrected_norm_nm"] is None and not final[side]["gate_active"]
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
