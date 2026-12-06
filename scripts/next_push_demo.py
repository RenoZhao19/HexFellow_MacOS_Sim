#!/usr/bin/env python3
"""Visible, simulation-only NEXT push test. Put this file in scripts/.

Run from the repository root:
  python scripts/next_push_demo.py --checkpoint runs/next_training_varied_v4/best.pt

Open the printed local URL. Hold the push button, or run the automatic sequence.
Ctrl-C saves the raw 100 Hz recording, metrics, and plots. No weights are trained.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import threading
import time
from queue import Empty, Full
from urllib.parse import urlparse
import webbrowser

# Running a file from scripts/ should work without an editable pip installation.
ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src/hexfellow_deploy").is_dir():
    sys.path.insert(0, str(ROOT / "src"))


class Shared:
    """HTTP threads exchange plain data; only the main thread touches physics."""
    def __init__(self):
        self.lock = threading.Lock()
        self.command = None
        self.serial = 0
        self.sequences = {}
        self.frame = b""
        self.state = {"ready": False, "time_s": 0., "trace": [], "status": "Starting MuJoCo"}

    def submit(self, value):
        if not isinstance(value, dict):
            raise ValueError("Command must be an object")
        action = value.get("action")
        if action not in ("push", "stop", "auto"):
            raise ValueError("Unknown action")
        normalized = {"action": action}
        if action == "push":
            arm, axis = value.get("arm"), value.get("axis")
            force = value.get("newtons")
            if (arm not in ("left", "right") or axis not in ("x", "y", "z")
                    or isinstance(force, bool) or not isinstance(force, (int, float))
                    or not math.isfinite(force) or abs(force) > 15.):
                raise ValueError("Use left/right, x/y/z and a finite force within +/-15 N")
            normalized.update(arm=arm, axis=axis, newtons=float(force))
        client, seq = value.get("client_id", "local"), value.get("client_seq")
        if not isinstance(client, str) or len(client) > 100:
            raise ValueError("Invalid client id")
        if seq is not None and (isinstance(seq, bool) or not isinstance(seq, int) or seq < 0):
            raise ValueError("Invalid command sequence")
        with self.lock:
            if seq is not None:
                if seq <= self.sequences.get(client, -1):
                    return {"ok": True, "ignored": "stale command"}
                if len(self.sequences) > 100:
                    self.sequences.clear()
                self.sequences[client] = seq
            if action != "stop" and not self.state.get("ready"):
                raise ValueError("Wait for model history and initial settling")
            self.serial += 1
            self.command = (self.serial, time.monotonic(), normalized)
        return {"ok": True}


def start_server(shared, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, content, kind="application/json"):
            try:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self.reply(200, DASHBOARD_HTML.encode(), "text/html; charset=utf-8")
            elif path == "/state":
                with shared.lock:
                    payload = json.dumps(shared.state, allow_nan=False).encode()
                self.reply(200, payload)
            elif path == "/frame.png":
                with shared.lock:
                    payload = shared.frame
                self.reply(200 if payload else 503, payload, "image/png")
            elif path == "/favicon.ico":
                self.reply(204, b"")
            else:
                self.reply(404, b'{"error":"Not found"}')

        def do_POST(self):
            if urlparse(self.path).path != "/command":
                self.reply(404, b'{"error":"Not found"}')
                return
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                self.reply(403, b'{"error":"Use the local dashboard"}')
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2048:
                    raise ValueError("Invalid command size")
                result = shared.submit(json.loads(self.rfile.read(length)))
                self.reply(200, json.dumps(result).encode())
            except (ValueError, TypeError, KeyError) as error:
                self.reply(400, json.dumps({"error": str(error)}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class ForceProgram:
    """Known Cartesian force; manual commands have a 350 ms wall-clock lease."""
    def __init__(self, shared, np, automatic=False, magnitude=5.):
        self.shared, self.np = shared, np
        self.auto_start = 0. if automatic else None
        self.magnitude = magnitude
        self.last_serial = 0
        self.manual = None
        self.completed = False
        self.arm = "left"
        self.force = np.zeros(3)
        self.phase = "Settling"

    def sample(self, simulation_time, dt):
        np = self.np
        with self.shared.lock:
            incoming = self.shared.command
        if incoming is not None and incoming[0] != self.last_serial:
            self.last_serial, received, command = incoming
            self.completed = False
            if command["action"] == "auto":
                self.auto_start, self.manual = simulation_time, None
            elif command["action"] == "stop":
                self.auto_start, self.manual = None, None
            else:
                self.manual, self.auto_start = (received, command), None
        target = np.zeros(3)
        arm = self.arm
        self.phase = "Ready / no push" if simulation_time >= 2. else "Settling"
        if self.completed:
            self.phase = "Sequence complete"
        if self.auto_start is not None:
            elapsed = simulation_time-self.auto_start
            if elapsed < 4.:
                self.phase = "Auto: baseline"
            elif elapsed < 40.:
                slot = min(5, int((elapsed-4.)//6.))
                local = (elapsed-4.)-slot*6.
                arm, axis = ("left" if slot < 3 else "right"), slot % 3
                if local < 3.:
                    # Zero velocity at the boundaries of a 0.3-second ramp.
                    envelope = min(1., local/.3, (3.-local)/.3)
                    envelope = .5-.5*np.cos(np.pi*np.clip(envelope, 0., 1.))
                    target[axis] = self.magnitude * (1. if slot % 2 == 0 else -1.) * envelope
                    self.phase = f"Auto: {arm} {'XYZ'[axis]} push"
                else:
                    self.phase = "Auto: release"
            elif elapsed < 44.:
                self.phase = "Auto: recovery"
            else:
                self.auto_start = None
                self.completed = True
                self.phase = "Sequence complete"
        elif self.manual is not None:
            received, command = self.manual
            if time.monotonic()-received <= .35:
                arm = command["arm"]
                target["xyz".index(command["axis"])] = command["newtons"]
                self.phase = "Manual push"
            else:
                self.manual = None
                self.phase = "Push released / command expired"
        if simulation_time < 2.:
            target[:] = 0.
        # Never transfer an existing force abruptly to the other arm.
        if arm != self.arm and np.linalg.norm(self.force) > 1e-12:
            target[:] = 0.
        else:
            self.arm = arm
        difference = target-self.force
        size = np.linalg.norm(difference)
        self.force += difference * min(1., 60.*dt/max(size, 1e-12))
        self.force[np.abs(self.force) < 1e-12] = 0.
        return self.arm, self.force.copy()


def render_worker(model_path, snapshots, frames, stopped, fps):
    """Own OpenGL on this process's main thread; never block the physics loop.

    This independent model copy receives poses only. It cannot change physics,
    motor commands or estimator inputs. A one-item queue prevents frame backlog.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.setdefault("LP_NUM_THREADS", "1")
    import numpy as np
    import mujoco
    from PIL import Image
    renderer = None
    try:
        model = mujoco.MjModel.from_binary_path(model_path)
        model.vis.quality.offsamples = 0
        model.vis.quality.shadowsize = 512
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=400, width=640)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0., 0., .95]
        camera.distance, camera.azimuth, camera.elevation = 2.6, 135., -18.
        while not stopped.is_set():
            try:
                snapshot = snapshots.get(timeout=.1)
            except Empty:
                continue
            try:
                while True:
                    snapshot = snapshots.get_nowait()
            except Empty:
                pass
            started = time.monotonic()
            qpos, qvel, force, arm, timestamp = snapshot
            data.qpos[:], data.qvel[:], data.time = qpos, qvel, timestamp
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            if np.linalg.norm(force) > .01 and renderer.scene.ngeom < renderer.scene.maxgeom:
                point = data.site(arm+"_tcp").xpos.copy()
                geom = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3),
                    np.zeros(3), np.eye(3).ravel(), np.array([1., .48, .12, 1.], dtype=np.float32))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .012, point, point+.045*force)
                renderer.scene.ngeom += 1
            buffer = BytesIO()
            Image.fromarray(renderer.render()).save(buffer, format="PNG", compress_level=1)
            try:
                frames.put_nowait((timestamp, buffer.getvalue(), None))
            except Full:
                pass
            stopped.wait(max(0., 1./fps-(time.monotonic()-started)))
    except Exception as error:
        try:
            frames.put((0., b"", f"{type(error).__name__}: {error}"), timeout=1.)
        except Full:
            pass
    finally:
        if renderer is not None:
            renderer.close()


def save_results(output, rows, estimator, audit, failure, args):
    import numpy as np
    arrays = {name: np.asarray([row[name] for row in rows]) for name in rows[0]} if rows else {}
    summary = {"checkpoint": str(estimator.checkpoint_path), "checkpoint_epoch": estimator.checkpoint_epoch,
        "failure": failure, "samples": len(rows), "joint_names": estimator.joint_names,
        "sign_convention": "Arrow: force ON robot. Plots: reaction = -J^T F, estimate = tau_motor - predicted_free.",
        "truth_scope": "Only the scripted/manual Cartesian TCP push; other contacts flagged separately.",
        "timing": "100 Hz post-step recorder; truth is exact generalized force held over final 2 ms physics step.",
        "controller": "Existing MIT/IK position controller; estimator is read-only and never drives feedback.",
        "model_inputs": ["q", "qdot", "q_cmd_minus_q"], "arguments": vars(args)}
    if rows:
        with (output/"push_data.npz").open("xb") as stream:
            np.savez_compressed(stream, joint_names=np.array(estimator.joint_names), **arrays)
        summary["metrics_raw"] = push_metrics(arrays["time_s"], arrays["tau_truth_reaction"],
            arrays["tau_estimated_reaction"], arrays["force_world"], arrays["push_arm"])
        clean = arrays["tau_estimated_reaction"].copy()
        invalid = arrays["other_contacts"] | arrays["saturated"]
        clean[invalid] = np.nan
        summary["metrics_without_contact_or_saturation"] = push_metrics(arrays["time_s"],
            arrays["tau_truth_reaction"], clean, arrays["force_world"], arrays["push_arm"])
        summary["flagged_rows"] = int(invalid.sum())
        summary["maximum_base_displacement_x_y_yaw"] = np.max(np.abs(arrays["base_displacement"]), axis=0).tolist()
        summary["maximum_jacobian_projection_difference_nm"] = float(np.max(arrays["projection_error"]))
        summary["median_inference_ms"] = float(np.median(arrays["inference_ms"][arrays["inference_ms"] > 0])) if np.any(arrays["inference_ms"] > 0) else None
    if audit is not None:
        summary["physics_audit"] = audit.report()
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, default=encode, allow_nan=False)+"\n")
    if rows:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            for side, offset in (("left", 0), ("right", 7)):
                fig, axes = plt.subplots(7, 1, figsize=(14, 12), sharex=True)
                for j, ax in enumerate(axes):
                    ax.plot(arrays["time_s"], arrays["tau_truth_reaction"][:, j+offset], color="#159a99", lw=1.5, label="MuJoCo reaction (-J^T F)")
                    ax.plot(arrays["time_s"], arrays["tau_estimated_reaction"][:, j+offset], color="#e58537", lw=1., label="NEXT residual (motor - predicted free)")
                    ax.set_ylabel(f"{side[0].upper()}{j+1}\nNm")
                    ax.grid(alpha=.2)
                axes[0].legend(loc="upper right", fontsize=9)
                axes[-1].set_xlabel("Simulation time (s)")
                fig.suptitle(f"{side.capitalize()} arm — known TCP pushes, unchanged checkpoint")
                fig.tight_layout()
                fig.savefig(output/f"{side}_push_torque.png", dpi=160)
                plt.close(fig)
        except ImportError:
            print("Matplotlib missing: raw data and summary saved; static PNG plots skipped.", flush=True)
    return summary


class RollingEstimator:
    """Frozen NEXT checkpoint with the same causal window as offline evaluation."""

    def __init__(self, checkpoint_path, joint_names, threads=1):
        from collections import deque
        from pathlib import Path
        import time
        import numpy as np
        import torch
        from hexfellow_deploy.next.model import TorqueEstimator

        self.np, self.torch, self._clock = np, torch, time.perf_counter
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 32:
            raise ValueError("Inference CPU threads must be an integer in [1, 32]")
        torch.set_num_threads(threads)
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.joint_names = list(joint_names)
        if (len(self.joint_names) != 14 or len(set(self.joint_names)) != 14
                or checkpoint.get("schema_version") != 2
                or checkpoint.get("joint_names") != self.joint_names
                or checkpoint.get("n_joints") != 14
                or checkpoint.get("feature_order") != ["q", "qdot", "q_cmd_minus_q"]
                or checkpoint.get("target") != "tau_motor"
                or checkpoint.get("target_units") != "Nm"):
            raise ValueError("Expected a schema-2 NEXT checkpoint with the exact fourteen recorded arm joints")
        history = checkpoint.get("history")
        if isinstance(history, bool) or not isinstance(history, int) or not 1 <= history <= 1000:
            raise ValueError("Checkpoint history must be an integer in [1, 1000]")
        dt = checkpoint.get("sample_interval_s", float("nan"))
        if not np.isfinite(dt) or not np.isclose(dt, .01, rtol=0, atol=1e-12):
            raise ValueError("The live push test requires the checkpoint's 100 Hz sample interval")
        self.history_required, self.sample_interval_s = history, float(dt)
        self.mean = torch.as_tensor(checkpoint["input_mean"], dtype=torch.float32).clone()
        self.scale = torch.as_tensor(checkpoint["input_scale"], dtype=torch.float32).clone()
        if (self.mean.shape != (42,) or self.scale.shape != (42,)
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all()
                or not (self.scale > 0).all()):
            raise ValueError("Checkpoint input normalization must contain finite 42-vectors and positive scales")
        self.model = TorqueEstimator(n_joints=14)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError("Checkpoint model contains nonfinite weights")
        self.model.eval()
        self.rows = deque(maxlen=history)
        self.last_time_s = None
        self.checkpoint_epoch = checkpoint.get("epoch")

    @property
    def history_fill(self):
        return len(self.rows)

    def append(self, time_s, q, qdot, q_cmd, tau_motor):
        """Predict torque at this row; truth force/torque is never an input."""
        np, torch = self.np, self.torch
        time_s = float(time_s)
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError("Inference timestamp must be finite and nonnegative")
        if self.last_time_s is not None and not np.isclose(
                time_s-self.last_time_s, self.sample_interval_s, rtol=0, atol=1e-6):
            raise ValueError("Inference samples must advance continuously by 0.01 seconds")
        arrays = [np.asarray(value, dtype=np.float32).copy() for value in (q, qdot, q_cmd)]
        torque = np.asarray(tau_motor, dtype=np.float64).copy()
        if any(value.shape != (14,) or not np.isfinite(value).all() for value in [*arrays, torque]):
            raise ValueError("Inference needs four finite fourteen-joint vectors")
        position, velocity, command = arrays
        features = np.concatenate([position, velocity, command-position])
        self.rows.append(features)
        self.last_time_s = time_s
        result = dict(prediction=None, residual=None, inference_ms=0., history_fill=len(self.rows))
        if len(self.rows) != self.history_required:
            return result
        started = self._clock()
        window = (torch.from_numpy(np.stack(self.rows))-self.mean)/self.scale
        with torch.inference_mode():
            prediction = self.model(window.unsqueeze(0))[0].cpu().numpy().copy()
        if prediction.shape != (14,) or not np.isfinite(prediction).all():
            raise RuntimeError("The frozen model produced invalid torque predictions")
        result.update(prediction=prediction, residual=torque-prediction.astype(np.float64),
                      inference_ms=1000.*(self._clock()-started))
        return result


def push_metrics(time_s, truth_reaction, predicted_external, force_world,
                 push_arms=None, scoring_start_s=2.):
    """Score raw aligned torque residuals in Nm; unavailable predictions stay unscored.

    Truth must use reaction-on-environment sign (-J^T F_on_robot), matching
    tau_motor - tau_free. No calibration, shifting, smoothing or force labels
    enter inference. Metrics exclude only initial settling and unavailable rows;
    contact/saturation validity is a separate audit performed by the caller.
    """
    import numpy as np
    times = np.asarray(time_s, dtype=np.float64)
    truth = np.asarray(truth_reaction, dtype=np.float64)
    prediction = np.asarray(predicted_external, dtype=np.float64)
    force = np.asarray(force_world, dtype=np.float64)
    if (times.ndim != 1 or truth.shape != (len(times), 14)
            or prediction.shape != truth.shape or force.shape != (len(times), 3)
            or not np.isfinite(times).all() or not np.isfinite(truth).all()
            or not np.isfinite(force).all() or not np.isfinite(scoring_start_s)
            or scoring_start_s < 0 or (len(times) > 1 and np.any(np.diff(times) <= 0))):
        raise ValueError("Invalid push metric arrays or scoring start time")
    eligible = (times >= scoring_start_s) & np.isfinite(prediction).all(axis=1)
    magnitude = np.linalg.norm(force, axis=1)
    error = prediction-truth

    def summarize(rows, columns=None):
        values = np.broadcast_to(rows[:, None], error.shape).copy()
        if columns is not None:
            values &= columns
        selected = error[values]
        result = dict(samples=int(np.sum(np.any(values, axis=1))), values=int(len(selected)),
                      rmse_nm=None, mae_nm=None, p99_abs_error_nm=None, max_abs_error_nm=None)
        if len(selected):
            absolute = np.abs(selected)
            result.update(rmse_nm=float(np.sqrt(np.mean(selected**2))),
                          mae_nm=float(np.mean(absolute)),
                          p99_abs_error_nm=float(np.percentile(absolute, 99)),
                          max_abs_error_nm=float(np.max(absolute)))
        per_joint = []
        for joint in range(14):
            x = error[values[:, joint], joint]
            per_joint.append(dict(samples=len(x),
                rmse_nm=float(np.sqrt(np.mean(x*x))) if len(x) else None,
                mae_nm=float(np.mean(np.abs(x))) if len(x) else None,
                p99_abs_error_nm=float(np.percentile(np.abs(x), 99)) if len(x) else None,
                max_abs_error_nm=float(np.max(np.abs(x))) if len(x) else None))
        result["per_joint"] = per_joint
        return result

    applied = eligible & (magnitude > .05)
    result = dict(scoring_start_s=float(scoring_start_s),
        available_prediction_rows=int(np.isfinite(prediction).all(axis=1).sum()),
        no_force_threshold_n=1e-9, applied_force_threshold_n=.05,
        all=summarize(eligible), no_force=summarize(eligible & (magnitude < 1e-9)),
        applied_force=summarize(applied),
        definition="Raw same-time reaction torque; excludes initial settling and unavailable model windows. "
        "No-force rows may include recovery after a push; applied rows require force norm > 0.05 N.")
    if push_arms is not None:
        arms = np.asarray(push_arms, dtype=str)
        if arms.shape != times.shape or not np.isin(arms, ["left", "right", "none", ""]).all():
            raise ValueError("Push-arm labels must be left/right/none/empty for every timestamp")
        if np.any(applied & ~np.isin(arms, ["left", "right"])):
            raise ValueError("An applied-force row lacks a left/right push-arm label")
        selected = np.zeros(error.shape, dtype=bool)
        selected[arms == "left", :7] = True
        selected[arms == "right", 7:] = True
        result.update(pushed_arm=summarize(applied, selected), other_arm=summarize(applied, ~selected))
    return result

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>NEXT · MuJoCo push test</title>
  <style>
    :root{color-scheme:dark;--bg:#0b1017;--panel:#111923;--panel2:#16212d;--border:#273542;--text:#edf3f7;--muted:#91a4b4;--cyan:#5cd4d0;--orange:#ffad68;--red:#ff7e86;--green:#8bdfaf}
    *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}button,input,select{font:inherit}button,select{color:var(--text)}button{cursor:pointer}button:disabled{cursor:not-allowed;opacity:.45}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--cyan);outline-offset:3px}header,main,.metrics,footer{max-width:1600px;margin:auto}header{padding:24px 28px 18px;display:flex;justify-content:space-between;gap:24px;align-items:center}.eyebrow{font-size:11px;font-weight:700;letter-spacing:.16em;color:var(--cyan);text-transform:uppercase}h1{font-size:25px;letter-spacing:-.6px;margin:3px 0 2px;font-weight:650}p{margin:0}.subtle{color:var(--muted);font-size:12px}.status-pill{display:flex;align-items:center;gap:8px;white-space:nowrap;border:1px solid var(--border);padding:8px 12px;border-radius:30px;font-size:12px}.dot{height:7px;width:7px;background:#b29460;border-radius:100%}.status-pill.live .dot{background:var(--green);box-shadow:0 0 12px #8bdfaf55}.status-pill.bad .dot{background:var(--red)}
    .metrics{padding:0 28px 18px;display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}.metric{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:11px 14px}.metric .label{color:var(--muted);font-size:11px;letter-spacing:.02em}.metric .value{font-size:19px;font-weight:600;margin-top:3px;font-variant-numeric:tabular-nums;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.metric .value.small{font-size:15px;padding-top:4px}.unit{font-size:12px;font-weight:400;color:var(--muted)}
    main{padding:0 28px;display:grid;grid-template-columns:minmax(350px,.92fr) minmax(480px,1.08fr);gap:18px;align-items:start}.panel{border:1px solid var(--border);background:var(--panel);border-radius:13px;overflow:hidden}.panel-head{display:flex;align-items:center;justify-content:space-between;padding:15px 17px;gap:12px}.panel-head h2{font-size:14px;font-weight:600;margin:0}.tag{font-size:10px;letter-spacing:.08em;color:var(--muted);text-transform:uppercase}.scene{position:relative;background:#080d13;aspect-ratio:16/10;overflow:hidden}.scene img{display:block;width:100%;height:100%;object-fit:contain}.scene-note{position:absolute;top:12px;left:12px;background:#0b1017d9;border:1px solid #34435199;padding:5px 9px;border-radius:5px;font-size:11px;color:#d5e3ed}.scene-empty{position:absolute;inset:0;display:flex;justify-content:center;align-items:center;color:var(--muted);font-size:12px;pointer-events:none}.scene-caption{padding:10px 16px;color:var(--muted);font-size:11px;border-top:1px solid var(--border)}
    .controls{margin-top:16px;padding:16px}.controls-top{display:flex;align-items:center;justify-content:space-between;gap:15px;margin-bottom:15px}.controls h2{font-size:14px;margin:0}.fields{display:grid;grid-template-columns:1fr 1fr;gap:12px}label.field{display:block;color:var(--muted);font-size:11px}select{display:block;width:100%;margin-top:5px;background:var(--panel2);border:1px solid #364553;border-radius:6px;padding:8px 10px;font-size:13px}select option{background:var(--panel2)}.force-label{display:flex;justify-content:space-between;align-items:baseline;margin-top:16px}.force-label label{font-size:12px;color:var(--muted)}output{font-size:20px;color:var(--text);font-weight:600;font-variant-numeric:tabular-nums}input[type=range]{width:100%;accent-color:var(--cyan);margin:12px 0 2px;cursor:pointer}.range-labels{display:flex;justify-content:space-between;color:var(--muted);font-size:10px}.actions{display:grid;grid-template-columns:1.1fr 1fr auto;gap:8px;margin-top:16px}.actions button{min-height:42px;padding:9px 12px;border-radius:7px;border:1px solid #405161;background:#1b2835;font-size:12px;font-weight:600}.actions #push{background:var(--cyan);color:#092326;border-color:var(--cyan);touch-action:none;user-select:none;-webkit-user-select:none}.actions #push.held{background:#a6f4ea;box-shadow:0 0 0 3px #5cd4d02d}.actions #stop{color:var(--red);border-color:#78434b;background:#301c24}.key-hint{margin-top:11px;font-size:11px;color:var(--muted)}kbd{padding:1px 4px;border:1px solid #3a4c5a;background:#19232d;border-radius:3px;font:10px ui-monospace,SFMono-Regular,monospace}.force-now{display:flex;justify-content:space-between;gap:12px;align-items:center;padding-top:12px;margin-top:12px;border-top:1px solid var(--border);font-size:11px;color:var(--muted)}.force-now strong{color:var(--text);font-weight:500;font-variant-numeric:tabular-nums}.message{font-size:11px;margin-top:11px;color:var(--muted);min-height:16px}.message.error{color:var(--red)}
    .graph-head{padding-bottom:9px}.segmented{display:flex;background:#0a1119;border:1px solid var(--border);border-radius:7px;padding:3px;gap:3px}.segmented button{border:0;border-radius:4px;padding:5px 12px;background:transparent;font-size:11px;color:var(--muted)}.segmented button.active{background:#293c4b;color:var(--text)}.legend{display:flex;gap:17px;flex-wrap:wrap;padding:0 17px 9px;font-size:11px;color:var(--muted)}.legend span{display:inline-flex;align-items:center;gap:6px}.line{display:inline-block;width:19px;height:2px;background:var(--cyan)}.line.orange{background:var(--orange)}.formula{padding:0 17px 12px;font-size:11px;color:var(--muted)}.chart-wrap{position:relative;border-top:1px solid var(--border);padding:5px 9px 0}canvas{display:block;width:100%;height:560px}.chart-hint{display:flex;justify-content:space-between;gap:10px;padding:7px 17px 13px;font-size:10px;color:var(--muted)}.warning-strip{margin:12px 16px 0;padding:8px 10px;border-radius:6px;background:#332129;color:#ffa0a6;font-size:11px;display:none}.warning-strip.visible{display:block}.tooltip{display:none;position:absolute;z-index:3;pointer-events:none;background:#071018f2;border:1px solid #425462;border-radius:6px;padding:8px 10px;font-size:11px;min-width:170px;box-shadow:0 8px 24px #0007;font-variant-numeric:tabular-nums}.tooltip .cyan{color:var(--cyan)}.tooltip .orange{color:var(--orange)}footer{padding:16px 28px 23px;color:var(--muted);font-size:11px;display:flex;justify-content:space-between;gap:20px}footer strong{color:#c1cfdb;font-weight:500}.nojs{margin:25px;padding:15px;background:#442833;color:#fff}
    @media(max-width:1050px){main{grid-template-columns:1fr}.scene{aspect-ratio:16/9}.metrics{grid-template-columns:repeat(5,1fr)}.metric{padding:9px}.metric .value{font-size:16px}.metric .value.small{font-size:12px}.scene-panel{max-width:none}.controls{margin-bottom:2px}canvas{height:610px}}
    @media(max-width:620px){header{padding:20px 15px 15px;align-items:flex-start}h1{font-size:21px}.status-pill{font-size:10px;padding:7px 9px}.metrics{padding:0 15px 14px;grid-template-columns:repeat(3,1fr)}main{padding:0 15px;gap:14px}.metric:nth-child(4),.metric:nth-child(5){display:none}.metric .label{font-size:10px}.metric .value.small{font-size:11px}.actions{grid-template-columns:1fr 1fr}.actions #stop{grid-column:1/-1;min-height:35px}.legend{gap:12px;font-size:10px}.formula{font-size:10px}.panel-head{padding:12px 14px}.graph-head{align-items:flex-start}.graph-head h2{font-size:13px}.segmented button{padding:5px 9px}.force-now{display:block}.force-now strong{display:block;margin-top:3px}.chart-hint{font-size:9px}footer{padding:15px;display:block}footer p+p{margin-top:5px}}
  </style>
</head>
<body>
  <noscript><div class="nojs">Enable JavaScript to show the live simulation and torque plots.</div></noscript>
  <header>
    <div><div class="eyebrow">NEXT · Hexfellow</div><h1>MuJoCo push test</h1><p class="subtle">Watch a known push become joint torque.</p></div>
    <div id="connection" class="status-pill" role="status"><span class="dot"></span><span id="connectionText">Connecting</span></div>
  </header>
  <section class="metrics" aria-label="Simulation status">
    <div class="metric"><div class="label">Simulation time</div><div class="value"><span id="simTime">—</span> <span class="unit">s</span></div></div>
    <div class="metric"><div class="label">Model history</div><div id="modelState" class="value small">Waiting</div></div>
    <div class="metric"><div class="label">Phase</div><div id="phase" class="value small">Starting</div></div>
    <div class="metric"><div class="label">Simulation speed</div><div class="value"><span id="rtf">—</span><span class="unit"> × real time</span></div></div>
    <div class="metric"><div class="label">Inference</div><div class="value"><span id="inference">—</span> <span class="unit">ms</span></div></div>
  </section>
  <main>
    <div>
      <section class="panel scene-panel" aria-label="Live MuJoCo rendering">
        <div class="panel-head"><h2>Robot view</h2><span class="tag">MuJoCo physics</span></div>
        <div class="scene"><img id="sceneImage" alt="Live MuJoCo rendering of the Hexfellow robot and applied push arrow"><div id="sceneEmpty" class="scene-empty">Waiting for the first rendered frame…</div><div class="scene-note">Arrow = force applied to the robot</div></div>
        <p class="scene-caption">The plots use the opposite, reaction-torque sign to match the NEXT residual.</p>
      </section>
      <section class="panel controls" aria-labelledby="controlsHeading">
        <div class="controls-top"><h2 id="controlsHeading">Apply a push</h2><span class="tag">World coordinates</span></div>
        <div class="fields">
          <label class="field" for="pushArm">Arm to push<select id="pushArm"><option value="left">Left arm</option><option value="right">Right arm</option></select></label>
          <label class="field" for="pushAxis">Force direction<select id="pushAxis"><option value="x">X axis</option><option value="y">Y axis</option><option value="z">Z axis · vertical</option></select></label>
        </div>
        <div class="force-label"><label for="forceSlider">Requested force</label><output id="forceValue" for="forceSlider">+5.0 N</output></div>
        <input id="forceSlider" type="range" min="-15" max="15" step="0.5" value="5" aria-label="Requested push force in newtons">
        <div class="range-labels"><span>−15 N</span><span>0</span><span>+15 N</span></div>
        <div class="actions"><button id="push" type="button" disabled>Hold to push</button><button id="auto" type="button" disabled>Run push sequence</button><button id="stop" type="button">Stop force</button></div>
        <p class="key-hint">Hold <kbd>Space</kbd> to push · <kbd>Esc</kbd> stops manual or automatic force.</p>
        <div class="force-now"><span>Applied force <strong id="forceMagnitude">0.00 N</strong></span><span>World [X, Y, Z] <strong id="forceVector">[0.00, 0.00, 0.00] N</strong></span></div>
        <p id="message" class="message" role="status">Waiting for simulation status.</p>
      </section>
    </div>
    <section class="panel" aria-labelledby="torqueHeading">
      <div class="panel-head graph-head"><div><h2 id="torqueHeading">External joint torque</h2><span class="subtle">Live · last 12 simulation seconds</span></div><div class="segmented" role="group" aria-label="Arm shown in torque plots"><button class="active" id="plotLeft" aria-pressed="true">Left arm</button><button id="plotRight" aria-pressed="false">Right arm</button></div></div>
      <div class="legend"><span><i class="line"></i>MuJoCo reaction torque</span><span><i class="line orange"></i>NEXT estimate</span></div>
      <p class="formula">NEXT estimate = measured motor torque − predicted free-motion torque</p>
      <div id="physicsWarning" class="warning-strip" role="status"></div>
      <div class="chart-wrap"><canvas id="torqueCanvas" role="img" aria-label="Seven live joint torque plots in newton metres comparing MuJoCo reaction torque with the NEXT estimate"></canvas><div id="tooltip" class="tooltip"></div></div>
      <div class="chart-hint"><span>Each joint has its own Nm scale · hover for values</span><span>Time is simulation time</span></div>
    </section>
  </main>
  <footer><p><strong>Estimator test.</strong> The existing position controller remains active; this is not a compliant controller.</p><p>Ground-truth force is used for evaluation only.</p></footer>
  <script>
  'use strict';
  const $=id=>document.getElementById(id);
  const ui={push:$('push'),auto:$('auto'),stop:$('stop'),arm:$('pushArm'),axis:$('pushAxis'),slider:$('forceSlider'),canvas:$('torqueCanvas'),tooltip:$('tooltip')};
  const ctx=ui.canvas.getContext('2d');
  const clientId=globalThis.crypto?.randomUUID?.()||('page-'+Date.now()+'-'+Math.random().toString(16).slice(2));
  let state=null, connected=false, lastGood=0, graphArm='left', held=null, sequence=0, hover=null;
  let scales=Array(7).fill(.1), frameSerial=0, frameBusy=false, stopped=false;
  const finite=x=>typeof x==='number'&&Number.isFinite(x);
  const num=(x,n=2)=>finite(x)?x.toFixed(n):'—';
  const signed=(x,n=2)=>finite(x)?(x>=0?'+':'')+x.toFixed(n):'—';
  function setMessage(message,error=false){$('message').textContent=message;$('message').classList.toggle('error',error);}
  function setConnection(ok){connected=ok;const pill=$('connection');pill.classList.toggle('live',ok);pill.classList.toggle('bad',!ok&&lastGood>0);$('connectionText').textContent=ok?'Live':lastGood?'Disconnected':'Connecting';ui.push.disabled=!ok||!state?.ready;ui.auto.disabled=!ok||!state?.ready;}
  async function command(payload){
    const body={...payload,client_id:clientId,client_seq:++sequence};
    try{
      const response=await fetch('/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),cache:'no-store'});
      if(!response.ok){const detail=await response.text();throw new Error(detail||`HTTP ${response.status}`);}
      const result=await response.json().catch(()=>({}));
      if(result.error)throw new Error(result.error);
      return true;
    }catch(error){setMessage(`Command failed: ${error.message}`,true);return false;}
  }
  function updateForceLabel(){$('forceValue').textContent=signed(Number(ui.slider.value),1)+' N';}
  function startPush(){
    if(held||!connected||!state?.ready)return;
    held={action:'push',arm:ui.arm.value,axis:ui.axis.value,newtons:Number(ui.slider.value)};
    ui.push.classList.add('held');ui.push.textContent='Pushing · release to stop';
    [ui.arm,ui.axis,ui.slider,ui.auto].forEach(x=>x.disabled=true);
    command(held);
  }
  function releasePush(send=true){
    const wasHeld=!!held;held=null;ui.push.classList.remove('held');ui.push.textContent='Hold to push';
    [ui.arm,ui.axis,ui.slider].forEach(x=>x.disabled=false);ui.auto.disabled=!connected||!state?.ready;
    if(send&&wasHeld)command({action:'stop'});
  }
  function stopForce(){releasePush(false);command({action:'stop'});}
  ui.slider.addEventListener('input',updateForceLabel);
  ui.push.addEventListener('pointerdown',event=>{if(event.button!==0)return;event.preventDefault();ui.push.setPointerCapture(event.pointerId);startPush();});
  ui.push.addEventListener('pointerup',()=>releasePush());
  ui.push.addEventListener('pointercancel',()=>releasePush());
  ui.push.addEventListener('lostpointercapture',()=>releasePush());
  window.addEventListener('pointerup',()=>releasePush());
  ui.stop.addEventListener('click',stopForce);
  ui.auto.addEventListener('click',()=>{releasePush(false);command({action:'auto'});});
  window.addEventListener('keydown',event=>{
    if(event.code==='Escape'){event.preventDefault();stopForce();return;}
    const tag=document.activeElement?.tagName;
    if(event.code==='Space'&&!event.repeat&&!['INPUT','SELECT','TEXTAREA','BUTTON'].includes(tag)&&!document.activeElement?.isContentEditable){event.preventDefault();startPush();}
    else if(event.code==='Space'&&document.activeElement===ui.push&&!event.repeat){event.preventDefault();startPush();}
  });
  window.addEventListener('keyup',event=>{if(event.code==='Space'){event.preventDefault();releasePush();}});
  window.addEventListener('blur',()=>releasePush());
  document.addEventListener('visibilitychange',()=>{if(document.hidden)releasePush();});
  window.addEventListener('pagehide',()=>{releasePush(false);const payload=JSON.stringify({action:'stop',client_id:clientId,client_seq:++sequence});navigator.sendBeacon('/command',new Blob([payload],{type:'application/json'}));stopped=true;});
  setInterval(()=>{if(held)command(held);},100);
  function chooseArm(arm){graphArm=arm;scales=Array(7).fill(.1);hover=null;ui.tooltip.style.display='none';$('plotLeft').classList.toggle('active',arm==='left');$('plotRight').classList.toggle('active',arm==='right');$('plotLeft').setAttribute('aria-pressed',String(arm==='left'));$('plotRight').setAttribute('aria-pressed',String(arm==='right'));draw();}
  $('plotLeft').addEventListener('click',()=>chooseArm('left'));$('plotRight').addEventListener('click',()=>chooseArm('right'));
  function updateState(next){
    state=next;lastGood=performance.now();setConnection(true);
    $('simTime').textContent=num(state.time_s,2);
    $('phase').textContent=String(state.phase||state.status||'Running').replaceAll('_',' ');
    $('modelState').textContent=state.ready?'Ready':`${state.history_fill||0} / ${state.history_required||50} samples`;
    $('modelState').style.color=state.ready?'var(--green)':'var(--muted)';
    $('rtf').textContent=num(state.rtf,2);$('inference').textContent=num(state.inference_ms,1);
    const force=Array.isArray(state.force_world)?state.force_world:[0,0,0];
    $('forceMagnitude').textContent=num(Math.hypot(...force),2)+' N';$('forceVector').textContent='['+force.map(x=>num(x,2)).join(', ')+'] N';
    const warnings=[];
    if(state.contacts)warnings.push('Other modeled contact detected: the applied-push reference may not include every external torque.');
    if(state.saturated)warnings.push('Actuator saturation detected.');
    $('physicsWarning').textContent=warnings.join(' ');$('physicsWarning').classList.toggle('visible',warnings.length>0);
    if(state.error)setMessage(state.error,true);
    else setMessage(state.ready?String(state.status||'Hold to apply force, or run the repeatable sequence.'):`Filling the model history (${state.history_fill||0}/${state.history_required||50}).`);
    if(held){ui.auto.disabled=true;ui.push.disabled=false;}
    draw();
  }
  async function pollState(){
    if(stopped)return;
    try{const response=await fetch('/state',{cache:'no-store',signal:AbortSignal.timeout(2500)});if(!response.ok)throw new Error(`HTTP ${response.status}`);updateState(await response.json());}
    catch(error){setConnection(false);releasePush(false);setMessage('Connection interrupted. Manual force expires automatically; reconnecting…',true);}
    setTimeout(pollState,100);
  }
  const scene=$('sceneImage');
  function getFrame(){if(stopped||frameBusy)return;frameBusy=true;scene.src='/frame.png?n='+(++frameSerial);}
  scene.addEventListener('load',()=>{frameBusy=false;$('sceneEmpty').style.display='none';if(!stopped)setTimeout(getFrame,70);});
  scene.addEventListener('error',()=>{frameBusy=false;$('sceneEmpty').textContent='Waiting for the renderer…';$('sceneEmpty').style.display='flex';if(!stopped)setTimeout(getFrame,700);});
  function niceMax(value){const exp=10**Math.floor(Math.log10(Math.max(.02,value)));const u=value/exp;return(u<=1?1:u<=2?2:u<=5?5:10)*exp;}
  function plotData(){const rows=Array.isArray(state?.trace)?state.trace:[];const end=finite(state?.time_s)?state.time_s:(rows.length?rows[rows.length-1].t:12);const start=Math.max(0,end-12);return{rows:rows.filter(r=>finite(r.t)&&r.t>=start-.05&&r.t<=end+.01),start,end:Math.max(start+1,end)};}
  function chartSize(){const rect=ui.canvas.getBoundingClientRect();const dpr=Math.min(window.devicePixelRatio||1,2);const width=Math.round(rect.width*dpr),height=Math.round(rect.height*dpr);if(ui.canvas.width!==width||ui.canvas.height!==height){ui.canvas.width=width;ui.canvas.height=height;}ctx.setTransform(dpr,0,0,dpr,0,0);return{w:rect.width,h:rect.height};}
  function draw(){
    const{w,h}=chartSize();ctx.clearRect(0,0,w,h);const left=56,right=w<500?76:94,top=7,bottom=22;const plotWidth=w-left-right,rowHeight=(h-top-bottom)/7;
    const{rows,start,end}=plotData();const span=end-start,offset=graphArm==='left'?0:7;const x=t=>left+(t-start)/span*plotWidth;
    ctx.font='10px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif';ctx.textBaseline='middle';
    for(let joint=0;joint<7;joint++){
      const index=joint+offset,center=top+(joint+.5)*rowHeight,half=rowHeight*.34;
      let maxAbs=.02;for(const row of rows){const a=row.truth?.[index],b=row.estimate?.[index];if(finite(a))maxAbs=Math.max(maxAbs,Math.abs(a));if(finite(b))maxAbs=Math.max(maxAbs,Math.abs(b));}
      const target=niceMax(maxAbs*1.12);scales[joint]=Math.max(target,scales[joint]*.98);const bound=scales[joint],y=v=>center-v/bound*half;
      if(joint%2===0){ctx.fillStyle='#14202a66';ctx.fillRect(0,top+joint*rowHeight,w,rowHeight);}
      ctx.lineWidth=1;ctx.strokeStyle='#2b3a4855';
      for(let tick=0;tick<=4;tick++){const xx=left+tick*plotWidth/4;ctx.beginPath();ctx.moveTo(xx,center-half);ctx.lineTo(xx,center+half);ctx.stroke();}
      ctx.strokeStyle='#43556399';ctx.setLineDash([3,4]);ctx.beginPath();ctx.moveTo(left,center);ctx.lineTo(w-right,center);ctx.stroke();ctx.setLineDash([]);
      ctx.textAlign='left';ctx.fillStyle='#c6d4de';ctx.font='600 11px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif';ctx.fillText((graphArm==='left'?'L':'R')+(joint+1),7,center-6);ctx.font='9px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif';ctx.fillStyle='#8297a8';ctx.fillText('Nm',7,center+8);
      ctx.textAlign='right';ctx.fillText(num(bound,bound>=1?1:2),left-7,center-half+1);ctx.fillText('0',left-7,center);ctx.fillText('−'+num(bound,bound>=1?1:2),left-7,center+half-1);
      function line(key,color){ctx.beginPath();ctx.lineWidth=1.8;ctx.strokeStyle=color;let pen=false,lastT=null;for(const row of rows){const value=row[key]?.[index];if(!finite(value)){pen=false;continue;}const xx=x(row.t),yy=y(value);if(!pen||(lastT!==null&&row.t-lastT>.1)){ctx.moveTo(xx,yy);pen=true;}else ctx.lineTo(xx,yy);lastT=row.t;}ctx.stroke();}
      line('truth','#5cd4d0');line('estimate','#ffad68');
      const last=rows[rows.length-1];ctx.textAlign='left';ctx.font='10px ui-monospace,SFMono-Regular,monospace';ctx.fillStyle='#5cd4d0';ctx.fillText(signed(last?.truth?.[index],3),w-right+12,center-7);ctx.fillStyle='#ffad68';ctx.fillText(signed(last?.estimate?.[index],3),w-right+12,center+8);
    }
    ctx.font='10px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif';ctx.fillStyle='#91a4b4';ctx.textAlign='center';for(let i=0;i<=4;i++)ctx.fillText((start+i*span/4).toFixed(1)+' s',left+i*plotWidth/4,h-9);
    if(!rows.length){ctx.textAlign='center';ctx.fillStyle='#91a4b4';ctx.fillText('Waiting for torque samples…',w/2,h/2);}
    if(hover&&rows.length&&hover.x>=left&&hover.x<=w-right){const time=start+(hover.x-left)/plotWidth*span;let nearest=rows[0];for(const row of rows)if(Math.abs(row.t-time)<Math.abs(nearest.t-time))nearest=row;const j=Math.max(0,Math.min(6,Math.floor((hover.y-top)/rowHeight)));ctx.strokeStyle='#d2e1ed66';ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(x(nearest.t),top);ctx.lineTo(x(nearest.t),h-bottom);ctx.stroke();ctx.setLineDash([]);ui.tooltip.innerHTML=`<div>${graphArm==='left'?'L':'R'}${j+1} · ${num(nearest.t,2)} s</div><div class="cyan">MuJoCo: ${signed(nearest.truth?.[offset+j],4)} Nm</div><div class="orange">NEXT: ${signed(nearest.estimate?.[offset+j],4)} Nm</div>`;ui.tooltip.style.display='block';ui.tooltip.style.left=Math.min(w-185,Math.max(4,hover.x+13))+'px';ui.tooltip.style.top=Math.max(3,Math.min(h-75,hover.y-65))+'px';}else ui.tooltip.style.display='none';
  }
  ui.canvas.addEventListener('pointermove',event=>{const r=ui.canvas.getBoundingClientRect();hover={x:event.clientX-r.left,y:event.clientY-r.top};draw();});ui.canvas.addEventListener('pointerleave',()=>{hover=null;ui.tooltip.style.display='none';draw();});
  new ResizeObserver(()=>draw()).observe(ui.canvas);
  updateForceLabel();draw();pollState();getFrame();
  </script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="runs/next_push_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--duration", type=float, default=0., help="Simulation seconds; 0 runs until Ctrl-C")
    parser.add_argument("--auto", action="store_true", help="Start a 44-second repeatable six-push sequence")
    parser.add_argument("--force", type=float, default=5., help="Automatic sequence magnitude, N (0 < F <= 15)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fps", type=float, default=10., help="Render rate; inference remains at 100 Hz")
    parser.add_argument("--profile", help="Optional existing motion-profile YAML; use same gains as data collection")
    parser.add_argument("--posture", choices=("nominal", "heldout"), default="nominal")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--headless", action="store_true", help="No renderer/server; saves physics and inference evidence")
    parser.add_argument("--fast", action="store_true", help="Run headless without wall-clock throttling")
    args = parser.parse_args()
    if (not math.isfinite(args.duration) or args.duration < 0 or not math.isfinite(args.force)
            or not 0 < args.force <= 15 or not math.isfinite(args.fps) or not 1 <= args.fps <= 30
            or not 0 <= args.port <= 65535):
        parser.error("Invalid duration, force, fps or port")
    if args.fast and not args.headless:
        parser.error("--fast requires --headless")
    if args.headless and args.duration <= 0:
        parser.error("--headless requires a positive --duration")
    if not Path(args.checkpoint).expanduser().is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    # Preserve repository native-library import order (qpsolvers before Pinocchio).
    from hexfellow_deploy.benchmark.run import (initial_state, poses, scene_for_run,
        experiment_profile, load_motion_profile, controller_config_for_profile,
        ContactAudit, JOINTS, SIDES, PROJECT_ROOT)
    import numpy as np
    import yaml
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.simulation import SimulationPlant

    estimator = RollingEstimator(args.checkpoint, list(JOINTS[1:]))
    output = Path(args.output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output is not empty; choose a new --output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    profile_path = Path(args.profile).expanduser().resolve() if args.profile else experiment_profile(output, version="v1", hz=100, fast=False, tuning={}, dynamics=False)
    profile = load_motion_profile(profile_path)
    config = controller_config_for_profile(profile, lift_position_margin=0.)
    if not np.isclose(config.control_dt, .01, atol=1e-12, rtol=0):
        raise ValueError("Push demo requires a 100 Hz motion profile")
    adapter_config = output/"controller.yaml"
    adapter_config.write_text(yaml.safe_dump(dict(motion_profile=str(profile_path),
        measured_pose_tracking=False, arm_velocity_limit_rad_s="profile", lift_velocity_limit_m_s=.025)))
    kinematics = Kinematics(PROJECT_ROOT/"robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf",
        load_assembly(PROJECT_ROOT/"configs/robot/maver_gp80.yaml"))
    adapter = UMIPinkIK(kinematics, adapter_config)
    core = adapter.core
    if list(core.model.names)[1:] != list(JOINTS):
        raise ValueError("Unexpected controller joint order")
    q = initial_state(args.posture)
    start = poses(core.model, core.model.createData(), q)
    policy_start = {s: start[s]*adapter.policy_T_umi[s].inverse() for s in SIDES}
    adapter.track({s: (p.translation, p.rotation) for s, p in policy_start.items()})
    adapter.initialize_reference(dict(timestamp_s=0., joint_positions=dict(zip(JOINTS, map(float, q))),
        joint_velocities=dict(zip(JOINTS, [0.]*len(JOINTS))), gripper_state=dict(left="closed", right="closed")))
    shared = Shared()
    force_program = ForceProgram(shared, np, args.auto, args.force)

    class PushPlant(SimulationPlant):
        def _cycle(self):
            arm, force = force_program.sample(float(self.data.time), float(self.model.opt.timestep))
            site = self.model.site(arm+"_tcp")
            point = self.data.site_xpos[site.id].copy()
            self.push_time = float(self.data.time)
            self.push_point, self.push_arm, self.push_force = point, arm, force
            self.data.qfrc_applied[:] = 0.
            self.mj.mj_applyFT(self.model, self.data, force, np.zeros(3), point,
                int(self.model.site_bodyid[site.id]), self.data.qfrc_applied)
            # Independent consistency check; evaluator only, never a model input.
            jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
            self.mj.mj_jacSite(self.model, self.data, jp, jr, site.id)
            self.projection_error = float(np.max(np.abs(self.data.qfrc_applied-jp.T@force)))
            super()._cycle()

    plant = rendering = server = audit = None
    rows, trace = [], deque(maxlen=601)
    failure = None
    try:
        print(f"Loading checkpoint: {estimator.checkpoint_path}", flush=True)
        print("Building MuJoCo scene…", flush=True)
        plant = PushPlant(scene_for_run(output, q, .01), output/"plant", profile=profile,
            effort_limits=profile.mit_servo.torque_limit_nm, realtime=False)
        audit = ContactAudit(plant.physics_audit, plant.model)
        plant.physics_audit = audit
        base_q = [int(plant.model.joint(n).qposadr[0]) for n in plant.base_joints]
        base_v = [int(plant.model.joint(n).dofadr[0]) for n in plant.base_joints]
        initial_base = plant.data.qpos[base_q].copy()
        if not args.headless:
            context = mp.get_context("spawn")
            snapshots, frames, render_stopped = context.Queue(1), context.Queue(1), context.Event()
            rendering = context.Process(target=render_worker,
                args=(str(output/"plant/plant.mjb"), snapshots, frames, render_stopped, args.fps), daemon=True)
            rendering.start()
            server = start_server(shared, args.port)
            url = f"http://127.0.0.1:{server.server_port}"
            print(f"\nDashboard: {url}\nHold to push, or click Run push sequence. Ctrl-C saves and exits.\n", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
        plant.acquire()
        beginning = time.monotonic()
        next_render, next_publish, next_report = 0., 0., 5.
        frame_time_s = None
        sequence = 0
        rtf, inference_ms = 1., 0.
        while args.duration == 0 or float(plant.data.time) < args.duration-1e-9:
            measured = plant.read()
            now = float(measured["timestamp_s"])
            q = np.array([measured["joint_positions"][n] for n in JOINTS])
            velocity = np.array([measured["joint_velocities"][n] for n in JOINTS])
            result = core.step(q, start, measured_velocity=velocity, state_timestamp=now,
                control_timestamp=now, feedback_received={s: now for s in ("left", "right", "theta", "base")},
                feedback_policy="strict")
            if not result.executable or result.diagnostics.fault:
                raise RuntimeError(result.diagnostics.fault or result.diagnostics.status)
            before_contact, before_saturation = audit.steps, audit.saturated_steps
            count = len(plant.next_recorder.samples)
            plant.submit(sequence, dict(joint_positions=dict(zip(JOINTS, map(float, result.positions))),
                base_velocity_body=[0., 0., 0.], gripper_open=dict(left=None, right=None)), result.mit)
            plant.advance(.01)
            if plant.acknowledgement(sequence) is None:
                raise RuntimeError("MIT command was not applied")
            if len(plant.next_recorder.samples) != count+1:
                raise RuntimeError("Expected exactly one synchronized 100 Hz recorder row")
            row = dict(plant.next_recorder.samples[-1])
            inference = estimator.append(**row)
            inference_ms = inference["inference_ms"]
            prediction = inference["prediction"]
            residual = inference["residual"]
            truth = -plant.data.qfrc_applied[plant.next_dof_indices].copy()
            contacts, saturated = audit.steps > before_contact, audit.saturated_steps > before_saturation
            row.update(tau_predicted_free=np.full(14, np.nan) if prediction is None else prediction,
                tau_estimated_reaction=np.full(14, np.nan) if residual is None else residual,
                tau_truth_reaction=truth, tau_push_on_robot=-truth,
                force_world=plant.push_force.copy(), push_arm=plant.push_arm,
                force_application_point_world=plant.push_point.copy(), force_application_time_s=plant.push_time,
                other_contacts=contacts, saturated=saturated,
                base_displacement=plant.data.qpos[base_q].copy()-initial_base,
                base_velocity=plant.data.qvel[base_v].copy(), projection_error=plant.projection_error,
                inference_ms=inference_ms)
            rows.append(row)
            current = float(row["time_s"])
            if sequence % 2 == 0:
                trace.append(dict(t=current, truth=truth.tolist(), estimate=None if residual is None else residual.tolist(), force=plant.push_force.tolist()))
            elapsed = time.monotonic()-beginning
            rtf = current/max(elapsed, 1e-9)
            if elapsed >= next_publish:
                with shared.lock:
                    shared.state = dict(time_s=current, phase=force_program.phase, force_world=plant.push_force.tolist(),
                        push_arm=plant.push_arm, ready=prediction is not None and current >= 2.,
                        history_fill=estimator.history_fill, history_required=estimator.history_required,
                        rtf=rtf, inference_ms=inference_ms, contacts=contacts, saturated=saturated,
                        trace=list(trace), frame_time_s=frame_time_s,
                        status="Live estimator test · Ctrl-C saves recording")
                next_publish = elapsed+.08
            if rendering is not None:
                try:
                    frame_time_s, png, render_error = frames.get_nowait()
                    if render_error:
                        raise RuntimeError("MuJoCo rendering failed: "+render_error)
                    with shared.lock:
                        shared.frame = png
                except Empty:
                    pass
                if not rendering.is_alive():
                    raise RuntimeError("MuJoCo renderer exited unexpectedly")
                if elapsed >= next_render:
                    try:
                        snapshots.put_nowait((plant.data.qpos.copy(), plant.data.qvel.copy(),
                            plant.push_force.copy(), plant.push_arm, current))
                    except Full:
                        pass
                    next_render = elapsed+1./args.fps
            if current >= next_report:
                print(f"t={current:6.2f}s | {force_program.phase} | force={np.linalg.norm(plant.push_force):.2f}N | {rtf:.2f}x real time | inference={inference_ms:.2f}ms", flush=True)
                next_report += 5.
            sequence += 1
            if not args.fast:
                remaining = beginning+current-time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, .01))
    except KeyboardInterrupt:
        print("\nSaving push test…", flush=True)
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        print(f"Push test stopped: {failure}", file=sys.stderr, flush=True)
    finally:
        with shared.lock:
            shared.state.update(ready=False, status="Stopped", error=failure)
        if plant is not None:
            plant.data.qfrc_applied[:] = 0.
            plant.close()
        if rendering is not None:
            render_stopped.set()
            # Drain large PNG pipe messages while joining to avoid feeder deadlock.
            until = time.monotonic()+3.
            while rendering.is_alive() and time.monotonic() < until:
                try:
                    frames.get(timeout=.05)
                except Empty:
                    pass
                rendering.join(.05)
            if rendering.is_alive():
                rendering.terminate()
                rendering.join(1.)
            snapshots.cancel_join_thread()
            frames.cancel_join_thread()
            snapshots.close()
            frames.close()
        if server is not None:
            server.shutdown()
            server.server_close()
        summary = save_results(output, rows, estimator, audit, failure, args)
        print(f"Saved: {output}", flush=True)
        if rows:
            metrics = summary["metrics_without_contact_or_saturation"]
            for key in ("no_force", "pushed_arm", "other_arm"):
                score = metrics[key]["rmse_nm"]
                print(f"{key}: {'unscored' if score is None else f'{score:.4f} Nm RMSE'}", flush=True)
    return 1 if failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
