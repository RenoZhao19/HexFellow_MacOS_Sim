"""Local dashboard and isolated MuJoCo renderer for next_compliance_demo.

The HTTP threads exchange plain data only. They never step physics, write motor
commands, or feed simulation truth to an estimator/controller.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from queue import Empty, Full
import signal
import threading
import time
from urllib.parse import urlparse


class Shared:
    """One pending command with monotonically ordered per-client sequences.

    The simulation owner must expire a manual push after 300 ms without renewal.
    The dashboard renews at 100 ms and stops on pointer release or window blur.
    """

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
        if action not in ("push", "stop", "run", "hold"):
            raise ValueError("Unknown action")
        normalized = {"action": action}
        if action == "push":
            arm, axis = value.get("arm"), value.get("axis")
            location, force = value.get("location", "tcp"), value.get("newtons")
            if (arm not in ("left", "right") or axis not in ("x", "y", "z", "sweep", "oppose")
                    or location not in ("tcp", "elbow") or isinstance(force, bool)
                    or not isinstance(force, (int, float)) or not math.isfinite(force)
                    or abs(force) > 15.):
                raise ValueError("Choose an arm, x/y/z/sweep/oppose, tcp/elbow, and a finite force within +/-15 N")
            normalized.update(arm=arm, axis=axis, location=location, newtons=float(force))
        client, sequence = value.get("client_id", "local"), value.get("client_seq")
        if not isinstance(client, str) or not client or len(client) > 100:
            raise ValueError("Invalid client id")
        if sequence is not None and (isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0):
            raise ValueError("Invalid command sequence")
        with self.lock:
            if sequence is not None:
                if sequence <= self.sequences.get(client, -1):
                    return {"ok": True, "ignored": "stale command"}
                if len(self.sequences) >= 100 and client not in self.sequences:
                    raise ValueError("Too many command clients; restart this demo")
                self.sequences[client] = sequence
            if action not in ("stop", "hold") and not self.state.get("ready"):
                raise ValueError("Wait for estimator history and baseline calibration")
            self.serial += 1
            self.command = (self.serial, time.monotonic(), normalized)
        return {"ok": True}


def start_server(shared, port):
    """Serve the demonstration locally; the caller owns shutdown."""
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


def render_worker(model_path, snapshots, frames, stopped, fps):
    """Render an independent model copy; this process cannot change the plant.

    Snapshots: (qpos, qvel, force_world, arm, time_s, contact_point_world,
                {goals_world, compliant_world, path_world,
                 elbow_initial_world, elbow_world}).
    Goal/path positions are visual overlays only, never physical geometry.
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
        renderer = mujoco.Renderer(model, height=480, width=720)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0., 0., .95]
        camera.distance, camera.azimuth, camera.elevation = 2.6, 135., -18.

        def sphere(point, radius, color):
            if renderer.scene.ngeom >= renderer.scene.maxgeom:
                return
            geom = renderer.scene.geoms[renderer.scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([radius, radius, radius]), np.asarray(point), np.eye(3).ravel(),
                np.asarray(color, dtype=np.float32))
            renderer.scene.ngeom += 1

        def connector(a, b, width, color, arrow=False):
            if renderer.scene.ngeom >= renderer.scene.maxgeom or np.linalg.norm(np.asarray(b)-a) < 1e-9:
                return
            kind = mujoco.mjtGeom.mjGEOM_ARROW if arrow else mujoco.mjtGeom.mjGEOM_LINE
            geom = renderer.scene.geoms[renderer.scene.ngeom]
            mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3),
                np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
            mujoco.mjv_connector(geom, kind, width, np.asarray(a), np.asarray(b))
            renderer.scene.ngeom += 1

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
            qpos, qvel, force, arm, timestamp, point, *more = snapshot
            overlays = more[0] if more and isinstance(more[0], dict) else {}
            data.qpos[:], data.qvel[:], data.time = qpos, qvel, timestamp
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            path = np.asarray(overlays.get("path_world", []), dtype=float)
            if path.ndim == 2 and path.shape[1] == 3 and np.isfinite(path).all():
                path = path[::max(1, len(path)//120)]
                for a, b in zip(path[:-1], path[1:]):
                    connector(a, b, 2., [.74, .77, .9, .45])
            goals = np.asarray(overlays.get("goals_world", []), dtype=float)
            compliant = np.asarray(overlays.get("compliant_world", []), dtype=float)
            if goals.shape == (2, 3) and np.isfinite(goals).all():
                for i, goal in enumerate(goals):
                    sphere(goal, .015, [.91, .89, 1., .55])
                    actual = data.site(("left" if i == 0 else "right")+"_tcp").xpos.copy()
                    connector(actual, goal, 2., [.83, .84, .97, .6])
            if compliant.shape == (2, 3) and np.isfinite(compliant).all():
                for target in compliant:
                    sphere(target, .008, [.26, .87, .77, .95])
            elbows_before = np.asarray(overlays.get("elbow_initial_world", []), dtype=float)
            elbows_now = np.asarray(overlays.get("elbow_world", []), dtype=float)
            if (elbows_before.shape == (2, 3) and elbows_now.shape == (2, 3)
                    and np.isfinite(elbows_before).all() and np.isfinite(elbows_now).all()):
                for origin, current in zip(elbows_before, elbows_now):
                    sphere(origin, .012, [.57, .7, 1., .35])
                    connector(origin, current, 3., [.57, .7, 1., .9])
                    sphere(current, .008, [.57, .7, 1., .95])
            force = np.asarray(force, dtype=float)
            if force.shape == (3,) and np.isfinite(force).all() and np.linalg.norm(force) > .01:
                point = np.asarray(point, dtype=float)
                connector(point, point+.035*force, .012, [1., .51, .27, 1.], arrow=True)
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


DASHBOARD_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hexfellow · Estimated-force compliance</title>
<style>
:root{--bg:#0b1118;--panel:#111c27;--edge:#253543;--text:#e8f0f5;--muted:#91a5b6;--cyan:#55d8c5;--orange:#ffad76;--blue:#92b3ff;--red:#ff9d9d}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}button,input,select{font:inherit}button{cursor:pointer}button:disabled{cursor:not-allowed;opacity:.4}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--cyan);outline-offset:3px}header,main,footer,.stats,.diagnostic{max-width:1580px;margin:auto}header{display:flex;justify-content:space-between;align-items:center;gap:18px;padding:22px 26px 16px}.brand{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.16em;color:var(--cyan)}h1{font-weight:600;font-size:25px;letter-spacing:-.7px;margin:3px 0 0}.subtitle{font-size:12px;color:var(--muted);margin:4px 0 0}.connection{border:1px solid var(--edge);padding:8px 12px;border-radius:20px;font-size:12px;white-space:nowrap}.connection i{display:inline-block;width:7px;height:7px;border-radius:100%;background:#cfb47c;margin-right:7px}.connection.live i{background:var(--cyan);box-shadow:0 0 10px #55d8c54d}.connection.bad i{background:var(--red)}.stats{padding:0 26px 16px;display:grid;grid-template-columns:1.4fr 1fr 1fr 1fr;gap:10px}.stat{border:1px solid var(--edge);border-radius:8px;background:#101a24;padding:10px 13px}.label{font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}.stat strong{display:block;font-size:19px;font-weight:550;font-variant-numeric:tabular-nums;margin-top:2px}.stat strong.small{font-size:14px;line-height:1.9}.stat em{font-size:11px;font-style:normal;color:var(--muted)}main{display:grid;grid-template-columns:minmax(0,.95fr) minmax(0,1.05fr);gap:15px;padding:0 26px}.panel{background:var(--panel);border:1px solid var(--edge);border-radius:10px;overflow:hidden}.panel-head{padding:13px 16px;display:flex;justify-content:space-between;gap:14px;align-items:center;border-bottom:1px solid var(--edge)}h2{font-size:14px;font-weight:600;margin:0}.tag{font-size:10px;color:var(--muted);white-space:nowrap}.scene{position:relative;background:#0c151d;aspect-ratio:3/2}.scene img{display:block;width:100%;height:100%;object-fit:contain}.empty{position:absolute;inset:0;display:grid;place-items:center;font-size:12px;color:var(--muted)}.scene-labels{padding:9px 14px;display:flex;gap:14px;flex-wrap:wrap;background:#0d1720;border-top:1px solid var(--edge);font-size:10px;color:var(--muted)}.key{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:5px}.goal{background:#dcdcf5}.target{background:var(--cyan)}.pushkey{background:var(--orange)}.controls{padding:14px 15px}.intro{font-size:12px;color:var(--muted);min-height:34px;margin:0 0 12px}.fields{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}.field{font-size:10px;color:var(--muted)}select{margin-top:4px;width:100%;display:block;background:#172633;color:var(--text);border:1px solid #354959;border-radius:5px;padding:6px 7px;font-size:12px}.force-row{display:flex;align-items:center;gap:12px;margin:13px 0 10px}.force-row label{font-size:11px;color:var(--muted);white-space:nowrap}.force-row input{min-width:0;width:100%;accent-color:var(--cyan)}.force-row output{font-size:15px;min-width:50px;text-align:right;font-variant-numeric:tabular-nums}.actions{display:grid;grid-template-columns:1.1fr 1fr 1fr;gap:8px}.actions button{padding:9px 6px;border-radius:6px;border:1px solid #40515f;background:#1d2c39;color:var(--text);font-size:12px;font-weight:600;min-height:38px}#run{background:var(--cyan);border-color:var(--cyan);color:#09231e}#push.held{background:var(--orange);color:#302010;border-color:var(--orange)}.secondary{margin-top:9px;display:flex;align-items:center;justify-content:space-between;gap:12px}#hold{border:1px solid #75434b;border-radius:5px;padding:6px 11px;background:#2d1c25;color:var(--red);font-size:11px}.hint{font-size:10px;color:var(--muted);margin:0}.message{font-size:11px;color:var(--muted);margin:9px 0 0;min-height:16px}.message.error{color:var(--red)}.chart-panel .panel-head{border-bottom:0;padding-bottom:7px}.legend{display:flex;gap:15px;font-size:10px;color:var(--muted);padding:0 16px 10px}.legend i{display:inline-block;width:15px;height:2px;vertical-align:middle;margin-right:5px;background:var(--cyan)}.legend i.orange{background:var(--orange)}.legend i.blue{background:var(--blue)}.norms{display:grid;grid-template-columns:1fr 1fr;gap:0;padding:0 15px 12px}.norm-arm{min-width:0}.norm-arm:first-child{padding-right:12px}.norm-arm+.norm-arm{padding-left:12px;border-left:1px solid var(--edge)}h3{font-size:12px;margin:0;font-weight:600}.norm-values{display:flex;justify-content:space-between;gap:8px;padding:7px 0 2px}.norm-values span{font-size:9px;color:var(--muted)}.norm-values strong{display:block;font-size:24px;font-weight:550;letter-spacing:-.5px;font-variant-numeric:tabular-nums;line-height:1.2}.norm-values .truth{color:var(--cyan)}.norm-values .estimate{color:var(--orange)}.norm-values small{font-size:10px;font-weight:400;margin-left:3px}.norm-arm canvas{display:block;width:100%;height:152px}.caption{font-size:10px;color:var(--muted);padding:0 16px 11px;margin:0}.errors{border-top:1px solid var(--edge);padding:12px 15px}.errors-top{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:9px}.errors .legend{padding:0}.errors canvas{display:block;width:100%;height:154px}.arm-metrics{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:11px 15px 14px;border-top:1px solid var(--edge)}.arm-metrics>div+div{border-left:1px solid var(--edge);padding-left:12px}.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:9px 8px;margin-top:9px}.metric-grid span{display:block;font-size:9px;color:var(--muted)}.metric-grid strong{font-size:13px;font-weight:500;font-variant-numeric:tabular-nums}.metric-grid em{font-size:10px;font-style:normal;color:var(--muted)}footer{display:flex;justify-content:space-between;gap:15px;padding:12px 26px 19px;font-size:10px;color:var(--muted)}footer p{margin:0}.diagnostic{padding:0 26px 13px}.diagnostic>div{padding:10px 13px;border:1px solid #ae6b38;border-radius:7px;background:#352516;color:#ffd4a9;font-size:13px;font-weight:650}.diagnostic p{font-weight:400;margin:3px 0 0;font-size:11px}[hidden]{display:none!important}kbd{font:10px ui-monospace,monospace;border:1px solid #425260;border-radius:3px;padding:1px 3px}@media(min-width:1300px) and (min-height:850px){.scene{aspect-ratio:1.65}.norm-arm canvas{height:185px}.errors canvas{height:175px}}@media(max-width:1000px){main{grid-template-columns:1fr 1fr;padding:0 16px;gap:12px}header{padding:17px 16px 14px}.stats{padding:0 16px 12px}.scene{aspect-ratio:1.35}.fields{grid-template-columns:1fr 1fr}.field:last-child{grid-column:1/-1}.actions{grid-template-columns:1fr 1fr}.actions #release{grid-column:1/-1;min-height:30px}.norm-values strong{font-size:20px}.norms{padding:0 10px 10px}.norm-arm:first-child{padding-right:8px}.norm-arm+.norm-arm{padding-left:8px}.metric-grid{grid-template-columns:1fr}.errors-top{display:block}.errors .legend{margin-top:7px}}@media(max-width:720px){header{align-items:flex-start}h1{font-size:22px}.stats{grid-template-columns:1fr 1fr}.stat strong{font-size:17px}main{grid-template-columns:1fr}.scene{aspect-ratio:3/2}.fields{grid-template-columns:1fr 1fr 1fr}.field:last-child{grid-column:auto}.actions{grid-template-columns:1.1fr 1fr 1fr}.actions #release{grid-column:auto;min-height:38px}.metric-grid{grid-template-columns:1fr 1fr}.errors-top{display:flex}.errors .legend{margin:0}.norm-arm canvas{height:150px}.norm-values strong{font-size:23px}.diagnostic{padding:0 16px 12px}footer{display:block;padding:12px 16px}footer p+p{margin-top:4px}}@media(max-width:390px){.fields{grid-template-columns:1fr 1fr}.field:last-child{grid-column:1/-1}.norm-values strong{font-size:20px}.connection{font-size:10px;padding:6px 8px}.norms{padding-left:9px;padding-right:9px}.errors-top{display:block}.errors .legend{margin-top:5px}}
@media(min-width:1001px){header{padding:14px 26px 10px}.stats{padding-bottom:10px}.stat{padding:8px 13px}.scene{aspect-ratio:2}.controls{padding:12px 15px}.intro{min-height:0;margin-bottom:8px}.force-row{margin:10px 0 8px}.norm-arm canvas{height:150px}.errors canvas{height:135px}}@media(min-width:1001px) and (max-height:800px){header{padding-top:10px;padding-bottom:8px}.stats{padding-bottom:8px}.stat{padding:6px 13px}.scene{height:250px;aspect-ratio:auto}.controls{padding:10px 15px}.intro{font-size:11px}.norm-arm canvas{height:115px}.errors canvas{height:105px}.actions button{min-height:34px;padding:7px 6px}.panel-head{padding-top:10px;padding-bottom:10px}}
</style>
</head>
<body>
<header><div><div class="brand">Hexfellow / NEXT</div><h1>Yield. Recover. Keep moving.</h1><p class="subtitle">Estimated-force compliance · Simulation</p></div><div id="connection" class="connection"><i></i><span id="connectionText">Connecting</span></div></header>
<div class="diagnostic" id="diagnostic" hidden><div>Diagnostic synthetic residual—not your trained model<p>This run tests controller mechanics. It does not validate NEXT prediction accuracy.</p></div></div>
<div class="stats"><div class="stat"><span class="label">Demonstration</span><strong class="small" id="scenario">Starting…</strong></div><div class="stat"><span class="label">Simulation time</span><strong><span id="time">0.00</span> <em>s</em></strong></div><div class="stat"><span class="label">Applied push</span><strong><span id="force">0.00</span> <em>N</em></strong></div><div class="stat"><span class="label">Inference / simulation rate</span><strong class="small"><span id="inference">—</span> ms <em>·</em> <span id="rtf">—</span>×</strong></div></div>
<main>
<section class="panel"><div class="panel-head"><h2>MuJoCo scene</h2><span class="tag" id="phase">Preparing model</span></div><div class="scene"><img id="scene" alt="Live MuJoCo robot with goal markers and push arrow"><div id="sceneEmpty" class="empty">Waiting for the renderer…</div></div><div class="scene-labels"><span><i class="key goal"></i>Desired hand pose</span><span><i class="key target"></i>Compliant target</span><span><i class="key pushkey"></i>Applied push</span><span id="elbowKey" hidden><i class="key" style="background:var(--blue)"></i>Elbow start → current</span></div><div class="controls"><p class="intro" id="intro">Waiting for estimator history and initial calibration.</p><div class="fields"><label class="field">Arm<select id="arm"><option value="left">Left arm</option><option value="right">Right arm</option></select></label><label class="field">Push direction<select id="axis"><option value="x">World X</option><option value="y">World Y</option><option value="z">World Z</option><option value="sweep">Varying direction</option><option value="oppose">Against travel</option></select></label><label class="field">Push location<select id="location"><option value="tcp">Hand / TCP</option><option value="elbow">Elbow / link</option></select></label></div><div class="force-row"><label for="newtons">Push strength</label><input id="newtons" type="range" min="-15" max="15" step="0.5" value="8"><output id="newtonsValue">8.0 N</output></div><div class="actions"><button id="run" type="button" disabled>Run demo</button><button id="push" type="button" disabled>Hold to push</button><button id="release" type="button">Release push</button></div><div class="secondary"><p class="hint"><kbd>Space</kbd> push · <kbd>Esc</kbd> release</p><button id="hold" type="button">Stop / hold</button></div><p class="message" id="message">The push is a simulated physical disturbance.</p></div></section>
<section class="panel chart-panel"><div class="panel-head"><h2>External joint-torque magnitude</h2><span class="tag">Both arms · Nm</span></div><div class="legend"><span><i></i>MuJoCo known</span><span><i class="orange"></i>NEXT estimate</span></div><div class="norms"><div class="norm-arm"><h3>Left arm</h3><div class="norm-values"><div><span>MuJoCo</span><strong class="truth"><b id="leftTruth">—</b><small>Nm</small></strong></div><div><span>NEXT</span><strong class="estimate"><b id="leftEstimate">—</b><small>Nm</small></strong></div></div><canvas id="leftNorm" aria-label="Left arm torque magnitude: MuJoCo versus NEXT"></canvas></div><div class="norm-arm"><h3>Right arm</h3><div class="norm-values"><div><span>MuJoCo</span><strong class="truth"><b id="rightTruth">—</b><small>Nm</small></strong></div><div><span>NEXT</span><strong class="estimate"><b id="rightEstimate">—</b><small>Nm</small></strong></div></div><canvas id="rightNorm" aria-label="Right arm torque magnitude: MuJoCo versus NEXT"></canvas></div></div><p class="caption">L2 norm of seven joint torques; shared scale. Magnitude does not show direction.</p><div class="errors"><div class="errors-top"><h3>Hand position error to desired goal</h3><div class="legend"><span><i class="blue"></i>Left</span><span><i class="orange"></i>Right</span></div></div><canvas id="errors" aria-label="Hand position tracking errors in millimeters"></canvas></div><div class="arm-metrics"><div><h3>Left hand / arm</h3><div class="metric-grid"><div><span>Actual → desired</span><strong id="leftError">—</strong> <em>mm</em></div><div><span>Compliant target offset</span><strong id="leftOffset">—</strong> <em>mm</em></div><div><span>Orientation error</span><strong id="leftRotation">—</strong> <em>°</em></div><div><span>Joint posture change</span><strong id="leftPosture">—</strong> <em>rad</em></div><div><span>Elbow displacement</span><strong id="leftElbow">—</strong> <em>mm</em></div></div></div><div><h3>Right hand / arm</h3><div class="metric-grid"><div><span>Actual → desired</span><strong id="rightError">—</strong> <em>mm</em></div><div><span>Compliant target offset</span><strong id="rightOffset">—</strong> <em>mm</em></div><div><span>Orientation error</span><strong id="rightRotation">—</strong> <em>°</em></div><div><span>Joint posture change</span><strong id="rightPosture">—</strong> <em>rad</em></div><div><span>Elbow displacement</span><strong id="rightElbow">—</strong> <em>mm</em></div></div></div></div></section>
</main><footer><p id="status">Starting simulation…</p><p id="truthNote">MuJoCo truth is a comparison signal; NEXT drives the compliance response.</p></footer>
<script>
(()=>{'use strict';
const $=id=>document.getElementById(id), ids=['run','push','release','hold','arm','axis','location','newtons'];
const ui=Object.fromEntries(ids.map(id=>[id,$(id)]));
const clientId='browser-'+Math.random().toString(36).slice(2), colors={truth:'#55d8c5',estimate:'#ffad76',left:'#92b3ff',right:'#ffad76'};
let state=null,connected=false,held=false,renew=null,sequence=0,initial=false,stopped=false,frameBusy=false,frameCounter=0,sceneOkay=false,latestTrace=[],normTop=.1;
const scenarios={static:['01 · Fixed hand goal','Push the hand away from its goal. On release, the virtual spring returns it while damping suppresses oscillation.'],posture:['02 · Keep the hand, move the elbow','Push the elbow in a smoothly varying direction. The hand goal stays fixed while redundant joints adapt and retain their new posture.'],trajectory:['03 · Rejoin a straight-line path','The hand travels back and forth along a straight line. Push against its travel, then release to rejoin the moving goal.']};
const finite=x=>typeof x==='number'&&Number.isFinite(x), number=(x,d=2)=>finite(x)?x.toFixed(d):'—';
const vectorNorm=a=>Array.isArray(a)&&a.every(finite)?Math.hypot(...a):null;
function torque(row,which,arm){const a=row?.[which+'14']??row?.[which];return Array.isArray(a)&&a.length===14?vectorNorm(a.slice(7*arm,7*arm+7)):null;}
function setMessage(text,error=false){$('message').textContent=text;$('message').classList.toggle('error',error);}
function connection(ok){connected=ok;$('connection').classList.toggle('live',ok&&!!state?.ready);$('connection').classList.toggle('bad',!ok);$('connectionText').textContent=ok?(state?.ready?'Live':'Calibrating'):'Disconnected';ui.push.disabled=!ok||!state?.ready;ui.run.disabled=!ok||!state?.ready||!!state?.running;}
async function send(action,extra={}){try{const r=await fetch('/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,...extra,client_id:clientId,client_seq:++sequence})});const answer=await r.json();if(!r.ok)throw Error(answer.error||'Command rejected');return true;}catch(error){setMessage(error.message,true);return false;}}
function directionControls(){const oppose=ui.axis.value==='oppose',force=Number(ui.newtons.value);ui.newtons.min=oppose?'0':'-15';if(oppose)ui.newtons.value=String(Math.abs(force));$('newtonsValue').textContent=Number(ui.newtons.value).toFixed(1)+' N';}
function pushPayload(){return{arm:ui.arm.value,axis:ui.axis.value,location:ui.location.value,newtons:Number(ui.newtons.value)};}
function renewPush(){if(held)send('push',pushPayload());}
function release(sendStop=true){const was=held;held=false;if(renew!==null){clearInterval(renew);renew=null;}ui.push.classList.remove('held');ui.push.textContent='Hold to push';[ui.arm,ui.axis,ui.location,ui.newtons].forEach(e=>e.disabled=false);if(sendStop&&was)send('stop');}
function startPush(){if(held||!connected||!state?.ready)return;held=true;[ui.arm,ui.axis,ui.location,ui.newtons].forEach(e=>e.disabled=true);ui.push.classList.add('held');ui.push.textContent='Pushing…';renewPush();renew=setInterval(renewPush,100);}
ui.axis.addEventListener('change',directionControls);
ui.newtons.addEventListener('input',()=>$('newtonsValue').textContent=Number(ui.newtons.value).toFixed(1)+' N');
ui.push.addEventListener('pointerdown',e=>{e.preventDefault();ui.push.setPointerCapture(e.pointerId);startPush();});
ui.push.addEventListener('pointerup',()=>release());ui.push.addEventListener('pointercancel',()=>release());ui.push.addEventListener('lostpointercapture',()=>release());
ui.release.addEventListener('click',()=>{release(false);send('stop');});
ui.hold.addEventListener('click',()=>{release(false);send('hold');});
ui.run.addEventListener('click',()=>{release(false);send('run');});
window.addEventListener('keydown',e=>{if(e.code==='Escape'){e.preventDefault();release(false);send('stop');}else if(e.code==='Space'&&!/INPUT|SELECT|BUTTON/.test(document.activeElement?.tagName||'')){e.preventDefault();if(!e.repeat)startPush();}});
window.addEventListener('keyup',e=>{if(e.code==='Space')release();});window.addEventListener('blur',()=>release());document.addEventListener('visibilitychange',()=>{if(document.hidden)release();});
window.addEventListener('pagehide',()=>{release(false);stopped=true;const payload=JSON.stringify({action:'stop',client_id:clientId,client_seq:++sequence});navigator.sendBeacon('/command',new Blob([payload],{type:'application/json'}));});
function canvasContext(canvas){const rect=canvas.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);const w=Math.max(1,Math.round(rect.width*dpr)),h=Math.max(1,Math.round(rect.height*dpr));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);return[ctx,rect.width,rect.height];}
function niceTop(value){if(!finite(value)||value<=0)return.1;const exp=10**Math.floor(Math.log10(value)),scaled=value/exp;return(scaled<=1?1:scaled<=2?2:scaled<=5?5:10)*exp;}
function plot(canvas,series,top,unit){const[ctx,w,h]=canvasContext(canvas),pad={l:36,r:7,t:12,b:24},pw=w-pad.l-pad.r,ph=h-pad.t-pad.b;ctx.clearRect(0,0,w,h);if(pw<=0||ph<=0)return;ctx.font='9px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif';ctx.fillStyle='#91a5b6';ctx.textAlign='right';const latest=latestTrace.at(-1)?.t??state?.time_s??0,end=Math.max(10,latest),begin=Math.max(0,end-24);for(let i=0;i<=2;i++){let y=pad.t+ph*(1-i/2);ctx.strokeStyle='#293b49';ctx.lineWidth=.6;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();ctx.fillText(number(top*i/2,top<1?2:top<10?1:0),pad.l-5,y+3);}ctx.textAlign='left';ctx.fillText(unit,pad.l,9);ctx.fillText(begin.toFixed(0)+' s',pad.l,h-5);ctx.textAlign='right';ctx.fillText(end.toFixed(0)+' s',w-pad.r,h-5);ctx.save();ctx.beginPath();ctx.rect(pad.l,pad.t,pw,ph);ctx.clip();for(const s of series){ctx.strokeStyle=s.color;ctx.lineWidth=1.8;ctx.setLineDash(s.dash||[]);ctx.beginPath();let pen=false;for(const row of latestTrace){const y=s.value(row);if(row.t<begin||!finite(y)){pen=false;continue;}const px=pad.l+pw*(row.t-begin)/(end-begin),py=pad.t+ph*(1-y/top);if(pen)ctx.lineTo(px,py);else ctx.moveTo(px,py);pen=true;}ctx.stroke();}ctx.restore();ctx.setLineDash([]);}
function charts(){let maxNorm=.03;for(const r of latestTrace)for(let arm=0;arm<2;arm++)for(const kind of['truth','estimate']){const v=torque(r,kind,arm);if(finite(v))maxNorm=Math.max(maxNorm,v);}normTop=niceTop(maxNorm*1.12);for(let arm=0;arm<2;arm++)plot($(arm?'rightNorm':'leftNorm'),[{color:colors.truth,value:r=>torque(r,'truth',arm)},{color:colors.estimate,dash:[4,2],value:r=>torque(r,'estimate',arm)}],normTop,'Nm');let maxError=2;for(const r of latestTrace)for(const v of r.position_error_m2||[])if(finite(v))maxError=Math.max(maxError,v*1000);plot($('errors'),[{color:colors.left,value:r=>finite(r.position_error_m2?.[0])?r.position_error_m2[0]*1000:null},{color:colors.right,value:r=>finite(r.position_error_m2?.[1])?r.position_error_m2[1]*1000:null}],niceTop(maxError*1.1),'mm');}
function update(next){state=next;connection(true);const scenario=scenarios[next.scenario]||['Compliance demo','Move with the estimated interaction torque.'];$('scenario').textContent=scenario[0];$('elbowKey').hidden=next.scenario!=='posture';$('intro').textContent=scenario[1];$('phase').textContent=next.phase||'Ready';$('time').textContent=number(next.time_s);$('force').textContent=number(vectorNorm(next.force_world));$('inference').textContent=number(next.inference_ms,1);$('rtf').textContent=number(next.rtf);$('status').textContent=next.error||next.status||'Simulation running';ui.axis.querySelector('[value=oppose]').disabled=next.scenario!=='trajectory';if(!initial&&next.scenario){ui.axis.value=next.scenario==='posture'?'sweep':next.scenario==='trajectory'?'oppose':'x';directionControls();ui.arm.value=next.arm==='left'?'left':'right';ui.location.value=next.scenario==='posture'?'elbow':'tcp';initial=true;}const diagnostic=next.controller_source&&next.controller_source!=='next';$('diagnostic').hidden=!diagnostic;$('truthNote').textContent=diagnostic?'Diagnostic control input: synthetic residual. No learned-model performance claim.':'MuJoCo truth is a comparison signal; NEXT drives the compliance response.';ui.run.textContent=next.running?'Demo running…':'Run demo';latestTrace=(Array.isArray(next.trace)?next.trace:[]).filter(r=>finite(r.t));const last=latestTrace.at(-1);for(let arm=0;arm<2;arm++){const side=arm?'right':'left';$(side+'Truth').textContent=number(torque(last,'truth',arm),3);$(side+'Estimate').textContent=number(torque(last,'estimate',arm),3);$(side+'Error').textContent=number(finite(next.position_error_m2?.[arm])?next.position_error_m2[arm]*1000:null,1);$(side+'Offset').textContent=number(finite(next.displacement_m2?.[arm])?next.displacement_m2[arm]*1000:null,1);$(side+'Rotation').textContent=number(next.rotation_error_deg2?.[arm],2);$(side+'Posture').textContent=number(next.posture_change_rad2?.[arm],3);$(side+'Elbow').textContent=number(finite(next.elbow_displacement_m2?.[arm])?next.elbow_displacement_m2[arm]*1000:null,1);}if(next.error)setMessage(next.error,true);else if(next.target_limited)setMessage('A configured compliance limit is active.');else if(!held)setMessage(next.ready?'Ready for manual pushes or the repeatable demo.':'Filling model history and calibrating the stationary residual…');charts();}
async function poll(){if(stopped)return;try{const response=await fetch('/state',{cache:'no-store'});if(!response.ok)throw Error('State unavailable');update(await response.json());}catch(error){connection(false);release(false);setMessage('Connection interrupted. Manual force expires unless renewed.',true);}if(!stopped)setTimeout(poll,100);}
function frame(){if(stopped||frameBusy)return;frameBusy=true;$('scene').src='/frame.png?n='+(++frameCounter);}
$('scene').addEventListener('load',()=>{frameBusy=false;sceneOkay=true;$('sceneEmpty').hidden=true;if(!stopped)setTimeout(frame,70);});
$('scene').addEventListener('error',()=>{frameBusy=false;if(!sceneOkay)$('sceneEmpty').hidden=false;if(!stopped)setTimeout(frame,600);});
window.addEventListener('resize',charts);poll();frame();
})();
</script>
</body></html>'''
