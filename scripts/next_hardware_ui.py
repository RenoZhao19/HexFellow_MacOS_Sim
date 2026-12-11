"""Read-only local dashboard for NEXT hardware observations.

This module has no robot imports and exposes no command endpoints. Keyboard
control stays in the launcher; opening, reloading or closing this page cannot
arm or stop a robot. Missing/nonfinite observations are displayed as unavailable.
"""
from __future__ import annotations

from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from numbers import Integral, Real
import threading
import time
from urllib.parse import urlsplit


def _plain(value):
    """Copy numeric telemetry into strict JSON without importing numpy."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if callable(getattr(value, "tolist", None)):
        return _plain(value.tolist())
    raise TypeError(f"Unsupported dashboard value: {type(value).__name__}")


class Shared:
    """One immutable observation snapshot, with an honest publication age."""

    def __init__(self, *, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._payload = dict(phase="warming", reason="Waiting for robot observations", left={}, right={})
        self._published = None
        self._revision = 0

    def publish(self, state):
        if not isinstance(state, dict):
            raise TypeError("Dashboard state must be a dictionary")
        payload = _plain(state)
        # Validate before replacing the last good publication.
        json.dumps(payload, allow_nan=False)
        with self._lock:
            self._payload = payload
            self._published = self._clock()
            self._revision += 1

    def snapshot(self):
        with self._lock:
            result = _plain(self._payload)
            result["revision"] = self._revision
            result["update_age_s"] = (None if self._published is None else
                                      max(0., self._clock() - self._published))
        return result


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HexFellow · NEXT live torque</title>
<style>
:root{color-scheme:dark;--bg:#0c1320;--card:#121e30;--line:#29384e;--text:#e9f1fd;--muted:#95a6bd;--blue:#64c7ff;--orange:#ffba72;--green:#84dfbb;--red:#ff8d9b}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 20% 0,#182b43 0,transparent 55%),var(--bg);color:var(--text);font:15px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;min-height:100vh}
main{max-width:1440px;margin:auto;padding:28px 32px}header{display:flex;justify-content:space-between;align-items:flex-start;gap:20px}.eyebrow{font-size:12px;letter-spacing:.18em;text-transform:uppercase;color:var(--blue);font-weight:650}h1{font-size:30px;font-weight:650;letter-spacing:-.04em;margin:6px 0}p{margin:5px 0;color:var(--muted)}.badge{display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);background:#142337;border-radius:99px;padding:7px 13px;font-size:13px;white-space:nowrap}.dot{width:8px;height:8px;border-radius:50%;background:var(--muted)}.badge.live .dot{background:var(--green)}.badge.warn .dot{background:var(--orange)}.badge.fault .dot{background:var(--red)}.badges{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end}.status{margin:20px 0;display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:13px 17px;border:1px solid var(--line);border-radius:10px;background:#101c2a}.status strong{font-size:14px}.status span{color:var(--muted)}#reason{flex:1;min-width:180px}#clock{font-variant-numeric:tabular-nums;color:var(--text)}.arms{display:grid;grid-template-columns:1fr 1fr;gap:20px}.arm{background:linear-gradient(145deg,#17273b,#111c2c);border:1px solid var(--line);border-radius:16px;overflow:hidden}.arm-head{display:flex;justify-content:space-between;align-items:center;padding:20px 24px 0}.arm-head h2{font-size:20px;margin:0;letter-spacing:-.02em}.gate{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);padding:4px 8px;border:1px solid var(--line);border-radius:6px}.gate.active{border-color:#326753;color:var(--green);background:#14332c}.metrics{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:20px 24px 16px}.label{color:var(--muted);font-size:12px}.value{font-size:clamp(30px,4vw,52px);font-weight:650;letter-spacing:-.055em;font-variant-numeric:tabular-nums;line-height:1.22}.unit{font-size:15px;color:var(--muted);letter-spacing:0;margin-left:5px}.raw{color:var(--orange)}.corrected{color:var(--blue)}.small{font-size:12px}.legend{display:flex;gap:16px;flex-wrap:wrap;margin:0 24px;font-size:11px;color:var(--muted)}.swatch{display:inline-block;width:18px;height:2px;vertical-align:middle;margin-right:5px;background:var(--orange)}.swatch.corrected{background:var(--blue)}.plot{padding:8px 12px 0;height:185px}canvas{display:block;width:100%;height:100%}.detail{margin:4px 24px 17px;display:flex;justify-content:space-between;gap:12px;font-size:12px;color:var(--muted)}.detail b{color:var(--text);font-weight:500;font-variant-numeric:tabular-nums}table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}th{color:var(--muted);font-weight:500;font-size:11px}th,td{text-align:right;padding:7px 24px 7px 8px;border-top:1px solid #26344a}th:first-child,td:first-child{text-align:left;padding-left:24px}td:last-child{color:var(--orange)}.foot{display:flex;justify-content:space-between;align-items:start;gap:22px;margin-top:20px;color:var(--muted);font-size:12px}.keys{display:flex;gap:13px;flex-wrap:wrap;max-width:650px}kbd{font:11px system-ui;background:#182638;border:1px solid #35455b;border-bottom-width:2px;border-radius:4px;padding:2px 5px;color:var(--text)}.model{max-width:420px;text-align:right;overflow-wrap:anywhere}.note{font-size:11px;color:var(--muted);margin:16px 0 0}.unavailable .value{opacity:.5}@media(max-width:760px){main{padding:20px 14px}header{display:block}h1{font-size:25px}.badges{justify-content:flex-start;margin-top:14px}.arms{grid-template-columns:1fr}.status{gap:8px 14px}.metrics{padding-top:16px}.value{font-size:45px}.foot{flex-direction:column}.model{text-align:left}.arm-head{padding-top:17px}th,td{padding-right:16px}}
</style></head><body><main>
<header><div><div class="eyebrow">HexFellow / NEXT</div><h1>Feeling the push</h1><p>Estimated external joint torque · live hardware feedback</p></div><div class="badges"><span class="badge" id="phase"><i class="dot"></i><span>Waiting for data</span></span><span class="badge" id="session">Read-only observations</span></div></header>
<div class="status"><strong id="mode">Torque monitor</strong><span id="reason">Waiting for robot observations</span><span id="clock">—</span></div>
<div class="arms" id="arms"></div>
<div class="foot"><div><div style="margin-bottom:7px">Control from the terminal running this demo</div><div class="keys"><span><kbd>Enter</kbd> Arm / resume</span><span><kbd>Space</kbd> Hold</span><span><kbd>Q</kbd> Finish</span><span><kbd>Esc</kbd> / <kbd>Ctrl+C</kbd> Cancel</span></div></div><div class="model"><div id="model">Checkpoint: —</div><div id="timing">Inference: waiting</div></div></div>
<p class="note">Magnitude is the L2 norm across seven joint torques, in Nm. Raw residual = measured motor effort − predicted free-motion effort. Bias correction is fixed after startup. These are estimates; there is no independent external-force measurement on this display.</p>
</main><script>
'use strict';
const $=id=>document.getElementById(id),finite=x=>typeof x==='number'&&Number.isFinite(x),fmt=(x,n=3)=>finite(x)?x.toFixed(n):'—';
const arms=['left','right'], histories={left:[],right:[]};let revision=-1,lastPayload=null,lastPlotTime=null;
for(const side of arms){const title=side==='left'?'Left arm':'Right arm',prefix=side==='left'?'L':'R';
const el=document.createElement('section');el.className='arm unavailable';el.id=side;el.innerHTML=`<div class="arm-head"><h2>${title}</h2><span class="gate" id="${side}-gate">Feedback inactive</span></div><div class="metrics"><div><div class="label">External torque · raw</div><div class="value raw"><span id="${side}-raw">—</span><span class="unit">Nm</span></div></div><div><div class="label">After fixed bias correction</div><div class="value corrected"><span id="${side}-corrected">—</span><span class="unit">Nm</span></div></div></div><div class="legend"><span><i class="swatch"></i>Raw residual norm</span><span><i class="swatch corrected"></i>Bias-corrected norm</span></div><div class="plot"><canvas id="${side}-plot" aria-label="${title} estimated torque magnitude history"></canvas></div><div class="detail"><span>Last 30 seconds</span><span>Hand position error <b id="${side}-error">—</b></span></div><table><thead><tr><th>Joint</th><th>Measured motor<br>Nm</th><th>Predicted free<br>Nm</th><th>Raw residual<br>Nm</th></tr></thead><tbody>${Array.from({length:7},(_,i)=>`<tr><td>${prefix}${i+1}</td><td id="${side}-m-${i}">—</td><td id="${side}-f-${i}">—</td><td id="${side}-r-${i}">—</td></tr>`).join('')}</tbody></table>`;$('arms').appendChild(el);}
function plot(side){const canvas=$(side+'-plot'),rect=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1,w=rect.width,h=rect.height;if(w<1||h<1)return;canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);const c=canvas.getContext('2d');c.scale(ratio,ratio);const left=42,right=w-12,top=12,bottom=h-24,history=histories[side];const end=history.length?Math.max(30,history[history.length-1].t):30,start=end-30;const values=history.flatMap(p=>[p.raw,p.corrected]).filter(finite),maximum=Math.max(.2,...values),cap=Math.ceil(maximum*1.15*5)/5;const x=t=>left+(t-start)/30*(right-left),y=v=>bottom-v/cap*(bottom-top);c.font='10px system-ui';c.fillStyle='#95a6bd';c.strokeStyle='#29384e';c.lineWidth=1;for(let i=0;i<=4;i++){const v=cap*i/4,yy=y(v);c.beginPath();c.moveTo(left,yy);c.lineTo(right,yy);c.stroke();c.textAlign='right';c.fillText(v.toFixed(cap<2?2:1),left-7,yy+3);}c.textAlign='center';for(let i=0;i<=3;i++)c.fillText((start+i*10).toFixed(0)+'s',x(start+i*10),h-6);for(const [key,color] of [['raw','#ffba72'],['corrected','#64c7ff']]){c.strokeStyle=color;c.lineWidth=2;c.beginPath();let active=false,previous=null;for(const p of history){if(p.t<start||!finite(p[key])){active=false;continue;}if(!active||(previous!==null&&p.t-previous>.5))c.moveTo(x(p.t),y(p[key]));else c.lineTo(x(p.t),y(p[key]));active=true;previous=p.t;}c.stroke();}}
function render(data,networkLost=false){lastPayload=data;const publicationStale=!finite(data.update_age_s)||data.update_age_s>.5,estimatorStale=finite(data.estimator_age_s)&&data.estimator_age_s>.15;const stale=networkLost||publicationStale||estimatorStale;const state=data.phase??data.state??'warming',fault=state==='fault',stopped=['stopped','finished','cancelled'].includes(state);const warm=state==='warming'||state==='warmup';const usable=!stale&&!fault&&!stopped;let label=networkLost?'Disconnected':publicationStale?'Data stale':estimatorStale?'Estimate stale':state.replaceAll('_',' ');if(data.revision===0&&!networkLost)label='Waiting for data';$('phase').className='badge '+(fault?'fault':stale||warm||stopped?'warn':'live');$('phase').lastElementChild.textContent=label.charAt(0).toUpperCase()+label.slice(1);$('session').textContent=data.execute?'Hardware command session':'Read-only observations';$('mode').textContent=data.mode==='compliance'?'Fixed-goal compliance':'Fixed-goal torque monitor';$('reason').textContent=networkLost?'The display lost its connection. Use the terminal for robot control.':publicationStale&&data.revision>0?'No fresh publication. Last history retained; live readings unavailable.':data.reason||'';$('clock').textContent=finite(data.elapsed_s)?data.elapsed_s.toFixed(1)+' s':'—';$('model').textContent='Checkpoint: '+(data.checkpoint||'—');$('timing').textContent=warm?`History ${data.history_fill??0} / ${data.history_required??'—'}`:`Estimate age: ${finite(data.estimator_age_s)?(data.estimator_age_s*1000).toFixed(0)+' ms':'—'}`;
for(const side of arms){const a=data[side]||{};$(side).classList.toggle('unavailable',!usable);$(side+'-raw').textContent=fmt(usable?a.raw_norm_nm:null);$(side+'-corrected').textContent=fmt(usable?a.corrected_norm_nm:null);const gate=$(side+'-gate');gate.classList.toggle('active',usable&&!!a.gate_active);gate.textContent=usable&&a.gate_active?'Feedback active':'Feedback inactive';$(side+'-error').textContent=usable&&finite(a.tcp_error_m)?(a.tcp_error_m*1000).toFixed(1)+' mm':'—';for(let i=0;i<7;i++)for(const [key,field]of[['m','motor'],['f','free'],['r','residual']])$(side+'-'+key+'-'+i).textContent=fmt(usable&&Array.isArray(a[field])?a[field][i]:null);}
if(data.revision!==revision){revision=data.revision;const t=data.elapsed_s;if(finite(t)&&t!==lastPlotTime){if(lastPlotTime!==null&&t<lastPlotTime)for(const side of arms)histories[side]=[];lastPlotTime=t;for(const side of arms){const a=data[side]||{};histories[side].push({t,raw:usable?a.raw_norm_nm:null,corrected:usable?a.corrected_norm_nm:null});while(histories[side].length>600||histories[side].length&&histories[side][0].t<t-30)histories[side].shift();plot(side);}}}}
async function poll(){
  const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),2000);
  try{
    const response=await fetch('/state',{cache:'no-store',signal:controller.signal});
    if(!response.ok)throw new Error('HTTP '+response.status);
    render(await response.json());
  }catch(error){
    if(lastPayload)render(lastPayload,true);
    else render({phase:'warming',left:{},right:{}},true);
  }finally{
    clearTimeout(timeout);
    setTimeout(poll,100);
  }
}
new ResizeObserver(()=>arms.forEach(plot)).observe($('arms'));poll();
</script></body></html>'''


def start_server(shared, port=8766):
    """Start a loopback-only observation server. Caller owns shutdown/close."""
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("port must be an integer in [0, 65535]")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, content, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/state":
                self._send(200, json.dumps(shared.snapshot(), allow_nan=False).encode(),
                           "application/json; charset=utf-8")
            else:
                self._send(404, b"Not found", "text/plain; charset=utf-8")

        def do_POST(self):
            self._send(405, b"Read-only dashboard; use the local terminal for control", "text/plain; charset=utf-8")

        do_PUT = do_POST
        do_DELETE = do_POST
        do_PATCH = do_POST

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="next-hardware-dashboard", daemon=True).start()
    return server
