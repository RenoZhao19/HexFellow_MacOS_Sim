"""Render saved NEXT collection references and simulated motion, without hardware.

Reads a collection manifest and each episode's next_data.npz + plant.mjb.
Only mj_forward is used: this is kinematic playback, not a new dynamics run.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import sys

import numpy as np


def load_collection(path):
    """Accept one split manifest or a whole collection (train + validation).

    Resolve paths against each original manifest, never against the exporter
    cwd or the absolute paths from the machine that made the recordings.
    """
    source = Path(path).resolve()
    if source.is_dir():
        source /= 'manifest.json' if (source/'manifest.json').exists() else 'collection.json'
    config = json.loads(source.read_text())
    if not config.get('completed'):
        raise ValueError(f'Collection is incomplete: {source}')
    if source.name == 'collection.json':
        splits = list(config.get('split_seconds', {}))
        if not splits or any(s not in ('train', 'validation', 'test') for s in splits):
            raise ValueError('collection.json must declare train/validation/test split_seconds')
        manifests = [(s, source.parent/s/'manifest.json') for s in splits]
    else:
        manifests = [('', source)]
    episodes = []
    for split, manifest in manifests:
        data = json.loads(manifest.read_text())
        if not data.get('completed'):
            raise ValueError(f'Split is incomplete: {manifest}')
        for row in data['episodes']:
            if not row.get('accepted'):
                continue
            entry = dict(row, name=f"{split}/{row['name']}" if split else row['name'],
                         data_path=str((manifest.parent/row['data_path']).resolve()),
                         source_manifest=str(manifest))
            if row.get('spec_path'):
                spec = (manifest.parent/row['spec_path']).resolve()
                if row.get('spec_sha256') and hashlib.sha256(spec.read_bytes()).hexdigest() != row['spec_sha256']:
                    raise ValueError(f'Trajectory specification hash differs: {spec}')
                metadata = (manifest.parent/row.get('metadata_path', str(Path(row['data_path']).parent.parent/'metadata.json'))).resolve()
                if json.loads(metadata.read_text()).get('trajectory_spec') != json.loads(spec.read_text()):
                    raise ValueError(f'Metadata trajectory differs from frozen specification: {spec}')
                entry['spec_path'] = str(spec)
            episodes.append(entry)
    if not episodes:
        raise ValueError(f'No accepted episodes: {source}')
    return source, episodes


def load_episode(path):
    with np.load(path, allow_pickle=False) as source:
        rows = {k: source[k].copy() for k in ('time_s', 'joint_names', 'q', 'q_cmd')}
    times = rows['time_s']
    names = rows['joint_names'].astype(str).tolist()
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)):
        raise ValueError(f'Invalid timestamps: {path}')
    if len(names) != 14 or len(set(names)) != 14:
        raise ValueError(f'Expected 14 unique arm joints: {path}')
    for key in ('q', 'q_cmd'):
        if rows[key].shape != (len(times), 14) or not np.isfinite(rows[key]).all():
            raise ValueError(f'Invalid {key}: {path}')
    return rows


def sample_index(times, timestamp):
    """Last available sample, never a future frame; clamp at episode boundaries."""
    return int(np.clip(np.searchsorted(times, timestamp, side='right') - 1, 0, len(times)-1))


def planned_rows(path, rows, *, speed=1., flip_j5=False, preserve_tool_axes=False):
    """Use the current collector's pure planner with the saved, exact parameters.

    No IK, DirectJointReference.command(), controller, or endpoint is invoked.
    The saved simulator model supplies geometry only.
    """
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    episode = path.parent.parent
    metadata = json.loads((episode/'metadata.json').read_text())
    spec = metadata.get('trajectory_spec', {})
    if spec.get('type') == 'next_varied_session':
        source = root/'scripts/collect_next_varied.py'
        module_spec = importlib.util.spec_from_file_location('preview_varied_planner', source)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        from hexfellow_deploy.robot.kinematics import Kinematics
        from hexfellow_deploy.robot.assembly import load_assembly
        model = Kinematics(root/'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf',
                           load_assembly(root/'configs/robot/maver_gp80.yaml')).model
        trajectory = module.ExcitationTrajectory(model, np.asarray(spec['initial_joint_state']), spec)
        sampler = trajectory.joint_sample
        params = spec
    elif (episode/'plan.json').exists():
        source = root/'scripts/collect_next_joint_sweeps.py'
        module_spec = importlib.util.spec_from_file_location('preview_sweep_planner', source)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        params = json.loads((episode/'plan.json').read_text())
        sampler = lambda t: module.sample(params, t)
    else:
        raise ValueError(f'Unsupported planned trajectory: {episode}')
    from hexfellow_deploy.robot.joints import JOINTS, LEFT, RIGHT
    if list(rows['joint_names']) != list(JOINTS[1:]):
        raise ValueError('Planner and recording joint order differ')
    # A new planning preview has its own 100-Hz time axis, starting exactly at
    # zero. Do not inherit the feedback/command phase offset from old recordings.
    length = float(params['duration_s'])
    times = (np.linspace(0., length, int(round(length*100))+1) if speed == 1.
             else np.arange(int(np.ceil(length*100/speed))+1)/100)
    planned = np.asarray([sampler(min(float(t)*speed, length))[0] for t in times])
    if planned.shape != (len(times), 15) or not np.isfinite(planned).all():
        raise ValueError('Planner returned invalid joint positions')
    provenance = dict(planner_source=str(source), planner_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      parameters=params, parameters_sha256=hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest())
    if preserve_tool_axes and not flip_j5:
        raise ValueError('Preserving the tool axes requires a J5 half-turn')
    if flip_j5:
        columns = [JOINTS.index(arm[4]) for arm in (LEFT, RIGHT)]
        offsets = np.where(planned[0, columns] >= 0., -np.pi, np.pi)
        # Keep each branch constant throughout the episode, including zero crossings.
        planned[:, columns] += offsets
        provenance['j5_offset_rad'] = offsets.tolist()
        if preserve_tool_axes:
            downstream = [JOINTS.index(joint) for arm in (LEFT, RIGHT) for joint in arm[5:]]
            planned[:, downstream] *= -1.
            provenance['preserve_tool_axes_after_j5'] = True
    result = dict(rows, time_s=times, q=planned[:, 1:], q_cmd=planned[:, 1:], lift_m=planned[:, 0])
    return result, provenance


def render_episode(path, output, *, fps, duration, azimuth, planned=False, flip_j5=False,
                   preserve_tool_axes=False):
    import mujoco
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    rows = load_episode(path)
    planner = None
    position_plan = {}
    if planned:
        rows, planner = planned_rows(path, rows, flip_j5=flip_j5, preserve_tool_axes=preserve_tool_axes)
        if flip_j5:
            frozen = output.with_suffix('.npz')
            np.savez_compressed(frozen, time_s=rows['time_s'], q_target=rows['q_cmd'],
                                joint_names=rows['joint_names'], lift_m=rows['lift_m'])
            position_plan = dict(position_plan=frozen.name, position_plan_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
    model_path = path.parent / 'plant.mjb'
    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    initial = data.qpos.copy()
    addresses = [int(model.joint(n).qposadr[0]) for n in rows['joint_names'].astype(str)]
    trace_path = path.parent.parent / 'trace.npz'
    trace = None
    if trace_path.exists() and not planned:
        with np.load(trace_path, allow_pickle=False) as source:
            trace = {k: source[k].copy() for k in ('time_s', 'plant_qpos')}
        if (trace['plant_qpos'].shape != (len(trace['time_s']), model.nq)
                or not np.isfinite(trace['plant_qpos']).all()
                or not np.isfinite(trace['time_s']).all()
                or not np.all(np.diff(trace['time_s']) > 0)):
            raise ValueError(f'Invalid full-state trace: {trace_path}')
    # Fixed-base/lift single-joint runs have no full-state trace. Display their
    # saved initial non-arm posture; do not invent a measured non-arm trajectory.
    background = 'recorded full-state trace' if trace is not None else 'saved initial non-arm posture'
    width, height = 640, 480
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    model.vis.quality.offsamples = 0
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.15, 0., .95]
    camera.distance, camera.azimuth, camera.elevation = 2.5, azimuth, -12
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    times = rows['time_s']
    length = float(times[-1] - times[0])
    if duration is not None:
        length = min(length, duration)
    font_path = next((p for p in (
        '/System/Library/Fonts/Supplemental/Arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists()), None)
    font = ImageFont.truetype(font_path, 20) if font_path else ImageFont.load_default()
    small = ImageFont.truetype(font_path, 16) if font_path else font
    writer = imageio_ffmpeg.write_frames(str(output), (1280, 592), fps=fps,
        codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p', quality=7,
        output_params=['-movflags', '+faststart'])
    writer.send(None)
    peaks = np.ptp(rows['q_cmd'], axis=0)
    active = ', '.join(str(n) for n, span in zip(rows['joint_names'], peaks) if span > .02)
    frame_count = int(np.ceil(length*fps)) + 1
    try:
        for frame in range(frame_count):
            elapsed = min(frame/fps, length)
            timestamp = float(times[0] + elapsed)
            index = sample_index(times, timestamp)
            base = initial if trace is None else trace['plant_qpos'][sample_index(trace['time_s'], timestamp)]
            canvas = Image.new('RGB', (1280, 592), '#101a2b')
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 12), 'Direct joint PLAN | view A' if planned else 'Applied joint reference (q_cmd)', font=font, fill='#83c8ff')
            draw.text((660, 12), 'Same PLAN | view B' if planned else 'Recorded simulation (q)', font=font, fill='#92e7b4')
            for column, field in enumerate(('q_cmd', 'q')):
                data.qpos[:] = base
                data.qpos[addresses] = rows[field][index]
                data.qvel[:] = 0.
                mujoco.mj_forward(model, data)
                camera.azimuth = azimuth - 90*column if planned else azimuth
                renderer.update_scene(data, camera)
                canvas.paste(Image.fromarray(renderer.render()), (column*640, 48))
            error = float(np.max(np.abs(rows['q_cmd'][index] - rows['q'][index])))
            caption = 'kinematic PLAN only | no IK/QP | no measured motion' if planned else f'max tracking error {error:.4f} rad | offline playback'
            draw.text((20, 536), f'{elapsed:6.2f} / {length:.2f} s | {caption}', font=small, fill='white')
            short_active = active.replace('maver_x4_asm_7_urdf_SLDASM2_joint_', 'R J').replace('maver_x4_asm_7_urdf_SLDASM_joint_', 'L J')
            draw.text((20, 562), f'Moving references: {short_active}', font=small, fill='#b7c7db')
            writer.send(np.asarray(canvas))
            if frame == min(frame_count-1, int(3*fps)):
                canvas.save(output.with_suffix('.png'))
    finally:
        writer.close()
        renderer.close()
    return dict(video=output.name, poster=output.with_suffix('.png').name,
                duration_s=length, source_duration_s=float(times[-1]-times[0]),
                data_path=str(path), data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                model_path=str(model_path), non_arm_state=background, moving_joints=active,
                frames=frame_count, fps=fps, azimuth=azimuth,
                mode='planned' if planned else 'recorded', planner=planner, **position_plan)


def write_gallery(output, entries, *, controls='', write=True):
    """The episode player, titled with the trajectory directory it shows."""
    payload = json.dumps(entries, ensure_ascii=True).replace('<', '\\u003c')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__DIRECTORY__</title><style>
body{margin:0;background:#0b1220;color:#e4edf9;font:16px system-ui,sans-serif}main{max-width:1280px;margin:auto;padding:24px 28px}
h1{font-size:26px;margin:0;overflow-wrap:anywhere}select,button{font:inherit;background:#1a2a43;color:white;padding:10px;border:1px solid #425775;border-radius:8px}
.bar{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:16px 0}video{width:100%;background:black;border-radius:12px}.tag{color:#92e7b4}
</style><main><h1>__DIRECTORY__</h1>
<div class="bar"><label>Trajectory <select id="episode"></select></label><label>Speed <select id="speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
<button id="next">Next</button><label><input id="auto" type="checkbox"> Autoplay next</label><span class="tag" id="count"></span></div>
<video id="video" controls preload="metadata" playsinline></video>
__RECORDING_CONTROLS__</main>
<script>
const rows=__DATA__,sel=document.getElementById('episode'),v=document.getElementById('video'),speed=document.getElementById('speed');
rows.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.name+' · '+r.duration_s.toFixed(1)+' s';sel.appendChild(o)});
function load(i,play=false){const r=rows[i];sel.value=i;v.src=r.video;v.poster=r.poster;v.playbackRate=Number(speed.value);document.getElementById('count').textContent=(i+1)+' / '+rows.length;
document.dispatchEvent(new Event('episode-change'));if(play)v.play().catch(()=>{});}
sel.onchange=()=>load(Number(sel.value));speed.onchange=()=>v.playbackRate=Number(speed.value);
v.onloadedmetadata=()=>v.playbackRate=Number(speed.value);
document.getElementById('next').onclick=()=>load((Number(sel.value)+1)%rows.length);
v.onended=()=>{if(document.getElementById('auto').checked&&Number(sel.value)+1<rows.length)load(Number(sel.value)+1,true)};
load(0);
</script></html>'''
    page = page.replace('__DIRECTORY__', html.escape(output.resolve().name))
    page = page.replace('__RECORDING_CONTROLS__', controls).replace('__DATA__', payload)
    if write:
        (output/'index.html').write_text(page, encoding='utf-8')
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Collection root, split directory, collection.json or manifest.json')
    parser.add_argument('--list', action='store_true', help='List episode indices without graphics')
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--episodes', type=int, nargs='+', help='Zero-based indices from --list')
    choice.add_argument('--all', action='store_true', help='Render every accepted episode')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true', help='Resume the same output, verifying completed clip sources')
    parser.add_argument('--planned', action='store_true', help='Current direct joint planner, frozen parameters, two camera views; no measured playback')
    parser.add_argument('--flip-j5', action='store_true', help='Offset each J5 by a constant half-turn throughout each planned episode')
    parser.add_argument('--preserve-tool-axes', action='store_true',
                        help='With --flip-j5, mirror J6 and J7 to preserve the forward and jaw axes')
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--duration', type=float, help='Limit each clip, for a quick smoke preview')
    parser.add_argument('--azimuth', type=float, default=135.)
    parser.add_argument('--serve', action='store_true', help='Serve an existing preview, and the hardware control panel, on 127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--recordings', type=Path, help='Directory for true-hardware recordings')
    parser.add_argument('--mapping', type=Path, help='Locally verified model/SDK mapping for POSITION')
    parser.add_argument('--panel-config', type=Path, help='Local panel settings (default: configs/local/panel.json)')
    parser.add_argument('--left-url', help='Skip the Connection page: all three endpoint URLs')
    parser.add_argument('--right-url')
    parser.add_argument('--theta-url', help='Theta endpoint for measured lift height and gated alignment')
    parser.add_argument('--replay-plan-speed', type=float, metavar='RAD_S',
                        help='Raise the 0.70 rad/s plan speed limit of recordings, up to 1.0 (graded tracking test)')
    parser.add_argument('--replay-tracking-limit', type=float, nargs=7, metavar=('J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7'),
                        help='Tracking-error fault limit per joint of recordings, rad (default 0.050 each; '
                             'at most 0.090 on J1/J2, 0.075 on J3/J4, 0.050 on the wrist)')
    args = parser.parse_args()
    if args.serve:
        from next_panel import load_settings, serve
        try:
            args.settings = load_settings(args.panel_config)
            if not isinstance(args.settings, dict):
                raise ValueError('settings must be a JSON object')
        except (OSError, ValueError) as error:
            parser.error(f'Cannot read panel settings: {error}. Check configs/local/panel.json or --panel-config.')
        root = Path(__file__).resolve().parents[1]
        for name in ('output', 'recordings', 'mapping'):
            if getattr(args, name) is None and args.settings.get(name):
                value = args.settings[name]
                if not isinstance(value, str) or not value.strip():
                    parser.error(f'Panel setting {name} must be a nonempty path string')
                setattr(args, name, root/Path(value).expanduser())
                if name == 'output' and not (args.output/'preview_manifest.json').is_file():
                    print(f'The saved trajectory folder {args.settings[name]} is missing; starting without one',
                          flush=True)
                    args.output = None
        if args.output is None:
            # Connection/setup is available on a fresh checkout. The panel gates
            # mapped observations and motion until the local mapping is present.
            args.recordings = args.recordings or root/'runs/hardware_recordings'
        elif args.mapping and not args.recordings:
            args.recordings = root/'runs/hardware_recordings'
        urls = (args.left_url, args.right_url, args.theta_url)
        if any(urls) and not all(urls):
            parser.error('Supply --left-url, --right-url and --theta-url together, or none to use the Connection page')
        if any(urls) and not args.mapping:
            parser.error('Endpoint overrides require --mapping; otherwise connect on the Connection page')
        args.replay_limits = None
        if args.replay_plan_speed is not None or args.replay_tracking_limit is not None:
            if not args.recordings:
                parser.error('Replay limits apply to hardware recordings: give --recordings and --mapping')
            from hexfellow_deploy.robotics.hardware.next_position import ReplayLimits
            try:
                args.replay_limits = ReplayLimits(**{key: value for key, value in (
                    ('plan_speed_rad_s', args.replay_plan_speed),
                    ('tracking_error_rad', args.replay_tracking_limit)) if value is not None})
            except ValueError as error:
                parser.error(str(error))
            print(f'Recordings use raised limits: plan speed {args.replay_limits.plan_speed_rad_s:.2f} rad/s, '
                  'tracking error J1-J7 ' + ' '.join(f'{x:.3f}' for x in args.replay_limits.tracking_error_rad)
                  + ' rad', flush=True)
        serve(args, write_gallery, planned_rows, load_episode)
        return
    if args.data is None:
        parser.error('--data is required when generating a preview')
    if args.flip_j5 and not args.planned:
        parser.error('--flip-j5 requires --planned')
    if args.preserve_tool_axes and not args.flip_j5:
        parser.error('--preserve-tool-axes requires --flip-j5')
    try:
        manifest, episodes = load_collection(args.data)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.list:
        for i, row in enumerate(episodes):
            print(f"{i:3d}  {row['name']}  {row.get('duration_s', 0):.2f} s")
        return
    if args.output is None:
        parser.error('--output is required for rendering')
    if not 1 <= args.fps <= 60 or (args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0)) or not np.isfinite(args.azimuth):
        parser.error('Require fps 1..60, finite azimuth, positive finite duration')
    indices = list(range(len(episodes))) if args.all else (args.episodes or [0])
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(episodes) for i in indices):
        parser.error('Episode indices must be unique and in range; use --list')
    os.environ.setdefault('MUJOCO_GL', 'cgl' if sys.platform == 'darwin' else 'egl')
    output = args.output.resolve()
    previous = {}
    if args.resume:
        saved = json.loads((output/'preview_manifest.json').read_text())
        if saved['source_manifest'] != str(manifest):
            parser.error('Resume requires the same source manifest')
        previous = {r['index']: r for r in saved['episodes']}
        if not set(previous).issubset(indices):
            parser.error('Resume must include all previously completed episodes')
    else:
        output.mkdir(parents=True, exist_ok=False)
    entries = []
    for i in indices:
        row = episodes[i]
        path = (manifest.parent/row['data_path']).resolve()
        if i in previous:
            old = previous[i]
            replay_rows = load_episode(path)
            current = None
            if args.planned:
                replay_rows, current = planned_rows(path, replay_rows, flip_j5=args.flip_j5,
                                                    preserve_tool_axes=args.preserve_tool_axes)
            full_length = float(np.ptp(replay_rows['time_s']))
            wanted = min(full_length, args.duration) if args.duration is not None else full_length
            if (old['data_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()
                    or old['fps'] != args.fps or old.get('azimuth', 135.) != args.azimuth
                    or old.get('mode', 'recorded') != ('planned' if args.planned else 'recorded')
                    or abs(old['duration_s']-wanted) > 1e-6
                    or not (output/old['video']).is_file() or not (output/old['poster']).is_file()):
                parser.error(f'Resume mismatch for episode {i}; choose a new output')
            if args.planned:
                if current != old.get('planner'):
                    parser.error(f'Planner changed for episode {i}; choose a new output')
            entries.append(old)
            print(f"Keeping {i}: {row['name']}", flush=True)
            continue
        print(f"Rendering {i}: {row['name']}", flush=True)
        entry = render_episode(path, output/f'episode_{i:03d}.mp4', fps=args.fps,
                               duration=args.duration, azimuth=args.azimuth, planned=args.planned,
                               flip_j5=args.flip_j5, preserve_tool_axes=args.preserve_tool_axes)
        entries.append(dict(index=i, name=row['name'],
                            source_manifest=row['source_manifest'], spec_path=row.get('spec_path'), **entry))
        (output/'preview_manifest.json').write_text(json.dumps(dict(source_manifest=str(manifest),
            completed=len(entries) == len(indices), episodes=entries), indent=2)+'\n')
        write_gallery(output, entries)
    write_gallery(output, entries)
    print(output/'index.html', flush=True)


if __name__ == '__main__':
    main()
