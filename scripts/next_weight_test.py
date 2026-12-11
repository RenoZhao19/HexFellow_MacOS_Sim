"""Known-weight test for NEXT on the real HexFellow: train, score, and a synthetic dry run.

A weight of known mass hangs from the last wrist joint (J7) of one arm while the
robot holds a pose (see collect_next_hold.py). The true external joint torque is
then known from geometry alone: tau_true = -J(q)^T F with F = (0, 0, -m g) at the
point the weight hangs from, in the NEXT convention tau_ext = tau_motor - tau_free.

Hang point. Only the vertical line through the hanging weight matters; its height
does not. The default is a point on the J7 axis, which does not depend on the
gripper that is mounted. --hang-offset-m ALONG RADIAL moves it along the axis
(towards the gripper) and away from the axis (towards the model's fingertips);
1 cm sideways changes the truth by about 0.1 Nm per kg. --hang tcp is the
fingertip centre of the model's gripper instead.

Estimators
    Three small ones are trained here, only on free-motion recordings:
        A_error   inputs [q, qdot, q_cmd - q], predicts motor torque
        B_qv      inputs [q, qdot],            predicts motor torque
        C_dir_res inputs [q, qdot, last direction of each joint],
                  predicts motor torque minus MuJoCo gravity g(q)
    Each arm has its own LSTM (2 x 128, 50-sample history at 100 Hz).
    score --checkpoint NAME=best.pt also scores a NEXT checkpoint from
    hexfellow_deploy.next.train_suite, such as the one the robot demo loads.

Subcommands
    train   python scripts/next_weight_test.py train --free-motion DIR [DIR ...] \\
                --plant PLANT.mjb --out runs/weight_test_models
    score   python scripts/next_weight_test.py score --models runs/weight_test_models \\
                --recordings DIR [DIR ...] --log trials.csv --out runs/weight_test_report
    synth   python scripts/next_weight_test.py synth --source EPISODE.npz --arm left \\
                --mass-g 775 --plant PLANT.mjb --out runs/synthetic_weight
            Copies one recording and adds the torque a hanging weight would add, so the
            whole score step can be checked without the robot.

Weight recordings are never exported on the Trajectory page: that export records
"no contact" and writes a free-motion training folder. score reads the raw log
(<record>/replay/next_raw) and aligns it into its own output folder instead.

Timing. The hold starts when the commanded pose stops changing; score finds that
in the recording. The weight goes on and comes off at fixed times after it
(8 s and 23 s unless the hold plan or the options say otherwise), and 3 s on each
side of both moments are left out, so a hand that is a second or two late does
not matter. Three windows are scored: before the weight, with it, and after it.
The motor torque is only used to cross-check the timing, because static friction
can carry part of the load and can keep the torque up after the weight is gone.

Joint coordinates are used as recorded. Hardware recordings run the wrist on the
flipped branch (J5 half a turn, J6/J7 mirrored); the model evaluated at those
angles is the pose the robot is in.

The trial log is a CSV with one row per weight recording:
    recording,arm,mass_g,t_on,t_off,notes
    20261210_101500_000_record,left,765,,,bag + bottle 1
`recording` matches the record folder name (or any part of the path), arm is
left or right, mass_g is everything that hangs (bag included). t_on / t_off
(seconds from the start of the recording) are only needed when the weight did
not go on and off at the planned times.
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HISTORY = 50
MOVE_THR = .003            # rad/s: a joint counts as moving above this
G = 9.81
STILL_STEP_RAD = 1e-6      # commanded change per sample below this is a hold (wire resolution 5e-8)
HANG_AFTER_S, REMOVE_AFTER_S, GUARD_S = 8., 23., 3.
LOADED_NM, MOTOR_STEP_NM = 1.5, 1.   # joints below these are left out of the gain and of the kept share
LIFT_JOINT = 'maver_x4_asm_URDF_joint_1'
VARIANTS = {
    'A_error': dict(inputs=('q', 'qd', 'err'), target='direct', label='A: [q, q̇, q_cmd − q]'),
    'B_qv': dict(inputs=('q', 'qd'), target='direct', label='B: [q, q̇]'),
    'C_dir_res': dict(inputs=('q', 'qd', 'ld'), target='residual', label='C: [q, q̇, direction], gravity + residual'),
}
COLORS = {'A_error': '#f47230', 'B_qv': '#257de0', 'C_dir_res': '#00b894'}
EXTRA_COLORS = ['#8e44ad', '#c0392b', '#7f8c8d', '#b7950b']
ARMS = {'left': slice(0, 7), 'right': slice(7, 14)}
KEYS = ('time_s', 'joint_names', 'q', 'qdot', 'tau_motor', 'q_cmd')


# ----------------------------------------------------------------------------- data

def find_episodes(paths, skip=()):
    found = []
    for path in map(Path, paths):
        if path.is_file() and path.suffix == '.npz':
            found.append(path)
        elif path.is_dir():
            found += sorted(path.rglob('*.npz'))
    out = []
    for p in found:
        p = p.resolve()
        if any(s in p.parents for s in skip):
            continue
        with np.load(p, allow_pickle=False) as z:
            if all(k in z.files for k in KEYS):
                out.append(p)
    return out


def find_metadata(npz):
    for candidate in (npz.parent/'metadata.json', npz.parent.parent/'next_raw'/'metadata.json',
                      npz.parent.parent/'metadata.json'):
        if candidate.is_file():
            return json.loads(candidate.read_text()), candidate
    return {}, None


def record_name(npz):
    for parent in npz.parents:
        if parent.name not in ('training', 'replay', 'plant', ''):
            return parent.name
    return npz.stem


def planner_spec(meta):
    plan = meta.get('plan') if isinstance(meta.get('plan'), dict) else {}
    planner = plan.get('planner') if isinstance(plan.get('planner'), dict) else {}
    return plan, planner, (planner.get('parameters') or meta.get('trajectory_spec') or {})


def wrist_branch(meta):
    """offset and sign with q_recorded = q_planned * sign + offset, for checking a recording against its plan."""
    _, planner, _ = planner_spec(meta)
    offset, sign = np.zeros(14), np.ones(14)
    if meta.get('backend') == 'simulation' or 'j5_offset_rad' not in planner:
        return offset, sign, 'planned'
    j5 = planner['j5_offset_rad']
    offset[4], offset[11] = j5[0], j5[1]
    if planner.get('preserve_tool_axes_after_j5'):
        sign[[5, 6, 12, 13]] = -1.
    return offset, sign, 'flipped'


def load_recording(npz, name=None):
    npz = Path(npz)
    meta, meta_path = find_metadata(npz)
    with np.load(npz, allow_pickle=False) as z:
        names = [str(n) for n in z['joint_names']]
        t = z['time_s'].astype(float)
        q, qd, tau, qc = (z[k].astype(float) for k in ('q', 'qdot', 'tau_motor', 'q_cmd'))
    if len(names) != 14:
        raise ValueError(f'{npz}: expected 14 arm joints')
    plan, _, spec = planner_spec(meta)
    offset, sign, branch = wrist_branch(meta)
    initial = np.asarray(spec.get('initial_joint_state', []), float)
    lift = plan.get('lift_measured_m') or plan.get('lift_plan_m') or (float(initial[0]) if initial.size == 15 else .3)
    if initial.size == 15 and branch == 'flipped':
        # The recording starts at plan time episode_start_s; compare with the plan at that moment.
        err = np.abs((q[0] - offset)*sign - planned_q(spec, plan.get('episode_start_s', 0.))[1:]).max()
        if err > .15:
            raise ValueError(f'{npz}: wrist branch check failed (max {err:.2f} rad from the plan); '
                             'the J5 offset in the metadata does not match these joints')
    return dict(path=npz, name=name or record_name(npz), meta=meta, meta_path=meta_path, joint_names=names, t=t - t[0],
                q=q, qd=qd, tau=tau, q_cmd=qc, lift=float(lift), branch=branch,
                hold=(spec.get('hold_test') or {}), plan=spec)


def planned_q(plan, time_s):
    """Planned 15-joint pose at a plan time, for the piecewise anchors only (good enough for a check)."""
    q = np.asarray(plan['initial_joint_state'], float).copy()
    for phase in plan.get('phases', []):
        if time_s >= phase['start_s'] + phase.get('transition_s', 5.):
            q = np.asarray(phase['anchor'], float)
    return q if time_s > 1.5 else np.asarray(plan['initial_joint_state'], float)


def weight_recordings(paths, cache, log=print):
    """Recordings to score: raw hardware logs are aligned into ``cache``; other episode files are used as they are.

    A hardware record folder is one with <record>/replay/next_raw. Its training folder, if somebody exported
    one on the page, is ignored.
    """
    sys.path.insert(0, str(ROOT/'src'))
    recs, handled = [], []
    for path in map(Path, paths):
        if not path.is_dir():
            continue
        for meta_path in sorted(path.rglob('next_raw/metadata.json')):
            raw = meta_path.parent
            if (raw.parent/'next_data.npz').is_file() or not (raw/'events.jsonl.gz').is_file():
                continue                                  # a simulated episode: its next_data.npz is found below
            record = raw.parent.parent if raw.parent.name == 'replay' else raw.parent
            handled.append(raw.parent.resolve())
            target = Path(cache)/record.name
            try:
                if not (target/'quality.json').is_file():
                    from hexfellow_deploy.next.events import export_episode
                    if target.exists():
                        shutil.rmtree(target)
                    export_episode(raw, target)
                    shutil.copyfile(meta_path, target/'metadata.json')
                quality = json.loads((target/'quality.json').read_text())
                if not quality['episodes']:
                    raise ValueError('the recording failed the time alignment check')
                longest = max(quality['episodes'], key=lambda row: row['samples'])
                if len(quality['episodes']) > 1:
                    log(f'{record.name}: {len(quality["episodes"])} valid segments (a feedback gap); '
                        f'using the longest, {longest["samples"]/100:.1f} s')
                recs.append(load_recording(target/longest['path'], name=record.name))
            except Exception as error:
                log(f'skip {record.name}: {type(error).__name__}: {error}')
    for npz in find_episodes(paths, skip=handled + [Path(cache).resolve()]):
        try:
            recs.append(load_recording(npz))
        except Exception as error:
            log(f'skip {npz}: {type(error).__name__}: {error}')
    return recs


def last_direction(qd):
    d, cur = np.zeros_like(qd), np.zeros(qd.shape[1])
    for k in range(len(qd)):
        moving = np.abs(qd[k]) > MOVE_THR
        cur[moving] = np.sign(qd[k, moving]); d[k] = cur
    return d


# ----------------------------------------------------------------------------- MuJoCo

class Plant:
    def __init__(self, path, joint_names, hang='j7', hang_offset_m=(0., 0.)):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_binary_path(str(path))
        self.d = mujoco.MjData(self.m)
        key = next((i for i in range(self.m.nkey) if self.m.key(i).name == 'initial'), 0 if self.m.nkey else None)
        if key is not None:
            mujoco.mj_resetDataKeyframe(self.m, self.d, key)
        self.base = self.d.qpos.copy()
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in joint_names])
        self.dadr = np.array([self.m.joint(n).dofadr[0] for n in joint_names])
        self.lift = self.m.joint(LIFT_JOINT).qposadr[0]
        self.sites = {arm: self.m.site(f'{arm}_tcp').id for arm in ARMS}
        self.j7 = {arm: self.m.joint(joint_names[ARMS[arm].stop - 1]).id for arm in ARMS}
        if hang not in ('j7', 'tcp') or len(hang_offset_m) != 2 or (hang == 'tcp' and any(hang_offset_m)):
            raise ValueError('The hang point is j7 (with an optional offset along and away from its axis) or tcp')
        self.hang, self.hang_offset_m = hang, tuple(float(v) for v in hang_offset_m)

    def _set(self, q, lift):
        self.d.qpos[:] = self.base; self.d.qpos[self.lift] = lift; self.d.qpos[self.qadr] = q
        self.d.qvel[:] = 0.; self.d.qacc[:] = 0.

    def gravity(self, Q, lift):
        out = np.zeros_like(Q)
        for k, q in enumerate(Q):
            self._set(q, lift); self.mj.mj_inverse(self.m, self.d); out[k] = self.d.qfrc_inverse[self.dadr]
        return out

    def hang_point(self, arm):
        """World position of the hang point at the pose last set (kinematics done)."""
        tcp = self.d.site_xpos[self.sites[arm]]
        if self.hang == 'tcp':
            return tcp.copy()
        anchor, axis = self.d.xanchor[self.j7[arm]], self.d.xaxis[self.j7[arm]]
        reach = tcp - anchor
        along = reach @ axis
        radial = reach - along*axis                       # from the J7 axis towards the model's fingertips
        return (anchor + self.hang_offset_m[0]*np.sign(along)*axis
                + self.hang_offset_m[1]*radial/np.linalg.norm(radial))

    def jacobian(self, q, lift, arm):
        """3 x 7 translational Jacobian of the arm's hang point, which moves with the link after J7."""
        self._set(q, lift); self.mj.mj_kinematics(self.m, self.d); self.mj.mj_comPos(self.m, self.d)
        jac = np.zeros((3, self.m.nv))
        self.mj.mj_jac(self.m, self.d, jac, None, self.hang_point(arm), self.m.jnt_bodyid[self.j7[arm]])
        return jac[:, self.dadr[ARMS[arm]]]

    def hang_text(self):
        if self.hang == 'tcp':
            return "fingertip centre of the model's gripper"
        along, radial = self.hang_offset_m
        return 'J7 axis' + (f', {along*100:+.1f} cm along it and {radial*100:+.1f} cm away from it' if along or radial else '')


# ----------------------------------------------------------------------------- models

def features(rec, arm, inputs):
    s = ARMS[arm]
    parts = {'q': rec['q'][:, s], 'qd': rec['qd'][:, s], 'err': (rec['q_cmd'] - rec['q'])[:, s]}
    if 'ld' in inputs:
        parts['ld'] = rec.setdefault('ld', last_direction(rec['qd']))[:, s]
    return np.concatenate([parts[k] for k in inputs], axis=1)


def target(rec, arm, kind):
    s = ARMS[arm]
    return rec['tau'][:, s] - (rec['g'][:, s] if kind == 'residual' else 0.)


def make_net(n_in):
    import torch
    from torch import nn

    class ArmNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, 128, num_layers=2, batch_first=True, dropout=.1)
            self.head = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Dropout(.1), nn.Linear(256, 7))

        def forward(self, x):
            return self.head(self.lstm(x)[0][:, -1])
    return ArmNet()


def windows(x, history=HISTORY):
    return x.unfold(0, history, 1).permute(0, 2, 1)


def train_arm(recs, arm, cfg, epochs, seed, log):
    import torch
    from torch import nn
    torch.manual_seed(seed); np.random.seed(seed)
    feats = [features(r, arm, cfg['inputs']) for r in recs]
    ys = [target(r, arm, cfg['target']) for r in recs]
    cut = [int(len(f)*.8) for f in feats]          # last 20% of every recording is validation
    allf = np.concatenate([f[:c] for f, c in zip(feats, cut)]); ally = np.concatenate([y[:c] for y, c in zip(ys, cut)])
    norm = dict(xm=allf.mean(0), xs=allf.std(0) + 1e-6, ym=ally.mean(0), ys=ally.std(0) + 1e-6)

    def build(part):
        X, Y = [], []
        for f, y, c in zip(feats, ys, cut):
            f, y = (f[:c], y[:c]) if part == 'train' else (f[c-HISTORY+1:], y[c-HISTORY+1:])
            X.append(windows(torch.tensor((f - norm['xm'])/norm['xs'], dtype=torch.float32)))
            Y.append(torch.tensor((y[HISTORY-1:] - norm['ym'])/norm['ys'], dtype=torch.float32))
        return X, Y
    Xtr, Ytr = build('train'); Xva, Yva = build('val')
    index = [(r, k) for r, W in enumerate(Xtr) for k in range(len(W))]
    net = make_net(feats[0].shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(len(index)); t0 = time.time()
        for b in range(0, len(perm), 256):
            sel = [index[j] for j in perm[b:b+256]]
            loss = nn.functional.mse_loss(net(torch.stack([Xtr[r][k] for r, k in sel])),
                                          torch.stack([Ytr[r][k] for r, k in sel]))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(np.mean([nn.functional.mse_loss(net(X), Y).item() for X, Y in zip(Xva, Yva)]))
        log(f'  {arm} epoch {ep+1}: validation {vl:.4f} ({time.time()-t0:.0f} s)')
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    return best_state, {k: v.tolist() for k, v in norm.items()}, best


def predict_free(model_dir, variant, rec, arm):
    """Predicted free-motion torque for one arm (NaN for the first HISTORY-1 samples)."""
    import torch
    saved = torch.load(model_dir/f'{variant}_{arm}.pt', weights_only=True)
    cfg = saved['config']
    norm = {k: np.asarray(v) for k, v in saved['norm'].items()}
    f = features(rec, arm, cfg['inputs'])
    net = make_net(f.shape[1]); net.load_state_dict(saved['state']); net.eval()
    with torch.no_grad():
        W = windows(torch.tensor((f - norm['xm'])/norm['xs'], dtype=torch.float32))
        out = np.concatenate([net(W[a:a+4096]).numpy() for a in range(0, len(W), 4096)])*norm['ys'] + norm['ym']
    pred = np.full((len(f), 7), np.nan); pred[HISTORY-1:] = out
    if cfg['target'] == 'residual':
        pred += rec['g'][:, ARMS[arm]]
    return pred


def trained_estimator(model_dir, variant):
    return lambda rec: np.concatenate([predict_free(model_dir, variant, rec, arm) for arm in ARMS], axis=1)


def checkpoint_estimator(path, plant_path=None):
    """A NEXT checkpoint from hexfellow_deploy.next.train_suite (schema 1 to 6), on the recorded joint angles.

    Schema 6 predicts motor torque minus gravity and needs the plant it was trained with.
    """
    import torch
    sys.path.insert(0, str(ROOT/'src'))
    from hexfellow_deploy.next.checkpoint import load_estimator, make_features
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    gravity = None
    if isinstance(checkpoint, dict) and checkpoint.get('schema_version') == 6:
        if not plant_path:
            raise SystemExit(f'{path} predicts motor torque minus gravity: give --plant')
        from hexfellow_deploy.next.gravity import PlantGravity
        gravity = PlantGravity(plant_path, checkpoint.get('joint_names') or [])
    model, mean, scale, order = load_estimator(checkpoint, gravity)
    history, names = int(checkpoint['history']), list(checkpoint['joint_names'])

    def predict(rec):
        if rec['joint_names'] != names:
            raise ValueError(f'{path}: the checkpoint was trained on other joints than {rec["name"]}')
        x = (torch.from_numpy(make_features(rec['q'], rec['qd'], rec['q_cmd'], order)) - mean)/scale
        W = windows(x, history)
        with torch.inference_mode():
            out = np.concatenate([model(W[a:a+2048]).numpy() for a in range(0, len(W), 2048)])
        pred = np.full((len(x), 14), np.nan); pred[history-1:] = out
        return pred
    return predict


def cmd_train(args):
    import torch
    torch.set_num_threads(args.threads)
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    paths = find_episodes(args.free_motion)
    if not paths:
        raise SystemExit(f'No recordings with q, qdot, tau_motor, q_cmd found under {args.free_motion}')
    recs = [load_recording(p) for p in paths]
    loaded = [r['name'] for r in recs if r['hold'].get('contains_external_load')]
    if loaded:
        raise SystemExit('These are weight recordings, not free motion; they are never training data: ' + ', '.join(loaded))
    plant = Plant(args.plant, recs[0]['joint_names'])
    for r in recs:
        r['g'] = plant.gravity(r['q'], r['lift'])
    logf = open(out/'train_log.txt', 'a')

    def log(msg):
        print(msg, flush=True); logf.write(msg + '\n'); logf.flush()
    log(f'{len(recs)} free-motion recordings, {sum(len(r["t"]) for r in recs)/100/60:.1f} min: '
        + ', '.join(r['name'] for r in recs))
    index = out/'models.json'
    previous = json.loads(index.read_text()) if index.is_file() else {}
    variants, summary = dict(previous.get('variants', {})), dict(previous.get('best_validation_loss', {}))
    for variant in args.variants:
        cfg = VARIANTS[variant]
        for arm in ARMS:
            log(f'{variant} {arm}')
            state, norm, best = train_arm(recs, arm, cfg, args.epochs, args.seed, log)
            torch.save(dict(state=state, norm=norm, config=cfg, variant=variant, arm=arm), out/f'{variant}_{arm}.pt')
            summary[f'{variant}_{arm}'] = best
        variants[variant] = cfg
    index.write_text(json.dumps(dict(
        variants=variants, history=HISTORY, move_threshold=MOVE_THR,
        plant=str(Path(args.plant).resolve()), training_recordings=[str(r['path']) for r in recs],
        best_validation_loss=summary), indent=1))
    log(f'Saved models to {out}')


# ----------------------------------------------------------------------------- scoring

def still_window(rec, min_s=10.):
    """Longest stretch where every commanded joint is constant (the hold)."""
    still = np.r_[False, np.all(np.abs(np.diff(rec['q_cmd'], axis=0)) < STILL_STEP_RAD, axis=1)]
    best, start = (0, 0), None
    for k, s in enumerate(np.r_[still, False]):
        if s and start is None:
            start = k - 1                      # sample k repeats k-1: the constant stretch starts there
        elif not s and start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    if (best[1] - best[0]) / 100. < min_s:
        raise ValueError(f'{rec["name"]}: no still window of {min_s:.0f} s found')
    return best[0], min(best[1], len(rec['t']))


def score_windows(rec, row, schedule):
    """Sample ranges (start, end) before, with and after the weight, and where the times came from."""
    a, b = still_window(rec)
    hold = rec['hold']
    hang, remove, guard = (schedule.get(k) if schedule.get(k) is not None else hold.get(k, default)
                           for k, default in (('hang_after_still_s', HANG_AFTER_S), ('remove_after_still_s', REMOVE_AFTER_S),
                                              ('guard_s', GUARD_S)))
    if row.get('t_on') and row.get('t_off'):
        on, off, source = int(round(float(row['t_on'])*100)), int(round(float(row['t_off'])*100)), 'log'
    else:
        on, off, source = a + int(round(hang*100)), a + int(round(remove*100)), 'schedule'
    g = int(round(guard*100))
    spans = dict(pre=(a + 100, on - g), loaded=(on + g, off - g), post=(off + g, b - 50))
    for key, what in (('pre', 'before the weight'), ('loaded', 'with the weight')):
        lo, hi = spans[key]
        if lo < a or hi > b or hi - lo < 100:
            raise ValueError(f'{rec["name"]}: less than 1 s {what} inside the hold (hold {a/100:.1f}-{b/100:.1f} s, '
                             f'weight on {on/100:.1f}-{off/100:.1f} s, guard {guard:.1f} s)')
    if spans['post'][1] - spans['post'][0] < 100:
        spans['post'] = None
    return spans, (on, off, a, b), source


def check_timing(rec, arm, mass_kg, plant, idx, fraction, guard_s):
    """Compare the planned times with the step in motor torque. Returns notes; never decides the windows."""
    on, off, a, b = idx
    s = ARMS[arm]
    u = -(plant.jacobian(rec['q'][(a + b)//2], rec['lift'], arm).T @ np.array([0., 0., -G]))   # per kg
    base = np.median(rec['tau'][a+50:a+250, s], axis=0)
    kg = (rec['tau'][a:b, s] - base) @ u / (u @ u)
    k = 25
    smooth = np.array([np.median(kg[max(0, i-k):i+k+1]) for i in range(len(kg))])
    above = smooth > fraction*mass_kg

    def first_run(mask, begin):
        run = 0
        for i in range(begin, len(mask)):
            run = run + 1 if mask[i] else 0
            if run >= 100:
                return i - 99
        return None
    seen_on = first_run(above, 0)
    if seen_on is None:
        return [f'the motor torque never rose by {fraction:.0%} of the weight: check the timing, '
                'or static friction is carrying the load']
    notes = []
    if abs(a + seen_on - on) > guard_s*100:
        notes.append(f'the motor torque rose at {(a + seen_on)/100:.1f} s, not near {on/100:.1f} s: put t_on / t_off in the log')
    seen_off = first_run(~above, seen_on + 100)
    if seen_off is None:
        notes.append('the motor torque stayed up after the weight came off (friction hysteresis)')
    elif abs(a + seen_off - off) > guard_s*100:
        notes.append(f'the motor torque fell at {(a + seen_off)/100:.1f} s, not near {off/100:.1f} s: put t_on / t_off in the log')
    return notes


def truth_torque(rec, arm, mass_kg, plant, on, off):
    truth = np.zeros((len(rec['t']), 7))
    F = np.array([0., 0., -mass_kg*G])
    for k in range(max(on, 0), min(off, len(truth))):
        truth[k] = -(plant.jacobian(rec['q'][k], rec['lift'], arm).T @ F)
    return truth


def ratio(x, y, floor):
    """x / y per joint where |y| is at least floor, else None."""
    return [float(a/b) if abs(b) >= floor else None for a, b in zip(x, y)]


def mean_of(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def score_one(rec, row, plant, estimators, schedule=None, fraction=.5):
    """Score one weight recording. ``estimators`` maps a name to a function rec -> predicted free torque (N, 14)."""
    arm, mass_kg = row['arm'], float(row['mass_g'])/1000.
    spans, idx, source = score_windows(rec, row, schedule or {})
    on, off, a, b = idx
    notes = check_timing(rec, arm, mass_kg, plant, idx, fraction, (spans['loaded'][0] - on)/100.)
    if spans['post'] is None:
        notes.append('less than 1 s after the weight came off: no "after" window')
    rec['g'] = plant.gravity(rec['q'], rec['lift'])
    truth = truth_torque(rec, arm, mass_kg, plant, on, off)
    s, other = ARMS[arm], ARMS['right' if arm == 'left' else 'left']
    pre, loaded = slice(*spans['pre']), slice(*spans['loaded'])
    post = slice(*spans['post']) if spans['post'] else None
    J = plant.jacobian(np.median(rec['q'][loaded], axis=0), rec['lift'], arm)
    formula = truth[loaded].mean(0)
    # Second ground truth from the measurement itself: motor torque with the weight minus before it.
    motor_step = rec['tau'][loaded][:, s].mean(0) - rec['tau'][pre][:, s].mean(0)
    motor_after = (rec['tau'][post][:, s].mean(0) - rec['tau'][pre][:, s].mean(0)) if post else None
    measured = ratio(motor_step, formula, LOADED_NM)
    error = np.abs(rec['q_cmd'] - rec['q'])[loaded][:, s].max(0)        # how close the weight came to the tracking limit
    result = dict(recording=rec['name'], arm=arm, mass_g=float(row['mass_g']), hang_point=plant.hang_text(),
                  pose=rec['hold'].get('pose', ''),
                  approach=rec['hold'].get('approach', ''), t_on=on/100, t_off=off/100, times_from=source,
                  still_window_s=[a/100, b/100], windows_s={k: ([v[0]/100, v[1]/100] if v else None) for k, v in spans.items()},
                  truth_J1_7=formula.tolist(), motor_step_J1_7=motor_step.tolist(),
                  motor_after_J1_7=None if motor_after is None else motor_after.tolist(),
                  measured_vs_formula_J1_7=measured, measured_vs_formula=mean_of(measured),
                  motor_after_vs_formula=None if motor_after is None else mean_of(ratio(motor_after, formula, LOADED_NM)),
                  tracking_error_loaded_J1_7=error.tolist(),
                  largest_tracking_error=dict(rad=float(error.max()), joint=f'J{int(error.argmax()) + 1}'),
                  timing_notes=notes, models={})
    series = {}
    for name, predict in estimators.items():
        ext = rec['tau'] - predict(rec)
        if not np.isfinite(ext[pre]).all() or not np.isfinite(ext[loaded]).all():
            raise ValueError(f'{rec["name"]}: {name} has no estimate in the scored windows')
        series[name] = ext
        e = ext[:, s]
        step = e[loaded].mean(0) - e[pre].mean(0)
        after = (e[post].mean(0) - e[pre].mean(0)) if post else None
        gain, kept = ratio(step, formula, LOADED_NM), ratio(step, motor_step, MOTOR_STEP_NM)
        F_hat = -np.linalg.lstsq(J.T, step, rcond=None)[0]
        F_raw = -np.linalg.lstsq(J.T, e[loaded].mean(0), rcond=None)[0]
        result['models'][name] = dict(
            joints={f'J{j+1}': dict(load_nm=float(formula[j]), step_nm=float(step[j]), gain=gain[j], kept_of_motor_step=kept[j],
                                    before_mean_nm=float(e[pre, j].mean()), before_rms_nm=float(np.sqrt(np.mean(e[pre, j]**2))),
                                    after_nm=None if after is None else float(after[j]),
                                    rmse_loaded_nm=float(np.sqrt(np.mean((e[loaded, j] - e[pre, j].mean() - truth[loaded, j])**2))))
                    for j in range(7)},
            gain=mean_of(gain), kept_of_motor_step=mean_of(kept),
            force_N=dict(true=[0., 0., -mass_kg*G], estimated=F_hat.tolist(), vertical_ratio=float(F_hat[2]/(-mass_kg*G)),
                         vertical_ratio_without_baseline=float(F_raw[2]/(-mass_kg*G))),
            false_rms_J1_4=float(np.sqrt(np.mean(e[pre][:, :4]**2))),
            after_vs_formula=None if after is None else mean_of(ratio(after, formula, LOADED_NM)),
            other_arm_step_J1_4=float(np.sqrt(np.mean((ext[loaded][:, other][:, :4].mean(0) - ext[pre][:, other][:, :4].mean(0))**2))))
    return result, truth, series, idx


def color_of(name, order):
    return COLORS.get(name) or EXTRA_COLORS[[n for n in order if n not in COLORS].index(name) % len(EXTRA_COLORS)]


def plot_trial(rec, res, truth, series, idx, path, labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    on, off, a, b = idx
    s = ARMS[res['arm']]
    t = rec['t']
    lo, hi = max(a - 300, 0), min(b + 100, len(t))
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), dpi=120, sharex=True)
    for j, ax in enumerate(axes.ravel()):
        for key, span in res['windows_s'].items():
            if span:
                ax.axvspan(span[0], span[1], color='#e4e4e4' if key == 'loaded' else '#f4f4f4', zorder=0)
        ax.plot(t[lo:hi], truth[lo:hi, j], color='#191919', lw=2, label='Truth (weight)')
        for name in series:
            ax.plot(t[lo:hi], series[name][lo:hi, s][:, j], color=color_of(name, list(series)), lw=1.3, label=labels[name])
        ax.set_title(f'{res["arm"]} J{j+1} (load {res["truth_J1_7"][j]:+.1f} Nm, motor step {res["motor_step_J1_7"][j]:+.1f} Nm)',
                     loc='left', fontsize=10)
        ax.grid(color='#ececec'); [ax.spines[k].set_visible(False) for k in ('top', 'right')]
        if j >= 2:
            ax.set_xlabel('Time (s)')
        if j % 2 == 0:
            ax.set_ylabel('External torque (Nm)')
    axes[0, 0].legend(fontsize=8, frameon=False, loc='best')
    fig.suptitle(f'{res["recording"]} · {res["pose"]} {res["approach"]} · {res["mass_g"]:.0f} g on the {res["arm"]} '
                 f'arm · shaded: scored windows before, with and after the weight (times from the {res["times_from"]})',
                 fontsize=10, x=.02, ha='left')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_summary(results, names, labels, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=120)
    panels = (('gain', 'Estimated step / true torque\n(grey dashes: motor torque step / true torque, per trial)'),
              ('kept_of_motor_step', 'Estimated step / motor torque step\n(1 = none of the load predicted away)'),
              ('false_rms_J1_4', 'Estimate before the weight\n(still, J1–J4, RMS Nm)'))
    for ax, (key, title) in zip(axes, panels):
        for k, name in enumerate(names):
            v = [r['models'][name][key] for r in results if r['models'][name][key] is not None]
            ax.bar(k, np.mean(v) if v else 0, color=color_of(name, names), zorder=2)
            ax.plot([k]*len(v), v, 'o', ms=3, color='#191919', zorder=3)
        if key != 'false_rms_J1_4':
            ax.axhline(1, color='#999', lw=1, ls='--')
        if key == 'gain':
            for r in results:
                if r['measured_vs_formula'] is not None:
                    ax.plot([-.5, len(names) - .5], [r['measured_vs_formula']]*2, color='#bbbbbb', lw=.8, ls=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(names)), [labels[n].split(':')[0] for n in names])
        ax.set_title(title, loc='left', fontsize=10)
        ax.grid(color='#ececec', zorder=0); [ax.spines[k].set_visible(False) for k in ('top', 'right')]
    fig.tight_layout(); fig.savefig(out/'summary.png'); plt.close(fig)


def read_log(path):
    rows = []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or '').strip() for k, v in row.items() if k}
            if not row.get('recording'):
                continue
            if row.get('arm') not in ARMS:
                raise SystemExit(f'{path}: arm must be left or right (row {row})')
            if bool(row.get('t_on')) != bool(row.get('t_off')):
                raise SystemExit(f'{path}: give both t_on and t_off, or neither (row {row})')
            float(row['mass_g'])
            rows.append(row)
    return rows


def fmt(value, digits=2):
    return '–' if value is None else f'{round(value, digits) + 0.:.{digits}f}'      # + 0.: no "-0.00"


def write_report(results, skipped, names, labels, out):
    (out/'metrics.json').write_text(json.dumps(dict(trials=results, skipped=skipped), indent=1))
    short = {n: labels[n].split(':')[0] for n in names}
    where = f' ({results[0]["hang_point"]})' if results else ''
    lines = ['# Known-weight test', '', f'{len(results)} trials. The weight is a known vertical force at the hang point'
             f'{where}; the true joint torque is -J^T F.', '']
    if results:
        lines += ['| model | estimated step / true torque | estimated step / motor torque step | estimated / true vertical force '
                  '| estimate before the weight (J1–J4 RMS, Nm) | other arm, step (J1–J4, Nm) |', '|---|---|---|---|---|---|']
        for name in names:
            col = lambda key: mean_of([r['models'][name][key] for r in results])
            force = mean_of([r['models'][name]['force_N']['vertical_ratio'] for r in results])
            lines.append(f'| {labels[name]} | {fmt(col("gain"))} | {fmt(col("kept_of_motor_step"))} | {fmt(force)} | '
                         f'{fmt(col("false_rms_J1_4"))} | {fmt(col("other_arm_step_J1_4"))} |')
        lines += ['', 'How to read it. Every step is "with the weight" minus "before the weight" in the same recording, '
                  f'on joints the weight loads by at least {LOADED_NM} Nm.',
                  '- Motor torque step / true torque (per trial below) is what any estimator can reach. Static friction '
                  'carries part of the load, so it is often below 1 and depends on the approach direction: average the two '
                  'approaches of a pose. Away from 1 after averaging means the reported motor torque is scaled, or the '
                  'weight did not hang where the truth assumes.',
                  '- Estimated step / motor torque step is what the model did with the torque that reached the motor: '
                  '1 keeps all of it as external torque, 0 predicts it away.',
                  '- "after" is what stayed once the weight was off, as a share of the true torque. When the motor torque '
                  'shows the same, it is friction hysteresis and not model error.', '']
        pairs = {}
        for r in results:
            if r['approach']:
                pairs.setdefault((r['pose'], r['arm'], r['mass_g']), {}).setdefault(r['approach'], []).append(r)
        pairs = {key: by for key, by in pairs.items() if len(by) > 1}
        if pairs:
            lines += ['Both approach directions of a pose (each direction, then their mean):', '',
                      '| pose | arm | mass (g) | motor step / true torque | '
                      + ' | '.join(f'{short[n]} step / true' for n in names) + ' |', '|' + '---|'*(4 + len(names))]
            for (pose, arm, mass), by in pairs.items():
                motor = {k: mean_of([r['measured_vs_formula'] for r in v]) for k, v in sorted(by.items())}
                model = [mean_of([mean_of([r['models'][n]['gain'] for r in v]) for v in by.values()]) for n in names]
                lines.append(f'| {pose} | {arm} | {mass:.0f} | ' + ', '.join(f'{k} {fmt(v)}' for k, v in motor.items())
                             + f'; mean {fmt(mean_of(list(motor.values())))} | ' + ' | '.join(fmt(v) for v in model) + ' |')
            lines.append('')
        lines += ['Per trial:', '',
                  '| recording | pose | approach | arm | mass (g) | weight on (s) | largest tracking error with the weight (rad) '
                  '| motor step / true | motor after / true | '
                  + ' | '.join(f'{short[n]} step / true' for n in names) + ' | notes |', '|' + '---|'*(10 + len(names))]
        for r in results:
            notes = '; '.join(r['timing_notes'] + ([r['notes']] if r.get('notes') else []))
            lines.append(f'| {r["recording"]} | {r["pose"]} | {r["approach"]} | {r["arm"]} | {r["mass_g"]:.0f} | '
                         f'{r["t_on"]:.1f}–{r["t_off"]:.1f} ({r["times_from"]}) | '
                         f'{r["largest_tracking_error"]["rad"]:.3f} ({r["largest_tracking_error"]["joint"]}) | '
                         f'{fmt(r["measured_vs_formula"])} | '
                         f'{fmt(r["motor_after_vs_formula"])} | ' + ' | '.join(fmt(r['models'][n]['gain']) for n in names)
                         + f' | {notes} |')
    if skipped:
        lines += ['', 'Not scored:', ''] + [f'- {row["recording"]}: {row["reason"]}' for row in skipped]
    (out/'report.md').write_text('\n'.join(lines) + '\n')
    return lines


def cmd_score(args):
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    estimators, labels, plant_path = {}, {}, args.plant
    if args.models:
        models = json.loads((args.models/'models.json').read_text())
        plant_path = plant_path or models['plant']
        for v in models['variants']:
            if v in VARIANTS:
                estimators[v], labels[v] = trained_estimator(args.models, v), VARIANTS[v]['label']
    for item in args.checkpoint or []:
        name, _, path = item.partition('=')
        if not name or not path or name in estimators:
            raise SystemExit(f'--checkpoint needs NAME=PATH with a new name, got {item!r}')
        estimators[name], labels[name] = checkpoint_estimator(Path(path), plant_path), f'{name}: {Path(path).parent.name}/{Path(path).name}'
    if not estimators:
        raise SystemExit('Nothing to score: give --models and/or --checkpoint NAME=PATH')
    if not plant_path:
        raise SystemExit('--plant is needed when no --models folder names one')
    recs = weight_recordings(args.recordings, out/'aligned')
    if not recs:
        raise SystemExit(f'No recordings found under {args.recordings}')
    plant = Plant(plant_path, recs[0]['joint_names'], args.hang, args.hang_offset_m)
    schedule = dict(hang_after_still_s=args.hang_after, remove_after_still_s=args.remove_after, guard_s=args.guard)
    names, results, skipped = list(estimators), [], []
    for row in read_log(args.log):
        match = [r for r in recs if row['recording'] in str(r['path']) or row['recording'] in r['name']]
        try:
            if len(match) != 1:
                raise ValueError(f'{len(match)} matching recordings')
            rec = match[0]
            res, truth, series, idx = score_one(rec, row, plant, estimators, schedule, args.detect_fraction)
            res['notes'] = row.get('notes', '')
            plot_trial(rec, res, truth, series, idx, out/f'trial_{len(results) + 1:02d}_{rec["name"]}.png', labels)
            results.append(res)
            print(f'{rec["name"]}: {res["arm"]} {res["mass_g"]:.0f} g, weight on {res["t_on"]:.1f}-{res["t_off"]:.1f} s '
                  f'({res["times_from"]}); largest tracking error {res["largest_tracking_error"]["rad"]:.3f} rad '
                  f'({res["largest_tracking_error"]["joint"]}); motor step / true {fmt(res["measured_vs_formula"])}; '
                  + ', '.join(f'{short} {fmt(res["models"][n]["gain"])}' for n, short in ((n, labels[n].split(":")[0]) for n in names))
                  + ''.join(f'\n  note: {note}' for note in res['timing_notes']), flush=True)
        except Exception as error:
            skipped.append(dict(recording=row['recording'], reason=f'{type(error).__name__}: {error}'))
            print(f'skip {row["recording"]}: {skipped[-1]["reason"]}', flush=True)
        write_report(results, skipped, names, labels, out)      # after every trial: a later failure loses nothing
    if not results:
        raise SystemExit('Nothing scored')
    plot_summary(results, names, labels, out)
    print('\n' + '\n'.join(write_report(results, skipped, names, labels, out)))
    print(f'\nReport, plots and metrics.json in {out}')


# ----------------------------------------------------------------------------- synthetic dry run

def cmd_synth(args):
    rec = load_recording(args.source)
    plant = Plant(args.plant, rec['joint_names'], args.hang, args.hang_offset_m)
    a, _ = still_window(rec)
    on = int(round(args.t_on*100)) if args.t_on is not None else a + int(round(rec['hold'].get('hang_after_still_s', HANG_AFTER_S)*100))
    off = int(round(args.t_off*100)) if args.t_off is not None else a + int(round(rec['hold'].get('remove_after_still_s', REMOVE_AFTER_S)*100))
    if not 0 <= on < off <= len(rec['t']):
        raise SystemExit(f'The weight must go on and come off inside the recording (0-{len(rec["t"])/100:.1f} s), '
                         f'got {on/100:.1f}-{off/100:.1f} s')
    truth = truth_torque(rec, args.arm, args.mass_g/1000., plant, on, off)
    with np.load(args.source, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    added = np.zeros(data['tau_motor'].shape)
    added[:, ARMS[args.arm]] = truth*args.motor_fraction
    added[off:, ARMS[args.arm]] = truth[max(off - 1, 0)]*args.after_fraction
    data['tau_motor'] = data['tau_motor'] + added
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out/'episode_0000.npz', **data)
    if rec['meta_path']:
        shutil.copyfile(rec['meta_path'], args.out/'metadata.json')
    (args.out/'synthetic.json').write_text(json.dumps(dict(
        source=str(args.source), arm=args.arm, mass_g=args.mass_g, t_on=on/100, t_off=off/100,
        hang_point=plant.hang_text(), motor_fraction=args.motor_fraction, after_fraction=args.after_fraction), indent=1))
    print(f'Wrote {args.out/"episode_0000.npz"}: {args.mass_g:.0f} g on the {args.arm} arm ({plant.hang_text()}), '
          f'{on/100:.1f}-{off/100:.1f} s; '
          f'true torque J1-J4 {truth[on:off, :4].mean(0).round(2)} Nm, {args.motor_fraction:.0%} of it added to the motor torque')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train', help='Train the three estimators on free-motion recordings')
    t.add_argument('--free-motion', nargs='+', required=True, help='Folders or episode npz files (free motion only)')
    t.add_argument('--plant', type=Path, required=True, help='MuJoCo plant.mjb of this robot model')
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    t.add_argument('--epochs', type=int, default=30)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--threads', type=int, default=4)
    s = sub.add_parser('score', help='Score estimators on weight recordings')
    s.add_argument('--models', type=Path, help='Folder written by train')
    s.add_argument('--checkpoint', nargs='*', metavar='NAME=PATH', help='NEXT checkpoints (train_suite best.pt) to score as well')
    s.add_argument('--recordings', nargs='+', required=True, help='Weight-test record folders or episode npz files')
    s.add_argument('--log', type=Path, required=True, help='CSV: recording,arm,mass_g,t_on,t_off,notes')
    s.add_argument('--plant', type=Path, help='Defaults to the plant used for training')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--hang-after', type=float, help=f'Weight on, seconds after the hold starts (plan value, else {HANG_AFTER_S:g})')
    s.add_argument('--remove-after', type=float, help=f'Weight off, seconds after the hold starts (plan value, else {REMOVE_AFTER_S:g})')
    s.add_argument('--guard', type=float, help=f'Seconds left out on each side of both moments (plan value, else {GUARD_S:g})')
    s.add_argument('--detect-fraction', type=float, default=.5,
                   help='Timing cross-check: the motor torque should rise by this fraction of the weight')
    y = sub.add_parser('synth', help='Make a synthetic weight recording from an existing one (dry run)')
    y.add_argument('--source', type=Path, required=True, help='episode npz to copy')
    y.add_argument('--arm', choices=list(ARMS), required=True)
    y.add_argument('--mass-g', type=float, required=True)
    y.add_argument('--t-on', type=float, help='Seconds from the start of the recording (default: the planned time)')
    y.add_argument('--t-off', type=float)
    y.add_argument('--motor-fraction', type=float, default=1.,
                   help='Share of the load that reaches the motor torque (friction carries the rest)')
    y.add_argument('--after-fraction', type=float, default=0.,
                   help='Share that stays in the motor torque after removal (hysteresis)')
    y.add_argument('--plant', type=Path, required=True)
    y.add_argument('--out', type=Path, required=True)
    for parser in (s, y):
        parser.add_argument('--hang', choices=('j7', 'tcp'), default='j7',
                            help="Where the weight hangs: on the J7 axis (default) or at the model gripper's fingertip centre")
        parser.add_argument('--hang-offset-m', type=float, nargs=2, default=(0., 0.), metavar=('ALONG', 'RADIAL'),
                            help='With --hang j7: metres along the J7 axis towards the gripper, and away from the axis '
                                 "towards the model's fingertips")
    args = p.parse_args()
    {'train': cmd_train, 'score': cmd_score, 'synth': cmd_synth}[args.command](args)


if __name__ == '__main__':
    main()
