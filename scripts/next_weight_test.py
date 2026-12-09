"""Known-weight test for NEXT on the real HexFellow: train, score, and a synthetic dry run.

A weight of known mass hangs from one gripper while the robot holds a pose
(see collect_next_hold.py). The true external joint torque is then known from
geometry alone: tau_true = -J(q)^T F with F = (0, 0, -m g) at the gripper TCP,
in the NEXT convention tau_ext = tau_motor - tau_free.

Three estimators are compared, all trained only on free-motion recordings:
    A_error   inputs [q, qdot, q_cmd - q], predicts motor torque
    B_qv      inputs [q, qdot],            predicts motor torque
    C_dir_res inputs [q, qdot, last direction of each joint],
              predicts motor torque minus MuJoCo gravity g(q)
Each arm has its own LSTM (2 x 128, 50-sample history at 100 Hz).

Subcommands
    train   python scripts/next_weight_test.py train --free-motion DIR [DIR ...] \\
                --plant PLANT.mjb --out runs/weight_test_models
    score   python scripts/next_weight_test.py score --models runs/weight_test_models \\
                --recordings DIR [DIR ...] --log trials.csv --out runs/weight_test_report
    synth   python scripts/next_weight_test.py synth --source EPISODE.npz --arm left \\
                --mass-g 1000 --t-on 30 --t-off 45 --plant PLANT.mjb --out runs/synthetic_record
            Copies one recording and adds the torque a hanging weight would add, so the
            whole score step can be checked without the robot.

Recordings are found as episode_*.npz files (the Trajectory page's export writes
<record>/replay/training/episode_0000.npz). Their raw metadata
(<record>/replay/next_raw/metadata.json, or metadata.json next to the npz) gives
the hold pose, the lift height and the wrist branch. Hardware recordings run the
wrist on the flipped branch (gallery --flip-j5 --preserve-tool-axes: J5 + pi,
J6/J7 mirrored). For this robot model that branch is an exact symmetry of the
planned one (same TCP position, same gravity on J1-J5, J6/J7 torques mirrored), so
the script maps recordings back to the planned branch and checks them against the plan.

The trial log is a CSV with one row per weight recording:
    recording,arm,mass_g,t_on,t_off,notes
    20261210_101500_000_record,left,1234,,,bottle + strap
`recording` matches the record folder name (or any part of the path), arm is
left or right, mass_g is everything that hangs (strap included). t_on / t_off
(seconds from the start of the recording) are optional: leave them empty to
detect the hang automatically.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HISTORY = 50
MOVE_THR = .003            # rad/s: a joint counts as moving above this
G = 9.81
LIFT_JOINT = 'maver_x4_asm_URDF_joint_1'
VARIANTS = {
    'A_error': dict(inputs=('q', 'qd', 'err'), target='direct', label='A: [q, q̇, q_cmd − q]'),
    'B_qv': dict(inputs=('q', 'qd'), target='direct', label='B: [q, q̇]'),
    'C_dir_res': dict(inputs=('q', 'qd', 'ld'), target='residual', label='C: [q, q̇, direction], gravity + residual'),
}
COLORS = {'A_error': '#f47230', 'B_qv': '#257de0', 'C_dir_res': '#00b894'}
ARMS = {'left': slice(0, 7), 'right': slice(7, 14)}


# ----------------------------------------------------------------------------- data

def find_episodes(paths):
    found = []
    for path in map(Path, paths):
        if path.is_file() and path.suffix == '.npz':
            found.append(path)
        elif path.is_dir():
            found += sorted(path.rglob('*.npz'))
    out = []
    for p in found:
        with np.load(p, allow_pickle=False) as z:
            if all(k in z.files for k in ('time_s', 'joint_names', 'q', 'qdot', 'tau_motor', 'q_cmd')):
                out.append(p.resolve())
    if not out:
        raise SystemExit(f'No recordings with q, qdot, tau_motor, q_cmd found under {paths}')
    return out


def find_metadata(npz):
    for candidate in (npz.parent/'metadata.json', npz.parent.parent/'next_raw'/'metadata.json',
                      npz.parent.parent/'metadata.json'):
        if candidate.is_file():
            return json.loads(candidate.read_text()), candidate
    return {}, None


def record_name(npz):
    for parent in npz.parents:
        if parent.name.endswith('_record') or parent.name.startswith('episode_') or parent.name.startswith('r0'):
            return parent.name
    return npz.parent.name


def convention(meta):
    """Map a recording on the flipped wrist branch back to the planned one: q = sign * (q_recorded - offset)."""
    planner = (meta.get('plan') or {}).get('planner') or {}
    offset, sign = np.zeros(14), np.ones(14)
    if meta.get('backend') == 'simulation' or 'j5_offset_rad' not in planner:
        return offset, sign, 'model'
    j5 = planner['j5_offset_rad']
    offset[4], offset[11] = j5[0], j5[1]
    if planner.get('preserve_tool_axes_after_j5'):
        sign[[5, 6, 12, 13]] = -1.
    return offset, sign, 'sdk'


def load_recording(npz):
    meta, meta_path = find_metadata(npz)
    with np.load(npz, allow_pickle=False) as z:
        names = [str(n) for n in z['joint_names']]
        t = z['time_s'].astype(float)
        q, qd, tau, qc = (z[k].astype(float) for k in ('q', 'qdot', 'tau_motor', 'q_cmd'))
        valid = z['valid_mask'].astype(bool) if 'valid_mask' in z.files else np.ones(len(t), bool)
    if len(names) != 14:
        raise ValueError(f'{npz}: expected 14 arm joints')
    offset, sign, conv = convention(meta)
    q, qc = (q - offset)*sign, (qc - offset)*sign
    qd, tau = qd*sign, tau*sign
    plan = (meta.get('plan') or {}).get('planner', {}).get('parameters') or meta.get('trajectory_spec') or {}
    initial = np.asarray(plan.get('initial_joint_state', []), float)
    lift = (meta.get('plan') or {}).get('lift_measured_m') or (meta.get('plan') or {}).get('lift_plan_m') \
        or (float(initial[0]) if initial.size == 15 else .3)
    if initial.size == 15 and conv == 'sdk':
        # The recording starts at plan time episode_start_s; compare with the plan at that moment.
        err = np.abs(q[0] - planned_q(plan, (meta.get('plan') or {}).get('episode_start_s', 0.))[1:]).max()
        if err > .15:
            raise ValueError(f'{npz}: joint convention check failed (max {err:.2f} rad from the plan); '
                             'the SDK-to-model mapping in metadata does not match these joints')
    return dict(path=npz, name=record_name(npz), meta=meta, meta_path=meta_path, joint_names=names, t=t - t[0],
                q=q, qd=qd, tau=tau, q_cmd=qc, valid=valid, lift=float(lift), convention=conv,
                hold=(plan.get('hold_test') or {}), plan=plan)


def planned_q(plan, time_s):
    """Planned 15-joint pose at a plan time, for the piecewise anchors only (good enough for a check)."""
    q = np.asarray(plan['initial_joint_state'], float).copy()
    for phase in plan.get('phases', []):
        if time_s >= phase['start_s'] + phase.get('transition_s', 5.):
            q = np.asarray(phase['anchor'], float)
    return q if time_s > 1.5 else np.asarray(plan['initial_joint_state'], float)


def last_direction(qd):
    d, cur = np.zeros_like(qd), np.zeros(qd.shape[1])
    for k in range(len(qd)):
        moving = np.abs(qd[k]) > MOVE_THR
        cur[moving] = np.sign(qd[k, moving]); d[k] = cur
    return d


# ----------------------------------------------------------------------------- MuJoCo

class Plant:
    def __init__(self, path, joint_names):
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

    def _set(self, q, lift):
        self.d.qpos[:] = self.base; self.d.qpos[self.lift] = lift; self.d.qpos[self.qadr] = q
        self.d.qvel[:] = 0.; self.d.qacc[:] = 0.

    def gravity(self, Q, lift):
        out = np.zeros_like(Q)
        for k, q in enumerate(Q):
            self._set(q, lift); self.mj.mj_inverse(self.m, self.d); out[k] = self.d.qfrc_inverse[self.dadr]
        return out

    def jacobian(self, q, lift, arm):
        """3 x 7 translational Jacobian of the arm's TCP site."""
        self._set(q, lift); self.mj.mj_kinematics(self.m, self.d); self.mj.mj_comPos(self.m, self.d)
        jac = np.zeros((3, self.m.nv)); self.mj.mj_jacSite(self.m, self.d, jac, None, self.sites[arm])
        return jac[:, self.dadr[ARMS[arm]]]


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


def windows(x):
    return x.unfold(0, HISTORY, 1).permute(0, 2, 1)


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
    saved = torch.load(model_dir/f'{variant}_{arm}.pt', weights_only=False)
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


def cmd_train(args):
    import torch
    torch.set_num_threads(args.threads)
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    recs = [load_recording(p) for p in find_episodes(args.free_motion)]
    plant = Plant(args.plant, recs[0]['joint_names'])
    for r in recs:
        r['g'] = plant.gravity(r['q'], r['lift'])
    logf = open(out/'train_log.txt', 'a')

    def log(msg):
        print(msg, flush=True); logf.write(msg + '\n'); logf.flush()
    log(f'{len(recs)} free-motion recordings, {sum(len(r["t"]) for r in recs)/100/60:.1f} min: '
        + ', '.join(r['name'] for r in recs))
    summary = {}
    for variant in args.variants:
        cfg = VARIANTS[variant]
        for arm in ARMS:
            log(f'{variant} {arm}')
            state, norm, best = train_arm(recs, arm, cfg, args.epochs, args.seed, log)
            torch.save(dict(state=state, norm=norm, config=cfg, variant=variant, arm=arm), out/f'{variant}_{arm}.pt')
            summary[f'{variant}_{arm}'] = best
    (out/'models.json').write_text(json.dumps(dict(
        variants={v: VARIANTS[v] for v in args.variants}, history=HISTORY, move_threshold=MOVE_THR,
        plant=str(Path(args.plant).resolve()), training_recordings=[str(r['path']) for r in recs],
        best_validation_loss=summary), indent=1))
    log(f'Saved models to {out}')


# ----------------------------------------------------------------------------- scoring

def still_window(rec, min_s=10.):
    """Longest stretch where every commanded joint is constant (the hold)."""
    still = np.r_[False, np.all(np.abs(np.diff(rec['q_cmd'], axis=0)) < 1e-7, axis=1)]
    best, start = (0, 0), None
    for k, s in enumerate(np.r_[still, False]):
        if s and start is None:
            start = k
        elif not s and start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    if (best[1] - best[0]) / 100. < min_s:
        raise ValueError(f'{rec["name"]}: no still window of {min_s:.0f} s found')
    return best


def detect_hang(rec, arm, mass_kg, plant, window, fraction):
    """Hang/remove indices from the measured torque projected on the expected per-kg load."""
    a, b = window
    s = ARMS[arm]
    mid = (a + b)//2
    u = -(plant.jacobian(rec['q'][mid], rec['lift'], arm).T @ np.array([0., 0., -G]))   # per kg
    base = np.median(rec['tau'][a:a+200, s], axis=0)
    kg = (rec['tau'][a:b, s] - base) @ u / (u @ u)
    k = 25
    smooth = np.array([np.median(kg[max(0, i-k):i+k+1]) for i in range(len(kg))])
    on = smooth > fraction*mass_kg
    best, start = (0, 0), None
    for i, x in enumerate(np.r_[on, False]):
        if x and start is None:
            start = i
        elif not x and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    if best[1] - best[0] < 200:
        raise ValueError(f'{rec["name"]}: could not detect the weight ({arm} arm, {mass_kg:.3f} kg); '
                         'give t_on/t_off in the log')
    return a + best[0], a + best[1], smooth


def truth_torque(rec, arm, mass_kg, plant, on, off):
    truth = np.zeros((len(rec['t']), 7))
    F = np.array([0., 0., -mass_kg*G])
    for k in range(on, off):
        truth[k] = -(plant.jacobian(rec['q'][k], rec['lift'], arm).T @ F)
    return truth


def score_one(rec, row, plant, model_dir, variants, fraction):
    arm, mass_kg = row['arm'], float(row['mass_g'])/1000.
    window = still_window(rec)
    a, b = window
    if row.get('t_on') and row.get('t_off'):
        on, off = (int(round(float(row[k])*100)) for k in ('t_on', 't_off'))
        detected = None
    else:
        on, off, detected = detect_hang(rec, arm, mass_kg, plant, window, fraction)
    rec['g'] = plant.gravity(rec['q'], rec['lift'])
    truth = truth_torque(rec, arm, mass_kg, plant, on, off)
    settle = 100                                            # skip 1 s after hang and after removal (swing)
    loaded = np.zeros(len(rec['t']), bool); loaded[on+settle:off] = True
    free = np.zeros(len(rec['t']), bool); free[a+HISTORY:on-25] = True; free[off+settle:b] = True
    pre = np.zeros(len(rec['t']), bool); pre[a+HISTORY:on-25] = True
    scored = loaded | free
    s, other = ARMS[arm], ARMS['right' if arm == 'left' else 'left']
    J = plant.jacobian(np.median(rec['q'][on+settle:off], axis=0), rec['lift'], arm)
    # Second ground truth from the measurement itself: motor torque with the weight minus before it.
    measured_step = rec['tau'][loaded][:, s].mean(0) - rec['tau'][pre][:, s].mean(0)
    formula = truth[loaded].mean(0)
    big = np.abs(formula) >= 1.5
    result = dict(recording=rec['name'], arm=arm, mass_g=float(row['mass_g']), pose=rec['hold'].get('pose', ''),
                  approach=rec['hold'].get('approach', ''), t_on=on/100, t_off=off/100,
                  detected=detected is not None, still_window_s=[a/100, b/100],
                  truth_mean_J1_7=formula.tolist(), measured_step_J1_7=measured_step.tolist(),
                  measured_vs_formula=float(np.median(measured_step[big]/formula[big])) if big.any() else None,
                  models={})
    series = {}
    for v in variants:
        ext = rec['tau'] - np.concatenate([predict_free(model_dir, v, rec, 'left'),
                                           predict_free(model_dir, v, rec, 'right')], axis=1)
        series[v] = ext
        for corrected in (False, True):
            e = ext[:, s] - (ext[pre][:, s].mean(0) if corrected else 0.)
            m = {}
            gains = []
            for j in range(7):
                x, y = truth[scored, j], e[scored, j]
                gain = float(np.dot(x - x.mean(), y - y.mean())/max(np.dot(x - x.mean(), x - x.mean()), 1e-9))
                m[f'J{j+1}'] = dict(load_nm=float(truth[loaded, j].mean()), gain=gain,
                                    rmse_loaded=float(np.sqrt(np.mean((e[loaded, j] - truth[loaded, j])**2))),
                                    false_rms=float(np.sqrt(np.mean(e[free, j]**2))))
                if abs(truth[loaded, j].mean()) >= 1.5:
                    gains.append(gain)
            tau_loaded = e[loaded].mean(0)
            F_hat = -np.linalg.lstsq(J.T, tau_loaded, rcond=None)[0]
            m['force_N'] = dict(true=[0., 0., -mass_kg*G], estimated=F_hat.tolist(),
                                vertical_ratio=float(F_hat[2]/(-mass_kg*G)))
            m['mean_gain_loaded_joints'] = float(np.mean(gains)) if gains else None
            m['false_rms_J1_4'] = float(np.mean([m[f'J{j}']['false_rms'] for j in range(1, 5)]))
            m['other_arm_false_rms_J1_4'] = float(np.sqrt(np.mean(ext[free][:, other][:, :4]**2)))
            result['models'][f'{v}{"_bias_corrected" if corrected else ""}'] = m
    return result, truth, series, (on, off, a, b), detected


def plot_trial(rec, res, truth, series, idx, detected, out, variants):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    on, off, a, b = idx
    s = ARMS[res['arm']]
    t = rec['t']
    lo, hi = max(a - 300, 0), min(b + 100, len(t))
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), dpi=120, sharex=True)
    for j, ax in enumerate(axes.ravel()):
        ax.axvspan(t[on], t[off], color='#f3f3f3', zorder=0)
        ax.plot(t[lo:hi], truth[lo:hi, j], color='#191919', lw=2, label='Truth (weight)')
        for v in variants:
            ax.plot(t[lo:hi], series[v][lo:hi, s][:, j], color=COLORS[v], lw=1.3, label=VARIANTS[v]['label'])
        ax.set_title(f'{res["arm"]} J{j+1} (load {res["truth_mean_J1_7"][j]:+.1f} Nm)', loc='left', fontsize=10)
        ax.grid(color='#ececec'); [ax.spines[k].set_visible(False) for k in ('top', 'right')]
        if j >= 2:
            ax.set_xlabel('Time (s)')
        if j % 2 == 0:
            ax.set_ylabel('External torque (Nm)')
    axes[0, 0].legend(fontsize=8, frameon=False, loc='best')
    fig.suptitle(f'{res["recording"]} · {res["pose"]} {res["approach"]} · {res["mass_g"]:.0f} g on the {res["arm"]} '
                 f'gripper · shaded: weight on ({"detected" if res["detected"] else "from log"})', fontsize=10, x=.02, ha='left')
    fig.tight_layout(); fig.savefig(out/f'trial_{res["recording"]}.png'); plt.close(fig)


def plot_summary(results, variants, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=120)
    ax = axes[0]
    for k, v in enumerate(variants):
        for c, corrected in enumerate((False, True)):
            key = v + ('_bias_corrected' if corrected else '')
            g = [r['models'][key]['mean_gain_loaded_joints'] for r in results if r['models'][key]['mean_gain_loaded_joints'] is not None]
            ax.bar(k*3 + c, np.mean(g) if g else 0, color=COLORS[v], alpha=.45 if corrected else 1., zorder=2)
            ax.plot([k*3 + c]*len(g), g, 'o', ms=3, color='#191919', zorder=3)
    ax.axhline(1, color='#999', lw=1, ls='--')
    ax.set_xticks([k*3 + .5 for k in range(len(variants))], [v.split('_')[0] for v in variants])
    ax.set_title('Gain on loaded joints (1 = full weight seen)\nsolid: raw · light: baseline subtracted', loc='left', fontsize=10)
    ax = axes[1]
    for v in variants:
        x = [r['mass_g']/1000*G for r in results]
        y = [-r['models'][v]['force_N']['estimated'][2] for r in results]
        ax.plot(x, y, 'o', color=COLORS[v], label=VARIANTS[v]['label'])
    lim = max([r['mass_g']/1000*G for r in results] + [1]) * 1.3
    ax.plot([0, lim], [0, lim], color='#999', ls='--', lw=1); ax.set_xlim(0, lim); ax.set_ylim(min(0, ax.get_ylim()[0]), lim)
    ax.set_xlabel('True weight (N)'); ax.set_ylabel('Estimated vertical force (N)')
    ax.set_title('Estimated vs true force at the gripper', loc='left', fontsize=10); ax.legend(fontsize=8, frameon=False)
    ax = axes[2]
    for k, v in enumerate(variants):
        f = [r['models'][v]['false_rms_J1_4'] for r in results]
        ax.bar(k, np.mean(f), color=COLORS[v], zorder=2); ax.plot([k]*len(f), f, 'o', ms=3, color='#191919', zorder=3)
    ax.set_xticks(range(len(variants)), [v.split('_')[0] for v in variants])
    ax.set_ylabel('RMS (Nm)'); ax.set_title('False torque with no weight (still, J1–J4)', loc='left', fontsize=10)
    for ax in axes:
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
            float(row['mass_g'])
            rows.append(row)
    return rows


def cmd_score(args):
    models = json.loads((args.models/'models.json').read_text())
    variants = [v for v in models['variants'] if v in VARIANTS]
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    recs = {p: load_recording(p) for p in find_episodes(args.recordings)}
    plant = Plant(args.plant or models['plant'], next(iter(recs.values()))['joint_names'])
    results = []
    for row in read_log(args.log):
        match = [p for p in recs if row['recording'] in str(p)]
        if len(match) != 1:
            print(f'skip {row["recording"]}: {len(match)} matching recordings', flush=True)
            continue
        rec = recs[match[0]]
        try:
            res, truth, series, idx, detected = score_one(rec, row, plant, args.models, variants, args.detect_fraction)
        except ValueError as error:
            print(f'skip {row["recording"]}: {error}', flush=True)
            continue
        res['notes'] = row.get('notes', '')
        results.append(res)
        plot_trial(rec, res, truth, series, idx, detected, out, variants)
        print(f'{rec["name"]}: {res["arm"]} {res["mass_g"]:.0f} g, weight on {res["t_on"]:.1f}-{res["t_off"]:.1f} s; '
              + ', '.join(f'{v} gain {res["models"][v]["mean_gain_loaded_joints"]}' for v in variants), flush=True)
    if not results:
        raise SystemExit('Nothing scored')
    (out/'metrics.json').write_text(json.dumps(results, indent=1))
    plot_summary(results, variants, out)
    lines = ['# Known-weight test', '', f'{len(results)} trials. Models: {", ".join(VARIANTS[v]["label"] for v in variants)}.', '',
             '| model | gain on loaded joints (raw / baseline-subtracted) | estimated / true vertical force | false torque, no weight (J1–J4 RMS, Nm) |',
             '|---|---|---|---|']
    for v in variants:
        g = [r['models'][v]['mean_gain_loaded_joints'] for r in results if r['models'][v]['mean_gain_loaded_joints'] is not None]
        gc = [r['models'][v + '_bias_corrected']['mean_gain_loaded_joints'] for r in results
              if r['models'][v + '_bias_corrected']['mean_gain_loaded_joints'] is not None]
        fr = [r['models'][v]['force_N']['vertical_ratio'] for r in results]
        fc = [r['models'][v + '_bias_corrected']['force_N']['vertical_ratio'] for r in results]
        fa = [r['models'][v]['false_rms_J1_4'] for r in results]
        lines.append(f'| {VARIANTS[v]["label"]} | {np.mean(g):.2f} / {np.mean(gc):.2f} | {np.mean(fr):.2f} (baseline-subtracted {np.mean(fc):.2f}) | {np.mean(fa):.2f} |')
    lines += ['', 'Per trial. "measured / formula": the motor-torque step when the weight went on, divided by the formula truth '
              '(median over joints loaded by at least 1.5 Nm); about 1 means the attach point, mass and torque scale agree.', '',
              '| recording | pose | approach | arm | mass (g) | weight on (s) | measured / formula | '
              + ' | '.join(f'{v.split("_")[0]} force (N)' for v in variants) + ' |',
              '|' + '---|'*(7 + len(variants))]
    for r in results:
        ratio = f'{r["measured_vs_formula"]:.2f}' if r['measured_vs_formula'] is not None else '–'
        lines.append(f'| {r["recording"]} | {r["pose"]} | {r["approach"]} | {r["arm"]} | {r["mass_g"]:.0f} | {r["t_on"]:.1f}–{r["t_off"]:.1f} | {ratio} | '
                     + ' | '.join(f'{-r["models"][v]["force_N"]["estimated"][2]:.1f} of {r["mass_g"]/1000*G:.1f}' for v in variants) + ' |')
    (out/'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nReport, plots and metrics.json in {out}')


# ----------------------------------------------------------------------------- synthetic dry run

def cmd_synth(args):
    rec = load_recording(args.source)
    plant = Plant(args.plant, rec['joint_names'])
    on, off = int(round(args.t_on*100)), int(round(args.t_off*100))
    truth = truth_torque(rec, args.arm, args.mass_g/1000., plant, on, off)
    offset, sign, _ = convention(rec['meta'])
    with np.load(args.source, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    added = np.zeros_like(data['tau_motor'])
    added[:, ARMS[args.arm]] = truth
    data['tau_motor'] = data['tau_motor'] + added*sign        # back into the recording's own convention
    target = args.out/'replay'/'training'; target.mkdir(parents=True, exist_ok=True)
    np.savez(target/'episode_0000.npz', **data)
    if rec['meta_path']:
        (args.out/'replay'/'next_raw').mkdir(parents=True, exist_ok=True)
        (args.out/'replay'/'next_raw'/'metadata.json').write_text(rec['meta_path'].read_text())
    (args.out/'synthetic.json').write_text(json.dumps(dict(source=str(args.source), arm=args.arm, mass_g=args.mass_g,
                                                           t_on=args.t_on, t_off=args.t_off), indent=1))
    print(f'Wrote {target/"episode_0000.npz"}: {args.mass_g:.0f} g on the {args.arm} gripper, {args.t_on}-{args.t_off} s; '
          f'mean added torque J1-J4 {truth[on:off, :4].mean(0).round(2)} Nm')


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
    s = sub.add_parser('score', help='Score the estimators on weight recordings')
    s.add_argument('--models', type=Path, required=True)
    s.add_argument('--recordings', nargs='+', required=True, help='Weight-test record folders or episode npz files')
    s.add_argument('--log', type=Path, required=True, help='CSV: recording,arm,mass_g,t_on,t_off,notes')
    s.add_argument('--plant', type=Path, help='Defaults to the plant used for training')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--detect-fraction', type=float, default=.5,
                   help='Weight counts as on when the torque step reaches this fraction of the logged mass')
    y = sub.add_parser('synth', help='Make a synthetic weight recording from an existing one (dry run)')
    y.add_argument('--source', type=Path, required=True, help='episode npz to copy')
    y.add_argument('--arm', choices=list(ARMS), required=True)
    y.add_argument('--mass-g', type=float, required=True)
    y.add_argument('--t-on', type=float, required=True)
    y.add_argument('--t-off', type=float, required=True)
    y.add_argument('--plant', type=Path, required=True)
    y.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    {'train': cmd_train, 'score': cmd_score, 'synth': cmd_synth}[args.command](args)


if __name__ == '__main__':
    main()
