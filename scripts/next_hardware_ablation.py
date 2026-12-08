"""NEXT ablation on recorded HexFellow hardware free motion (offline, no devices).

Factors: tracking-error input (off/on) x arm training (joint: one 14-joint LSTM;
separate: one 7-joint LSTM per arm). `joint_wide` is a capacity control: a joint
network with about as many parameters as the two separate ones.

Protocols
  cv        five folds of whole episodes. Test episodes select nothing: weights
            come from six training episodes, the epoch from two others.
  official  manifest split (train 000-007). Validation 008-009 selects the epoch
            and is also scored, as in the simulated factorial; saves checkpoints.

There is no contact in these recordings. The contact numbers are COUNTERFACTUAL:
a smooth joint deflection is added to held-out data and the motor torque it would
cause follows from the PD law identified on that fold's training episodes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hexfellow_deploy.next.checkpoint import (HEXFELLOW_JOINT_NAMES, INDEPENDENT_ARCHITECTURE,
                                              LEGACY_FEATURE_ORDER, STATE_FEATURE_ORDER, load_estimator)
from hexfellow_deploy.next.evaluate import collect_paths, digest, read_episode
from hexfellow_deploy.next.model import TorqueEstimator

HISTORY, DT, MOVING = 50, 0.01, 0.02
EPOCHS, WARMUP, PATIENCE, BATCH, STRIDE, LR = 80, 10, 20, 128, 3, 1e-3  # stopping rule: FACTR 2, Table 3
SEEDS = (1206, 1207, 1208)
WIDE = 184  # hidden size giving the joint network the separate networks' parameter count
CONFIGS = [(a, te) for te in (False, True) for a in ("joint", "separate", "joint_wide")]
FOLDS = [((8, 9), (6, 7)), ((0, 1), (8, 9)), ((2, 3), (0, 1)), ((4, 5), (2, 3)), ((6, 7), (4, 5))]
PULSE_NM = np.array([2, 2, 2, 2, .2, .2, .2] * 2)
ARMS = (slice(0, 7), slice(7, 14))


class Joint(TorqueEstimator):
    def __init__(self, k, hidden=128):
        super().__init__(14, k)
        if hidden != 128:
            self.lstm = nn.LSTM(14*k, hidden, 2, batch_first=True, dropout=0.1)
            self.head[0] = nn.Linear(hidden, 256)

    def groups(self):
        return [list(self.parameters())]


class Separate(nn.Module):
    """No shared weights, states, inputs or gradient clipping between the arms."""
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.left, self.right = TorqueEstimator(7, k), TorqueEstimator(7, k)

    def forward(self, x):
        pick = lambda o: torch.cat([x[..., 14*g+o:14*g+o+7] for g in range(self.k)], -1)
        return torch.cat((self.left(pick(0)), self.right(pick(7))), -1)

    def groups(self):
        return [list(self.left.parameters()), list(self.right.parameters())]


def build(arch, te):
    k = 3 if te else 2
    return Separate(k) if arch == "separate" else Joint(k, WIDE if arch == "joint_wide" else 128)


def load(root):
    episodes = []
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        source = run/"replay/training"
        paths, _ = collect_paths(source)
        role = json.loads((source/"manifest.json").read_text())["split_role"]
        if len(paths) != 1:
            raise ValueError(f"Expected one segment in {source}")
        ep = read_episode(paths[0], HEXFELLOW_JOINT_NAMES, DT, LEGACY_FEATURE_ORDER)
        ep.update(name=run.name[-10:-7], role=role, path=str(paths[0]), sha256=digest(paths[0]))
        episodes.append(ep)
    if [e["name"] for e in episodes] != [f"{i:03d}" for i in range(10)]:
        raise ValueError("Expected episodes 000-009")
    if [e["role"] for e in episodes] != ["train"]*8 + ["validation"]*2:
        raise ValueError("Manifest split changed")
    return episodes


def columns(x, te):
    return x if te else x[:, :28]


class Windows:
    """Device-resident windows; none crosses an episode boundary."""
    def __init__(self, features, mean, scale, device, stride=1):
        z, ends, offset = [], [], 0
        for f in features:
            z.append((f-mean)/scale)
            ends.append(np.arange(HISTORY-1, len(f), stride)+offset)
            offset += len(f)
        self.x = torch.tensor(np.concatenate(z), dtype=torch.float32, device=device)
        self.ends = torch.tensor(np.concatenate(ends), device=device)
        self.back = torch.arange(-HISTORY+1, 1, device=device)

    def get(self, i):
        return self.x[self.ends[i][:, None]+self.back]


@torch.inference_mode()
def predict(model, w, batch=2048):
    model.eval()
    n = len(w.ends)
    return torch.cat([model(w.get(torch.arange(s, min(s+batch, n), device=w.x.device)))
                      for s in range(0, n, batch)]).cpu().numpy()


def fit(train, val, arch, te, seed, device, stopping=True):
    rows = np.concatenate([columns(e["features"], te) for e in train]).astype(np.float64)
    mean, scale = rows.mean(0).astype(np.float32), rows.std(0).astype(np.float32)
    scale[scale < 1e-6] = 1
    tw = Windows([columns(e["features"], te) for e in train], mean, scale, device, STRIDE)
    vw = Windows([columns(e["features"], te) for e in val], mean, scale, device)
    y = torch.tensor(np.concatenate([e["torque"] for e in train]), device=device)[tw.ends]
    vy = np.concatenate([e["torque"][HISTORY-1:] for e in val])
    torch.manual_seed(seed)
    model = build(arch, te).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-6)
    order = torch.Generator().manual_seed(seed)  # same batches for every configuration
    best, curve = (np.inf, None, 0), []
    for epoch in range(1, EPOCHS+1):
        model.train()
        for idx in torch.randperm(len(y), generator=order).split(BATCH):
            idx = idx.to(device)
            error = (model(tw.get(idx))-y[idx]).square()
            # Separate: each arm gets exactly the loss/clipping of training it alone.
            loss = error[:, :7].mean()+error[:, 7:].mean() if arch == "separate" else error.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for g in model.groups():
                torch.nn.utils.clip_grad_norm_(g, 1.0)
            opt.step()
        mse = float(np.mean((predict(model, vw)-vy)**2))
        if not np.isfinite(mse):
            raise ValueError("Nonfinite validation error")
        curve.append(mse**.5)
        if mse < best[0]-1e-5:
            best = (mse, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch)
        elif stopping and epoch >= WARMUP and epoch-best[2] >= PATIENCE:
            break
    model.load_state_dict(best[1])
    return model, mean, scale, dict(best_epoch=best[2], val_rmse=best[0]**.5, curve=curve)


def pd_law(train):
    """tau_j = Kp e_j + Kd qdot_j + c per joint. Returns (14, 3)."""
    x, t = (np.concatenate([e[k] for e in train]).astype(np.float64) for k in ("features", "torque"))
    return np.stack([np.linalg.lstsq(np.c_[x[:, 28+j], x[:, 14+j], np.ones(len(x))], t[:, j], rcond=None)[0]
                     for j in range(14)])


def pd_predict(ep, law):
    x = ep["features"]
    return (law[:, 0]*x[:, 28:42]+law[:, 1]*x[:, 14:28]+law[:, 2])[HISTORY-1:]


def pulse(n):
    """4 s cycles: 1 s off, 0.5 s ramp, 1 s hold, 0.5 s ramp, 1 s off; alternating sign."""
    t = np.arange(n)*DT
    c, s = t % 4, np.where((t//4) % 2 == 0, 1., -1.)
    up, down = np.clip((c-1)/.5, 0, 1), np.clip((3-c)/.5, 0, 1)
    u = np.minimum(up, down)
    return s*u*u*(3-2*u)


def evaluate(model, mean, scale, te, test, law, device):
    run = lambda f, stride=1: predict(model, Windows([columns(f, te)], mean, scale, device, stride))
    out = []
    for i, ep in enumerate(test):
        x, y = ep["features"], ep["torque"][HISTORY-1:]
        err = run(x)-y
        mv = np.abs(ep["qdot"][HISTORY-1:]).max(1) > MOVING
        r = dict(episode=ep["name"], mse_joint=(err**2).mean(0).tolist(), mae_joint=np.abs(err).mean(0).tolist(),
                 mse_moving_joint=(err[mv]**2).mean(0).tolist(), var_joint=y.var(0).tolist())
        # Other arm replaced by its (equally real) motion in the partner test episode.
        other = test[1-i]["features"]
        n = min(len(x), len(other))
        swapped = []
        for own, foreign in (ARMS, ARMS[::-1]):
            mixed = x[:n].copy()
            for g in range(3):
                cols = np.arange(14*g+foreign.start, 14*g+foreign.stop)
                mixed[:, cols] = other[:n, cols]
            swapped += ((run(mixed)-y[:n-HISTORY+1])[:, own]**2).mean(0).tolist()
        r["mse_swap_joint"] = swapped
        # Counterfactual contact, one joint at a time.
        base = run(x, 5)
        ys = y[::5]
        gain, ext, ref, leak = [], [], [], []
        for j in range(14):
            u = pulse(len(x))*PULSE_NM[j]
            dq = -u/law[j, 0]
            dv = np.gradient(dq, DT)
            f = x.copy()
            f[:, j] += dq; f[:, 14+j] += dv; f[:, 28+j] -= dq
            dtau = (law[j, 0]*-dq+law[j, 1]*dv)[HISTORY-1:][::5]
            delta = run(f, 5)-base
            on = np.abs(pulse(len(x))[HISTORY-1:][::5]) > .99
            gain.append(float(((dtau-delta[:, j])*dtau).sum()/(dtau**2).sum()))
            residual = ys[:, j]+dtau-(base+delta)[:, j]
            ext.append(float(((residual-dtau)[on]**2).mean()))
            ref.append(float((dtau[on]**2).mean()))
            leak.append(float((delta[on][:, ARMS[1] if j < 7 else ARMS[0]]**2).mean()))
        r.update(gain_joint=gain, ext_mse_joint=ext, ext_ref_joint=ref, leak_mse_joint=leak)
        out.append(r)
    return out


def save_checkpoint(path, model, mean, scale, arch, te, seed, info, train, val):
    schema = {("separate", False): 3, ("joint", True): 2}.get((arch, te), 4)
    record = lambda eps: [dict(path=e["path"], sha256=e["sha256"]) for e in eps]
    value = dict(
        schema_version=schema, tracking_error=te,
        model_architecture=INDEPENDENT_ARCHITECTURE if arch == "separate" else "shared_lstm",
        model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, n_joints=14,
        joint_names=HEXFELLOW_JOINT_NAMES, input_mean=torch.from_numpy(mean), input_scale=torch.from_numpy(scale),
        history=HISTORY, sample_interval_s=DT, feature_order=LEGACY_FEATURE_ORDER if te else STATE_FEATURE_ORDER,
        target="tau_motor", target_units="Nm", epoch=info["best_epoch"], val_mse=info["val_rmse"]**2,
        baseline_torque_nm=torch.from_numpy(
            np.concatenate([e["torque"][HISTORY-1:] for e in train]).astype(np.float64).mean(0)),
        baseline_source="Mean of training targets, excluding each episode's history warm-up",
        dataset_splits=dict(train=record(train), validation=record(val)),
        moving_threshold_rad_s=MOVING,
        hyperparameters=dict(batch_size=BATCH, learning_rate=LR, seed=seed, weight_decay=1e-6,
                             epochs=EPOCHS, training_window_stride=STRIDE))
    torch.save(value, path)
    if schema in (2, 3):
        load_estimator(torch.load(path, map_location="cpu", weights_only=True))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="next_varied_v4_hardware_replay folder")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--protocol", choices=("cv", "official", "pilot"), required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th job, for parallel processes")
    a = p.parse_args()
    torch.set_num_threads(2)
    shard, shards = map(int, a.shard.split("/"))
    episodes = load(a.data)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.protocol == "pilot":  # budget check on one validation curve; no test data
        te_ix, va_ix = FOLDS[0]
        train = [e for i, e in enumerate(episodes) if i not in te_ix+va_ix]
        for arch, te in CONFIGS:
            t = time.perf_counter()
            *_, info = fit(train, [episodes[i] for i in va_ix], arch, te, 0, a.device, False)
            print(arch, te, sum(q.numel() for q in build(arch, te).parameters()), info["best_epoch"],
                  [round(c, 3) for c in info["curve"][4::5]], f"{time.perf_counter()-t:.0f}s", flush=True)
        return
    plan = dict(protocol=a.protocol, configs=CONFIGS, folds=FOLDS, seeds=SEEDS, epochs=EPOCHS, warmup=WARMUP, patience=PATIENCE, batch=BATCH,
                stride=STRIDE, lr=LR, wide_hidden=WIDE, pulse_nm=PULSE_NM.tolist(), device=a.device,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                data={e["name"]: e["sha256"] for e in episodes})
    (a.output/f"plan_{a.protocol}.json").write_text(json.dumps(plan, indent=1))
    folds = FOLDS if a.protocol == "cv" else [((8, 9), (8, 9))]
    configs = CONFIGS if a.protocol == "cv" else [c for c in CONFIGS if c[0] != "joint_wide"]
    jobs = [(f, c, s) for s in SEEDS for f in range(len(folds)) for c in configs]
    for k, (f, (arch, te), seed) in enumerate(jobs):
        name = f"{a.protocol}_f{f}_{arch}_te{int(te)}_s{seed}"
        target = a.output/f"{name}.json"
        if k % shards != shard or target.exists():
            continue
        t = time.perf_counter()
        te_ix, va_ix = folds[f]
        train = [e for i, e in enumerate(episodes) if i not in te_ix+va_ix]
        val, test = [episodes[i] for i in va_ix], [episodes[i] for i in te_ix]
        model, mean, scale, info = fit(train, val, arch, te, seed, a.device)
        law = pd_law(train)
        result = dict(name=name, fold=f, arch=arch, te=te, seed=seed, **info,
                      train=[e["name"] for e in train], val=[e["name"] for e in val],
                      parameters=sum(q.numel() for q in model.parameters()), pd_law=law.tolist(),
                      pd_mse=[((pd_predict(e, law)-e["torque"][HISTORY-1:])**2).mean(0).tolist() for e in test],
                      mean_mse=[((e["torque"][HISTORY-1:]-np.concatenate([q["torque"] for q in train]).mean(0))**2)
                                .mean(0).tolist() for e in test],
                      test=evaluate(model, mean, scale, te, test, law, a.device))
        if a.protocol == "official":
            save_checkpoint(a.output/f"{name}.pt", model, mean, scale, arch, te, seed, info, train, val)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, allow_nan=False))
        temporary.replace(target)
        rmse = np.sqrt(np.mean([r["mse_joint"] for r in result["test"]]))
        print(f"{name} epoch {info['best_epoch']} val {info['val_rmse']:.4f} test {rmse:.4f} "
              f"gain {np.mean([r['gain_joint'] for r in result['test']]):.3f} {time.perf_counter()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
