"""History-length ablation for separate arms without tracking error (offline).

Same data, folds, seeds, optimizer and stopping rule as next_hardware_ablation.py;
only what the network can see of the past changes. Every variant trains and is
scored on the same frames: history before an episode's start repeats its first frame.

  dense<N>  the last N frames at 100 Hz (dense50 is the original 0.5 s model)
  multi<N>  the last 50 frames at 100 Hz, then 10 Hz averages back to N frames
  play      0.5 s window plus play-operator inputs computed from q alone. A play
            operator is a rate-independent hysteresis state, so its memory is
            unlimited: it holds which way the joint last moved, however long ago.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

import next_hardware_ablation as A

VARIANTS = ("dense50", "dense200", "dense400", "multi200", "multi400", "multi800", "multi1600", "play")
RADII = (0.002, 0.006, 0.02)  # rad; fixed before training
BLOCK = 10


class HistoryWindows:
    def __init__(self, variant, features, mean, scale, device, stride=1):
        n = int(variant[5:]) if variant != "play" else A.HISTORY
        multi = variant.startswith("multi")
        recent = A.HISTORY if multi else n
        z, slow, ends, first, offset = [], [], [], [], 0
        for f in features:
            f = (f-mean)/scale
            z.append(f)
            if multi:  # trailing mean of BLOCK frames, first frame repeated before the start
                c = np.cumsum(np.vstack([np.zeros((1, f.shape[1])), np.repeat(f[:1], BLOCK-1, 0), f]), 0, dtype=np.float64)
                slow.append((c[BLOCK:]-c[:-BLOCK])/BLOCK)
            e = np.arange(A.HISTORY-1, len(f), stride)
            ends.append(e+offset)
            first.append(np.full(len(e), offset))
            offset += len(f)
        tensor = lambda v: torch.tensor(np.concatenate(v), dtype=torch.float32, device=device)
        self.x, self.slow = tensor(z), tensor(slow) if multi else None
        self.ends, self.first = (torch.tensor(np.concatenate(v), device=device) for v in (ends, first))
        self.back = torch.arange(-recent+1, 1, device=device)
        self.slow_back = torch.arange(-n+BLOCK, -recent+1, BLOCK, device=device) if multi else None

    def get(self, i):
        if self.x.device.type == "mps":
            torch.mps.synchronize()  # otherwise queued steps exhaust memory on long windows
        e, first = self.ends[i][:, None], self.first[i][:, None]
        x = self.x[torch.maximum(e+self.back, first)]
        if self.slow is not None:
            x = torch.cat((self.slow[torch.maximum(e+self.slow_back, first)], x), 1)
        return x


def play(q):
    """Play operators q-z with z = clip(z, q-r, q+r), starting relaxed. (T, 14*len(RADII))"""
    r = np.repeat(RADII, q.shape[1])
    q = np.tile(q.astype(np.float64), (1, len(RADII)))
    z, out = q[0].copy(), np.empty_like(q)
    for t in range(len(q)):
        z = np.minimum(np.maximum(z, q[t]-r), q[t]+r)
        out[t] = q[t]-z
    return out


def play_columns(x, te):
    # Whole episodes only, so the counterfactual deflection also moves the play states.
    return np.hstack([x[:, :28], play(x[:, :14])]).astype(np.float32)


def use(variant):
    A.Windows = partial(HistoryWindows, variant)
    A.columns = play_columns if variant == "play" else (lambda x, te: x[:, :28])
    A.build = lambda arch, te: A.Separate(2+len(RADII) if variant == "play" else 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    p.add_argument("--device", default="mps")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--time", action="store_true", help="time two epochs per variant and exit")
    a = p.parse_args()
    torch.set_num_threads(2)
    shard, shards = map(int, a.shard.split("/"))
    episodes = A.load(a.data)
    pick = lambda ix: [episodes[i] for i in ix]
    split = lambda f: (pick([i for i in range(10) if i not in sum(A.FOLDS[f], ())]), pick(A.FOLDS[f][1]), pick(A.FOLDS[f][0]))
    if a.time:
        A.EPOCHS = 2
        for v in a.variants:
            use(v)
            train, val, _ = split(0)
            t = time.perf_counter()
            *_, info = A.fit(train, val, "separate", False, 0, a.device)
            print(v, f"{(time.perf_counter()-t)/2:.1f} s/epoch", info["curve"], flush=True)
        return
    a.output.mkdir(parents=True, exist_ok=True)
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    (a.output/"plan.json").write_text(json.dumps(dict(
        variants=VARIANTS, radii=RADII, folds=A.FOLDS, seeds=A.SEEDS, epochs=A.EPOCHS, warmup=A.WARMUP,
        patience=A.PATIENCE, batch=A.BATCH, stride=A.STRIDE, lr=A.LR, device=a.device, script_sha256=sha(__file__),
        base_script_sha256=sha(A.__file__), data={e["name"]: e["sha256"] for e in episodes}), indent=1))
    jobs = [(v, f, s) for s in A.SEEDS for f in range(len(A.FOLDS)) for v in VARIANTS if v in a.variants]
    for k, (variant, f, seed) in enumerate(jobs):
        name = f"{variant}_f{f}_s{seed}"
        target = a.output/f"{name}.json"
        if k % shards != shard or target.exists():
            continue
        t = time.perf_counter()
        use(variant)
        train, val, test = split(f)
        model, mean, scale, info = A.fit(train, val, "separate", False, seed, a.device)
        result = dict(name=name, variant=variant, fold=f, seed=seed, **info,
                      parameters=sum(q.numel() for q in model.parameters()),
                      train=[e["name"] for e in train], val=[e["name"] for e in val],
                      test=A.evaluate(model, mean, scale, False, test, A.pd_law(train), a.device))
        np.savez_compressed(a.output/f"{name}.npz", **{
            e["name"]: A.predict(model, A.Windows([A.columns(e["features"], False)], mean, scale, a.device))
            .astype(np.float32) for e in test})
        target.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
        target.with_suffix(".tmp").replace(target)
        rmse = np.sqrt(np.mean([r["mse_joint"] for r in result["test"]]))
        print(f"{name} epoch {info['best_epoch']}/{len(info['curve'])} val {info['val_rmse']:.4f} test {rmse:.4f} "
              f"{time.perf_counter()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
