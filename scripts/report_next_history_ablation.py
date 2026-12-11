"""Tables and figure from scripts/next_history_ablation.py results (no training)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import next_hardware_ablation as A
from next_history_ablation import VARIANTS

LABEL = {"dense50": "0.5 s（原模型）", "dense200": "2 s，100 Hz", "multi200": "2 s，混合采样", "multi400": "4 s，混合采样",
         "multi800": "8 s，混合采样", "multi1600": "16 s，混合采样", "play": "0.5 s + 迟滞状态"}
BIG = [0, 1, 2, 3, 7, 8, 9, 10]
EDGES = [0, .5, 2, 8, 16]  # s since the joint's position was last >0.01 rad away
BINS = ["≤0.5 s", "0.5–2 s", "2–8 s", "8–16 s", ">16 s"]
rms = lambda v: float(np.sqrt(np.mean(v)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--data", type=Path, required=True)
    a = p.parse_args()
    episodes = {e["name"]: e for e in A.load(a.data)}
    cut, sub = A.HISTORY-1, 10  # dwell bins use every 10th scored frame
    bins = {}
    for n, e in episodes.items():
        d = np.empty((len(range(cut, len(e["q"]), sub)), 14))
        q = e["features"][:, :14]
        for k, t in enumerate(range(cut, len(q), sub)):
            far = np.abs(q[:t]-q[t]) > .01
            last = t-1-np.argmax(far[::-1], 0)
            d[k] = np.where(far.any(0), (t-last)*A.DT, np.inf)
        bins[n] = np.digitize(d, EDGES[1:])
    runs = [json.loads(f.read_text()) for f in sorted(a.folder.glob("*_s*.json"))]
    out = {}
    for v in VARIANTS:
        rows = [r for r in runs if r["variant"] == v]
        if not rows:
            continue
        seeds = sorted({r["seed"] for r in rows})
        per_ep = {}
        col = {k: {s: [] for s in seeds} for k in ("all", "big", "gain", "real")}
        binned = [[] for _ in BINS]
        joints = []
        for r in rows:
            z = np.load(a.folder/f"{r['name']}.npz")
            for t in r["test"]:
                e = episodes[t["episode"]]
                sq = (z[t["episode"]]-e["torque"][cut:])**2
                if not np.allclose(sq.mean(0), t["mse_joint"], rtol=1e-3):
                    raise ValueError(f"Predictions disagree with {r['name']}")
                s = r["seed"]
                col["all"][s].append(sq.mean())
                col["big"][s].append(sq[:, BIG].mean())
                col["real"][s].append(sq[1600-cut:][:, BIG].mean())  # no repeated-frame history in any variant
                col["gain"][s].append(np.mean(np.array(t["gain_joint"])[BIG]))
                per_ep.setdefault(t["episode"], []).append(np.sqrt(sq.mean()))
                joints.append(sq.mean(0))
                b, q = bins[t["episode"]][:, BIG], sq[::sub][:, BIG]
                for i in range(len(BINS)):
                    binned[i].append((q[b == i].sum(), (b == i).sum()))
        stat = lambda k, f: np.array([f(col[k][s]) for s in seeds])
        out[v] = dict(
            runs=len(rows), seeds=seeds, parameters=rows[0]["parameters"], best_epochs=[r["best_epoch"] for r in rows],
            per_seed={k: stat(k, np.mean if k == "gain" else rms).tolist() for k in col},
            episode={n: float(np.mean(x)) for n, x in sorted(per_ep.items())},
            joint_rmse=np.sqrt(np.mean(joints, 0)).tolist(),
            bin_rmse=[float(np.sqrt(sum(x for x, _ in b)/max(1, sum(n for _, n in b)))) for b in binned],
            bin_share=[int(sum(n for _, n in b)) for b in binned])
        m = {k: (np.mean(x), np.std(x, ddof=1) if len(x) > 1 else 0) for k, x in out[v]["per_seed"].items()}
        print(f"{v:10s} {len(rows):2d} runs", " ".join(f"{k} {x:.3f}±{y:.3f}" for k, (x, y) in m.items()),
              "| bins", np.round(out[v]["bin_rmse"], 2), "| epoch", int(np.median(out[v]["best_epochs"])))
    share = np.array(out["dense50"]["bin_share"])
    print("frames per bin", dict(zip(BINS, (share/share.sum()).round(2))))
    base = out["dense50"]["episode"]
    for v in out:
        d = np.array([out[v]["episode"][n]-base[n] for n in base if n in out[v]["episode"]])
        out[v]["vs_dense50"] = dict(mean=float(d.mean()), improved=int((d < 0).sum()), episodes=len(d))
        print(v, f"vs 0.5 s: {d.mean():+.3f} Nm, better in {(d < 0).sum()}/{len(d)}")
    (a.folder/"summary.json").write_text(json.dumps(out, indent=1))
    figure(a.folder, out)


def figure(folder, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": ["Hiragino Sans GB", "Arial Unicode MS"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.unicode_minus": False})
    names = [v for v in VARIANTS if v in out]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained")
    for i, v in enumerate(names[::-1]):
        s = np.array(out[v]["per_seed"]["all"])
        ax.barh(i, s.mean(), .6, color="#f47230" if v == "play" else "#257de0", zorder=2)
        ax.plot(s, [i]*len(s), "o", ms=4, color=INK, mec="white", mew=.8, zorder=3)
        ax.annotate(f"{s.mean():.2f}", (s.max(), i), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(names)), [LABEL[v] for v in names[::-1]])
    ax.set_xlim(0, 1.05)
    ax.set_title("自由运动力矩 RMSE（Nm，14 关节，10 段留出）", loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID, lw=.8, zorder=0)
    for v, color, marker in (("dense50", "#257de0", "o"), ("multi1600", "#00b894", "s"), ("play", "#f47230", "D")):
        if v in out:
            bx.plot(range(len(BINS)), out[v]["bin_rmse"], marker=marker, ms=8, lw=2, color=color, mec="white", label=LABEL[v])
    bx.set_xticks(range(len(BINS)), BINS)
    bx.set_xlabel("该关节上次移动（>0.01 rad）距今", color=MUTED)
    bx.set_ylim(0)
    bx.set_title("J1–J4 RMSE（Nm），按关节停了多久分组", loc="left", fontsize=11)
    bx.grid(axis="y", color=GRID, lw=.8)
    bx.legend(frameon=False)
    for x in (ax, bx):
        x.tick_params(length=0)
    fig.savefig(folder/"history.png", dpi=170)


if __name__ == "__main__":
    main()
