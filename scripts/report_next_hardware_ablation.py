"""Tables and figures from scripts/next_hardware_ablation.py results (no training)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARCH = {"joint": "双臂联合", "separate": "分臂", "joint_wide": "双臂联合（加宽）"}
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
BIG = [0, 1, 2, 3, 7, 8, 9, 10]
SMALL = [4, 5, 6, 11, 12, 13]
rt = lambda x, axis=None: np.sqrt(np.mean(x, axis=axis))


def table(runs):
    """Arrays indexed [seed][episode][joint] for each configuration."""
    out = {}
    for key in sorted({(r["arch"], r["te"]) for r in runs}):
        rows = [r for r in runs if (r["arch"], r["te"]) == key]
        seeds = sorted({r["seed"] for r in rows})
        eps = sorted({t["episode"] for r in rows for t in r["test"]})
        fields = [k for k in rows[0]["test"][0] if k != "episode"]
        a = {f: np.full((len(seeds), len(eps), 14), np.nan) for f in fields}
        for r in rows:
            for t in r["test"]:
                for f in fields:
                    a[f][seeds.index(r["seed"]), eps.index(t["episode"])] = t[f]
        if any(np.isnan(v).any() for v in a.values()):
            raise ValueError(f"Incomplete results for {key}")
        a.update(seeds=seeds, episodes=eps, parameters=rows[0]["parameters"],
                 best_epochs=[r["best_epoch"] for r in rows])
        out[key] = a
    return out


def metrics(a):
    """One value per seed, pooled over test episodes."""
    ext = lambda j: np.sqrt(a["ext_mse_joint"][..., j].mean((1, 2))/a["ext_ref_joint"][..., j].mean((1, 2)))
    return {
        "rmse": rt(a["mse_joint"], (1, 2)), "left": rt(a["mse_joint"][..., :7], (1, 2)),
        "right": rt(a["mse_joint"][..., 7:], (1, 2)), "mae": a["mae_joint"].mean((1, 2)),
        "moving": rt(a["mse_moving_joint"], (1, 2)),
        "nrmse": np.sqrt(a["mse_joint"].mean(1)/a["var_joint"].mean(1)).mean(1),
        "swap": rt(a["mse_swap_joint"], (1, 2)),
        "gain_big": a["gain_joint"][..., BIG].mean((1, 2)), "gain_small": a["gain_joint"][..., SMALL].mean((1, 2)),
        "ext_big": rt(a["ext_mse_joint"][..., BIG], (1, 2)), "ext_small": rt(a["ext_mse_joint"][..., SMALL], (1, 2)),
        "ext_rel_big": ext(BIG), "ext_rel_small": ext(SMALL),
        "leak_big": rt(a["leak_mse_joint"][..., BIG], (1, 2))}


def paired(base, new):
    """Per-episode RMSE change new-base, seeds averaged first."""
    d = (rt(new["mse_joint"], 2)-rt(base["mse_joint"], 2)).mean(0)
    from scipy.stats import wilcoxon
    return dict(mean=float(d.mean()), improved=int((d < 0).sum()), episodes=len(d),
                p=float(wilcoxon(d).pvalue) if len(d) > 5 else None, per_episode=d.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    summary = {}
    for protocol in ("cv", "official"):
        runs = [json.loads(f.read_text()) for f in sorted(folder.glob(f"{protocol}_f*.json"))]
        t = table(runs)
        m = {k: metrics(a) for k, a in t.items()}
        # References that involve no network; identical across configurations and seeds.
        one = {r["fold"]: r for r in runs}.values()
        ref = {k: float(rt(np.concatenate([r[k] for r in one]))) for k in ("pd_mse", "mean_mse")}
        contrasts = {}
        for arch in {k[0] for k in t}:
            contrasts[f"加入TE | {ARCH[arch]}"] = paired(t[arch, False], t[arch, True])
        for te in (False, True):
            for other in ("joint", "joint_wide"):
                if (other, te) in t:
                    contrasts[f"{ARCH[other]}→分臂 | {'有' if te else '无'}TE"] = paired(t[other, te], t["separate", te])
        summary[protocol] = dict(
            runs=len(runs), references=ref, contrasts=contrasts,
            configs=[dict(arch=k[0], te=k[1], parameters=t[k]["parameters"], best_epochs=t[k]["best_epochs"],
                          **{n: dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), seeds=v.tolist())
                             for n, v in m[k].items()},
                          rmse_joint=rt(t[k]["mse_joint"], (0, 1)).tolist(),
                          gain_joint=t[k]["gain_joint"].mean((0, 1)).tolist()) for k in t])
        with (folder/f"{protocol}_summary.csv").open("w", newline="") as stream:
            w = csv.writer(stream)
            names = list(next(iter(m.values())))
            w.writerow(["arch", "tracking_error", "parameters"]+[f"{n}_{s}" for n in names for s in ("mean", "sd")])
            for k in t:
                w.writerow([*k, t[k]["parameters"]]+[f(m[k][n]) for n in names for f in (np.mean, lambda v: np.std(v, ddof=1))])
        if protocol == "cv":
            figures(folder, t, m, ref)
        print(f"\n== {protocol}: {len(runs)} runs; mean-torque {ref['mean_mse']:.3f} Nm, PD law {ref['pd_mse']:.3f} Nm")
        for k in sorted(t, key=lambda k: (k[1], k[0])):
            print(f"{k[0]:11s} TE={int(k[1])} {t[k]['parameters']} ep {np.median(t[k]['best_epochs']):.0f} "
                  + " ".join(f"{n} {v.mean():.3f}±{v.std(ddof=1):.3f}" for n, v in m[k].items()))
        for n, c in contrasts.items():
            print(n, f"{c['mean']:+.4f} Nm, better in {c['improved']}/{c['episodes']}, p={c['p']}")
    (folder/"summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


def figures(folder, t, m, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Hiragino Sans GB", "Arial Unicode MS"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.labelcolor": MUTED, "axes.unicode_minus": False})
    archs = ["joint", "joint_wide", "separate"]

    def bars(ax, key, title, fmt="{:.2f}", line=None):
        for i, arch in enumerate(archs):
            for s, (te, color) in enumerate(((False, BLUE), (True, ORANGE))):
                v = m[arch, te][key]
                x = i+(s-.5)*.34
                ax.bar(x, v.mean(), .32, color=color, zorder=2)
                ax.plot([x]*len(v), v, "o", ms=4, color=INK, mec="white", mew=.8, zorder=3)
                ax.annotate(fmt.format(v.mean()), (x, max(v.max(), 0)), xytext=(0, 5), textcoords="offset points",
                            ha="center", fontsize=9, zorder=5, bbox=dict(fc="white", ec="none", pad=1))
        ax.set_xticks(range(3), [ARCH[a] for a in archs])
        ax.set_title(title, loc="left", fontsize=11, pad=12)
        ax.grid(axis="y", color=GRID, lw=.8, zorder=0)
        ax.tick_params(length=0)
        ax.set_ylim(0, 1.2)
        if line:
            ax.axhline(line[0], color=MUTED, lw=1)
            ax.annotate(line[1], (1, line[0]), xycoords=("axes fraction", "data"), xytext=(-2, 4),
                        textcoords="offset points", ha="right", fontsize=9, color=MUTED)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained")
    bars(axes[0], "rmse", "自由运动力矩 RMSE（Nm，越低越好）\n真机实测，10 段留出", line=(ref["mean_mse"], "均值力矩基线"))
    bars(axes[1], "gain_big", "J1–J4 外力响应增益（1 = 外力完整保留，0 = 被模型吃掉）\n反事实推算，非实测接触", line=(1, "理想 = 1"))
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    fig.legend(h, ["输入 q, dq（无 TE）", "输入 q, dq, tracking error（有 TE）"], loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(folder/"ablation_main.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), layout="constrained")
    for ax, te in zip(axes, (False, True)):
        for arch, color, marker in (("joint", "#00b894", "o"), ("separate", "#6a4ce2", "s")):
            ax.plot(range(14), rt(t[arch, te]["mse_joint"], (0, 1)), marker, ms=8, color=color, mec="white",
                    label=ARCH[arch], zorder=3)
        ax.plot(range(14), rt(t["joint", te]["var_joint"], (0, 1)), "_", ms=16, color=MUTED, label="力矩自身标准差")
        ax.set_xticks(range(14), [f"{a}{j}" for a in "LR" for j in range(1, 8)])
        ax.set_title(f"各关节 RMSE（Nm）：{'有 TE' if te else '无 TE'}", loc="left", fontsize=11)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_ylim(0)
        ax.tick_params(length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(folder/"ablation_per_joint.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
