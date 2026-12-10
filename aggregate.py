"""
aggregate.py -- combine the 3-seed runs (recall + overwrite) into tables and figures.
Usage: python aggregate.py
"""
import math
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ORDER = ["lstm", "stpn", "stp_no_ach", "init_win2", "init_both",
         "ach_const", "ach_const1", "ach_no_tm", "ach_full", "ach_oracle"]
GROUP = {"lstm": "recurrent baseline",
         "stpn": "fast weights, no gain", "stp_no_ach": "fast weights, no gain",
         "init_win2": "no gates, rescaled init", "init_both": "no gates, rescaled init"}
COLORS = {"recurrent baseline": "#666666", "fast weights, no gain": "#D55E00",
          "no gates, rescaled init": "#009E73", "ACh-style gain": "#0072B2"}
TASKS = {
    "recall": dict(tags=["main_s0", "main_s1", "main_s2", "ctrl_s0", "ctrl_s1", "ctrl_s2",
                         "init_s0", "init_s1", "init_s2"],
                   kind="load", hard=6,
                   curve_label="accuracy (K=3, D=6)",
                   hard_label="final accuracy, K=6"),
    "overwrite": dict(tags=["ow_s0", "ow_s1", "ow_s2"],
                      kind="overwrite", hard=4,
                      curve_label="accuracy (3 repeats)",
                      hard_label="final accuracy, 4 repeats"),
}


def group(m):
    return GROUP.get(m, "ACh-style gain")


def load(prefix, task, tags):
    frames = []
    for t in tags:
        f = f"results/{prefix}_{task}_{t}.csv"
        if os.path.exists(f):
            frames.append(pd.read_csv(f))
    df = pd.concat(frames, ignore_index=True)
    return df[df.model.isin(ORDER)]


tables = {}
for task, cfg in TASKS.items():
    log = load("log", task, cfg["tags"])
    fin = load("final", task, cfg["tags"])
    rows = []
    for (m, s), g in log.groupby(["model", "seed"]):
        g = g.sort_values("step")
        hit = g[g.eval_acc >= 0.9]
        rows.append(dict(task=task, model=m, seed=int(s),
                         steps_to_90=float(hit.step.min()) if len(hit) else np.nan))
    ps = pd.DataFrame(rows)
    hard = fin[(fin.kind == cfg["kind"]) & (fin.level == cfg["hard"])]
    hard = hard[["model", "seed", "acc"]].rename(columns={"acc": "hard"})
    ps = ps.merge(hard, on=["model", "seed"])
    tables[task] = ps

    print(f"\n{task}: steps to 90% accuracy, and {cfg['hard_label']}")
    print("model         solved   steps to 90% (s0 / s1 / s2)    hardest-level accuracy")
    for m in ORDER:
        d = ps[ps.model == m].sort_values("seed")
        if d.empty:
            continue
        st = " / ".join("never" if np.isnan(v) else str(int(v)) for v in d.steps_to_90)
        hv = " / ".join(f"{v:.2f}" for v in d.hard)
        print(f"{m:12s}  {int(d.steps_to_90.notna().sum())}/{len(d)}      {st:30s}  {hv}")

    models = [m for m in ORDER if m in set(log.model)]
    ncol = 5
    nrow = math.ceil(len(models) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.6 * nrow + 0.8),
                             sharey=True, squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, m in zip(axes.ravel(), models):
        ax.set_visible(True)
        for s, g in log[log.model == m].groupby("seed"):
            g = g.sort_values("step")
            ax.plot(g.step, g.eval_acc, lw=1.4, label=f"seed {int(s)}")
        ax.axhline(0.125, ls="--", c="gray", lw=0.8)
        ax.set_title(m, fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("training step", fontsize=8)
    for r in range(nrow):
        axes[r, 0].set_ylabel(cfg["curve_label"], fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(f"{task}: learning curves per seed (dashed = chance)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(f"results/fig_curves_{task}.png", dpi=150)
    plt.close(fig)

pd.concat(tables.values(), ignore_index=True).to_csv("results/per_seed_all.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
for j, (task, cfg) in enumerate(TASKS.items()):
    ps = tables[task]
    models = [m for m in ORDER if m in set(ps.model)]
    xs = {m: i for i, m in enumerate(models)}
    top, bot = axes[0, j], axes[1, j]
    for _, r in ps.iterrows():
        x = xs[r.model] + (r.seed - 1) * 0.12
        col = COLORS[group(r.model)]
        if np.isnan(r.steps_to_90):
            top.scatter(x, 3200, marker="x", color="k")
        else:
            top.scatter(x, r.steps_to_90, color=col)
        bot.scatter(x, r.hard, color=col)
    top.axhline(3000, ls=":", c="gray")
    top.set_ylim(0, 3400)
    top.set_title(task)
    top.set_ylabel("steps to 90% accuracy")
    bot.set_ylim(0, 1.03)
    bot.axhline(0.125, ls="--", c="gray", lw=0.8)
    bot.set_ylabel(cfg["hard_label"])
    for a in (top, bot):
        a.set_xticks(range(len(models)))
        a.set_xticklabels(models, rotation=35, ha="right", fontsize=9)
handles = [Line2D([0], [0], marker="o", ls="", color=c, label=g) for g, c in COLORS.items()]
handles.append(Line2D([0], [0], marker="x", ls="", color="k", label="not reached in 3000"))
axes[0, 0].legend(handles=handles, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig("results/fig_summary.png", dpi=150)
plt.close(fig)

f = "results/mq_mq_s0.csv"
if os.path.exists(f):
    mq = pd.read_csv(f)
    print("\nmulti-query (seed 0, final): accuracy by query position")
    print(mq.pivot_table(index=["model", "K", "D"], columns="query", values="acc").round(2).to_string())

print("\nsaved: results/per_seed_all.csv, fig_curves_recall.png, fig_curves_overwrite.png, fig_summary.png")
