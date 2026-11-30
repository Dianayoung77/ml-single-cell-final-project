"""Collect ARI results for all methods on one dataset and plot ARI against cluster number.

Usage: python 05_compare.py <dataset>
"""
import json
import re
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CATEGORICAL, INK, INK2, RESULTS, SURFACE

METHODS = ["lsi", "peakvi", "poissonvi"]
COLORS = dict(zip(METHODS, CATEGORICAL))


def parse(name):
    m = re.match(r"(?P<dataset>.+?)_(?P<kb>\d+)kb_(?P<method>[a-z]+)(?:_seed(?P<seed>\d+))?$", name)
    return m.groupdict()


def main(dataset):
    rows = []
    lsi = pd.read_csv(RESULTS / "lsi" / f"summary_{dataset}.csv")
    rows += lsi.to_dict("records")
    for m in ("peakvi", "poissonvi"):
        for f in sorted((RESULTS / m).glob(f"summary_{dataset}_*.json")):
            rows.append(json.loads(f.read_text()))
    summ = pd.DataFrame(rows)
    summ = pd.concat([summ, summ.name.apply(lambda n: pd.Series(parse(n)))], axis=1)
    summ["kb"] = summ.kb.astype(int)
    summ["seed"] = summ.seed.fillna("-")
    cols = ["method", "kb", "seed", "n_bins", "ari_matched_k", "ari_sweep_max", "epochs", "train_minutes"]
    table = summ[[c for c in cols if c in summ]].sort_values(["kb", "method", "seed"])
    table.to_csv(RESULTS / f"comparison_{dataset}.csv", index=False)
    agg = (table.groupby(["kb", "method"]).ari_matched_k
           .agg(n_seeds="size", mean="mean", sd="std", min="min", max="max").round(3).reset_index())
    agg.to_csv(RESULTS / f"comparison_{dataset}_by_seed.csv", index=False)
    print(agg.to_string(index=False))

    # Figure: ARI at matched k, one dot per seed, bar at the mean
    kbs = sorted(table.kb.unique())
    fig, ax = plt.subplots(figsize=(7, 3.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
    width = 0.26
    for j, m in enumerate(METHODS):
        for i, kb in enumerate(kbs):
            v = table[(table.method == m) & (table.kb == kb)].ari_matched_k.to_numpy()
            x = i + (j - 1) * width
            ax.scatter(np.full(len(v), x) + np.linspace(-0.04, 0.04, len(v)), v, s=36, color=COLORS[m],
                       edgecolor=SURFACE, linewidth=1.5, zorder=3, label=m if i == 0 else None)
            ax.hlines(v.mean(), x - 0.09, x + 0.09, color=INK, lw=2, zorder=4)
    ax.set_xticks(range(len(kbs)), [f"{kb} kb" for kb in kbs])
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_ylabel(f"ARI at {int(summ.k_target.iloc[0])} clusters", color=INK2)
    ax.set_title(f"{dataset}: one dot per seed, black bar = mean", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / f"fig_ari_by_seed_{dataset}.png", dpi=150, facecolor=SURFACE)

    sweeps = [pd.read_csv(RESULTS / "lsi" / f"resolution_sweep_{dataset}.csv")]
    for m in ("peakvi", "poissonvi"):
        sweeps += [pd.read_csv(f) for f in (RESULTS / m).glob(f"resolution_sweep_{dataset}_*.csv")]
    sw = pd.concat(sweeps)
    sw = pd.concat([sw, sw.name.apply(lambda n: pd.Series(parse(n)))], axis=1)
    sw["kb"] = sw.kb.astype(int)

    kbs = sorted(sw.kb.unique())
    fig, axes = plt.subplots(1, len(kbs), figsize=(4.3 * len(kbs), 3.8), sharey=True, facecolor=SURFACE)
    for ax, kb in zip(axes, kbs):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
        for m in METHODS:
            for _, g in sw[(sw.kb == kb) & (sw.method == m)].groupby("name"):
                g = g.groupby("n_clusters").ari.max().reset_index()
                ax.plot(g.n_clusters, g.ari, color=COLORS[m], lw=1.2, alpha=0.7, marker="o", ms=3, label=m)
        ax.axvline(6, color=INK2, lw=1, ls=":")
        ax.set_xscale("log"); ax.set_xlim(1.5, 60)
        ax.set_xticks([2, 3, 6, 10, 20, 40])
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(colors=INK2, labelsize=9)
        ax.set_title(f"{dataset}, {kb} kb", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("number of Leiden clusters", color=INK2)
    axes[0].set_ylabel("ARI vs celltype_l1", color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    axes[-1].legend(uniq.values(), uniq.keys(), frameon=False, labelcolor=INK)
    axes[0].text(6.2, 0.02, "6 labelled types", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / f"fig_ari_vs_clusters_{dataset}.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main(sys.argv[1])
