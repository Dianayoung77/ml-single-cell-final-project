"""Shared loading, filtering and evaluation code, so every method is scored the same way."""
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MIN_CELL_FRAC = 0.01           # keep bins with signal in at least 1% of cells
EVAL_LABEL = "celltype_l1"
EVAL_DROP = {"other", "other T"}
# Zhang: Azimuth score from ADT. Wu: kNN vote fraction from label transfer (06_label_transfer.py),
# evaluated at three lineages because the six-class transfer is only 88% accurate in cross-validation.
EVAL_MIN_SCORE = {"zhang2022": 0.7, "wu2021": 0.6}
LINEAGE = {"Mono": "myeloid", "DC": "myeloid", "CD4 T": "T/NK", "CD8 T": "T/NK", "NK": "T/NK", "B": "B"}
N_NEIGHBORS = 15
RESOLUTIONS = np.round(np.arange(0.1, 2.01, 0.1), 2)

SURFACE, INK, INK2, GREY = "#fcfcfb", "#0b0b0b", "#52514e", "#d4d3cd"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def load(dataset, bin_kb):
    """Read a count matrix and apply the shared bin filter (blacklist + 1% of cells)."""
    a = ad.read_h5ad(PROCESSED / f"{dataset}_H3K27me3_{bin_kb}kb.h5ad")
    keep = (~a.var.blacklist.to_numpy()) & (a.var.n_cells.to_numpy() >= MIN_CELL_FRAC * a.n_obs)
    a = a[:, keep].copy()
    a.uns["bin_filter"] = f"blacklist removed, bins in >= {MIN_CELL_FRAC:.0%} of cells"
    if dataset == "wu2021":
        lab = pd.read_csv(RESULTS / "label_transfer" / "wu2021_transferred_labels.csv", index_col=0).reindex(a.obs_names)
        a.obs["celltype_l1_fine"] = lab.celltype_l1.to_numpy()
        a.obs[EVAL_LABEL] = lab.celltype_l1.map(LINEAGE).to_numpy()
        a.obs[f"{EVAL_LABEL}_score"] = lab.celltype_l1_score.to_numpy()
    a.obs["eval_cell"] = ((a.obs[f"{EVAL_LABEL}_score"] >= EVAL_MIN_SCORE[dataset])
                          & ~a.obs[EVAL_LABEL].isin(EVAL_DROP)).to_numpy()
    return a


def eval_mask(obs):
    """Cells used for ARI, as set in load(): confident labels, ambiguous classes removed."""
    return obs["eval_cell"].astype(bool)


def _leiden(a, res, seed=0):
    sc.tl.leiden(a, resolution=res, key_added="leiden", flavor="igraph", n_iterations=2,
                 directed=False, random_state=seed)
    return a.obs.leiden.to_numpy()


def resolution_for_k(a, k, seed=0, lo=0.01, hi=3.0, iters=30):
    """Bisection on resolution until Leiden returns k clusters (or the closest found)."""
    best = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        n = len(np.unique(_leiden(a, mid, seed)))
        if best is None or abs(n - k) < abs(best[1] - k):
            best = (mid, n)
        if n == k:
            break
        lo, hi = (mid, hi) if n < k else (lo, mid)
    return best


def evaluate(emb, obs, name, out_dir, seed=0):
    """Cluster an embedding on all cells, score ARI on evaluation cells, save UMAP.

    `seed` drives the kNN graph, Leiden and UMAP, so a deterministic embedding such as
    LSI can still show clustering variation across seeds.
    Returns (summary dict, per-resolution DataFrame).
    """
    a = ad.AnnData(obs=obs.copy())
    a.obsm["X_emb"] = emb
    sc.pp.neighbors(a, n_neighbors=N_NEIGHBORS, use_rep="X_emb", random_state=seed)
    m = eval_mask(a.obs).to_numpy()
    truth = a.obs[EVAL_LABEL].to_numpy()[m]
    k = len(np.unique(truth))

    res_k, n_k = resolution_for_k(a, k, seed)
    ari_k = adjusted_rand_score(truth, _leiden(a, res_k, seed)[m])
    sweep = pd.DataFrame([{"resolution": r, "n_clusters": len(np.unique(c := _leiden(a, r, seed))),
                           "ari": adjusted_rand_score(truth, c[m])} for r in RESOLUTIONS])
    summary = {"name": name, "n_cells": a.n_obs, "n_eval_cells": int(m.sum()), "k_target": k,
               "resolution_k": round(res_k, 4), "n_clusters_k": n_k, "ari_matched_k": round(ari_k, 4),
               "ari_sweep_max": round(sweep.ari.max(), 4)}
    if "replicate" in a.obs:
        # share of kNN neighbours from the cell's own sample, against the share expected under random mixing
        rep = a.obs.replicate.astype(str).to_numpy()
        nn = a.obsp["distances"].tolil().rows
        same = np.mean([np.mean(rep[r] == rep[i]) for i, r in enumerate(nn)])
        expected = float((pd.Series(rep).value_counts(normalize=True) ** 2).sum())
        summary.update(same_replicate_frac=round(same, 4), same_replicate_expected=round(expected, 4))

    sc.tl.umap(a, random_state=seed)
    plot_umap(a, m, name, out_dir / f"umap_{name}.png")
    np.save(out_dir / f"umap_{name}.npy", a.obsm["X_umap"])
    return summary, sweep.assign(name=name)


def plot_umap(a, m, name, path):
    xy = a.obsm["X_umap"]
    lab = a.obs[EVAL_LABEL].to_numpy()
    classes = sorted(np.unique(lab[m]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax = axes[0]
    ax.scatter(*xy[~m].T, s=2, c=GREY, lw=0, rasterized=True, label="not evaluated")
    for cls, col in zip(classes, CATEGORICAL):
        sel = m & (lab == cls)
        ax.scatter(*xy[sel].T, s=2, c=col, lw=0, rasterized=True, label=cls)
        cx, cy = np.median(xy[sel], axis=0)
        ax.text(cx, cy, cls, color=INK, fontsize=9, ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.8))
    ax.legend(frameon=False, fontsize=8, markerscale=5, labelcolor=INK, loc="best")
    ax.set_title(f"{name}: {EVAL_LABEL}", color=INK, fontsize=10, loc="left")
    ax = axes[1]
    depth = np.log10(a.obs["n_counts"].to_numpy())
    p = ax.scatter(*xy.T, s=2, c=depth, cmap="Blues", lw=0, rasterized=True)
    cb = fig.colorbar(p, ax=ax, shrink=0.8)
    cb.set_label("log10 counts per cell", color=INK2)
    ax.set_title(f"{name}: sequencing depth", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
