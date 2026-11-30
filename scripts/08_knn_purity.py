"""Clustering-free score: kNN label purity of each saved embedding.

For every evaluation cell, the share of its 15 nearest evaluation-cell neighbours that carry the
same label; averaged within each class, then across classes (so small classes such as B count
as much as T/NK). Unlike ARI at a fixed k, it does not depend on where Leiden draws its cuts.

Scored at three lineages on both datasets, and at the six Zhang classes.
Usage: python 08_knn_purity.py
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from common import EVAL_LABEL, LINEAGE, N_NEIGHBORS, RESULTS, eval_mask, load

KBS, SEEDS = [20, 50, 100], [0, 1, 2]


def purity(emb, lab):
    idx = NearestNeighbors(n_neighbors=N_NEIGHBORS + 1).fit(emb).kneighbors(emb, return_distance=False)[:, 1:]
    same = (lab[idx] == lab[:, None]).mean(axis=1)
    return pd.Series(same).groupby(lab).mean().mean()


def main():
    rows = []
    for dataset, levels in [("zhang2022", ["l1", "lineage"]), ("wu2021", ["lineage"])]:
        for kb in KBS:
            obs = load(dataset, kb).obs
            m = eval_mask(obs).to_numpy()
            l1 = obs[EVAL_LABEL].astype(str).to_numpy()[m]
            labels = {"l1": l1, "lineage": pd.Series(l1).map(LINEAGE).fillna(pd.Series(l1)).to_numpy()}
            for method in ("lsi", "peakvi", "poissonvi"):
                for seed in ([0] if method == "lsi" else SEEDS):  # LSI embedding has no seed
                    f = f"{dataset}_{kb}kb_lsi.npy" if method == "lsi" else f"{dataset}_{kb}kb_{method}_seed{seed}.npy"
                    emb = np.load(RESULTS / "embeddings" / f)[m]
                    for level in levels:
                        rows.append({"dataset": dataset, "level": level, "kb": kb, "method": method,
                                     "seed": seed, "knn_purity": purity(emb, labels[level])})
    table = pd.DataFrame(rows)
    out = RESULTS / "knn_purity"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "knn_purity_all.csv", index=False)
    agg = table.groupby(["dataset", "level", "kb", "method"]).knn_purity.agg(["mean", "min", "max"]).round(3)
    agg.to_csv(out / "knn_purity_summary.csv")
    print(agg.unstack("method")["mean"].to_string())


if __name__ == "__main__":
    main()
