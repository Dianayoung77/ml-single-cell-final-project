"""TF-IDF + LSI baseline, following Signac defaults.

TF-IDF  : log1p(TF * IDF * 1e4), TF = counts / cell total, IDF = n_cells / bin total
SVD     : 50 components on the sparse TF-IDF matrix
Embedding: each component standardized; component 1 dropped (it tracks depth), components 2-30 used

LSI itself is deterministic, so it is computed once per bin size and evaluated with
several clustering seeds to show the variation that comes from the kNN graph and Leiden.

Usage: python 03_lsi_baseline.py <dataset> [bin_kb ...]
"""
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from common import RESULTS, evaluate, load

N_COMPONENTS, DIMS = 50, slice(1, 30)
SEEDS = [0, 1, 2]


def lsi(X):
    X = sp.csr_matrix(X, dtype=np.float64)
    tf = sp.diags(1 / np.asarray(X.sum(axis=1)).ravel()) @ X
    idf = X.shape[0] / np.asarray(X.sum(axis=0)).ravel()
    tfidf = (tf @ sp.diags(idf)) * 1e4
    tfidf.data = np.log1p(tfidf.data)
    u = TruncatedSVD(n_components=N_COMPONENTS, algorithm="arpack", random_state=0).fit_transform(tfidf)
    return (u - u.mean(axis=0)) / u.std(axis=0)


def main(dataset, bins):
    emb_dir, out_dir = RESULTS / "embeddings", RESULTS / "lsi"
    emb_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
    summaries, sweeps = [], []
    for kb in bins:
        a = load(dataset, kb)
        comps = lsi(a.X)
        depth = np.log10(a.obs.n_counts.to_numpy())
        r = [abs(np.corrcoef(comps[:, i], depth)[0, 1]) for i in range(N_COMPONENTS)]
        emb = comps[:, DIMS]
        np.save(emb_dir / f"{dataset}_{kb}kb_lsi.npy", emb)
        for seed in SEEDS:
            name = f"{dataset}_{kb}kb_lsi_seed{seed}"
            s, sw = evaluate(emb, a.obs, name, out_dir, seed=seed)
            s.update(n_bins=a.n_vars, depth_corr_comp1=round(r[0], 3), depth_corr_max_kept=round(max(r[1:30]), 3))
            print(s, flush=True)
            summaries.append(s); sweeps.append(sw)
    pd.DataFrame(summaries).to_csv(out_dir / f"summary_{dataset}.csv", index=False)
    pd.concat(sweeps).to_csv(out_dir / f"resolution_sweep_{dataset}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], [int(b) for b in sys.argv[2:]] or [20, 50, 100])
