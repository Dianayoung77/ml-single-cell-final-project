"""Transfer celltype_l1 labels from Zhang et al. (reference) to Wu et al. (query).

Reference : Zhang evaluation cells (6 classes, l1 score >= 0.7), 100 kb bins after the shared filter
Projection: LSI fitted on the reference only (TF-IDF with reference IDF, 50-component SVD,
            standardized with reference mean/sd, components 2-30); query cells are projected
            with the reference IDF and loadings, as in Signac's LSI projection
Prediction: majority vote among the 30 nearest reference cells; score = winning vote fraction

Validation: 5-fold cross-validation inside the reference, refitting LSI on each training fold.
Sanity check: fraction of fragments in Zhang-defined signal bins (from 01_barcode_qc.py),
              which separates myeloid (~0.8) from lymphoid (~0.5) cells and is not used here.

Usage: python 06_label_transfer.py
"""
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

from common import EVAL_LABEL, PROCESSED, RESULTS, eval_mask, load

BIN_KB, K, N_COMPONENTS, DIMS = 100, 30, 50, slice(1, 30)
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]


class ReferenceLSI:
    def fit(self, X):
        X = sp.csr_matrix(X, dtype=np.float64)
        self.idf = X.shape[0] / np.asarray(X.sum(axis=0)).ravel()
        self.svd = TruncatedSVD(n_components=N_COMPONENTS, algorithm="arpack", random_state=0)
        u = self.svd.fit_transform(self._tfidf(X))
        self.mu, self.sd = u.mean(axis=0), u.std(axis=0)
        return self

    def _tfidf(self, X):
        X = sp.csr_matrix(X, dtype=np.float64)
        tf = sp.diags(1 / np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1)) @ X
        t = (tf @ sp.diags(self.idf)) * 1e4
        t.data = np.log1p(t.data)
        return t

    def transform(self, X):
        return ((self.svd.transform(self._tfidf(X)) - self.mu) / self.sd)[:, DIMS]


def knn_predict(ref_xy, ref_lab, query_xy):
    idx = NearestNeighbors(n_neighbors=K).fit(ref_xy).kneighbors(query_xy, return_distance=False)
    votes = pd.DataFrame(ref_lab[idx]).apply(lambda r: r.value_counts(), axis=1).fillna(0)
    return votes.idxmax(axis=1).to_numpy(), (votes.max(axis=1) / K).to_numpy()


def main():
    out = RESULTS / "label_transfer"
    out.mkdir(parents=True, exist_ok=True)

    zh = load("zhang2022", BIN_KB)
    zh = zh[eval_mask(zh.obs).to_numpy()].copy()
    ref_lab = zh.obs[EVAL_LABEL].astype(str).to_numpy()
    print(f"reference: {zh.n_obs} cells x {zh.n_vars} bins", pd.Series(ref_lab).value_counts().to_dict(), flush=True)

    # 1. cross-validation inside the reference
    pred, score = np.empty(zh.n_obs, dtype=object), np.zeros(zh.n_obs)
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(zh.X, ref_lab)):
        lsi = ReferenceLSI().fit(zh.X[tr])
        pred[te], score[te] = knn_predict(lsi.transform(zh.X[tr]), ref_lab[tr], lsi.transform(zh.X[te]))
        print(f"  fold {fold}: accuracy {(pred[te] == ref_lab[te]).mean():.3f}", flush=True)
    cv = pd.DataFrame({"true": ref_lab, "pred": pred, "score": score}, index=zh.obs_names)
    cv.to_csv(out / "cv_predictions_zhang2022.csv")
    print(f"\nCV accuracy, all cells: {(cv.true == cv.pred).mean():.3f}")
    print("\nper-class recall:")
    print(cv.groupby("true").apply(lambda g: (g.pred == g.true).mean()).round(3).to_string())
    print("\nconfusion (rows true, columns predicted):")
    print(pd.crosstab(cv.true, cv.pred).to_string())
    calib = pd.DataFrame([{"min_score": t, "kept_frac": (cv.score >= t).mean(),
                           "accuracy": (cv[cv.score >= t].true == cv[cv.score >= t].pred).mean()} for t in THRESHOLDS])
    calib.round(3).to_csv(out / "cv_calibration_zhang2022.csv", index=False)
    print("\nscore threshold vs kept fraction and accuracy:")
    print(calib.round(3).to_string(index=False))

    # 2. transfer to Wu
    wu = ad.read_h5ad(PROCESSED / f"wu2021_H3K27me3_{BIN_KB}kb.h5ad")
    wu = wu[:, zh.var_names].copy()
    lsi = ReferenceLSI().fit(zh.X)
    wu_pred, wu_score = knn_predict(lsi.transform(zh.X), ref_lab, lsi.transform(wu.X))
    labels = pd.DataFrame({"celltype_l1": wu_pred, "celltype_l1_score": wu_score,
                           "replicate": wu.obs.replicate.to_numpy()}, index=wu.obs_names)
    labels.to_csv(out / "wu2021_transferred_labels.csv")
    print(f"\nWu: {wu.n_obs} cells; predicted l1:", labels.celltype_l1.value_counts().to_dict())
    print("by replicate (fractions):")
    print(pd.crosstab(labels.replicate, labels.celltype_l1, normalize="index").round(3).to_string())
    print("\nWu score threshold vs kept fraction:",
          {t: round((labels.celltype_l1_score >= t).mean(), 3) for t in THRESHOLDS})

    # 3. sanity check with the signal-bin fraction
    qc = pd.concat([pd.read_csv(RESULTS / "qc" / f"barcode_stats_Wu_{r}.csv", index_col=0)
                    .rename(index=lambda b, r=r: f"{r}_{b}") for r in ("R1", "R2")])
    labels["frac_signal"] = qc.frac_signal.reindex(labels.index).to_numpy()
    print("\nmedian fraction in signal bins by predicted label (Zhang: Mono ~0.79, lymphoid ~0.54):")
    print(labels.groupby("celltype_l1").frac_signal.median().round(3).to_string())
    labels.to_csv(out / "wu2021_transferred_labels.csv")


if __name__ == "__main__":
    main()
