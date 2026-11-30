"""Re-score the saved Zhang embeddings at three lineages (myeloid / T-NK / B), as used for Wu.

Same evaluation cells as the six-class run (l1 score >= 0.7, other/other T dropped), labels
collapsed with LINEAGE, Leiden bisected to k = 3. No retraining: embeddings come from
results/embeddings. This separates the effect of label granularity from the effect of dataset
when comparing the Zhang and Wu rankings.

Usage: python 07_lineage_eval.py
"""
import numpy as np
import pandas as pd

from common import EVAL_LABEL, LINEAGE, RESULTS, evaluate, load

DATASET, KBS, SEEDS = "zhang2022", [20, 50, 100], [0, 1, 2]


def main():
    out = RESULTS / "lineage_eval"
    out.mkdir(parents=True, exist_ok=True)
    emb_dir = RESULTS / "embeddings"
    rows = []
    for kb in KBS:
        obs = load(DATASET, kb).obs
        obs[EVAL_LABEL] = obs[EVAL_LABEL].map(LINEAGE).fillna(obs[EVAL_LABEL]).to_numpy()
        for method in ("lsi", "peakvi", "poissonvi"):
            for seed in SEEDS:
                f = f"{DATASET}_{kb}kb_lsi.npy" if method == "lsi" else f"{DATASET}_{kb}kb_{method}_seed{seed}.npy"
                summary, _ = evaluate(np.load(emb_dir / f), obs, f"{DATASET}_{kb}kb_{method}_seed{seed}_lineage", out, seed=seed)
                rows.append({"kb": kb, "method": method, "seed": seed, **summary})
                print(summary["name"], f"ARI={summary['ari_matched_k']:.3f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / f"summary_{DATASET}_lineage.csv", index=False)
    agg = (table.groupby(["kb", "method"]).ari_matched_k
           .agg(mean="mean", sd="std", min="min", max="max").round(3).reset_index())
    agg.to_csv(out / f"comparison_{DATASET}_lineage_by_seed.csv", index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
