"""Train PeakVI or PoissonVI on an H3K27me3 matrix, with scvi-tools defaults.

peakvi    : the matrix is binarized before setup, so both the encoder input and the
            Bernoulli reconstruction target are 0/1 (PeakVI itself only binarizes the target).
poissonvi : raw unique-fragment counts, Poisson likelihood. POISSONVI subclasses PEAKVI,
            so network size and the training schedule share the same defaults.

Usage: python 04_train_vae.py <peakvi|poissonvi> <dataset> <bin_kb> <seed>
"""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scvi
import torch

from common import INK, INK2, RESULTS, SURFACE, evaluate, load

MODELS = {"peakvi": scvi.model.PEAKVI, "poissonvi": scvi.external.POISSONVI}


def main(method, dataset, kb, seed):
    name = f"{dataset}_{kb}kb_{method}_seed{seed}"
    emb_dir, out_dir = RESULTS / "embeddings", RESULTS / method
    emb_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)

    a = load(dataset, kb)
    a.X = (a.X > 0).astype(np.float32) if method == "peakvi" else a.X.astype(np.float32)
    scvi.settings.seed = seed
    cls = MODELS[method]
    cls.setup_anndata(a)
    model = cls(a)
    print(model, flush=True)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train(accelerator="gpu")
    minutes = (time.time() - t0) / 60
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    emb = model.get_latent_representation()
    np.save(emb_dir / f"{name}.npy", emb)
    model.save(RESULTS / "models" / name, overwrite=True)

    hist = pd.concat([model.history[k] for k in ("elbo_train", "elbo_validation")], axis=1)
    hist.to_csv(out_dir / f"history_{name}.csv")
    fig, ax = plt.subplots(figsize=(6, 3.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(hist.index, hist.elbo_train, color="#2a78d6", lw=2, label="train")
    ax.plot(hist.index, hist.elbo_validation, color="#eb6834", lw=2, label="validation")
    ax.set_xlabel("epoch", color=INK2); ax.set_ylabel("negative ELBO", color=INK2)
    ax.set_title(name, color=INK, fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout(); fig.savefig(out_dir / f"loss_{name}.png", dpi=150, facecolor=SURFACE)

    summary, sweep = evaluate(emb, a.obs, name, out_dir, seed=seed)
    summary.update(n_bins=a.n_vars, n_hidden=getattr(model.module, "n_hidden", None), n_latent=emb.shape[1],
                   epochs=len(hist), train_minutes=round(minutes, 1), peak_gpu_gb=round(peak_gb, 2))
    sweep.to_csv(out_dir / f"resolution_sweep_{name}.csv", index=False)
    (out_dir / f"summary_{name}.json").write_text(json.dumps(summary, indent=2, default=float))
    print(summary, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
