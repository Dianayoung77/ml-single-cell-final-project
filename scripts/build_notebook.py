import sys
import nbformat as nbf

out = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final project: PeakVI and PoissonVI on single-cell H3K27me3 CUT&Tag

This notebook records the analysis so far. The heavy steps, which read the fragment files, build the count matrices and train the models, live in `scripts/`. With `RUN_HEAVY = False` every cell reads the saved outputs; set it to `True` to rerun the scripts from here.

Contents
1. Datasets
2. Barcode QC
3. Count matrices
4. Evaluation protocol
5. LSI baseline
6. PeakVI and PoissonVI
7. Comparison on dataset A
8. Labels for dataset B by transfer from A
9. Comparison on dataset B
10. Checking the metric: kNN label purity
11. Conclusions
""")

code("""
import subprocess
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from IPython.display import Image, display

warnings.filterwarnings("ignore")

ROOT = Path.cwd()                       # notebook lives in final_project/
SCRIPTS = ROOT / "scripts"
RAW, PROCESSED, RESULTS = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "results"
sys.path.insert(0, str(SCRIPTS))
import json
from common import EVAL_LABEL, LINEAGE, N_NEIGHBORS, eval_mask, load

RUN_HEAVY = False                       # True reruns the scripts (about 30 min in total)


def run(*args):
    \"\"\"Run one pipeline script with this kernel's Python and show its last lines.\"\"\"
    r = subprocess.run([sys.executable, *map(str, args)], cwd=SCRIPTS, capture_output=True, text=True)
    print("\\n".join(r.stdout.strip().splitlines()[-15:]))
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
""")

md("""
---
# Part 1: Datasets

Both datasets profile H3K27me3 in human PBMCs.

- **Dataset A, Zhang et al. 2022 (scCUT&Tag-pro).** Surface proteins were measured in the same cells, and the authors' cell type labels come from mapping those protein profiles with Azimuth. The labels therefore do not depend on the chromatin data, which makes this the fair test set. Fragments from GEO [GSE195725](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE195725); the authors' Seurat object `H3K27me3.rds` from [Zenodo 5504061](https://zenodo.org/records/5504061).
- **Dataset B, Wu et al. 2021 (scCUT&Tag).** The dataset named in the proposal. Its published annotation came from clustering the H3K27me3 data itself, so it is not used as ground truth. Fragments for two PBMC samples, R1 and R2, from GEO [GSE157910](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157910). GEO gives no list of cell barcodes.

The cell type annotation table was exported from the `.rds` with base R, because `rds2py` cannot parse one of its columns.
""")

code("""
for f in sorted(RAW.rglob("*")):
    if f.is_file():
        print(f"{f.relative_to(RAW)!s:75s} {f.stat().st_size / 1e6:8.1f} MB")
""")

code("""
meta = pd.read_csv(RAW / "zhang2022" / "H3K27me3_metadata.csv")
print("Zhang cells:", len(meta))
print("\\ncelltype l1:", meta["predicted.celltype.l1"].value_counts().to_dict())
print("number of l2 types:", meta["predicted.celltype.l2"].nunique())
print("\\nl1 score quantiles:", meta["predicted.celltype.l1.score"].quantile([.1, .25, .5]).round(2).to_dict())
print("HTO:", meta["HTO_classification.global"].value_counts().to_dict())
""")

md("""
---
# Part 2: Barcode QC

`scripts/01_barcode_qc.py` counts unique fragments per barcode on chr1-22 and chrX. It also computes the fraction of each barcode's fragments that fall in H3K27me3 signal bins, defined as the top 10% of 5 kb bins in a pseudobulk of the 8,232 annotated Zhang cells. The Zhang barcodes serve as a control, since we know which of them are real cells.
""")

code("""
if RUN_HEAVY:
    run("01_barcode_qc.py", ROOT)
else:
    run("01_barcode_qc.py", ROOT, "--plots-only")
display(Image(RESULTS / "qc" / "fig_knee_plots.png"))
""")

md("""
In all three files the barcode rank curve drops steeply between 30 and 75 fragments, which separates cells from empty droplets. The authors' Zhang cells span 101 to 4,382 fragments. For Wu we keep barcodes with 250 to 5,000 fragments in each file, the range Zhang et al. applied to this same data. The lower bound sits well above the drop, and the upper bound removes likely doublets, since Wu has no hashtags. This gives about 23,600 Wu cells, while Zhang et al. report 8,362; their paper does not state the extra filtering, so we could not reproduce that number.
""")

code("""
display(Image(RESULTS / "qc" / "fig_signal_fraction.png"))
z = pd.read_csv(RESULTS / "qc" / "barcode_stats_Zhang.csv", index_col=0)
m = meta.set_index("barcode").join(z)
print(m.groupby("predicted.celltype.l1").frac_signal.median().round(3).sort_values().to_string())
""")

md("""
The fraction in signal bins is bimodal, but the two modes are lineages rather than cells and background. Monocytes and DCs sit near 0.75 to 0.79 and lymphocytes near 0.53 to 0.57, because the pseudobulk is dominated by monocytes. Filtering on this fraction would remove one lineage, so it is not used as a QC filter.
""")

md("""
---
# Part 3: Count matrices

`scripts/02_build_matrices.py` builds one AnnData per dataset and bin size. Each unique fragment goes to the bin containing its midpoint, only chr1-22 and chrX are used, and `X` keeps raw counts. Wu barcodes get an `R1_` or `R2_` prefix, because the two files share 67,245 barcodes. The script checks that each matrix total equals the QC fragment count.

The shared bin filter in `scripts/common.py` drops ENCODE blacklist bins and bins with signal in fewer than 1% of cells. A 5% threshold would leave only 880 bins for Zhang at 20 kb.
""")

code("""
if RUN_HEAVY:
    run("02_build_matrices.py", ROOT)

rows = []
for ds in ["zhang2022", "wu2021"]:
    for kb in [20, 50, 100]:
        a = ad.read_h5ad(PROCESSED / f"{ds}_H3K27me3_{kb}kb.h5ad")
        rows.append({"dataset": ds, "bin_kb": kb, "cells": a.n_obs, "bins": a.n_vars,
                     "median_counts": int(np.median(a.obs.n_counts)),
                     "nonzero_gt1": round((a.X.data > 1).mean(), 3),
                     "bins_after_filter": load(ds, kb).n_vars})
pd.DataFrame(rows)
""")

md("""
The matrices are very sparse. Among nonzero entries only 3.5% to 11% exceed one fragment, so binarization removes little information, and PeakVI and PoissonVI may behave similarly. Wu cells carry about twice as many fragments as Zhang cells.
""")

md("""
---
# Part 4: Evaluation protocol

All methods go through `evaluate()` in `scripts/common.py`. A kNN graph with 15 neighbours is built on the embedding of all cells, Leiden resolution is bisected until there are as many clusters as label classes, and ARI is computed on the evaluation cells. ARI is also reported over resolutions 0.1 to 2.0, because it depends on the number of clusters. Evaluation cells have an l1 score of at least 0.7; the ambiguous classes `other` and `other T` are dropped.

Every configuration is run with seeds 0, 1 and 2, and the seed also drives the kNN graph, Leiden and UMAP. LSI is deterministic, so it is computed once per bin size and clustered with the three seeds. Its spread therefore reflects clustering alone, while the VAE spread also includes training.
""")

code("""
a = load("zhang2022", 100)
mask = eval_mask(a.obs)
print("evaluation cells:", int(mask.sum()), "of", a.n_obs)
print(a.obs.loc[mask, EVAL_LABEL].value_counts().loc[lambda s: s > 0].to_dict())
""")

md("""
---
# Part 5: LSI baseline

`scripts/03_lsi_baseline.py` follows Signac defaults: TF-IDF as log1p(TF × IDF × 10^4), a 50-component SVD, standardized components, and components 2 to 30 for the embedding, since component 1 tracks sequencing depth.
""")

code("""
if RUN_HEAVY:
    run("03_lsi_baseline.py", "zhang2022")
pd.read_csv(RESULTS / "lsi" / "summary_zhang2022.csv")[
    ["name", "n_bins", "ari_matched_k", "ari_sweep_max", "depth_corr_comp1", "depth_corr_max_kept"]]
""")

code("""
display(Image(RESULTS / "lsi" / "umap_zhang2022_100kb_lsi_seed0.png"))
display(Image(RESULTS / "lsi" / "umap_zhang2022_20kb_lsi_seed0.png"))
""")

md("""
Larger bins help LSI: mean ARI at six clusters rises from 0.20 at 20 kb to 0.50 at 100 kb, and the 20 kb UMAP shows little structure beyond the myeloid and lymphoid split. The clustering seed alone moves ARI by up to 0.12 at 100 kb. The table below breaks down the 100 kb clustering for seed 0.
""")

code("""
b = ad.AnnData(obs=a.obs.copy())
b.obsm["X"] = np.load(RESULTS / "embeddings" / "zhang2022_100kb_lsi.npy")
sc.pp.neighbors(b, n_neighbors=N_NEIGHBORS, use_rep="X", random_state=0)
res_k = pd.read_csv(RESULTS / "lsi" / "summary_zhang2022.csv").set_index("name").loc["zhang2022_100kb_lsi_seed0", "resolution_k"]
sc.tl.leiden(b, resolution=res_k, flavor="igraph", n_iterations=2, directed=False, random_state=0)
display(pd.crosstab(b.obs.loc[mask, EVAL_LABEL], b.obs.loc[mask, "leiden"]))

mono = mask & (b.obs[EVAL_LABEL] == "Mono")
top2 = b.obs.loc[mono, "leiden"].value_counts().index[:2]
for c in top2:
    sel = mono & (b.obs.leiden == c)
    print(f"Mono cluster {c}: {sel.sum()} cells, median log10 counts {np.log10(b.obs.loc[sel, 'n_counts']).median():.2f}, "
          f"{(b.obs.loc[sel, 'celltype_l2'] == 'CD14 Mono').mean():.0%} CD14 Mono")
""")

md("""
B cells and DCs form their own clusters, NK cells merge with CD8 T cells, and monocytes split in two. The two monocyte clusters differ in depth by about 2.3-fold, so the split is at least partly a depth artefact that survives dropping the first LSI component.
""")

md("""
---
# Part 6: PeakVI and PoissonVI

`scripts/04_train_vae.py` trains either model with scvi-tools 1.5.1 defaults: hidden width √(bins), latent size √(hidden), at most 500 epochs, learning rate 1e-4 and early stopping on validation reconstruction loss. For PeakVI the matrix is binarized before setup, so the encoder also sees 0/1 input; PeakVI itself only binarizes the reconstruction target. PoissonVI subclasses PeakVI and uses the same defaults with raw fragment counts. It is built on scvi's general VAE module, so besides the likelihood it differs from PeakVI in its activation function and in using the observed library size instead of a learned depth factor.
""")

code("""
if RUN_HEAVY:
    for seed in [0, 1, 2]:
        for method in ["peakvi", "poissonvi"]:
            for kb in [20, 50, 100]:
                run("04_train_vae.py", method, "zhang2022", kb, seed)

rows = [json.loads(f.read_text()) for m in ["peakvi", "poissonvi"]
        for f in sorted((RESULTS / m).glob("summary_zhang2022_*.json"))]
pd.DataFrame(rows)[["name", "n_bins", "n_hidden", "n_latent", "epochs", "train_minutes", "peak_gpu_gb", "ari_matched_k"]]
""")

code("""
display(Image(RESULTS / "peakvi" / "loss_zhang2022_100kb_peakvi_seed0.png"))
display(Image(RESULTS / "peakvi" / "umap_zhang2022_100kb_peakvi_seed0.png"))
display(Image(RESULTS / "poissonvi" / "umap_zhang2022_100kb_poissonvi_seed0.png"))
""")

md("""
Each run takes about a minute and under 0.2 GB of GPU memory. Validation loss levels off after about 25 epochs and rises slightly after epoch 48, so early stopping ends training at 112 epochs for PeakVI at 100 kb. scvi-tools keeps the final weights rather than the best ones; the validation loss of the two differs by about 0.5%. PeakVI separates myeloid and lymphoid cells into two islands, but it places B cells inside the CD4 T region and DCs inside the monocytes.
""")

md("""
---
# Part 7: Comparison on dataset A

Three seeds per configuration. `scripts/05_compare.py` collects every summary, tabulates ARI at six clusters by seed, and plots ARI against the number of clusters.
""")

code("""
run("05_compare.py", "zhang2022")
by_seed = pd.read_csv(RESULTS / "comparison_zhang2022_by_seed.csv")
display(by_seed.pivot(index="kb", columns="method", values="mean").round(3))
display(by_seed)
display(Image(RESULTS / "fig_ari_by_seed_zhang2022.png"))
display(Image(RESULTS / "fig_ari_vs_clusters_zhang2022.png"))
""")

md("""
At 20 kb every VAE run scores above every LSI run, with mean ARI of 0.35 for PeakVI against 0.20 for LSI. The order reverses at larger bins. At 50 kb all LSI runs score above all VAE runs, and at 100 kb LSI reaches the best mean of the whole comparison at 0.50.

The two families respond very differently to bin size. LSI more than doubles its ARI between 20 and 100 kb, while both VAEs stay between 0.31 and 0.40. LSI is the better method when the bin size suits it, and the VAEs are the safer choice when it does not.

For Aim 1.1, PoissonVI scores above PeakVI in every run at 100 kb and, by a small margin, at 50 kb, but not at 20 kb. This matches the sparsity in Part 3: larger bins hold more entries above one fragment, so keeping counts carries more information there.

For every method ARI peaks at three to five clusters, suggesting that H3K27me3 alone resolves the major lineages more reliably than the six l1 types; Part 10 tests this directly. Two caveats apply: three seeds allow no formal test, and LSI uses 29 dimensions while the VAEs use their default of 10.
""")

md("""
---
# Part 8: Labels for dataset B by transfer from A

The Wu cells have no labels that are independent of their H3K27me3 data, so we transfer the protein-derived labels of dataset A (`scripts/06_label_transfer.py`). This is the standard reference-mapping approach used by Seurat, Signac and ArchR. An LSI model is fitted on the 5,331 Zhang evaluation cells at 100 kb, and the Wu cells are projected into it with the reference IDF and SVD loadings. Each Wu cell takes the majority label among its 30 nearest reference cells, and the share of votes for that label is its score.

The method is first checked by 5-fold cross-validation inside dataset A, refitting LSI on each training fold.
""")

code("""
if RUN_HEAVY:
    run("06_label_transfer.py")
LT = RESULTS / "label_transfer"
cv = pd.read_csv(LT / "cv_predictions_zhang2022.csv", index_col=0)
print(f"CV accuracy, six classes: {(cv.true == cv.pred).mean():.3f}")
print(f"CV accuracy, three lineages: {(cv.true.map(LINEAGE) == cv.pred.map(LINEAGE)).mean():.3f}")
conf = cv[cv.score >= 0.6]
print(f"score >= 0.6 ({len(conf) / len(cv):.0%} of cells): six classes {(conf.true == conf.pred).mean():.3f}, "
      f"three lineages {(conf.true.map(LINEAGE) == conf.pred.map(LINEAGE)).mean():.3f}")
print("per-class recall:", cv.groupby("true").apply(lambda g: (g.pred == g.true).mean()).round(2).to_dict())
display(pd.crosstab(cv.true, cv.pred, rownames=["true"], colnames=["predicted"]))
display(pd.read_csv(LT / "cv_calibration_zhang2022.csv"))
""")

md("""
Six-class accuracy is 77%, with monocytes and CD4 T cells recovered well and NK cells and DCs poorly; most errors fall within a lineage, so three-lineage accuracy is 94.5%. Requiring a vote score of at least 0.6 keeps 59% of cells and raises accuracy to 87.5% for six classes and 98.7% for three lineages. Dataset B is therefore evaluated at three lineages (myeloid = Mono + DC, T/NK = CD4 T + CD8 T + NK, B) on cells with a score of at least 0.6.
""")

code("""
wu_lab = pd.read_csv(LT / "wu2021_transferred_labels.csv", index_col=0)
print("predicted composition by sample:")
display(pd.crosstab(wu_lab.replicate, wu_lab.celltype_l1, normalize="index").round(3))
print("median fraction of fragments in signal bins, by predicted label:")
print(wu_lab.groupby("celltype_l1").frac_signal.median().round(3).sort_values().to_string())
wu = load("wu2021", 100)
print("\\nWu evaluation cells:", int(eval_mask(wu.obs).sum()), "of", wu.n_obs,
      wu.obs.loc[eval_mask(wu.obs), EVAL_LABEL].value_counts().to_dict())
""")

md("""
Two checks support the transferred labels. R1 and R2 receive almost the same composition, and the predicted classes reproduce a feature the labels were never fitted to: the fraction of fragments in signal bins, which in dataset A separates myeloid cells (about 0.79) from lymphocytes (about 0.55), is 0.80 for predicted monocytes and 0.37 to 0.44 for predicted B and T cells (0.59 for the few predicted NK cells). GEO provides no published annotation for these cells, so no direct comparison is possible.

One caveat remains: the labels come from an LSI projection, which could favour LSI in the comparison below.
""")

md("""
---
# Part 9: Comparison on dataset B

Same pipeline as dataset A, with Leiden bisected to three clusters. Each summary also records how well the two samples mix: the share of a cell's 15 nearest neighbours that come from its own sample, against the share expected if the samples were mixed at random.
""")

code("""
if RUN_HEAVY:
    run("03_lsi_baseline.py", "wu2021")
    for seed in [0, 1, 2]:
        for method in ["peakvi", "poissonvi"]:
            for kb in [20, 50, 100]:
                run("04_train_vae.py", method, "wu2021", kb, seed)
run("05_compare.py", "wu2021")
by_seed = pd.read_csv(RESULTS / "comparison_wu2021_by_seed.csv")
display(by_seed.pivot(index="kb", columns="method", values="mean").round(3))
display(by_seed)
display(Image(RESULTS / "fig_ari_by_seed_wu2021.png"))
""")

code("""
rows = pd.read_csv(RESULTS / "lsi" / "summary_wu2021.csv").to_dict("records")
rows += [json.loads(f.read_text()) for m in ["peakvi", "poissonvi"] for f in sorted((RESULTS / m).glob("summary_wu2021_*.json"))]
mix = pd.DataFrame(rows)
mix["method"] = mix.name.str.extract(r"_(lsi|peakvi|poissonvi)_")[0]
print("share of neighbours from the same sample (expected under random mixing: "
      f"{mix.same_replicate_expected.iloc[0]:.3f})")
display(mix.groupby("method").same_replicate_frac.agg(["mean", "min", "max"]).round(3))
display(Image(RESULTS / "lsi" / "umap_wu2021_100kb_lsi_seed0.png"))
display(Image(RESULTS / "poissonvi" / "umap_wu2021_100kb_poissonvi_seed0.png"))
""")

md("""
All three methods reach ARI of 0.96 to 0.98 at every bin size, so dataset B is near the ceiling and cannot rank the methods. The VAEs score about 0.01 above LSI in every run, even though the labels come from an LSI projection. The one outlier, PoissonVI at 50 kb with seed 1 (0.49), is a clustering failure rather than a poor embedding: its UMAP separates B cells cleanly, but Leiden at three clusters splits T/NK in two and merges B into one half.

The two samples mix well. About 54% of neighbours come from a cell's own sample against 50% expected, with no difference between methods.

ARI over the resolution sweep is not used for dataset B, because for the VAEs a resolution of 0.1 already gives more than three clusters.
""")

code("""
b = ad.AnnData(obs=load("wu2021", 50).obs)
b.obsm["X"] = np.load(RESULTS / "embeddings" / "wu2021_50kb_poissonvi_seed1.npy")
sc.pp.neighbors(b, n_neighbors=N_NEIGHBORS, use_rep="X", random_state=1)
res_k = json.loads((RESULTS / "poissonvi" / "summary_wu2021_50kb_poissonvi_seed1.json").read_text())["resolution_k"]
sc.tl.leiden(b, resolution=res_k, flavor="igraph", n_iterations=2, directed=False, random_state=1)
m = eval_mask(b.obs)
pd.crosstab(b.obs.loc[m, EVAL_LABEL], b.obs.loc[m, "leiden"])
""")

md("""
---
# Part 10: Checking the metric: kNN label purity

Dataset B uses three lineages and dataset A six classes, so the two rankings could differ because of the label level rather than the data. `scripts/07_lineage_eval.py` re-scores the saved dataset A embeddings at three lineages, with no retraining.
""")

code("""
if RUN_HEAVY:
    run("07_lineage_eval.py")
lin = pd.read_csv(RESULTS / "lineage_eval" / "summary_zhang2022_lineage.csv")
display(lin.pivot_table(index="kb", columns="method", values="ari_matched_k", aggfunc=["mean", "min", "max"]).round(2))
""")

md("""
ARI at three clusters is unstable on dataset A, ranging from about 0 to 0.86, because Leiden often does not cut along lineages. For LSI at 50 kb it forms one large cluster and two small clusters of deeply sequenced cells. For the VAEs it separates myeloid cells cleanly but splits T/NK in two and leaves B cells inside T/NK. ARI at a fixed number of clusters therefore mixes embedding quality with where Leiden happens to cut.

`scripts/08_knn_purity.py` adds a score that involves no clustering. For each evaluation cell it takes the share of its 15 nearest evaluation-cell neighbours that carry the same label, averages within each class, then across classes, so small classes such as B count as much as T/NK.
""")

code("""
if RUN_HEAVY:
    run("08_knn_purity.py")
pur = pd.read_csv(RESULTS / "knn_purity" / "knn_purity_summary.csv")
display(pur.pivot_table(index=["dataset", "level", "kb"], columns="method", values="mean").round(3))
""")

md("""
On dataset A, PoissonVI has the purest neighbourhoods at every bin size and at both label levels, and its lead over PeakVI grows with bin size. LSI is weakest at 20 kb and improves with bin size, but at 100 kb it still trails PoissonVI (0.53 against 0.62 for six classes). On dataset B all methods are near the ceiling, with the VAEs at 0.99 and LSI at 0.96.
""")

md("""
---
# Part 11: Conclusions

PeakVI trains quickly on H3K27me3 scCUT&Tag and gives a usable embedding with its default settings. On both datasets it separates myeloid from lymphoid cells, and on dataset B it mixes the two samples as well as LSI does. Its weakness is resolution within a lineage: in dataset A it places B cells among the T cells and DCs among the monocytes.

Modelling counts instead of presence helps, but only when bins are large enough for counts to carry information. At 20 kb, where almost every nonzero bin holds a single fragment, PoissonVI and PeakVI perform alike. At 50 and 100 kb PoissonVI pulls ahead on both metrics, and at 100 kb it has the purest neighbourhoods of any method (0.62). PoissonVI also differs from PeakVI in its activation function and in how it handles library size, so this gain cannot be credited to the likelihood alone.

How the VAEs compare with LSI depends more on bin size than on the method. LSI is the weakest method at 20 kb and improves sharply with larger bins, while both VAEs barely change. At 100 kb the two metrics disagree: LSI gives the best ARI at six clusters, and PoissonVI gives purer neighbourhoods. A likely reading is that LSI produces a coarse structure that Leiden cuts cleanly, whereas PoissonVI keeps cells closer to others of the same type. This partly agrees with Raimundo et al., who found LSI-based methods strongest on single-cell histone modification data and identified Signac, whose defaults our LSI follows, as the method most sensitive to bin size. For H3K27me3 they recommend bins of 50 kb or more, which matches where LSI is competitive here; at 20 kb the VAEs are the safer choice.

Dataset B could not test whether these rankings generalize. At three lineages every method separates the cell types almost perfectly, so the differences between methods are too small to rank. The labels themselves come from an LSI projection, yet the VAEs still score slightly higher, which suggests that this choice does not favour LSI.

Three limitations apply. Three seeds per setting allow no formal test. LSI uses 29 dimensions against 10 for the VAEs, which affects nearest-neighbour distances. ARI at a fixed number of clusters proved sensitive to where Leiden cuts, which is why kNN purity is reported alongside it. A natural next step is to repeat the comparison on an active mark, whose sharper peaks may make bin size matter less.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "lab1", "language": "python", "name": "python3"}
nbf.write(nb, out)
print("written", out, len(cells), "cells")
