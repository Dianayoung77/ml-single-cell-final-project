# Handoff: PeakVI / PoissonVI on single-cell H3K27me3 CUT&Tag

## 1. What the project does
The proposal asks whether PeakVI, a VAE built for scATAC-seq, also works on scCUT&Tag histone data. It has three aims:
- **Aim 1:** run PeakVI on the binarized matrix and check whether it recovers cell types.
- **Aim 1.1:** replace the binary likelihood with a count likelihood, using PoissonVI from scvi-tools.
- **Aim 2:** compare both models with the standard TF-IDF + LSI approach (Signac defaults), scored by ARI.

The revised proposal is `MLE sc-st project proposal v2.docx`. The original file is unchanged.

## 2. Data
- **Dataset A: Zhang et al. 2022, scCUT&Tag-pro**
  - Human PBMCs, 8,232 cells.
  - Surface proteins were measured in the same cells, so the cell type labels come from proteins rather than chromatin. This makes A the **main evaluation dataset**.
- **Dataset B: Wu et al. 2021, scCUT&Tag**
  - The dataset named in the proposal. Human PBMCs from two samples, R1 and R2, with 23,602 cells after QC.
  - Its published annotation came from clustering the H3K27me3 data itself and would bias the comparison, so it is not used. Labels are **transferred from A** instead, and B is evaluated at three lineages.

### Why two datasets
Each dataset covers the other's weakness. Wu is the dataset named in the proposal, but its published labels came from clustering the same H3K27me3 data, so they would favour methods that resemble that clustering. Zhang measured surface proteins in the same cells, which gives labels independent of the chromatin data. Zhang is therefore the fair benchmark. Wu, with labels transferred from Zhang, checks whether the conclusions carry over to a second dataset.

Likely follow-up questions:
- **Why not use only Zhang?** A single dataset cannot show whether results generalize, and Wu was the dataset the proposal set out to study.
- **Are the transferred labels reliable?** In cross-validation on Zhang, the transfer was about 99% accurate at the lineage level for confident cells. The predicted cell types also match a chromatin feature the transfer did not use: the fraction of fragments in signal bins, which is high in myeloid cells and low in lymphocytes.
- **Did the conclusions generalize?** Only partly. On Wu every method separated the three lineages almost perfectly, so the dataset was too easy to rank them. It did confirm that the VAEs work there and that the two samples mix well.

Raw data is in `data/raw/`. Processed matrices are in `data/processed/`, one per dataset at each bin size: 20, 50 and 100 kb.

## 3. Notebook walkthrough (focus of the presentation)
`sc_cuttag_vae.ipynb` has 11 parts. Each part below lists what it shows, the figures or tables it contains, and the point to make on a slide. All figures are also saved as PNGs under `results/`, so they can go straight into slides.

### Part 1: Datasets
- **Shows:** the raw files, and a summary of the Zhang annotation: 8,232 cells, six l1 types, 29 l2 types, and the score distribution.
- **Point:** dataset A has labels that do not come from chromatin, which makes it the fair test set.

### Part 2: Barcode QC
- **Figures:** `results/qc/fig_knee_plots.png` (barcode rank curves) and `results/qc/fig_signal_fraction.png`.
- **Point:**
  - The rank curves drop sharply between 30 and 75 fragments, which separates cells from empty droplets.
  - For Wu, barcodes with 250 to 5,000 fragments are kept, the same rule Zhang et al. applied to this data. This gives 23,602 cells. Zhang et al. report 8,362 but do not describe their extra filtering.
  - The fraction of fragments in signal bins is bimodal, but the two modes are lineages, not cells against background. Monocytes sit near 0.79 and lymphocytes near 0.55, so this fraction is **not** used as a QC filter. It is reused later to check the transferred labels.

### Part 3: Count matrices
- **Table:** cells, bins and sparsity for each dataset and bin size.
- **Point:**
  - The matrices are very sparse. Only 3.5–11% of nonzero entries exceed one fragment, so binarizing loses little, and the share above one grows with bin size.
  - Bins are dropped if they fall in the ENCODE blacklist or have signal in fewer than 1% of cells.

### Part 4: Evaluation protocol
- **Point:**
  - Every method goes through the same `evaluate()` function. It builds a 15-NN graph on all cells, then searches the Leiden resolution until the number of clusters equals the number of classes, then computes ARI on the evaluation cells.
  - The evaluation cells for A are 5,331 cells with l1 score ≥ 0.7, in six classes.
  - Each configuration is run with three seeds. LSI is deterministic, so its spread comes only from clustering.

### Part 5: LSI baseline
- **Figures:** `results/lsi/umap_zhang2022_100kb_lsi_seed0.png` and `results/lsi/umap_zhang2022_20kb_lsi_seed0.png`. Each has two panels, one coloured by cell type and one by sequencing depth.
- **Table:** a crosstab of clusters against cell types at 100 kb.
- **Point:**
  - Bin size matters a lot for LSI. ARI rises from 0.20 at 20 kb to 0.50 at 100 kb.
  - At 100 kb, B cells and DCs get their own clusters, and NK cells merge with CD8 T cells.
  - Monocytes split into two clusters whose depth differs about 2.3-fold, so the split is at least partly a depth artefact.

### Part 6: PeakVI and PoissonVI
- **Figures:** the PeakVI training loss (`results/peakvi/loss_zhang2022_100kb_peakvi_seed0.png`) and UMAPs for PeakVI and PoissonVI at 100 kb.
- **Table:** for every run, the model size, number of epochs, training time and ARI.
- **Point:**
  - Each run takes about a minute and under 0.2 GB of GPU memory.
  - PeakVI cleanly separates myeloid from lymphoid cells, but places B cells inside the CD4 T region and DCs among the monocytes.

### Part 7: Comparison on dataset A (main result)
- **Figures:** `results/fig_ari_by_seed_zhang2022.png` (one dot per seed, a bar at the mean) and `results/fig_ari_vs_clusters_zhang2022.png` (ARI against number of clusters).
- **Key table:** mean ARI at six clusters.

  | bin | LSI | PeakVI | PoissonVI |
  |---|---|---|---|
  | 20 kb | 0.20 | **0.35** | 0.31 |
  | 50 kb | **0.42** | 0.33 | 0.36 |
  | 100 kb | **0.50** | 0.33 | 0.40 |

- **Point:**
  - At 20 kb the VAEs beat LSI in every seed. At 50 and 100 kb LSI wins.
  - LSI more than doubles its ARI with larger bins, while the VAEs stay flat.
  - PoissonVI beats PeakVI at 50 and 100 kb, which is Aim 1.1.
  - Every method peaks at three to five clusters.

### Part 8: Labels for dataset B by transfer from A
- **Tables:** cross-validation accuracy, a confusion matrix, score threshold against accuracy, Wu composition by sample, and the signal-bin fraction by predicted label.
- **Point:**
  - LSI is fitted on A, the Wu cells are projected into it, and each Wu cell takes a 30-NN majority vote.
  - In 5-fold cross-validation, accuracy is 77% for six classes and 94.5% for three lineages. With a score of at least 0.6, these rise to 87.5% and 98.7%.
  - Most errors fall within a lineage, such as CD4 against CD8 T cells. Wu is therefore evaluated at three lineages: myeloid, T/NK and B. That leaves 10,081 cells.
  - Two sanity checks:
    - R1 and R2 get almost the same composition.
    - Predicted monocytes have a signal fraction of 0.80, against 0.37–0.44 for predicted B and T cells. The transfer never used this feature.

### Part 9: Comparison on dataset B
- **Figures:** `results/fig_ari_by_seed_wu2021.png` and UMAPs for LSI and PoissonVI at 100 kb.
- **Tables:** sample mixing for each method, and the crosstab of one outlier run.
- **Point:**
  - All methods score 0.96–0.98, so dataset B is at the ceiling and cannot rank them. The VAEs are about 0.01 higher in every run.
  - About 54% of each cell's neighbours come from its own sample, against 50% expected under random mixing. The samples mix well, with no difference between methods.
  - One run scored 0.49: PoissonVI at 50 kb with seed 1. Its embedding is fine, but Leiden at three clusters split T/NK in two and merged B into one half. This is a good example of ARI depending on where the clustering cuts.

### Part 10: Checking the metric with kNN label purity
- **Tables:** ARI for dataset A at three lineages, and kNN purity for every setting.
- **Point:**
  - Re-scoring A at three lineages gives an unstable ARI, from about 0 to 0.86. Leiden often does not cut along lineages. For LSI at 50 kb, it makes one big cluster plus small clusters driven by depth.
  - kNN purity is added to remove clustering from the evaluation. For each cell, it is the share of its 15 nearest neighbours with the same label, averaged per class.

  | Dataset A, six classes | LSI | PeakVI | PoissonVI |
  |---|---|---|---|
  | 20 kb | 0.31 | 0.39 | **0.41** |
  | 50 kb | 0.46 | 0.45 | **0.54** |
  | 100 kb | 0.53 | 0.46 | **0.62** |

  - By purity, PoissonVI is best at every bin size. At 100 kb the two metrics disagree: ARI favours LSI and purity favours PoissonVI.

### Part 11: Conclusions
Five paragraphs: one each for Aim 1, Aim 1.1 and Aim 2, one for dataset B, and one for limitations. Section 5 below summarizes them.

### Suggested slide order
1. Question and datasets: Part 1, plus the "Why two datasets" text above.
2. QC and the sparsity of the data: Part 2 knee plot and the Part 3 table.
3. The evaluation protocol: Part 4.
4. Main result: the Part 7 ARI figure and table.
5. UMAPs of LSI at 20 kb and 100 kb against PoissonVI: Parts 5 and 6. These show the bin-size effect visually.
6. Label transfer and dataset B: Parts 8 and 9.
7. The metric check and the kNN purity table: Part 10.
8. Conclusions and limitations: Part 11.

## 4. Where the code and results are
Everything is under `final_project/`:

| Location | Contents |
|---|---|
| `sc_cuttag_vae.ipynb` | **Main notebook**, described in section 3. **Start here.** |
| `scripts/01–02` | Barcode QC and count matrix construction |
| `scripts/03` | LSI baseline |
| `scripts/04_train_vae.py` | Trains PeakVI or PoissonVI: `python 04_train_vae.py <peakvi\|poissonvi> <dataset> <bin_kb> <seed>` |
| `scripts/05` | Comparison tables and figures |
| `scripts/06` | Label transfer from A to B |
| `scripts/07–08` | Lineage-level re-evaluation and kNN label purity |
| `scripts/common.py` | Loading, filtering and evaluation code shared by all methods |
| `scripts/build_notebook.py` | Generates the notebook. To change the notebook's text, edit this file and regenerate. |
| `results/` | All outputs: tables, figures, embeddings and models |

**Environment**
- Conda env `lab1`, with scvi-tools 1.5.1 and torch with CUDA.
- In the notebook, `RUN_HEAVY = False` reads saved results. Setting it to `True` reruns the whole pipeline, which takes about 1.5 hours.
- Each VAE run takes 1–5 minutes and uses under 0.2 GB of GPU memory, so an 8 GB GPU is plenty.

## 5. Main findings
1. **PeakVI works with its default settings.** It separates myeloid from lymphoid cells but does not resolve cell types within a lineage.
2. **Counts help only at large bins.** At 50 and 100 kb, PoissonVI beats PeakVI on both metrics. At 20 kb the two perform alike.
3. **VAE vs LSI depends on bin size.** LSI is strong at large bins but drops sharply at 20 kb, while both VAEs stay stable across bin sizes. At 100 kb the two metrics disagree: ARI favours LSI and kNN purity favours PoissonVI.
4. **Dataset B cannot rank the methods.** All three score near the ceiling. The two samples mix well, with no clear batch effect.
5. **Consistent with the literature.** Raimundo et al. 2023 also found LSI strongest and named Signac as the method most sensitive to bin size.

## 6. Limitations
- Three seeds per configuration allow no formal statistical test.
- LSI uses 29 dimensions against 10 for the VAEs.
- Labels for dataset B are transferred, not ground truth.

## 7. References
- **Dataset A:** Zhang B, Srivastava A, Mimitou E, et al. Characterizing cellular heterogeneity in chromatin state with scCUT&Tag-pro. *Nat Biotechnol* 40, 1220–1230 (2022). https://doi.org/10.1038/s41587-022-01250-0. Data: GEO GSE195725; Zenodo 5504061.
- **Dataset B:** Wu SJ, Furlan SN, Mihalas AB, et al. Single-cell CUT&Tag analysis of chromatin modifications in differentiation and tumor progression. *Nat Biotechnol* 39, 819–824 (2021). https://doi.org/10.1038/s41587-021-00865-z. Data: GEO GSE157910.
- **Benchmark:** Raimundo F, Prompsy P, Vert J-P, Vallot C. A benchmark of computational pipelines for single-cell histone modification data. *Genome Biol* 24, 143 (2023). https://doi.org/10.1186/s13059-023-02981-2

## 8. Not yet done (optional)
- Repeat the comparison on an active mark such as H3K4me3.
- A cell-number subsampling experiment.
- A biological interpretation of the latent factors.
