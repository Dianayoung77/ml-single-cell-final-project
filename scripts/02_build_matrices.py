"""Build cell-by-bin fragment count matrices (AnnData) for both H3K27me3 PBMC datasets.

Cells
  Zhang et al. 2022 : the 8,232 cells annotated by the authors (labels from ADT via Azimuth)
  Wu et al. 2021    : barcodes with 250-5,000 unique fragments, per file (see 01_barcode_qc.py)
                      Barcodes get an "R1_"/"R2_" prefix because the two files share barcodes.

Counting
  Each unique fragment is assigned to the bin containing its midpoint, so it is counted once.
  Only chr1-22 and chrX are used. X holds raw counts; no binarization and no bin filtering here.
  var["blacklist"] marks bins overlapping the ENCODE hg38 blacklist v2; they are kept for now.

Usage: python 02_build_matrices.py <final_project_dir>
"""
import gzip
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

BIN_SIZES = [20_000, 50_000, 100_000]
CHUNK = 5_000_000
WU_MIN_FRAG, WU_MAX_FRAG = 250, 5_000

CHROM_SIZES = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
    "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
    "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
    "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
    "chr21": 46709983, "chr22": 50818468, "chrX": 156040895,
}


def bin_layout(size):
    """Global bin offsets per chromosome and the var table."""
    offset, rows, total = {}, [], 0
    for c, L in CHROM_SIZES.items():
        n = L // size + 1
        offset[c] = total
        starts = np.arange(n) * size
        rows.append(pd.DataFrame({"chrom": c, "start": starts, "end": np.minimum(starts + size, L)}))
        total += n
    var = pd.concat(rows, ignore_index=True)
    var.index = var.chrom + ":" + var.start.astype(str) + "-" + var.end.astype(str)
    return offset, var


def blacklist_mask(var, offset, size, bed):
    mask = np.zeros(len(var), dtype=bool)
    for c, s, e in bed.itertuples(index=False):
        if c in offset:
            mask[offset[c] + s // size: offset[c] + (e - 1) // size + 1] = True
    return mask


def count_matrix(path, cells, layouts):
    """Return {bin_size: csr matrix} for the given cell barcodes (in that order)."""
    cell_idx = pd.Series(np.arange(len(cells)), index=cells)
    keys = {size: [] for size in layouts}
    reader = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[0, 1, 2, 3],
                         names=["chrom", "start", "end", "bc"],
                         dtype={"chrom": str, "start": np.int64, "end": np.int64, "bc": str},
                         chunksize=CHUNK)
    for chunk in reader:
        chunk = chunk[chunk.chrom.isin(CHROM_SIZES.keys()) & chunk.bc.isin(cell_idx.index)]
        ci = cell_idx.loc[chunk.bc].to_numpy()
        mid = (chunk.start.to_numpy() + chunk.end.to_numpy()) // 2
        for size, (offset, var) in layouts.items():
            bi = chunk.chrom.map(offset).to_numpy() + mid // size
            keys[size].append(ci * len(var) + bi)
    out = {}
    for size, (offset, var) in layouts.items():
        k, n = np.unique(np.concatenate(keys[size]), return_counts=True)
        out[size] = sp.csr_matrix((n.astype(np.int32), (k // len(var), k % len(var))),
                                  shape=(len(cells), len(var)))
    return out


def save(X, obs, var, bl, path):
    a = ad.AnnData(X=X, obs=obs, var=var.copy())
    a.var["blacklist"] = bl
    a.var["n_cells"] = np.asarray((X > 0).sum(axis=0)).ravel()
    a.obs["n_counts"] = np.asarray(X.sum(axis=1)).ravel()
    a.write_h5ad(path, compression="gzip")
    print(f"  {path.name}: {a.n_obs:,} cells x {a.n_vars:,} bins, "
          f"bins with any count {(a.var.n_cells > 0).mean():.1%}, "
          f"median counts/cell {int(np.median(a.obs.n_counts))}", flush=True)


def main(root):
    raw, qc, out = root / "data" / "raw", root / "results" / "qc", root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    layouts = {size: bin_layout(size) for size in BIN_SIZES}
    with gzip.open(raw / "reference" / "hg38-blacklist.v2.bed.gz", "rt") as f:
        bed = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"])
    bl = {size: blacklist_mask(var, offset, size, bed) for size, (offset, var) in layouts.items()}

    # Zhang et al. 2022
    print("Zhang 2022 ...", flush=True)
    meta = pd.read_csv(raw / "zhang2022" / "H3K27me3_metadata.csv").set_index("barcode")
    keep_cols = ["predicted.celltype.l1", "predicted.celltype.l1.score", "predicted.celltype.l2",
                 "predicted.celltype.l2.score", "predicted.celltype.l3", "predicted.celltype.l3.score",
                 "hand_cell", "HTO_classification.global", "nCount_ADT", "nCount_tiles"]
    obs = meta[keep_cols].copy()
    obs.columns = [c.replace("predicted.celltype.", "celltype_").replace(".score", "_score") for c in obs.columns]
    qc_z = pd.read_csv(qc / "barcode_stats_Zhang.csv", index_col=0)
    obs["n_frag"] = qc_z.n_frag.reindex(obs.index).to_numpy()
    mats = count_matrix(raw / "zhang2022" / "GSM5849227_scPBMC_H3K27me3_histone_fragments.tsv.gz",
                        obs.index.to_numpy(), layouts)
    for size, X in mats.items():
        assert X.sum() == obs.n_frag.sum(), "matrix total does not match QC fragment count"
        save(X, obs, layouts[size][1], bl[size], out / f"zhang2022_H3K27me3_{size // 1000}kb.h5ad")

    # Wu et al. 2021, two files
    print("Wu 2021 ...", flush=True)
    files = {"R1": "GSM5034342_K27me3_R1_PBMC.fragments.HG38.tsv.gz",
             "R2": "GSM5034343_K27me3_R2_PBMC.fragments.HG38.tsv.gz"}
    parts = {size: [] for size in BIN_SIZES}
    obs_parts = []
    for rep, fname in files.items():
        s = pd.read_csv(qc / f"barcode_stats_Wu_{rep}.csv", index_col=0)
        s = s[(s.n_frag >= WU_MIN_FRAG) & (s.n_frag <= WU_MAX_FRAG)]
        mats = count_matrix(raw / "wu2021" / fname, s.index.to_numpy(), layouts)
        for size, X in mats.items():
            assert X.sum() == s.n_frag.sum(), "matrix total does not match QC fragment count"
            parts[size].append(X)
        o = pd.DataFrame({"orig_barcode": s.index.to_numpy(), "replicate": rep, "n_frag": s.n_frag.to_numpy()})
        o.index = (rep + "_" + o.orig_barcode).to_numpy()
        obs_parts.append(o)
        print(f"  {rep}: {len(s):,} cells", flush=True)
    obs = pd.concat(obs_parts)
    obs["replicate"] = obs.replicate.astype("category")
    for size in BIN_SIZES:
        save(sp.vstack(parts[size]).tocsr(), obs, layouts[size][1], bl[size],
             out / f"wu2021_H3K27me3_{size // 1000}kb.h5ad")
    print("done", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
