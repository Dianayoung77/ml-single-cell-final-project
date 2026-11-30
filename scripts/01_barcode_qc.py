"""Barcode QC for the two H3K27me3 PBMC datasets.

For every barcode we compute
  n_frag      : unique fragments on chr1-22 and chrX
  frac_signal : fraction of those fragments that fall in H3K27me3 signal bins

Signal bins are the top 10% of 5 kb bins in a pseudobulk built from the 8,232
annotated Zhang et al. cells, so the definition is independent of the Wu data.
Zhang barcodes act as a control: we know which of them are real cells.

Finding: frac_signal is bimodal, but the two modes are lineages (myeloid ~0.79,
lymphoid ~0.54 in annotated Zhang cells), not cells vs background. It is
therefore NOT used as a filter; cells are called from fragment counts only.

Usage: python 01_barcode_qc.py <final_project_dir> [--plots-only]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BIN = 5_000
SIGNAL_TOP_FRAC = 0.10
CHUNK = 5_000_000
# fragment range Zhang et al. (2022) applied to the Wu et al. PBMC data
WU_MIN_FRAG, WU_MAX_FRAG = 250, 5_000

# hg38 lengths, main chromosomes only
CHROM_SIZES = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
    "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
    "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
    "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
    "chr21": 46709983, "chr22": 50818468, "chrX": 156040895,
}
n_bins = {c: L // BIN + 1 for c, L in CHROM_SIZES.items()}
offset, total = {}, 0
for c in CHROM_SIZES:
    offset[c] = total
    total += n_bins[c]
N_BINS = total

SURFACE, INK, INK2, GREY = "#fcfcfb", "#0b0b0b", "#52514e", "#b9b8b1"
CELL, OTHER = "#2a78d6", "#eb6834"
LINEAGE = {"T/NK": "#2a78d6", "Mono": "#eb6834", "B": "#1baf7a"}


def read_fragments(path):
    """Yield (barcode, global bin index) for fragments on main chromosomes."""
    reader = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[0, 1, 3],
                         names=["chrom", "start", "bc"], dtype={"chrom": str, "start": np.int64, "bc": str},
                         chunksize=CHUNK)
    for chunk in reader:
        chunk = chunk[chunk.chrom.isin(offset.keys())]
        idx = chunk.chrom.map(offset).to_numpy() + (chunk.start.to_numpy() // BIN)
        yield chunk.bc.to_numpy(), idx


def pseudobulk(path, cells):
    counts = np.zeros(N_BINS, dtype=np.int64)
    for bc, idx in read_fragments(path):
        keep = np.isin(bc, cells)
        counts += np.bincount(idx[keep], minlength=N_BINS)
    return counts


def barcode_stats(path, signal):
    parts = []
    for bc, idx in read_fragments(path):
        df = pd.DataFrame({"bc": bc, "sig": signal[idx]})
        parts.append(df.groupby("bc").sig.agg(n_frag="size", n_signal="sum"))
    out = pd.concat(parts).groupby(level=0).sum()
    out["frac_signal"] = out.n_signal / out.n_frag
    return out.sort_values("n_frag", ascending=False)


def cliff(n_frag, lo=20, hi=2000):
    """Rank where log count falls fastest per log rank: the cell/background boundary.

    A max-distance-to-chord knee picks the early bend of the curve instead, so it is not used.
    """
    y = np.log10(n_frag)
    x = np.log10(np.arange(1, len(n_frag) + 1))
    xs = np.linspace(x[0], x[-1], 400)
    ys = np.interp(xs, x, y)
    slope = np.gradient(ys, xs)
    ok = (10 ** ys >= lo) & (10 ** ys <= hi)
    i = int(np.argmin(np.where(ok, slope, np.inf)))
    return int(round(10 ** xs[i])), int(round(10 ** ys[i]))


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, which="major", color="#e6e5e1", linewidth=0.6)
    ax.set_axisbelow(True)


def main(root, plots_only=False):
    raw, out_dir = root / "data" / "raw", root / "results" / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(raw / "zhang2022" / "H3K27me3_metadata.csv")
    zhang_frag = raw / "zhang2022" / "GSM5849227_scPBMC_H3K27me3_histone_fragments.tsv.gz"
    wu = {"Wu R1": raw / "wu2021" / "GSM5034342_K27me3_R1_PBMC.fragments.HG38.tsv.gz",
          "Wu R2": raw / "wu2021" / "GSM5034343_K27me3_R2_PBMC.fragments.HG38.tsv.gz"}
    names = ["Zhang", *wu]

    if plots_only:
        stats = {n: pd.read_csv(out_dir / f"barcode_stats_{n.replace(' ', '_')}.csv", index_col=0)
                 for n in names}
    else:
        print("building Zhang pseudobulk ...", flush=True)
        pb = pseudobulk(zhang_frag, meta.barcode.to_numpy())
        thr = np.quantile(pb, 1 - SIGNAL_TOP_FRAC)
        signal = pb > thr
        print(f"signal bins: {signal.sum():,} of {N_BINS:,} ({signal.mean():.1%}), "
              f"holding {pb[signal].sum() / pb.sum():.1%} of pseudobulk fragments", flush=True)
        np.save(out_dir / "zhang_pseudobulk_5kb.npy", pb)

        stats = {}
        for name, path in [("Zhang", zhang_frag), *wu.items()]:
            print(f"barcode stats: {name} ...", flush=True)
            s = barcode_stats(path, signal)
            if name == "Zhang":
                s["annotated"] = s.index.isin(meta.barcode)
            s.to_csv(out_dir / f"barcode_stats_{name.replace(' ', '_')}.csv")
            stats[name] = s
    for s in stats.values():
        s.sort_values("n_frag", ascending=False, inplace=True)
    lineage = meta.set_index("barcode").hand_cell

    # summary table
    rows = []
    for name, s in stats.items():
        cr, cn = cliff(s.n_frag.to_numpy())
        row = {"dataset": name, "barcodes": len(s), "cliff_rank": cr, "cliff_n_frag": cn,
               "barcodes_ge_100": int((s.n_frag >= 100).sum())}
        if name == "Zhang":
            a = s[s.annotated]
            row.update(cells=len(a), cell_min_n_frag=int(a.n_frag.min()), cell_median_n_frag=int(a.n_frag.median()),
                       cell_max_n_frag=int(a.n_frag.max()))
            for lin, v in a.frac_signal.groupby(lineage).median().items():
                row[f"frac_signal_median_{lin}"] = round(v, 3)
        else:
            keep = s[(s.n_frag >= WU_MIN_FRAG) & (s.n_frag <= WU_MAX_FRAG)]
            row.update(cells=len(keep), cell_min_n_frag=int(keep.n_frag.min()),
                       cell_median_n_frag=int(keep.n_frag.median()), cell_max_n_frag=int(keep.n_frag.max()))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "qc_summary.csv", index=False)
    print(summary.T.to_string(), flush=True)

    # Figure 1: barcode rank plots
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, facecolor=SURFACE)
    for ax, (name, s) in zip(axes, stats.items()):
        style(ax)
        rank = np.arange(1, len(s) + 1)
        if name == "Zhang":
            m = s.annotated.to_numpy()
            ax.scatter(rank[~m], s.n_frag[~m], s=2, c=GREY, lw=0, rasterized=True, label="other barcodes")
            ax.scatter(rank[m], s.n_frag[m], s=2, c=CELL, lw=0, rasterized=True, label="annotated cells (kept)")
            ax.legend(frameon=False, fontsize=9, markerscale=5, labelcolor=INK, loc="lower left")
        else:
            m = ((s.n_frag >= WU_MIN_FRAG) & (s.n_frag <= WU_MAX_FRAG)).to_numpy()
            ax.plot(rank, s.n_frag, color=GREY, lw=2)
            ax.plot(rank[m], s.n_frag[m], color=CELL, lw=2,
                    label=f"kept: {WU_MIN_FRAG}–{WU_MAX_FRAG:,} fragments ({m.sum():,})")
            for t in (WU_MIN_FRAG, WU_MAX_FRAG):
                ax.axhline(t, color=INK2, lw=1, ls="--")
            ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
        cr, cn = cliff(s.n_frag.to_numpy())
        ax.plot([cr], [cn], marker="o", ms=8, mfc=SURFACE, mec=INK, mew=1.5)
        ax.annotate(f"steepest drop\n~{cn} fragments", (cr, cn), xytext=(cr * 0.06, cn * 0.12),
                    color=INK2, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(name, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("barcode rank", color=INK2)
    axes[0].set_ylabel("unique fragments per barcode", color=INK2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_knee_plots.png", dpi=150, facecolor=SURFACE)

    # Figure 2: fragments vs fraction in signal bins, barcodes with >= 50 fragments
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, facecolor=SURFACE)
    for ax, (name, s) in zip(axes, stats.items()):
        style(ax)
        s = s[s.n_frag >= 50]
        x, y = np.log10(s.n_frag), s.frac_signal
        if name == "Zhang":
            lin = lineage.reindex(s.index)
            ax.scatter(x[lin.isna()], y[lin.isna()], s=3, c=GREY, lw=0, alpha=0.4, rasterized=True,
                       label="not annotated")
            for k, col in LINEAGE.items():
                m = (lin == k).to_numpy()
                ax.scatter(x[m], y[m], s=3, c=col, lw=0, alpha=0.6, rasterized=True, label=k)
            ax.legend(frameon=False, fontsize=9, markerscale=5, labelcolor=INK, loc="lower right")
        else:
            ax.hexbin(x, y, gridsize=60, bins="log", cmap="Blues", mincnt=1)
        ax.axhline(SIGNAL_TOP_FRAC, color=INK2, lw=1, ls=":")
        ax.set_title(name, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("log10 unique fragments", color=INK2)
    axes[0].set_ylabel("fraction of fragments in signal bins", color=INK2)
    axes[0].text(1.75, SIGNAL_TOP_FRAC + 0.015, "expected if random", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_signal_fraction.png", dpi=150, facecolor=SURFACE)
    print("done", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), plots_only="--plots-only" in sys.argv)
