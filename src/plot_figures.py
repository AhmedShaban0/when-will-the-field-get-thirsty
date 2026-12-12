"""
Module : Task 6 figures, drawn from the CSVs (the CSV is the record, the figure is a view of it)

Inputs  : transfer_results.csv, temporal_results.csv, temporal_within_year.csv (optional)
Outputs : figures/transfer_matrix.png, figures/temporal_drop.png
Command : python src/plot_figures.py [--transfer transfer_results.csv] [--temporal temporal_results.csv]
                                     [--within temporal_within_year.csv] [--outdir figures]

If temporal_within_year.csv is missing, the within-year bar falls back to the mean spatial score from
transfer_results.csv and the figure says when the class sets differ (not like-for-like).
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROWS = ["ZAN", "SGZ", "MLL", "ZAN+SGZ"]
COLS = ["ZAN", "SGZ", "MLL"]


def kept_set(s):
    return set(re.search(r"kept=([^;]+)", s).group(1).split("+"))


def transfer_matrix(df, outdir):
    seasons = sorted(df.train_season.unique())
    fig, axes = plt.subplots(1, len(seasons), figsize=(5.2 * len(seasons) + 1, 4.6), squeeze=False)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    for ax, s in zip(axes[0], seasons):
        d = df[df.train_season == s]
        m = (d.groupby(["train_region", "test_region"]).macro_f1.mean().unstack()
             .reindex(index=ROWS, columns=COLS))
        im = ax.imshow(np.ma.masked_invalid(m.values), vmin=0, vmax=1, cmap=cmap)
        ax.set_xticks(range(len(COLS)), COLS)
        ax.set_yticks(range(len(ROWS)), ROWS)
        for i in range(len(ROWS)):
            for j in range(len(COLS)):
                v = m.values[i, j]
                if np.isnan(v):
                    ax.text(j, i, "n/a", ha="center", va="center", color="#999999", fontsize=9)
                else:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="black" if v > 0.7 else "white", fontsize=11)
                if ROWS[i] == COLS[j]:   # diagonal = within-region spatial reference
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="black", lw=2))
        ax.set_title(f"{s}: macro F1")
        ax.set_xlabel("test region")
        ax.set_ylabel("train region")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="macro F1")
    fig.text(0.5, -0.04, "Bold cells (diagonal) = mean of west->east and east->west spatial scores. "
             "n/a = direction not run. Class sets differ per cell (see transfer_results.csv).",
             ha="center", fontsize=8, color="#555555")
    fig.savefig(outdir / "transfer_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def temporal_drop(tdf, tr, within, outdir):
    rows = []
    for _, r in tdf.iterrows():
        season = r.train_season.split("_", 1)[1]
        cross_set = kept_set(r.class_set_restriction)
        if within is not None and not within[(within.region == r.region) & (within.season == season)].empty:
            w = within[(within.region == r.region) & (within.season == season)].iloc[0]
            win, like = w.macro_f1, True
        else:
            w = tr[(tr.direction.str.startswith("spatial")) & (tr.train_region == r.region)
                   & (tr.test_region == r.region) & (tr.train_season == season)]
            win = w.macro_f1.mean()
            like = all(kept_set(x) == cross_set for x in w.class_set_restriction)
        rows.append({"region": r.region, "season": season, "within": win, "cross": r.macro_f1,
                     "like": like, "n_cross": len(cross_set)})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    x = np.arange(len(d))
    b1 = ax.bar(x - 0.18, d.within, 0.36, label="within-year (2024, west<->east)", color="#2a788e")
    b2 = ax.bar(x + 0.18, d.cross, 0.36, label="cross-year (2024 -> 2023)", color="#fde725")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}",
                ha="center", fontsize=10)
    for i, r in d.iterrows():
        note = f"drop {r.cross - r.within:+.2f}" + ("" if r.like else "  (*)")
        ax.text(i, max(r.within, r.cross) + 0.07, note, ha="center", fontsize=9, color="black")
    ax.set_xticks(x, [f"{r.region}\n{r.season}, {r.n_cross} classes" for _, r in d.iterrows()])
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("macro F1")
    ax.set_title("Temporal transfer: within-year vs cross-year")
    ax.legend(loc="upper center", ncol=1, fontsize=8, frameon=False)
    if not d.like.all():
        fig.text(0.5, -0.1, "(*) within-year used a different class set than cross-year: not like-for-like.\n"
                 "Run `temporal` mode to produce temporal_within_year.csv on the same classes.",
                 ha="center", fontsize=8, color="#aa3300")
    fig.savefig(outdir / "temporal_drop.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transfer", default="transfer_results.csv")
    p.add_argument("--temporal", default="temporal_results.csv")
    p.add_argument("--within", default="temporal_within_year.csv")
    p.add_argument("--outdir", default="figures")
    a = p.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tr, tdf = pd.read_csv(a.transfer), pd.read_csv(a.temporal)
    within = pd.read_csv(a.within) if Path(a.within).exists() else None
    transfer_matrix(tr, outdir)
    print(temporal_drop(tdf, tr, within, outdir).to_string(index=False))
    print(f"saved {outdir}/transfer_matrix.png and {outdir}/temporal_drop.png")


if __name__ == "__main__":
    main()
