"""Figures for Part 4D (docs/figures/day4_*.png).

Same palette and helpers as analysis/pretrend_plots.py: forest and
shrubland take categorical slots 1 and 2; severity uses the blue ramp from
light (1) to dark (4); a single series is neutral ink. NBR solid, NDVI dashed.

  day4_robustness.png               M1 severity-4 coefficient and M3 (H4) across
                                    every row of data/results/robustness.csv
  day4_curves_by_severity_ndvi.png  NDVI recovery curves by severity
  day4_ri_both_indices.png          median RI by year, NBR and NDVI, pooled
                                    over severity
  day4_landtrendr.png               our recovery year vs LandTrendr's Y2R80

Redraw from saved results: .venv/bin/python analysis/robustness_plots.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from pretrend_plots import (FOREST, GRID, INK, INK_2, NEUTRAL, RAMP, SHADE, SHRUB, SURFACE,
                            _figure, _save)
from curves_plots import BINS, _band

REPO = Path(__file__).resolve().parents[1]
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
FIGURES = result_paths.FIGURES
VEG_COLOR = {"forest": FOREST, "shrubland": SHRUB}
LAST_YEAR = 16
READ = {"float_precision": "round_trip"}


def _row_label(r):
    tag = "" if r["check"] == "main" else f"{r['check']}. "
    return f"{tag}{r['label']}"


def plot_robustness(table, path):
    """Two panels sharing the rows: M1 severity 4 and M3 (H4), with 95%
    intervals where the row has one; the main estimate is the dashed line."""
    t = table.reset_index(drop=True)
    n = len(t)
    fig, axes = _figure(1, 2, (13, 0.36 * n + 2.0))
    y = np.arange(n)[::-1]
    panels = (("M1_sev4", "M1_sev4_lo", "M1_sev4_hi",
               "M1: stage 1, severity 4 minus 1 (year-3 RI)"),
              ("M3_h4", "M3_h4_lo", "M3_h4_hi",
               "M3: H4, share recovered by 15, forest minus shrubland"))
    main = t[t["check"] == "main"].iloc[0]
    for ax, (est, lo, hi, title) in zip(axes[0], panels):
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.axvline(main[est], color=FOREST, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        for k, r in t.iterrows():
            if pd.isna(r[est]):
                continue
            is_main = r["check"] == "main"
            color = FOREST if is_main else NEUTRAL
            has_ci = not (pd.isna(r[lo]) or pd.isna(r[hi]))
            if has_ci:
                ax.hlines(y[k], r[lo], r[hi], color=color, linewidth=2, zorder=2)
            ax.plot(r[est], y[k], "o", markersize=6.5, zorder=3,
                    markerfacecolor=color if has_ci else "white", markeredgecolor=color,
                    markeredgewidth=1.6)
        ax.set_yticks(y)
        ax.set_yticklabels([_row_label(r) for _, r in t.iterrows()] if ax is axes[0][0] else [])
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("difference in year-3 RI" if est == "M1_sev4"
                      else "difference in share recovered by year 15", fontsize=8, color=INK_2)
    axes[0][0].tick_params(axis="y", labelsize=8, labelcolor=INK)
    fig.text(0.01, 0.005, "Dots: estimate; lines: 95% interval (wild cluster restricted "
             "bootstrap by test inversion, 999 Webb draws; Conley rows: normal interval). Hollow "
             "dots: no interval saved. Empty row: the check doesn't include that result.\n"
             "Dashed blue line: the main result. The NDVI row is on NDVI's own index scale, "
             "which is compressed toward 1. Exploratory: no Holm adjustment.",
             fontsize=7, color=INK_2)
    fig.suptitle("Robustness of the main results (NBR unless noted)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_ndvi_severity(curves, steps, path):
    fig, axes = _figure(1, 2, (13, 5.4))
    data = curves[(curves["curve"] == "severity") & (curves["idx"] == "ndvi")
                  & (curves["rel_year"] <= LAST_YEAR)]
    for ax, veg in zip(axes[0], ("forest", "shrubland")):
        ax.axvspan(6.5, 9.5, color=SHADE, zorder=0)
        ax.text(8.0, 0.03, "recent fires drop out\n(observed 6 to 9 years)", ha="center",
                fontsize=7, color=INK_2, transform=ax.get_xaxis_transform())
        for sev in (1, 2, 3, 4):
            part = data[(data["veg_group"] == veg) & (data["group"] == str(sev))]
            _band(ax, part, RAMP[sev - 1], "-", f"severity {sev}")
        s = steps[(steps["idx"] == "ndvi") & (steps["veg_group"] == veg)].set_index("bin")
        for k, (b, lo, hi) in enumerate(BINS):
            ax.hlines(s.loc[b, "median_tau_pooled"], lo - 0.5, hi + 0.5, color=INK_2,
                      linewidth=1.2, linestyles=(0, (4, 3)), zorder=2,
                      label="median pooled NDVI threshold (per bin)" if k == 0 else None)
        ax.axhline(1, color=GRID, linewidth=1.2, zorder=1)
        ax.set_xlim(0.5, LAST_YEAR + 0.5)
        ax.set_xticks([1, 3, 5, 6, 9, 10, 12, 14, 16])
        ax.set_xlabel("years since fire", fontsize=8, color=INK_2)
        ax.set_ylabel("weighted median recovery index (NDVI)", fontsize=8, color=INK_2)
        ax.set_title(f"{veg} fires", fontsize=10, loc="left")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="lower right")
    fig.text(0.01, 0.005, "Points weighted by area weight x NDVI censoring weight. 95% bands: "
             "plain cluster bootstrap over the 33 inference clusters (999 draws, seed 42). "
             "Years 1 to 6: all 36 fires; years 10 to 16: the 18 older fires only.",
             fontsize=7, color=INK_2)
    _save(fig, "Recovery curves by severity (NDVI, robustness), weighted median RI by year "
               "since fire", path)


def plot_both_indices(curves, path):
    fig, axes = _figure(1, 2, (12, 4.8))
    data = curves[(curves["curve"] == "pooled") & (curves["rel_year"] <= LAST_YEAR)]
    for ax, veg in zip(axes[0], ("forest", "shrubland")):
        ax.axvspan(6.5, 9.5, color=SHADE, zorder=0)
        ends = {}
        for idx, dash, name in (("nbr", "-", "NBR (main)"), ("ndvi", "--", "NDVI")):
            part = data[(data["veg_group"] == veg) & (data["idx"] == idx)]
            _band(ax, part, VEG_COLOR[veg], dash, name)
            ends[name] = part[part["rel_year"] == LAST_YEAR]["median"].iloc[0]
        # End labels, pushed apart when the two lines finish close together.
        gap = 7 if abs(ends["NDVI"] - ends["NBR (main)"]) < 0.06 else 0
        for name, shift in (("NDVI", gap), ("NBR (main)", -gap)):
            ax.annotate(name, (LAST_YEAR, ends[name]), xytext=(6, shift),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.axhline(1, color=INK_2, linewidth=1, linestyle=(0, (2, 2)), zorder=1)
        ax.text(0.7, 0.995, " RI = 1: back to pre-fire, relative to unburned land", fontsize=7,
                color=INK_2, va="top")
        ax.set_xlim(0.5, LAST_YEAR + 2.5)
        ax.set_xticks([1, 3, 5, 6, 9, 10, 12, 14, 16])
        ax.set_xlabel("years since fire", fontsize=8, color=INK_2)
        ax.set_ylabel("weighted median recovery index", fontsize=8, color=INK_2)
        ax.set_title(f"{veg} fires, all severities", fontsize=10, loc="left")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="lower right")
    fig.text(0.01, 0.005, "Each index with its own censoring weights; points weighted by area "
             "weight x censoring weight. 95% bands: plain cluster bootstrap (33 clusters, 999 "
             "draws). Shaded: recent fires drop out.", fontsize=7, color=INK_2)
    _save(fig, "Median recovery index by year, NBR and NDVI", path)


def plot_landtrendr(points, summary, path):
    runs = summary[["fire_name", "veg_group", "run"]].drop_duplicates().reset_index(drop=True)
    fig, axes = _figure(1, len(runs), (4.2 * len(runs), 4.4))
    for ax, r in zip(axes[0], runs.itertuples()):
        d = points[(points["fire_name"] == r.fire_name) & (points["run"] == r.run)]
        d = d.dropna(subset=["ours_year", "lt_year"])
        counts = d.groupby(["ours_year", "lt_year"]).size().reset_index(name="n")
        ax.scatter(counts["ours_year"], counts["lt_year"], s=6 + 4 * np.sqrt(counts["n"]),
                   color=VEG_COLOR[r.veg_group], alpha=0.75, linewidths=0)
        top = max(d["ours_year"].max(), d["lt_year"].max(), 5) + 1
        ax.plot([0, top], [0, top], color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
        s = summary[(summary["fire_name"] == r.fire_name) & (summary["run"] == r.run)].iloc[0]
        ax.text(0.03, 0.97, f"Spearman {s['spearman']:.2f}\nmedian LT - ours "
                f"{s['median_diff']:+.0f} years\nn = {int(s['n_both_recovered'])} recovered "
                f"under both\nagree on 'by 15': {s['status_agreement']:.0%}",
                transform=ax.transAxes, va="top", fontsize=7, color=INK)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel("our recovery year (NBR, 2-summer rule)", fontsize=8, color=INK_2)
        ax.set_ylabel("LandTrendr Y2R80 year", fontsize=8, color=INK_2)
        label = "" if r.run == "main" else ", recoveryThreshold 1"
        ax.set_title(f"{r.fire_name.title()} ({r.veg_group}{label})", fontsize=9, loc="left")
    fig.text(0.01, 0.005, "Points recovered under both measures; dot area grows with the "
             "number of points. Dashed: same year. Fires drawn at random in advance "
             "(data/results/landtrendr_fires.txt).", fontsize=7, color=INK_2)
    _save(fig, "LandTrendr cross-check: recovery years point by point", path)


def main():
    table = pd.read_csv(RESULTS / "robustness.csv", **READ)
    plot_robustness(table, FIGURES / "day4_robustness.png")
    curves = pd.read_csv(RESULTS / "ndvi_curves.csv", dtype={"group": str}, **READ)
    steps = pd.read_csv(RESULTS / "ndvi_thresholds.csv", **READ)
    plot_ndvi_severity(curves, steps, FIGURES / "day4_curves_by_severity_ndvi.png")
    plot_both_indices(curves, FIGURES / "day4_ri_both_indices.png")
    # A missing input fails the run instead of leaving an old figure in place
    # (plan brief v13 audit, A20, A28).
    plot_landtrendr(pd.read_csv(RESULTS / "landtrendr_points.csv", **READ),
                    pd.read_csv(RESULTS / "landtrendr_agreement.csv", **READ),
                    FIGURES / "day4_landtrendr.png")


if __name__ == "__main__":
    main()
