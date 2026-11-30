"""Figures for analysis/curves.py (docs/figures/day4_curves_by_severity.png).

Same palette and helpers as analysis/pretrend_plots.py: severity uses the blue
ramp from light (1) to dark (4); forest and shrubland take categorical slots 1
and 2; older fires solid, recent dashed.

Redraw from saved results without recomputing:
.venv/bin/python analysis/curves_plots.py
"""
from pathlib import Path

import pandas as pd

from pretrend_plots import FOREST, GRID, INK, INK_2, RAMP, SHADE, SHRUB, _figure, _save

import result_paths  # noqa: E402
REPO = Path(__file__).resolve().parents[1]
PLOT_LAST_YEAR = 16
BINS = [("1-5", 1, 5), ("6-10", 6, 10), ("11-15", 11, 15), ("16+", 16, PLOT_LAST_YEAR)]
VEG_COLOR = {"forest": FOREST, "shrubland": SHRUB}


def _axes_common(ax, last_year):
    ax.axhline(1, color=GRID, linewidth=1.2, zorder=1)
    ax.set_xlim(0.5, last_year + 0.5)
    ax.set_xlabel("years since fire", fontsize=8, color=INK_2)
    ax.set_ylabel("weighted median recovery index (NBR)", fontsize=8, color=INK_2)


def _band(ax, part, color, dash, label):
    ax.fill_between(part["rel_year"], part["lower"], part["upper"], color=color, alpha=0.16,
                    linewidth=0, zorder=2)
    ax.plot(part["rel_year"], part["median"], color=color, linewidth=2, linestyle=dash,
            label=label, zorder=3)


def plot_severity(table, steps, path):
    fig, axes = _figure(1, 2, (13, 5.4))
    data = table[(table["curve"] == "severity") & (table["rel_year"] <= PLOT_LAST_YEAR)]
    for ax, veg in zip(axes[0], ("forest", "shrubland")):
        ax.axvspan(6.5, 9.5, color=SHADE, zorder=0)
        ax.text(8.0, 0.03, "recent fires drop out\n(observed 6 to 9 years)", ha="center",
                fontsize=7, color=INK_2, transform=ax.get_xaxis_transform())
        for sev in (1, 2, 3, 4):
            part = data[(data["veg_group"] == veg) & (data["group"] == str(sev))]
            _band(ax, part, RAMP[sev - 1], "-", f"severity {sev}")
        s = steps[steps["veg_group"] == veg].set_index("bin")["median_tau_pooled"]
        for n, (b, lo, hi) in enumerate(BINS):
            ax.hlines(s[b], lo - 0.5, hi + 0.5, color=INK_2, linewidth=1.2,
                      linestyles=(0, (4, 3)), zorder=2,
                      label="median pooled threshold (per bin)" if n == 0 else None)
        _axes_common(ax, PLOT_LAST_YEAR)
        ax.set_xticks([1, 3, 5, 6, 9, 10, 12, 14, 16])
        ax.set_title(f"{veg} fires", fontsize=10, loc="left")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="lower right")
    fig.text(0.01, 0.005, "Points weighted by area weight x censoring weight. 95% bands: "
             "plain cluster bootstrap over the 33 inference clusters (999 draws, seed 42). "
             "Years 1 to 6: all 36 fires; years 10 to 16: the 18 older fires only.",
             fontsize=7, color=INK_2)
    _save(fig, "Recovery curves by severity (NBR), weighted median RI by year since fire", path)


def plot_older_recent(table, path):
    fig, axes = _figure(1, 2, (11, 4.8))
    data = table[table["curve"] == "older_recent_standardized"]
    for ax, veg in zip(axes[0], ("forest", "shrubland")):
        for fg, dash in (("older", "-"), ("recent", "--")):
            part = data[(data["veg_group"] == veg) & (data["group"] == fg)]
            n = int(part["n_fires"].max())
            _band(ax, part, VEG_COLOR[veg], dash, f"{fg} fires ({n})")
        _axes_common(ax, 6)
        ax.set_xticks(range(1, 7))
        ax.set_title(f"{veg} fires", fontsize=10, loc="left")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper left")
    fig.text(0.01, 0.005, "Approximate: 8 to 10 fires and as few as 7 clusters per line. "
             "Pooled across severity, each fire group reweighted to its panel's pooled "
             "severity mix (area weights, years 1 to 6). Bands: plain cluster bootstrap "
             "(999 draws).", fontsize=7, color=INK_2)
    _save(fig, "Older vs recent fires, years 1 to 6 (NBR, approximate, severity mix "
               "standardized)", path)


def plot_all(table, steps, figures):
    """The severity figure only. curves_older_recent.png has one writer,
    analysis/survival_plots.py (the equal-mix version, decided before the
    time-to-recovery analysis was run); the pooled-mix plot_older_recent above
    is kept for ad hoc use (one writer per figure, after an audit of the
    code)."""
    plot_severity(table, steps, Path(figures) / "day4_curves_by_severity.png")


if __name__ == "__main__":
    results = result_paths.RESULTS
    plot_all(pd.read_csv(results / "curves.csv", dtype={"group": str}),
             pd.read_csv(results / "curves_thresholds.csv"), result_paths.FIGURES)
