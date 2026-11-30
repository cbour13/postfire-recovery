"""Figures for analysis/pretrend.py (docs/figures/pretrend_by_veg.png, pretrend_by_severity.png, honestdid.png).

Colors follow the dataviz reference palette, light mode: forest and shrubland
take categorical slots 1 and 2 (blue, orange); "all points" is neutral ink;
severity is ordered, so it uses the blue ramp from light to dark.

Redraw from saved results without recomputing:
.venv/bin/python analysis/pretrend_plots.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import result_paths  # noqa: E402
REPO = Path(__file__).resolve().parents[1]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e1"
SHADE = "#efeeea"
NEUTRAL = "#3b3a37"
FOREST, SHRUB = "#2a78d6", "#eb6834"
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # blue 250, 400, 550, 700

VEG = [("all", "all points", NEUTRAL, "-"), ("forest", "forest", FOREST, "-"),
       ("shrubland", "shrubland", SHRUB, "-")]
CELLS = [("forest_older", "forest, older", FOREST, "-"),
         ("forest_recent", "forest, recent", FOREST, "--"),
         ("shrubland_older", "shrubland, older", SHRUB, "-"),
         ("shrubland_recent", "shrubland, recent", SHRUB, "--")]
SEVERITY = [(f"severity_{k}", f"severity {k}", RAMP[k - 1], "-") for k in (1, 2, 3, 4)]
INDEX_NAME = {"nbr": "NBR (main)", "ndvi": "NDVI (robustness)"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.title.set_color(INK)


def _figure(nrows, ncols, size):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes.flat:
        _style(ax)
    return fig, axes


def _headroom(ax, share=0.45):
    """Extend the y axis upward so a top legend sits clear of the data."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + share * (hi - lo))


def _p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _event_study(ax, es, idx, series, check_all=False, legend_at=None):
    """Mean RI by year with 95% bands; a dashed line marks the fire."""
    ax.axvspan(6.5, 10.5, color=SHADE, zorder=0)
    ax.text(8.5, 0.02, "fewer fires\n(recent fires end\nat years 6 to 9)",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7,
            color=INK_2)
    ax.axvline(0, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.axhline(1, color=GRID, linewidth=1)
    for group, label, color, dash in series:
        d = es[(es["group"] == group) & (es["idx"] == idx) & (es["weighting"] == "ipcw")]
        d = d.sort_values("rel_year")
        for i, part in enumerate((d[d["rel_year"] < 0], d[d["rel_year"] > 0])):
            ax.fill_between(part["rel_year"], part["lower"], part["upper"], color=color,
                            alpha=0.12, linewidth=0)
            ax.plot(part["rel_year"], part["estimate"], color=color, linewidth=2,
                    linestyle=dash, label=label if i == 0 else None)
    if check_all:
        d = es[(es["group"] == "all") & (es["idx"] == idx) & (es["weighting"] == "area")]
        d = d[d["rel_year"] > 0].sort_values("rel_year")
        ax.plot(d["rel_year"], d["estimate"], color=INK_2, linewidth=1.2, linestyle=":",
                label="all points, area weights only (check)")
    ax.set_xticks([-6, -4, -2, -1, 1, 3, 5, 7, 10])
    ax.set_xlim(-6.5, 10.5)
    ax.set_xlabel("years from fire (no year 0)", fontsize=8, color=INK_2)
    ax.set_ylabel("mean recovery index", fontsize=8, color=INK_2)
    ax.text(-0.15, 0.97, "fire", transform=ax.get_xaxis_transform(), fontsize=7, color=INK_2,
            va="top", ha="right")
    # Default: the space after the fire line and above the rising curves.
    ax.legend(fontsize=7, frameon=False, labelcolor=INK,
              **(legend_at or {"loc": "upper left", "bbox_to_anchor": (0.37, 0.99)}))


def _contrasts(ax, pt, idx, series, approximate=False):
    """Years -6, -5, -4 minus the baseline mean, with 95% intervals."""
    ax.axhline(0, color=INK_2, linewidth=1)
    offsets = np.linspace(-0.24, 0.24, len(series))
    for (group, label, color, dash), off in zip(series, offsets):
        d = pt[(pt["group"] == group) & (pt["idx"] == idx)].sort_values("rel_year")
        x = d["rel_year"].to_numpy() + off
        ax.errorbar(x, d["estimate"],
                    yerr=[d["estimate"] - d["lower"], d["upper"] - d["estimate"]],
                    fmt="o", color=color, markersize=5, linewidth=1.5, capsize=0,
                    markerfacecolor=color if dash == "-" else SURFACE, markeredgewidth=1.5,
                    label=f"{label} (joint F test p {_p(d['p_value'].iloc[0])})")
    ax.set_xticks([-6, -5, -4])
    ax.set_xlabel("pre-fire year", fontsize=8, color=INK_2)
    ax.set_ylabel("RI minus baseline mean (years -3 to -1)", fontsize=8, color=INK_2)
    _headroom(ax)
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper right")
    if approximate:
        ax.text(0.01, 0.99, "approximate intervals", transform=ax.transAxes, fontsize=7,
                color=INK_2, va="top")


def _save(fig, title, path, bottom=0.0):
    """bottom: the share of the figure's height kept free below the axes for
    a footnote drawn with fig.text (tight_layout ignores it)."""
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, bottom, 1, 0.96))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_veg(es, pt, path):
    fig, axes = _figure(2, 3, (15, 8.5))
    for row, idx in enumerate(("nbr", "ndvi")):
        _event_study(axes[row, 0], es, idx, VEG, check_all=True)
        axes[row, 0].set_title(f"{INDEX_NAME[idx]}: mean RI by year", fontsize=10, loc="left")
        _contrasts(axes[row, 1], pt, idx, VEG)
        axes[row, 1].set_title(f"{INDEX_NAME[idx]}: pre-trend test", fontsize=10, loc="left")
        _contrasts(axes[row, 2], pt, idx, CELLS, approximate=True)
        axes[row, 2].set_title(f"{INDEX_NAME[idx]}: pre-trend test by fire group",
                               fontsize=10, loc="left")
    _save(fig, "Recovery index before and after the fire, by vegetation group "
               "(area x censoring weights, 95% fire-cluster bootstrap intervals)", path)


def plot_severity(es, pt, path):
    fig, axes = _figure(2, 2, (11, 8.5))
    for row, idx in enumerate(("nbr", "ndvi")):
        _event_study(axes[row, 0], es, idx, SEVERITY, legend_at={"loc": "lower left"})
        axes[row, 0].set_title(f"{INDEX_NAME[idx]}: mean RI by year", fontsize=10, loc="left")
        _contrasts(axes[row, 1], pt, idx, SEVERITY)
        axes[row, 1].set_title(f"{INDEX_NAME[idx]}: pre-trend test", fontsize=10, loc="left")
    _save(fig, "Recovery index before and after the fire, by MTBS severity class "
               "(area x censoring weights, 95% fire-cluster bootstrap intervals)", path)


def plot_honestdid(bounds, breakdown, cases, m_grid, m_multiples, path):
    """One column per target year (each on its own scale), one row per
    restriction; the three groups side by side at each setting. The
    smoothness ticks are in a fixed order: the fixed grid, then multiples of
    each case's own d2 (the largest pre-fire second difference)."""
    years = [1, 3, 5, 10]
    groups = [("all", "all points", NEUTRAL), ("forest", "forest", FOREST),
              ("shrubland", "shrubland", SHRUB)]
    offsets = np.linspace(-0.22, 0.22, len(groups))
    fig, axes = _figure(2, 4, (18, 8.5))
    for col, year in enumerate(years):
        for row, restriction in enumerate(("relative_magnitudes", "smoothness")):
            ax = axes[row, col]
            ax.axhline(0, color=INK_2, linewidth=1)
            for (group, label, color), off in zip(groups, offsets):
                b = bounds[(bounds["group"] == group) & (bounds["year"] == year)]
                case = next(c for c in cases if c["group"] == group and c["year"] == year)
                part = b[b["restriction"] == restriction]
                if restriction == "relative_magnitudes":
                    values = sorted(part["M"].unique())
                    ticks = ["original"] + [f"{m:g}" for m in values]
                    bd = breakdown[(breakdown["group"] == group) & (breakdown["year"] == year)]
                    legend = f"{label} (breakdown Mbar {bd['breakdown_mbar'].iloc[0]:.2f})"
                else:
                    d2 = case["largest_second_difference"]
                    values = list(m_grid) + [round(k * d2, 6) for k in m_multiples]
                    ticks = (["original"] + [f"{m:g}" for m in m_grid]
                             + [f"{k:g}x d2" for k in m_multiples])
                    legend = f"{label} (d2 = {d2:.4f})"
                orig = b[b["restriction"] == "original"].iloc[0]
                rows = [part[np.isclose(part["M"], v, atol=1e-9)].iloc[0] for v in values]
                lb = [orig["lb"]] + [r["lb"] for r in rows]
                ub = [orig["ub"]] + [r["ub"] for r in rows]
                x = np.arange(len(lb)) + off
                ax.vlines(x, lb, ub, color=color, linewidth=2.5, label=legend)
                ax.plot(x[0], orig["estimate"], "o", color=color, markersize=4)
            ax.set_xticks(np.arange(len(ticks)))
            ax.set_xticklabels(ticks, fontsize=7, rotation=0 if row == 0 else 45)
            ax.set_xlabel("Mbar" if row == 0 else "M (RI per year, per year)", fontsize=8,
                          color=INK_2)
            if col == 0:
                ax.set_ylabel("RI change from year -1 (95% robust interval)", fontsize=8,
                              color=INK_2)
            which = "older fires only" if year == 10 else "all fires"
            name = "relative magnitudes" if row == 0 else "smoothness"
            ax.set_title(f"year {year} ({which}): {name}", fontsize=10, loc="left")
            _headroom(ax, 0.5)
            ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper left")
    _save(fig, "Rambachan-Roth sensitivity of the NBR fire effect to violations of parallel "
               "trends (dot: estimate; bar at 'original': usual 95% interval)", path)


def plot_all(es, pt, bounds, breakdown, cases, m_grid, m_multiples, figures):
    figures.mkdir(parents=True, exist_ok=True)
    plot_veg(es, pt, figures / "pretrend_by_veg.png")
    plot_severity(es, pt, figures / "pretrend_by_severity.png")
    plot_honestdid(bounds, breakdown, cases, m_grid, m_multiples,
                   figures / "honestdid.png")


if __name__ == "__main__":
    from pretrend import M_GRID, M_MULTIPLES
    results = result_paths.RESULTS
    plot_all(pd.read_csv(results / "event_study.csv"), pd.read_csv(results / "pretrend_test.csv"),
             pd.read_csv(results / "honestdid_bounds.csv"),
             pd.read_csv(results / "honestdid_breakdown.csv"),
             json.loads((results / "honestdid_cases.json").read_text()), M_GRID, M_MULTIPLES,
             result_paths.FIGURES)
