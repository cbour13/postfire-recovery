"""Figures for the time-to-recovery analysis and the equal-mix older vs recent
curves (docs/figures/curves_older_recent.png, km_by_severity.png,
hazard_ratios.png, tipping_point.png).

Same palette and helpers as analysis/pretrend_plots.py and curves_plots.py:
severity uses the blue ramp from light (1) to dark (4); forest and shrubland
take categorical slots 1 and 2; "all severities" is neutral ink; older fires
solid, recent dashed.

Redraw from saved results without recomputing:
.venv/bin/python analysis/survival_plots.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from pretrend_plots import (FOREST, GRID, INK, INK_2, NEUTRAL, RAMP, SHADE, SHRUB, _figure,
                            _save)
from curves_plots import _axes_common, _band

REPO = Path(__file__).resolve().parents[1]
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
FIGURES = result_paths.FIGURES
VEG_COLOR = {"forest": FOREST, "shrubland": SHRUB}
EQUAL_MIX = "older_recent_equal_mix"


def plot_older_recent_equal_mix(table, path):
    fig, axes = _figure(1, 2, (11, 4.8))
    data = table[table["curve"] == EQUAL_MIX]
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
             "Pooled across severity, each fire group reweighted to the plain average\nof the two "
             "groups' severity mixes (area weights, years 1 to 6). Bands: plain cluster bootstrap "
             "(999 draws).", fontsize=7, color=INK_2)
    _save(fig, "Older vs recent fires, years 1 to 6 (NBR, approximate, severity mix "
               "standardized to the average of the two groups)", path)


def _step_band(ax, part, color, label, dash="-", band=True, width=2.0):
    # Each year's value is drawn from that year to the next; the last one
    # gets half a year so it shows as a step, not a tick.
    years = part["rel_year"].to_numpy()
    x = np.r_[0, years, years[-1] + 0.5]

    def ext(v):
        v = v.to_numpy()
        return np.r_[0, v, v[-1]]

    y = ext(part["share_recovered"])
    if band:
        ax.fill_between(x, ext(part["lower"]), ext(part["upper"]), step="post", color=color,
                        alpha=0.16, linewidth=0, zorder=2)
    ax.step(x, y, where="post", color=color, linewidth=width, linestyle=dash, label=label,
            zorder=3)


def plot_km(curves, path):
    fig, axes = _figure(2, 2, (13, 9))
    upper = curves[curves["bound"] == "upper"]
    for row, (spec, last, title) in enumerate((("older", 16, "older fires, years 1 to 16"),
                                               ("all", 6, "all 36 fires, years 1 to 6"))):
        for ax, veg in zip(axes[row], ("forest", "shrubland")):
            part = upper[(upper["spec"] == spec) & (upper["veg_group"] == veg)]
            for sev in (1, 2, 3, 4):
                _step_band(ax, part[part["severity"] == str(sev)], RAMP[sev - 1],
                           f"severity {sev}")
            _step_band(ax, part[part["severity"] == "all"], NEUTRAL, "all severities (area-weighted)",
                       dash=(0, (4, 3)), band=False, width=1.4)
            ax.axhline(0.5, color=GRID, linewidth=1.2, zorder=1)
            if spec == "older":
                ax.axvspan(14.5, 15.5, color=SHADE, zorder=0)
            ax.set_xlim(0, last + 0.6)
            ax.set_ylim(0, 1.0)
            ax.set_xticks(range(0, last + 1, 2 if last > 6 else 1))
            ax.set_xlabel("years since fire", fontsize=8, color=INK_2)
            ax.set_ylabel("share recovered (weighted Kaplan-Meier)", fontsize=8, color=INK_2)
            ax.set_title(f"{veg}: {title}", fontsize=10, loc="left")
            ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper left")
    fig.text(0.01, 0.005, "Weights: area weight x censoring weight at the next observed summer "
             "after each year (for a recovery, the summer that confirmed it). Recovery at the "
             "interval's upper bound; a point that has not recovered is at risk until "
             "min(censor year, last observed summer - 1).\n95% bands: re-pooling cluster bootstrap "
             "(33 clusters, 999 draws, seed 42), censoring weights fixed. Shaded: year 15. Each "
             "year's share is drawn from that year to the next.", fontsize=7, color=INK_2)
    _save(fig, "Time to recovery by severity (NBR): share recovered by each year since fire", path,
          bottom=0.035)


def plot_hazard(hrs, tests, path):
    """The main run (recovery at the upper bound)."""
    hrs, tests = hrs[hrs["bound"] == "upper"], tests[tests["bound"] == "upper"]
    fig, axes = _figure(1, 2, (12, 4.8))
    periods = ["1-5", "6-10", "11+"]
    for ax, veg in zip(axes[0], ("forest", "shrubland")):
        part = hrs[(hrs["veg_group"] == veg) & hrs["contrast"].str.startswith("severity")]
        for j, sev in enumerate((2, 3, 4)):
            s = part[part["contrast"] == f"severity {sev} vs 1"].set_index("period").loc[periods]
            x = np.arange(3) + (j - 1) * 0.2
            ax.errorbar(x, s["hr"], yerr=[s["hr"] - s["lower"], s["upper"] - s["hr"]], fmt="o",
                        color=RAMP[sev - 1], markersize=6, linewidth=1.6, capsize=0,
                        markeredgecolor="white", markeredgewidth=1.0,
                        label=f"severity {sev} vs 1", zorder=3)
        ax.axhline(1, color=INK_2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        ax.set_yscale("log")
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
        ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"])
        ax.set_ylim(0.015, 3)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"years {p}" for p in periods])
        ax.set_ylabel("hazard ratio of recovering (log scale)", fontsize=8, color=INK_2)
        t = tests[tests["veg_group"] == veg].iloc[0]
        ax.set_title(f"{veg} fires ({int(t['fires'])} fires, {int(t['clusters'])} clusters); "
                     f"interactions F({int(t['q'])}, {int(t['df2'])}) = {t['F']:.1f}, "
                     f"p = {t['p']:.1e}", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="lower right")
    fig.text(0.01, 0.005, "Discrete-time cloglog model on point-years at risk (area x censoring "
             "weight at the next observed summer after each year), with one dummy per year 1-16 "
             "and one for 17+, severity, recent vs older\nand severity x period; recovery at the "
             "upper bound. 95% intervals: CR1 by inference cluster, t(G - 1); approximate.",
             fontsize=7, color=INK_2)
    _save(fig, "Severity and the yearly chance of recovering (NBR), by period since fire", path,
          bottom=0.07)


def tipping_footnote(grid, flips):
    """The result sentence under the tipping-point figure, from the tables:
    which conclusion flips and where (flips: conclusion -> delta, NaN for
    none), and whether the Holm-adjusted p is constant over the grid."""
    lo, hi = grid["delta"].min(), grid["delta"].max()
    names = {"h4": "H4's significance flips at delta {d:.2f}",
             "forest_sev4": "the forest severity-4 share crosses 0.5 at delta {d:.2f}"}
    found = [names[k].format(d=d) for k, d in flips.items() if k in names and d is not None and np.isfinite(d)]
    text = (f"Neither conclusion flips for delta in [{lo:g}, {hi:g}]." if not found
            else "Within delta in [{:g}, {:g}]: {}.".format(lo, hi, "; ".join(found)))
    if grid["h4_p_holm"].nunique() == 1:
        text += " The Holm-adjusted p is flat because another hypothesis's bound sets Holm's running maximum."
    return text


def plot_tipping(grid, flips, path):
    fig, axes = _figure(1, 3, (15, 4.6))
    ax = axes[0][0]
    ax.plot(grid["delta"], grid["h4_estimate"], color=NEUTRAL, linewidth=2)
    ax.axhline(0, color=GRID, linewidth=1.2)
    ax.axvline(0, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.set_ylabel("forest minus shrubland share recovered by 15", fontsize=8, color=INK_2)
    ax.set_title("H4 estimate under the assumption", fontsize=10, loc="left")

    ax = axes[0][1]
    ax.plot(grid["delta"], grid["h4_p_holm"], color=NEUTRAL, linewidth=2)
    ax.axhline(0.05, color=INK_2, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(grid["delta"].min(), 0.055, "0.05", fontsize=7, color=INK_2, va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 1.5)
    ax.axvline(0, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.set_ylabel("H4 Holm-adjusted p (WCR, 9,999 draws)", fontsize=8, color=INK_2)
    ax.set_title("H4 significance", fontsize=10, loc="left")

    ax = axes[0][2]
    for sev in (1, 2, 3, 4):
        ax.plot(grid["delta"], grid[f"forest_share_sev{sev}"], color=RAMP[sev - 1],
                linewidth=2.6 if sev == 4 else 1.6, label=f"forest severity {sev}")
    ax.axhline(0.5, color=INK_2, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.axvline(0, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.set_ylim(0, 1)
    ax.set_ylabel("share recovered by year 15 (older forest fires)", fontsize=8, color=INK_2)
    ax.set_title("Forest share recovered by year 15", fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper right")

    for a, key in zip(axes[0], ("h4", "h4", "forest_sev4")):
        a.set_xlabel("delta (managed points recover at rate x (1 - delta))", fontsize=8,
                     color=INK_2)
        d = flips.get(key)
        if d is not None and np.isfinite(d):
            a.axvline(d, color=FOREST, linewidth=1.4)
            a.text(d, 0.98, f" flips at {d:.2f}", transform=a.get_xaxis_transform(),
                   fontsize=7, color=INK, va="top")
    fig.text(0.01, 0.005, "Points censored by management before year 15 are imputed at their "
             "severity x vegetation group's Kaplan-Meier rate of recovering by 15, given no "
             "recovery by their censor year, times (1 - delta); other censored points at that rate. "
             "delta < 0: managed land would have recovered faster than similar land.\n"
             + tipping_footnote(grid, flips), fontsize=7, color=INK_2)
    _save(fig, "Tipping point: how differently managed land would have to recover to change "
               "the conclusions", path)


def main():
    plot_older_recent_equal_mix(pd.read_csv(RESULTS / "curves.csv", dtype={"group": str}),
                                FIGURES / "curves_older_recent.png")
    plot_km(pd.read_csv(RESULTS / "km_curves.csv", dtype={"severity": str}),
            FIGURES / "km_by_severity.png")
    plot_hazard(pd.read_csv(RESULTS / "hazard_ratios.csv"), pd.read_csv(RESULTS / "hazard_tests.csv"),
                FIGURES / "hazard_ratios.png")
    # Every input must exist: a missing file fails the run instead of leaving
    # an old figure in place (after an audit of the code).
    flips = pd.read_csv(RESULTS / "tipping_flips.csv").set_index("conclusion")["delta"]
    plot_tipping(pd.read_csv(RESULTS / "tipping_grid.csv"), flips.to_dict(),
                 FIGURES / "tipping_point.png")


if __name__ == "__main__":
    main()
