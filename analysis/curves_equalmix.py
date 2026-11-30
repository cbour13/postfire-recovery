"""Older vs recent recovery curves, standardized to the plain average of the
two fire groups' severity mixes.

Same curve points as analysis/curves.py's older vs recent comparison (weighted
median NBR RI, years 1 to 6, by vegetation group, pooled across severity;
weight = area weight x censoring weight). Each weight is multiplied by
(target share of the point's severity class) / (its fire group's share),
where each group's shares are area-weighted over the panel's year 1-6
point-years (the rule of analysis/curves.py) and the target is the two groups'
shares averaged with equal weight (decided before the time-to-recovery
analysis was run). analysis/curves.py standardized to the pooled,
area-weighted mix, which sits near the group that burned more area; this
target gives both groups equal say.

95% bands: the same plain cluster bootstrap as analysis/curves.py (33
clusters, 999 draws, seed 42); every draw recomputes the shares with each
fire's copies.

Appends curve "older_recent_equal_mix" to data/results/curves.csv (the rows
of analysis/curves.py are kept unchanged; rerunning replaces only these
rows), writes data/results/curves_equalmix_shares.csv, and redraws
docs/figures/curves_older_recent.png with this version
(analysis/survival_plots.py). Rerunning analysis/curves.py would restore its own
figure and drop these rows, so run this script after it.
Usage: .venv/bin/python analysis/curves_equalmix.py
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import bootstrap as bs  # noqa: E402
import curves as cv  # noqa: E402

CURVE = "older_recent_equal_mix"


def equal_mix_factors(area, fire_group, copies):
    """area: one row per fire, one column per severity class (area-weight sums
    over the panel's year 1-6 point-years). Returns (fire group x severity)
    target share / group's share, the target being the plain average of the
    groups' shares."""
    a = area.mul(copies.reindex(area.index), axis=0)
    by_group = a.groupby(fire_group.reindex(area.index)).sum()
    by_group = by_group[by_group.sum(axis=1) > 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        share = by_group.div(by_group.sum(axis=1), axis=0)
        return share.mean(axis=0) / share


def statistic(curves, copies_by_fire):
    copies = copies_by_fire.reindex(curves.fires).fillna(0).astype(float)
    factors = {veg: equal_mix_factors(curves.area[veg], curves.group[veg], copies)
               for veg in curves.area}
    out = {}
    for (veg, fg, year), cell in curves.compare.items():
        by_sev = np.full(max(cv.SEVERITIES) + 1, np.nan)
        if fg in factors[veg].index:
            by_sev[list(cv.SEVERITIES)] = factors[veg].loc[fg, list(cv.SEVERITIES)].to_numpy()
        out[f"{CURVE}|{veg}|{fg}|{year}"] = cell.median(copies.to_numpy(), by_sev)
    return out


def shares_table(curves):
    rows = []
    ones = pd.Series(1.0, index=curves.fires)
    for veg in curves.area:
        a = curves.area[veg]
        by_group = a.groupby(curves.group[veg].reindex(a.index)).sum()
        share = by_group.div(by_group.sum(axis=1), axis=0)
        f = equal_mix_factors(a, curves.group[veg], ones.reindex(a.index))
        for fg in share.index:
            for sev in cv.SEVERITIES:
                rows.append({"veg_group": veg, "fire_group": fg, "severity_class": sev,
                             "share": share.loc[fg, sev], "target_share": share[sev].mean(),
                             "factor": f.loc[fg, sev]})
    return pd.DataFrame(rows)


def main():
    con = duckdb.connect(str(cv.WAREHOUSE), read_only=True)
    panel = cv.load_panel(con)
    fire_cluster = con.execute("SELECT event_id, cluster_id FROM mart_fire_summary "
                               "ORDER BY event_id").df().set_index("event_id")["cluster_id"]
    con.close()
    curves = cv.Curves(panel)
    start = time.perf_counter()
    result = bs.run_plain(lambda s: statistic(curves, s.copies), fire_cluster)
    print(f"plain bootstrap: {len(result.draws)} draws, {time.perf_counter() - start:.1f} s")

    n = cv.counts(panel)
    n = n[n["curve"] == "older_recent_standardized"].assign(curve=CURVE)
    table = cv.curve_table(result, n)
    old = pd.read_csv(cv.RESULTS / "curves.csv", dtype={"group": str})
    old = old[old["curve"] != CURVE]
    pd.concat([old, table], ignore_index=True).to_csv(cv.RESULTS / "curves.csv", index=False)
    shares = shares_table(curves)
    shares.to_csv(cv.RESULTS / "curves_equalmix_shares.csv", index=False)

    print(shares.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(table[["veg_group", "group", "rel_year", "median", "lower", "upper", "n_fires"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    # The figure is drawn once, by analysis/survival_plots.py (one writer per
    # figure, after an audit of the code).


if __name__ == "__main__":
    main()
