"""Robustness check f: the switch from Landsat 7 to Landsat 8 (decided before
the first analysis was run, with details settled after the 4D questions). NBR.

A gap of a fixed size between sensors is a bigger share of burned land's low
values than of unburned land's, so the controls may not cancel it fully.

1. Jump test, older fires. For each kept burned point, the change in RI
   between consecutive observed post-fire summers (both valid and natural,
   one calendar year apart), regressed on switch (the step from summer 2012,
   Landsat 7 alone, to 2013, the first Landsat 8 summer), one dummy per year
   since fire (recovery itself trends upward) and one per fire, weighted by
   area. A switch coefficient other than 0 means RI moved at the switch by
   more than a typical year's change at the same years since fire. Wild
   cluster restricted bootstrap (Webb, 999 draws, seed 42) by inference
   cluster: the 18 older fires are each their own. Also by vegetation group
   (approximate: 9 fires each). Reported with the weighted SD of the
   residual yearly change, for scale.
2. A sensor-era term in the hazard models (analysis/hazard.py, forest and
   shrubland separately): an indicator for point-years in the Landsat 8/9
   era (summer 2013 on). Every recent-fire point-year is in that era, so the
   term is identified within older fires, and the recent-vs-older hazard
   ratio with and without it shows how much of recent fires' faster yearly
   recovery the era could account for. Stage 1's year-3 RI has a single era
   per fire, which the fire dummies absorb, and at year 3 the era differs
   from the recent indicator in only 2 fires (2 older fires' year 3 is in
   2013 or later), so stage 1 and stage 2 can't separate the era from H5;
   they are not refitted with the term.

Writes data/results/sensor_switch.csv.
Usage: .venv/bin/python analysis/sensor_switch.py

References (docs/references_checked.md):
  Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for
    inference with clustered errors. The Review of Economics and Statistics, 90(3), 414–427.
    https://doi.org/10.1162/rest.90.3.414
  Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian
    Journal of Economics, 56(3), 839–858. (First circulated as Queen's Economics Department
    Working Paper 1315, 2014.)
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import hazard  # noqa: E402
import wild_bootstrap as wb  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
SWITCH_SUMMER = 2013          # first Landsat 8 summer (extract/ndvi_annual.py); main() reads
                              # the build's own value, last_summer + 1 of raw_nbr_calibration
SEED = 42
N_DRAWS = 999
ERA = "L8/L9 era"


def read_switch_summer(con):
    """The first Landsat 8 summer as the build knows it: the summer after the
    last one the NBR map covers (raw_nbr_calibration.last_summer)."""
    rows = con.execute("SELECT DISTINCT last_summer + 1 FROM raw_nbr_calibration").fetchall()
    if len(rows) != 1:
        raise ValueError(f"raw_nbr_calibration should hold one last_summer, found {rows}")
    return int(rows[0][0])


def consecutive_changes(obs, switch_summer=SWITCH_SUMMER):
    """obs: point_id, event_id, summer_year, rel_year, ri (observed summers).
    One row per summer whose previous calendar summer was observed too."""
    o = obs.sort_values(["point_id", "summer_year"]).reset_index(drop=True)
    g = o.groupby("point_id")
    prev_year, prev_ri = g["summer_year"].shift(), g["ri"].shift()
    keep = (o["summer_year"] - prev_year) == 1
    out = o[keep].assign(change=(o["ri"] - prev_ri)[keep],
                         switch=(o.loc[keep, "summer_year"] == switch_summer).astype(int))
    return out.drop(columns="ri").reset_index(drop=True)


def jump_design(ch):
    """switch, one dummy per year since fire (no intercept) and one per fire
    but the first."""
    cols = {"switch": ch["switch"].to_numpy(dtype=float)}
    for r in sorted(ch["rel_year"].unique()):
        cols[f"year {r}"] = (ch["rel_year"] == r).to_numpy(dtype=float)
    for f in sorted(ch["event_id"].unique())[1:]:
        cols[f"fire|{f}"] = (ch["event_id"] == f).to_numpy(dtype=float)
    return pd.DataFrame(cols)


def jump_test(ch, n_draws=N_DRAWS, seed=SEED):
    X = jump_design(ch)
    y, w = ch["change"].to_numpy(dtype=float), ch["w"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = wb.wcr_test(y, X.to_numpy(), ch["cluster_id"].to_numpy(), 0, weights=w,
                          n_draws=n_draws, seed=seed)
    s = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X.to_numpy() * s[:, None], y * s, rcond=None)
    resid = y - X.to_numpy() @ beta
    return {"switch": out["beta"], "se_cr1": out["se"], "p_wcr": out["p"], "n_draws": n_draws,
            "resid_sd": float(np.sqrt(np.average(resid ** 2, weights=w))),
            "n_changes": len(ch), "n_switch_changes": int(ch["switch"].sum()),
            "n_points": ch["point_id"].nunique(), "n_fires": ch["event_id"].nunique()}


def era_l8(rows, first_summer):
    """1 for point-years in summer SWITCH_SUMMER or later. first_summer:
    event_id -> the calendar year of its year-1 summer."""
    summer = rows["event_id"].map(first_summer).to_numpy() + rows["rel_year"].to_numpy() - 1
    return (summer >= SWITCH_SUMMER).astype(int)


def hazard_with_era(rows_all):
    """Recent-vs-older and era hazard ratios, per vegetation group, without
    and with the era term (otherwise analysis/hazard.py's model)."""
    out = []
    for veg in hazard.VEG_GROUPS:
        rows = rows_all[rows_all["veg_group"] == veg].reset_index(drop=True)
        y, w, cl = rows["event"].to_numpy(), rows["w"].to_numpy(), rows["cluster_id"].to_numpy()
        G = len(np.unique(cl))
        for with_era in (False, True):
            X = hazard.design(rows)
            if with_era:
                X[ERA] = rows["l8_era"].to_numpy(dtype=float)
            beta = hazard.fit_cloglog(X.to_numpy(), y, w)
            V = hazard.cluster_vcov(X.to_numpy(), y, w, beta, cl)
            hr = hazard.hazard_ratios(beta, V, list(X.columns), G - 1)
            rec = hr[hr["contrast"] == "recent vs older"].iloc[0]
            row = {"part": "hazard", "veg_group": veg, "model": "with era" if with_era else "main",
                   "recent_hr": rec["hr"], "recent_lower": rec["lower"],
                   "recent_upper": rec["upper"], "recent_p": rec["p"], "clusters": G}
            if with_era:
                j = list(X.columns).index(ERA)
                se = np.sqrt(V[j, j])
                crit = stats.t.ppf(0.975, G - 1)
                row.update(era_hr=np.exp(beta[j]), era_lower=np.exp(beta[j] - crit * se),
                           era_upper=np.exp(beta[j] + crit * se),
                           era_p=2 * stats.t.sf(abs(beta[j] / se), G - 1),
                           older_point_years_l8=int(((rows["fire_group"] == "older")
                                                     & (rows["l8_era"] == 1)).sum()),
                           older_point_years_l57=int(((rows["fire_group"] == "older")
                                                      & (rows["l8_era"] == 0)).sum()))
            out.append(row)
    return pd.DataFrame(out)


def main():
    from points4c import Points, warehouse_outcomes
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    obs = con.execute("""
        SELECT y.point_id, y.event_id, y.summer_year, y.rel_year, y.ri_nbr AS ri,
               m.cluster_id, m.veg_group, m.area_weight AS w
        FROM mart_point_year AS y JOIN mart_point_recovery AS m USING (point_id)
        WHERE NOT y.is_control AND y.rel_year >= 1 AND y.valid AND y.is_natural
          AND m.fire_group = 'older'
    """).df()
    first = (con.execute("SELECT DISTINCT event_id, summer_year FROM mart_point_year "
                         "WHERE rel_year = 1").df().set_index("event_id")["summer_year"])
    pts = Points(con)
    rows_all = hazard.point_years(pts, pts.outcomes(warehouse_outcomes(con)))
    switch_summer = read_switch_summer(con)
    con.close()
    print(f"first Landsat 8 summer from the build: {switch_summer}")

    extra = obs[["point_id", "cluster_id", "veg_group", "w"]].drop_duplicates("point_id")
    ch = consecutive_changes(obs[["point_id", "event_id", "summer_year", "rel_year", "ri"]],
                             switch_summer)
    ch = ch.merge(extra, on="point_id", validate="many_to_one")
    rows = [{"part": "jump", "veg_group": "all", **jump_test(ch)}]
    for veg, g in ch.groupby("veg_group"):
        rows.append({"part": "jump", "veg_group": veg, **jump_test(g.reset_index(drop=True))})
    jump = pd.DataFrame(rows)

    rows_all["l8_era"] = era_l8(rows_all, first)
    haz = hazard_with_era(rows_all)
    saved = pd.read_csv(RESULTS / "hazard_ratios.csv", float_precision="round_trip")
    saved = saved[(saved["contrast"] == "recent vs older")
                  & (saved["bound"] == "upper")].set_index("veg_group")["hr"]
    main_rows = haz[haz["model"] == "main"].set_index("veg_group")["recent_hr"]
    print(f"main hazard model reproduces analysis/hazard.py's recent HR: "
          f"largest gap {(main_rows - saved).abs().max():.2e}")

    out = pd.concat([jump, haz], ignore_index=True)
    out.to_csv(RESULTS / "sensor_switch.csv", index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
