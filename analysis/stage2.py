"""Stage 2 and H3/H5 (docs/hypotheses.md; decided before the first analysis
was run).

Outcome: the 36 fire effects from stage 1 (analysis/stage1.py), each fire's
expected year-3 NBR RI for a point at the sample's censoring-weighted means.
Regressors: intercept, rain in the first two years after the fire
(rain_y12_pct, per 10 points of normal), a forest indicator and a recent
indicator. H3 is the rain coefficient, H5 the recent coefficient.

  main            unweighted OLS (confirmatory)
  precision       weighted by 1 / SE^2 of each fire effect, SE from the
                  within-fire block bootstrap in stage1.py (secondary). The
                  CR2 working variance is 1/w here, since the weights are
                  inverse variances (clubSandwich inverse_var = TRUE); the
                  version with clubSandwich's default working variance (the
                  identity) is kept as a check.
  prefire_slope   main plus each fire's pre-fire RI slope (robustness to the
                  pre-trends found by the pre-trend test, analysis/pretrend.py):
                  the least-squares slope of the fire's area-weighted mean NBR
                  RI over years -6 to -1,
                  from all kept burned points observed in each year.

Standard errors: CR2 by the 33 inference clusters with Bell-McCaffrey degrees
of freedom (analysis/cr2.py), checked against R's clubSandwich to 1e-6.
Minimum detectable effect per coefficient: (t at 0.975 + t at 0.80, BM df) x SE.

Writes data/results/stage2_coefficients.csv and stage2_fires.csv.
Usage: .venv/bin/python analysis/stage2.py (after analysis/stage1.py)

References (docs/references_checked.md):
  Bell, R. M., & McCaffrey, D. F. (2002). Bias reduction in standard errors for linear
    regression with multi-stage samples. Survey Methodology, 28(2), 169–181.
  Pustejovsky, J. E., & Tipton, E. (2018). Small-sample methods for cluster-robust variance
    estimation and hypothesis testing in fixed effects models. Journal of Business & Economic
    Statistics, 36(4), 672–683. https://doi.org/10.1080/07350015.2016.1247004
"""
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import cr2  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
LEVEL = 0.95
PRE_YEARS = (-6, -5, -4, -3, -2, -1)
FAMILY = {"rain_per10": "H3", "recent": "H5"}
LABELS = {"intercept": "intercept", "rain_per10": "rain years 1-2, per 10 points of normal",
          "forest": "forest (vs shrubland)", "recent": "recent (vs older)",
          "prefire_slope": "pre-fire RI slope, per RI unit per year"}


def prefire_slopes(panel):
    """Per fire: the least-squares slope, on the year, of its area-weighted
    mean RI in each pre-fire year (each year counts once)."""
    panel = panel.assign(wri=panel["ri"] * panel["area_weight"])
    sums = panel.groupby(["event_id", "rel_year"])[["wri", "area_weight"]].sum()
    means = (sums["wri"] / sums["area_weight"]).rename("m").reset_index()

    def slope(g):
        t = g["rel_year"].to_numpy(dtype=float)
        m = g["m"].to_numpy()
        return ((t - t.mean()) * (m - m.mean())).sum() / ((t - t.mean()) ** 2).sum()

    return means.groupby("event_id")[["rel_year", "m"]].apply(slope)


def design(fires):
    return pd.DataFrame({"intercept": 1.0, "rain_per10": fires["rain_y12_pct"] / 10.0,
                         "forest": (fires["veg_group"] == "forest").astype(float),
                         "recent": (fires["fire_group"] == "recent").astype(float)},
                        index=fires.index)


def load_prefire(con):
    return con.execute(f"""
        SELECT r.event_id, r.rel_year, r.ri_nbr AS ri, m.area_weight
        FROM int_point_year_ri AS r JOIN mart_point_recovery AS m USING (point_id)
        WHERE NOT r.is_control AND r.ri_nbr IS NOT NULL
          AND r.rel_year BETWEEN {min(PRE_YEARS)} AND {max(PRE_YEARS)}
    """).df()


def fit(model, y, X, cluster, weights=None, inverse_var=False):
    out = cr2.cr2(y, X.to_numpy(), cluster, weights=weights, inverse_var=inverse_var)
    half = stats.t.ppf(1 - (1 - LEVEL) / 2, out["df"]) * out["se"]
    table = pd.DataFrame({"model": model, "term": X.columns, "beta": out["beta"],
                          "se_cr2": out["se"], "df_bm": out["df"], "t": out["t"],
                          "p": out["p"], "ci_lo": out["beta"] - half, "ci_hi": out["beta"] + half,
                          "mde": cr2.mde(out["se"], out["df"])})
    table.insert(2, "label", table["term"].map(LABELS))
    return table


def main():
    fires = pd.read_csv(RESULTS / "stage1_fire_effects.csv").sort_values("event_id",
                                                                         ignore_index=True)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    pre = load_prefire(con)
    con.close()
    years = pre.groupby("event_id")["rel_year"].nunique()
    if len(years) != len(fires) or (years != len(PRE_YEARS)).any():
        raise ValueError("a fire lacks a pre-fire year from -6 to -1")
    fires["prefire_slope"] = fires["event_id"].map(prefire_slopes(pre))
    fires["precision_weight"] = 1 / fires["se_block"] ** 2
    print(f"stage 2: {len(fires)} fires, {fires['cluster_id'].nunique()} clusters")

    y, cl = fires["fire_effect"].to_numpy(), fires["cluster_id"].to_numpy()
    X = design(fires)
    Xs = X.assign(prefire_slope=fires["prefire_slope"])
    w = fires["precision_weight"].to_numpy()
    tables = [fit("main", y, X, cl),
              fit("precision", y, X, cl, weights=w, inverse_var=True),
              fit("precision_identity_working", y, X, cl, weights=w, inverse_var=False),
              fit("prefire_slope", y, Xs, cl)]
    table = pd.concat(tables, ignore_index=True)
    table.insert(3, "hypothesis", np.where(table["model"] == "main",
                                           table["term"].map(FAMILY).fillna(""), ""))

    data = fires.assign(rain_per10=X["rain_per10"], forest=X["forest"], recent=X["recent"])
    gaps = []
    with tempfile.TemporaryDirectory() as tmp:
        r = cr2.clubsandwich(data, ["rain_per10", "forest", "recent"], "fire_effect",
                             "cluster_id", "precision_weight", tmp)
        r_slope = cr2.clubsandwich(data, ["rain_per10", "forest", "recent", "prefire_slope"],
                                   "fire_effect", "cluster_id", None, tmp)
    pairs = [("main", r[r["case"] == "unweighted"]),
             ("precision", r[r["case"] == "weighted_inverse_var"]),
             ("precision_identity_working", r[r["case"] == "weighted_identity"]),
             ("prefire_slope", r_slope)]
    for model, theirs in pairs:
        mine = table[table["model"] == model]
        for a, b in (("beta", "beta"), ("se_cr2", "se"), ("df_bm", "df"), ("p", "p")):
            gaps.append(np.abs(mine[a].to_numpy() - theirs[b].to_numpy()).max())
    print(f"largest gap to clubSandwich (beta, SE, df, p; all four fits): {max(gaps):.2e}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "stage2_coefficients.csv", index=False)
    fires.to_csv(RESULTS / "stage2_fires.csv", index=False)
    print(table[["model", "term", "hypothesis", "beta", "se_cr2", "df_bm", "p", "ci_lo",
                 "ci_hi", "mde"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(fires[["se_block", "precision_weight", "prefire_slope"]].describe().round(4)
          .to_string())


if __name__ == "__main__":
    main()
