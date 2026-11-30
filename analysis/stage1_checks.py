"""Exploratory checks on stage 1, outside the hypothesis family (decided before
the first analysis was run).

Each check keeps stage 1's sample, weights, fire dummies and centring unless
it says otherwise; p-values are Webb wild cluster restricted bootstrap
p-values (analysis/wild_bootstrap.py), 999 draws, seed 42.

  interactions  severity 2-4 and distance, each also times the forest
                indicator, in one model (forest's own effect is absorbed by
                the fire dummies). Read two ways from the same fit:
                "difference" (term x forest = forest minus shrubland) and
                "by_group" (each group's own coefficient). Approximate.
  log_distance  log(distance in m) instead of distance, distances under 30 m
                set to 30 m (one Landsat pixel).
  log_ri        log(ri_y3) on points with ri_y3 > 0, covariates re-centred on
                that sample. Share dropped reported by severity (unweighted).
  huber         statsmodels RLM with HuberT and fire dummies. RLM takes no
                observation weights, so it is unweighted, shown beside the
                stage 1 WLS and an unweighted OLS (decided before the
                first analysis was run).
                Coefficients only.
  conley        Conley SEs (analysis/conley.py), product Bartlett kernel, at
                0.5, 1 and 2 times the distance where the stage 1 residual
                correlogram fades, by vegetation group. The correlogram and
                fade rule are the warehouse build's
                (sql/intermediate_models.correlogram and
                block_size_from_correlogram: pairs within the same fire,
                250 m bins to 5 km, fade = upper edge of the first bin with
                correlation below 0.1), applied to the stage 1 residuals
                after subtracting each fire's plain mean, as the warehouse
                build did.
                Normal p-values, no small-sample factor.

Writes data/results/stage1_checks.csv, stage1_huber.csv, stage1_conley.csv,
stage1_residual_correlogram.csv and stage1_logri_dropped.csv.
Usage: .venv/bin/python analysis/stage1_checks.py

References (docs/references_checked.md):
  Huber, P. J. (1964). Robust estimation of a location parameter. The Annals of Mathematical
    Statistics, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732
  Conley, T. G. (1999). GMM estimation with cross sectional dependence. Journal of
    Econometrics, 92(1), 1–45. https://doi.org/10.1016/S0304-4076(98)00084-0
  Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for
    inference with clustered errors. The Review of Economics and Statistics, 90(3), 414–427.
    https://doi.org/10.1162/rest.90.3.414
  Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian
    Journal of Economics, 56(3), 839–858. (First circulated as Queen's Economics Department
    Working Paper 1315, 2014.)
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sql"))
sys.path.insert(0, str(ROOT / "analysis"))
from intermediate_models import (block_size_from_correlogram, correlogram,  # noqa: E402
                                 subtract_group_mean)
import conley  # noqa: E402
import stage1 as s1  # noqa: E402

RESULTS = s1.RESULTS
N_DRAWS = 999
DISTANCE_FLOOR_M = 30.0
INTERACTED = ["sev2", "sev3", "sev4", "dist_km"]
CONLEY_MULTIPLES = [0.5, 1.0, 2.0]


def interaction_columns(Zc, forest, terms, form):
    """Zc plus each term times forest ("difference": "<t> x forest"), or each
    term split into "<t>|shrubland" and "<t>|forest" ("by_group")."""
    forest = np.asarray(forest, dtype=float)
    if form == "difference":
        extra = {f"{t} x forest": Zc[t] * forest for t in terms}
        return pd.concat([Zc, pd.DataFrame(extra, index=Zc.index)], axis=1)
    split = {}
    for t in terms:
        split[f"{t}|shrubland"] = Zc[t] * (1 - forest)
        split[f"{t}|forest"] = Zc[t] * forest
    return pd.concat([Zc.drop(columns=terms), pd.DataFrame(split, index=Zc.index)], axis=1)


def log_distance(d_m, floor=DISTANCE_FLOOR_M):
    """log(distance in m) with distances under floor set to floor, and how many were."""
    d_m = np.asarray(d_m, dtype=float)
    return np.log(np.maximum(d_m, floor)), int((d_m < floor).sum())


def webb(model, y, X, cluster, w, terms):
    table = s1.coefficient_table(y, X, cluster, w, {t: N_DRAWS for t in terms})
    return table.assign(model=model)


def huber(y, X):
    import statsmodels.api as sm
    fit = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return fit.params, fit


def residual_fade(df, resid):
    """The warehouse build's correlogram, applied to the stage 1 residuals per
    vegetation group, and the distance where it fades."""
    tables, fade = [], {}
    centred = subtract_group_mean(resid, df["event_id"])
    for veg in sorted(df["veg_group"].unique()):
        here = (df["veg_group"] == veg).to_numpy()
        cg = correlogram(df.loc[here, "x"], df.loc[here, "y"], centred[here],
                         df.loc[here, "event_id"])
        fade[veg] = block_size_from_correlogram(cg)
        tables.append(cg.assign(veg_group=veg, fade_m=fade[veg]))
    return pd.concat(tables, ignore_index=True), fade


def main():
    con = duckdb.connect(str(s1.WAREHOUSE), read_only=True)
    df = s1.load(con)
    con.close()
    y, w, cluster = df["ri_y3"].to_numpy(), df["weight"].to_numpy(), df["cluster_id"].to_numpy()
    fire = df["event_id"].to_numpy()
    forest = (df["veg_group"] == "forest").to_numpy()
    Z = s1.covariates(df)
    X, means, beta = s1.fit_main(df)
    Zc = Z - means
    start = time.perf_counter()

    checks = []
    for form, terms in [("difference", [f"{t} x forest" for t in INTERACTED]),
                        ("by_group", [f"{t}|{g}" for t in INTERACTED
                                      for g in ("shrubland", "forest")])]:
        Xi = s1.add_fire_dummies(interaction_columns(Zc, forest, INTERACTED, form), fire)
        checks.append(webb(f"interactions_{form}", y, Xi, cluster, w, terms))

    Zl = Z.drop(columns="dist_km")
    Zl["log_dist"], n_floored = log_distance(df["dist_to_edge_m"])
    Xl, _ = s1.design(Zl, w, fire)
    checks.append(webb("log_distance", y, Xl, cluster, w, list(Zl.columns)))
    print(f"log distance: {n_floored} of {len(df):,} points under {DISTANCE_FLOOR_M:.0f} m "
          f"set to {DISTANCE_FLOOR_M:.0f} m")

    pos = df["ri_y3"] > 0
    dropped = (df.assign(dropped=~pos).groupby("severity_class")
               .agg(n_points=("dropped", "size"), n_dropped=("dropped", "sum")))
    dropped.loc["all"] = dropped.sum()
    dropped["share_dropped"] = dropped["n_dropped"] / dropped["n_points"]
    Xr, _ = s1.design(Z[pos], w[pos], fire[pos])
    checks.append(webb("log_ri", np.log(y[pos]), Xr, cluster[pos], w[pos], list(Z.columns)))
    checks = pd.concat(checks, ignore_index=True)
    print(f"Webb bootstraps for the checks: {time.perf_counter() - start:.1f} s")

    import statsmodels.api as sm
    h_params, h_fit = huber(y, X)
    ols = sm.OLS(y, X).fit().params
    hub = pd.DataFrame({"term": list(s1.TERMS), "wls_stage1": beta[list(s1.TERMS)].to_numpy(),
                        "ols_unweighted": ols[list(s1.TERMS)].to_numpy(),
                        "huber_unweighted": h_params[list(s1.TERMS)].to_numpy()})
    hub["share_downweighted"] = float((h_fit.weights < 1).mean())

    resid = y - X.to_numpy() @ beta.to_numpy()
    cg, fade = residual_fade(df, resid)
    print("stage 1 residual correlogram fades at: "
          + ", ".join(f"{g} {d:,.0f} m" for g, d in fade.items()))
    scores, bread = conley.within_scores(Z.to_numpy(), resid, w, fire)
    stage1_table = pd.read_csv(RESULTS / "stage1_coefficients.csv").set_index("term")
    rows = []
    for m in CONLEY_MULTIPLES:
        cutoffs = {g: m * d for g, d in fade.items()}
        start = time.perf_counter()
        i, j, k = conley.kernel_pairs(df[["x", "y"]].to_numpy(), cutoffs, df["veg_group"].to_numpy())
        V = bread @ conley.meat(scores, i, j, k) @ bread
        seconds = time.perf_counter() - start
        se = np.sqrt(np.diag(V))
        for n, term in enumerate(s1.TERMS):
            z = beta[term] / se[n]
            rows.append({"multiple": m, "cutoff_forest_m": cutoffs["forest"],
                         "cutoff_shrubland_m": cutoffs["shrubland"], "n_pairs": len(k),
                         "term": term, "beta": beta[term], "se_conley": se[n], "z": z,
                         "p_normal": 2 * stats.norm.sf(abs(z)),
                         "se_cr1": stage1_table.loc[term, "se_cr1"],
                         "p_wcr": stage1_table.loc[term, "p_wcr"],
                         "min_eigenvalue": np.linalg.eigvalsh(V).min(), "seconds": seconds})
    cz = pd.DataFrame(rows)
    cz["same_conclusion_at_5pct"] = (cz["p_normal"] < 0.05) == (cz["p_wcr"] < 0.05)

    checks.to_csv(RESULTS / "stage1_checks.csv", index=False)
    hub.to_csv(RESULTS / "stage1_huber.csv", index=False)
    cz.to_csv(RESULTS / "stage1_conley.csv", index=False)
    cg.to_csv(RESULTS / "stage1_residual_correlogram.csv", index=False)
    dropped.reset_index().to_csv(RESULTS / "stage1_logri_dropped.csv", index=False)

    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    print(checks[["model", "term", "beta", "se_cr1", "p_wcr"]].to_string(index=False, float_format=fmt))
    print(dropped.to_string(float_format=fmt))
    print(hub.to_string(index=False, float_format=fmt))
    print(cz.loc[cz["term"].isin(list(s1.FAMILY)),
                 ["multiple", "cutoff_forest_m", "cutoff_shrubland_m", "n_pairs", "term",
                  "se_conley", "se_cr1", "p_normal", "p_wcr", "same_conclusion_at_5pct"]]
          .to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
