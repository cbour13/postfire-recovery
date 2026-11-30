"""Event study, pre-trend test and Rambachan-Roth bounds (decided before the
first analysis was run).

Event study: m(t), the weighted mean RI (levels) of kept burned points observed
in year t, for t = -6 to -1 and 1 to 10. Each point weighs its area weight
times its censoring weight (analysis/ipcw.py) in post-fire years, and its area
weight alone before the fire, where every censoring weight is 1 (also decided
then). The check uses area weights in every year. NBR is the main index,
NDVI the robustness check. Groups: all points; forest, shrubland; forest and
shrubland x older and recent (approximate); severity classes 1 to 4; and
older fires alone (for year 10).

Pre-trend test: years -6, -5 and -4 against the baseline mean
(m(-3) + m(-2) + m(-1)) / 3, with 95% percentile intervals from the plain
cluster bootstrap (33 clusters, 999 draws, seed 42), and a joint Wald test of
the three using the bootstrap covariance: Wald / 3 against F(3, 32).

Rambachan-Roth (analysis/honestdid.R): coefficients re-normalized to year -1,
m(t) - m(-1), with their bootstrap covariance. Years 1, 3 and 5 use all fires
with post-fire years 1 to 6 (every fire is observed through year 6); year 10
uses older fires with post-fire years 1 to 10 (also decided then). Fires are
never dropped on these results.

Usage: .venv/bin/python analysis/pretrend.py

References (docs/references_checked.md):
  Rambachan, A., & Roth, J. (2023). A more credible approach to parallel trends. The Review of
    Economic Studies, 90(5), 2555–2591. https://doi.org/10.1093/restud/rdad018
"""
import json
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import bootstrap as bs  # noqa: E402

REPO = ROOT.parent
WAREHOUSE = REPO / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
FIGURES = result_paths.FIGURES
INDICES = ("nbr", "ndvi")
WEIGHTINGS = ("ipcw", "area")
PRE_YEARS = [-6, -5, -4, -3, -2, -1]
POST_YEARS = list(range(1, 11))
PRETREND = [-6, -5, -4]
BASELINE = [-3, -2, -1]
CLUSTERS = 33

GROUPS = {
    "all": lambda p: np.ones(len(p), dtype=bool),
    "forest": lambda p: p["veg_group"] == "forest",
    "shrubland": lambda p: p["veg_group"] == "shrubland",
    "older": lambda p: p["fire_group"] == "older",
    **{f"{v}_{g}": (lambda p, v=v, g=g: (p["veg_group"] == v) & (p["fire_group"] == g))
       for v in ("forest", "shrubland") for g in ("older", "recent")},
    **{f"severity_{k}": (lambda p, k=k: p["severity_class"] == k) for k in (1, 2, 3, 4)},
}
# Rambachan-Roth cases: (label, group, post-fire years in the fit, target years).
RR_CASES = [(label, group, list(range(1, 7)), [1, 3, 5])
            for label, group in [("all", "all"), ("forest", "forest"), ("shrubland", "shrubland")]]
RR_CASES += [(label, group, POST_YEARS, [10])
             for label, group in [("all", "older"), ("forest", "forest_older"),
                                  ("shrubland", "shrubland_older")]]
M_GRID = [0, 0.005, 0.01, 0.02, 0.05]
M_MULTIPLES = [0.5, 1, 2]


def key(group, weighting, idx, year):
    return f"{group}|{weighting}|{idx}|{year}"


# ---------------------------------------------------------------- the rules

def fire_sums(panel, groups):
    """Per fire and key (group, weighting, index, year): S = sum of weight x RI
    and N = sum of weight, so a draw's mean is (copies @ S) / (copies @ N).
    panel: point_id, event_id, idx, rel_year, ri, area_weight, ipcw, and the
    columns the group rules read."""
    fires = sorted(panel["event_id"].unique())
    S, N = {}, {}
    for weighting in WEIGHTINGS:
        w = panel["area_weight"] * (panel["ipcw"] if weighting == "ipcw" else 1.0)
        frame = panel.assign(w=w, wri=w * panel["ri"])
        for name, rule in groups.items():
            part = frame[np.asarray(rule(frame))]
            agg = part.groupby(["idx", "rel_year", "event_id"])[["wri", "w"]].sum()
            for (idx, year), g in agg.groupby(level=["idx", "rel_year"]):
                k = key(name, weighting, idx, year)
                S[k] = g["wri"].droplevel([0, 1]).reindex(fires, fill_value=0.0)
                N[k] = g["w"].droplevel([0, 1]).reindex(fires, fill_value=0.0)
    return {"fires": fires, "S": pd.DataFrame(S), "N": pd.DataFrame(N)}


def group_means(sums, copies):
    """Every key's weighted mean RI for these fire copies (missing where the
    group has no drawn point that year)."""
    c = pd.Series(copies).reindex(sums["fires"], fill_value=0).to_numpy(dtype=float)
    num, den = c @ sums["S"].to_numpy(), c @ sums["N"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.Series(np.where(den > 0, num / den, np.nan), index=sums["S"].columns)


def _frame(values, like):
    return pd.DataFrame(values) if isinstance(like, pd.DataFrame) else pd.Series(values)


def pretrend_contrasts(m, group, weighting, idx):
    """m(t) - baseline mean for t = -6, -5, -4. m is one draw (Series) or
    many (DataFrame, one row per draw)."""
    base = sum(m[key(group, weighting, idx, y)] for y in BASELINE) / len(BASELINE)
    return _frame({y: m[key(group, weighting, idx, y)] - base for y in PRETREND}, m)


def relative_to_minus1(m, group, weighting, idx, post_years):
    """m(t) - m(-1) for the pre-fire years -6 to -2, then the post-fire years."""
    ref = m[key(group, weighting, idx, -1)]
    years = PRE_YEARS[:-1] + list(post_years)
    return _frame({y: m[key(group, weighting, idx, y)] - ref for y in years}, m)


def wald_f(d, cov, df_denominator=CLUSTERS - 1):
    """Joint test that every contrast is 0: Wald / q against F(q, df)."""
    d = np.asarray(d, dtype=float)
    f = float(d @ np.linalg.solve(cov, d)) / len(d)
    return f, float(stats.f.sf(f, len(d), df_denominator))


def largest_second_difference(pre):
    """Largest absolute second difference of the pre-fire coefficients
    (-6 to -2, with 0 at the reference year -1)."""
    seq = np.r_[np.asarray(pre, dtype=float), 0.0]
    return float(np.abs(np.diff(seq, n=2)).max())


# ------------------------------------------------------------- the pipeline

def load_panel(con):
    points = con.execute("""
        SELECT r.point_id, r.event_id, r.rel_year, r.ri_nbr, r.ri_ndvi,
               m.area_weight, m.veg_group, m.fire_group, m.severity_class
        FROM int_point_year_ri AS r JOIN mart_point_recovery AS m USING (point_id)
        WHERE r.period IN ('pretrend', 'baseline', 'post') AND r.rel_year BETWEEN -6 AND 10
    """).df()
    long = pd.concat([points.drop(columns=["ri_nbr", "ri_ndvi"])
                      .assign(idx=idx, ri=points[f"ri_{idx}"]) for idx in INDICES],
                     ignore_index=True).dropna(subset=["ri"])
    weights = pd.read_parquet(RESULTS / "ipcw_weights.parquet")[
        ["point_id", "idx", "rel_year", "weight"]]
    long = long.merge(weights, on=["point_id", "idx", "rel_year"], how="left")
    post = long["rel_year"] > 0
    if long.loc[post, "weight"].isna().any():
        raise ValueError("an observed post-fire summer has no censoring weight")
    return long.assign(ipcw=np.where(post, long["weight"], 1.0)).drop(columns="weight")


def counts(panel):
    """Fires and points behind each group, index and year (original sample)."""
    rows = []
    for name, rule in GROUPS.items():
        part = panel[np.asarray(rule(panel))]
        g = part.groupby(["idx", "rel_year"]).agg(n_fires=("event_id", "nunique"),
                                                   n_points=("point_id", "nunique"))
        rows.append(g.reset_index().assign(group=name))
    return pd.concat(rows, ignore_index=True)


def event_study_table(result, n):
    est, iv = result.estimate, result.intervals
    parts = pd.Series(est.index).str.split("|", expand=True)
    table = pd.DataFrame({"group": parts[0], "weighting": parts[1], "idx": parts[2],
                          "rel_year": parts[3].astype(int), "estimate": est.to_numpy(),
                          "lower": iv["lower"].to_numpy(), "upper": iv["upper"].to_numpy(),
                          "n_missing_draws": iv["n_missing"].to_numpy()})
    return table.merge(n, on=["group", "idx", "rel_year"], how="left")


def pretrend_table(result, n_clusters=CLUSTERS):
    """n_clusters: the inference clusters in the data (main() passes the count
    from mart_fire_summary); the F test's denominator df is n_clusters - 1."""
    rows = []
    for group in GROUPS:
        for idx in INDICES:
            d_hat = pretrend_contrasts(result.estimate, group, "ipcw", idx)
            d_draws = pretrend_contrasts(result.draws, group, "ipcw", idx).dropna()
            f, p = wald_f(d_hat.to_numpy(), np.cov(d_draws.to_numpy(), rowvar=False),
                          n_clusters - 1)
            lo, hi = d_draws.quantile(0.025), d_draws.quantile(0.975)
            for y in PRETREND:
                rows.append({"group": group, "idx": idx, "rel_year": y, "estimate": d_hat[y],
                             "lower": lo[y], "upper": hi[y], "wald_f": f, "p_value": p,
                             "n_draws": len(d_draws)})
    return pd.DataFrame(rows)


def honestdid_cases(result, idx="nbr", weighting="ipcw"):
    cases = []
    for label, group, post_years, targets in RR_CASES:
        b = relative_to_minus1(result.estimate, group, weighting, idx, post_years)
        draws = relative_to_minus1(result.draws, group, weighting, idx, post_years).dropna()
        sigma = np.cov(draws.to_numpy(), rowvar=False)
        sd2 = largest_second_difference(b.loc[PRE_YEARS[:-1]])
        m_grid = sorted(set(M_GRID) | {round(k * sd2, 6) for k in M_MULTIPLES})
        for t in targets:
            cases.append({"group": label, "panel_group": group, "idx": idx,
                          "weighting": weighting, "year": t,
                          "target": post_years.index(t) + 1,
                          "num_pre": len(PRE_YEARS) - 1, "num_post": len(post_years),
                          "betahat": b.tolist(), "sigma": sigma.tolist(),
                          "m_grid": m_grid, "largest_second_difference": sd2})
    return cases


def run_honestdid(cases):
    path_in = RESULTS / "honestdid_cases.json"
    path_in.write_text(json.dumps(cases))
    subprocess.run(["Rscript", str(ROOT / "honestdid.R"), str(path_in),
                    str(RESULTS / "honestdid_bounds.csv"),
                    str(RESULTS / "honestdid_breakdown.csv")], check=True)
    return (pd.read_csv(RESULTS / "honestdid_bounds.csv"),
            pd.read_csv(RESULTS / "honestdid_breakdown.csv"))


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    panel = load_panel(con)
    fire_cluster = con.execute("SELECT event_id, cluster_id FROM mart_fire_summary "
                               "ORDER BY event_id").df().set_index("event_id")["cluster_id"]
    con.close()

    sums = fire_sums(panel, GROUPS)
    result = bs.run_plain(lambda s: group_means(sums, s.copies).to_dict(), fire_cluster)
    print(f"plain bootstrap: {len(result.draws)} draws, "
          f"{result.seconds_per_draw * 1000:.2f} ms per draw")

    RESULTS.mkdir(parents=True, exist_ok=True)
    es = event_study_table(result, counts(panel))
    es.to_csv(RESULTS / "event_study.csv", index=False)
    n_clusters = int(fire_cluster.nunique())
    print(f"joint pre-trend test on F(3, {n_clusters - 1}): {n_clusters} inference clusters in the data")
    pt = pretrend_table(result, n_clusters)
    pt.to_csv(RESULTS / "pretrend_test.csv", index=False)
    cases = honestdid_cases(result)
    bounds, breakdown = run_honestdid(cases)

    import pretrend_plots
    pretrend_plots.plot_all(es, pt, bounds, breakdown, cases, M_GRID, M_MULTIPLES, FIGURES)
    print(f"max missing draws in any event-study cell: {int(es['n_missing_draws'].max())}")


if __name__ == "__main__":
    main()
