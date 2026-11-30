"""The rain model (exploratory; section 5.5 of the written plan for the second
round of analysis, kept outside the repository; docs/rain_model_spec.md,
sections 3 to 5). H3 stays as registered.

Sample: kept burned points; one row per point and post-fire year t of 2 or
later in which years t and t - 1 are both natural and valid, so both have a
recovery index.
Outcome: the change in the NBR recovery index from t - 1 to t.
Regressor: the rain measure of the water year ending in summer t (percent of
normal per 10 points; October-to-April percent of normal per 10 points;
precipitation minus reference evapotranspiration per standard deviation).
Fixed effects: one indicator per fire; one per year since fire in each
vegetation group (year 2 the reference); one per severity class in each
vegetation group (class 1 the reference). An indicator that is an exact
combination of earlier ones is dropped.
Control: that water year's temperature anomaly.
Weights: area weight x the NBR censoring weight at t.

Versions (all reported):
  a  main; also with measures 2 and 3
  b  a plus calendar-year indicators
  c  a on the index without the control adjustment (NBR / baseline NBR)
  d  a plus the previous water year's measure
  e  a fitted on forest fires and on shrubland fires separately
  f  a with centre-cell weather
  g  a with a rain by vegetation-group interaction: one fit, the forest
     slope, the shrubland slope and their difference. Added after the
     results of a to f were seen (docs/rain_model_spec.md, section 4)

Inference: the wild cluster restricted bootstrap by inference cluster (Webb
weights, null imposed, 9,999 draws, seed 42) with the 95% interval by test
inversion, and the standard error clustered two ways, by inference cluster
and calendar year: V(cluster) + V(year) - V(cluster and year together), each
with its own small-sample factor G / (G - 1) x (N - 1) / (N - K).

The bootstrap is the registered one (analysis/wild_bootstrap.py and
stage1.wcr_interval), computed here from per-cluster sums: with N around
300,000 the registered functions would redo the whole regression for each of
the roughly 50 trial values the interval needs. tests/test_rain_model.py
checks that the two give the same numbers.

H3's two robustness rows refit stage 2 (analysis/stage2.py: the 36 fire
effects on rain, a forest indicator and a recent indicator, unweighted, CR2)
with the rain column replaced by (1) the registered measure from fire-wide
weather, (2) rain counted from the ignition date, in two readings, and (3) the
registered measure from the cell that holds the centroid, since the stored
centre-cell series is the neighbouring cell for five fires.

Writes data/results_v2/rain/: rain_model_coefficients.csv, rain_model_sample.csv,
h3_robustness.csv, manifest.json.
Usage: RESULTS_DIR=data/results_v2 .venv/bin/python analysis/rain_model.py
       (after analysis/rain_measures.py)

References (docs/references_checked.md):
  Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for
    inference with clustered errors. The Review of Economics and Statistics, 90(3), 414–427.
    https://doi.org/10.1162/rest.90.3.414
  Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian
    Journal of Economics, 56(3), 839–858. (First circulated as Queen's Economics Department
    Working Paper 1315, 2014.)
  Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference with multiway
    clustering. Journal of Business & Economic Statistics, 29(2), 238–249.
    https://doi.org/10.1198/jbes.2010.07136
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import config  # noqa: E402
import manifest  # noqa: E402
import result_paths  # noqa: E402
import wild_bootstrap as wb  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
RESULTS = result_paths.RESULTS
SEED = config.SEED
LEVEL = config.LEVEL
N_DRAWS = config.N_DRAWS_WILD
REFERENCE_YEAR, REFERENCE_SEVERITY = 2, 1
UNITS = {"pct_per10": "per 10 points of normal", "pct_octapr_per10": "per 10 points of normal",
         "pct_prev_per10": "per 10 points of normal, previous water year",
         "p_minus_et0_z": "per standard deviation", "temp_anomaly": "per deg C"}
VERSIONS = [
    ("a", "main: percent of normal", {"measures": ["pct"]}),
    ("a", "main: October to April percent of normal", {"measures": ["pct_octapr"]}),
    ("a", "main: precipitation minus evapotranspiration", {"measures": ["p_minus_et0_z"]}),
    ("b", "calendar-year indicators added", {"measures": ["pct"], "calendar": True}),
    ("c", "index without the control adjustment", {"measures": ["pct"], "outcome": "d_raw"}),
    ("d", "previous water year added", {"measures": ["pct", "pct_prev"]}),
    ("e", "forest fires only", {"measures": ["pct"], "group": "forest"}),
    ("e", "shrubland fires only", {"measures": ["pct"], "group": "shrubland"}),
    ("f", "centre-cell weather", {"measures": ["pct"], "weather": "centre"}),
    ("g", "rain by vegetation group (added after the results were seen)",
     {"measures": ["pct"], "by_group": True}),
]
REFERENCE_GROUP = "forest"


# ------------------------------------------------------------------ the sample

def load_point_summers(con):
    """Every post-fire summer of the kept burned points, with the recovery
    index and NBR / baseline NBR (the index without the control adjustment)."""
    return con.execute("""
        SELECT y.point_id, y.event_id, r.cluster_id, r.veg_group, r.severity_class, r.area_weight,
               y.summer_year, y.rel_year, y.valid, y.is_natural, y.ri_nbr,
               s.nbr / r.baseline_nbr AS raw_ratio
        FROM mart_point_year AS y
        JOIN mart_point_recovery AS r USING (point_id)
        JOIN stg_point_summer AS s USING (point_id, summer_year)
        WHERE y.rel_year >= 1
        ORDER BY y.point_id, y.rel_year
    """).df()


def point_years(s):
    """Rows for year t of 2 or later where t and t - 1 are both natural and
    valid: the year-t row with d_ri and d_raw, the changes since t - 1."""
    s = s.sort_values(["point_id", "rel_year"], ignore_index=True)
    ok = (s["valid"].fillna(False).astype(bool) & s["is_natural"].fillna(False).astype(bool)
          & s["ri_nbr"].notna())
    year_before = s["point_id"].eq(s["point_id"].shift(1)) & (s["rel_year"] == s["rel_year"].shift(1) + 1)
    keep = ok & ok.shift(1, fill_value=False) & year_before & (s["rel_year"] >= 2)
    out = s[keep].copy()
    out["d_ri"] = (s["ri_nbr"] - s["ri_nbr"].shift(1))[keep]
    out["d_raw"] = (s["raw_ratio"] - s["raw_ratio"].shift(1))[keep]
    return out.reset_index(drop=True)


def add_weights(py, ipcw):
    """w = area weight x the NBR censoring weight at year t."""
    w = ipcw.loc[ipcw["idx"] == "nbr", ["point_id", "rel_year", "weight"]]
    out = py.merge(w, on=["point_id", "rel_year"], how="left", validate="one_to_one")
    if out["weight"].isna().any():
        raise ValueError("a point-year has no censoring weight")
    return out.assign(w=out["area_weight"] * out["weight"])


def add_weather(py, wy, source):
    """The measures and the temperature anomaly of the water year ending in
    summer t, and pct_prev, the percent of normal of the water year before."""
    cols = ["pct", "pct_octapr", "p_minus_et0_z", "temp_anomaly"]
    w = wy.loc[wy["source"] == source, ["event_id", "water_year", *cols]]
    now = w.rename(columns={"water_year": "summer_year"})
    before = w[["event_id", "water_year", "pct"]].rename(columns={"pct": "pct_prev"})
    before = before.assign(summer_year=before.pop("water_year") + 1)
    out = (py.drop(columns=[c for c in cols + ["pct_prev"] if c in py.columns])
           .merge(now, on=["event_id", "summer_year"], how="left", validate="many_to_one")
           .merge(before, on=["event_id", "summer_year"], how="left", validate="many_to_one"))
    if out[cols + ["pct_prev"]].isna().any().any():
        raise ValueError("a point-year has no weather")
    return out


# ------------------------------------------------------------------ the design

def drop_dependent(X, tol=1e-8):
    """X without the columns that are exact combinations of the columns
    before them. Each column is stripped of its part along the kept columns;
    if nothing is left (relative to its length) it is dropped."""
    values = X.to_numpy(dtype=float)
    basis = np.empty((values.shape[0], 0))
    keep = []
    for j in range(values.shape[1]):
        v = values[:, j]
        rest = v - basis @ (basis.T @ v)
        rest = rest - basis @ (basis.T @ rest)
        if np.linalg.norm(rest) > tol * max(np.linalg.norm(v), 1e-300):
            keep.append(j)
            basis = np.column_stack([basis, rest / np.linalg.norm(rest)])
    return X.iloc[:, keep]


def measure_column(f, name):
    """Percent measures enter per 10 points; the standardized one as it is."""
    if name.startswith("pct"):
        return f"{name}_per10", f[name].astype(float) / 10.0
    return name, f[name].astype(float)


def unit_of(term):
    """The unit of a term; "pct_per10|forest" is that measure's slope in
    forest fires, "pct_per10|shrubland_minus_forest" the gap between slopes."""
    name, _, part = term.partition("|")
    return UNITS[name] + (f", {part.replace('_', ' ')}" + ("" if "_minus_" in part else " fires") if part else "")


def design(f, measures, calendar=False, by_group=None):
    """Fire indicators; years since fire by vegetation group (year 2 left
    out); severity by group (class 1 left out); calendar-year indicators if
    asked (the first year left out); dependent indicators dropped; then the
    measures and the temperature anomaly.

    by_group writes each measure's interaction with the vegetation group, in
    one of two forms of the same model:
      "difference": the measure, then the measure times an indicator for each
        group other than forest. The first coefficient is the forest slope,
        the second the other group's slope minus the forest slope.
      "slopes": the measure times an indicator for each group, so each
        coefficient is that group's own slope."""
    cols = {f"fire|{e}": f["event_id"] == e for e in sorted(f["event_id"].unique())}
    groups = sorted(f["veg_group"].unique())
    for g in groups:
        in_g = f["veg_group"] == g
        for t in sorted(f.loc[in_g, "rel_year"].unique()):
            if t != REFERENCE_YEAR:
                cols[f"ysf|{g}|{t}"] = in_g & (f["rel_year"] == t)
    for g in groups:
        in_g = f["veg_group"] == g
        for s in sorted(f.loc[in_g, "severity_class"].unique()):
            if s != REFERENCE_SEVERITY:
                cols[f"sev|{g}|{s}"] = in_g & (f["severity_class"] == s)
    if calendar:
        for year in sorted(f["summer_year"].unique())[1:]:
            cols[f"cal|{year}"] = f["summer_year"] == year
    X = drop_dependent(pd.DataFrame(cols, index=f.index).astype(float))
    if by_group not in (None, "difference", "slopes"):
        raise ValueError(f"unknown by_group: {by_group}")
    for m in measures:
        name, values = measure_column(f, m)
        if by_group != "slopes":
            X[name] = values
        for g in groups:
            if by_group == "slopes":
                X[f"{name}|{g}"] = values * (f["veg_group"] == g)
            elif by_group == "difference" and g != REFERENCE_GROUP:
                X[f"{name}|{g}_minus_{REFERENCE_GROUP}"] = values * (f["veg_group"] == g)
    X["temp_anomaly"] = f["temp_anomaly"].astype(float)
    return X


# --------------------------------------------------------- fit and variances

def wls(y, X, w):
    s = np.sqrt(np.asarray(w, dtype=float))
    beta, *_ = np.linalg.lstsq(np.asarray(X, dtype=float) * s[:, None], np.asarray(y, dtype=float) * s,
                               rcond=None)
    return beta


def group_sums(values, groups):
    """Sum of the rows of values within each group: groups x columns."""
    ids, pos = np.unique(groups, return_inverse=True)
    pick = sparse.csr_matrix((np.ones(len(pos)), (pos, np.arange(len(pos)))), shape=(len(ids), len(pos)))
    return pick @ values


def _sandwich(y, X, w):
    """Weighted fit: (X'WX)^-1 and each row's score x_i w_i e_i."""
    s = np.sqrt(np.asarray(w, dtype=float))
    Xs, ys = np.asarray(X, dtype=float) * s[:, None], np.asarray(y, dtype=float) * s
    A = np.linalg.inv(Xs.T @ Xs)
    resid = ys - Xs @ (A @ (Xs.T @ ys))
    return A, Xs * resid[:, None]


def _clustered(A, scores, groups, small_sample):
    S = group_sums(scores, groups)
    V = A @ (S.T @ S) @ A
    if small_sample:
        G, (N, K) = S.shape[0], scores.shape
        V = V * G / (G - 1) * (N - 1) / (N - K)
    return V


def cluster_variance(y, X, w, groups, small_sample=True):
    """Cluster-robust (CR1) variance matrix of the weighted fit."""
    A, scores = _sandwich(y, X, w)
    return _clustered(A, scores, np.asarray(groups), small_sample)


def twoway_variance(y, X, w, groups, years, small_sample=True):
    """Variance clustered by groups and by years: the two one-way matrices
    added, less the one clustered on each (group, year) pair."""
    A, scores = _sandwich(y, X, w)
    g = np.unique(np.asarray(groups), return_inverse=True)[1]
    t = np.unique(np.asarray(years), return_inverse=True)[1]
    both = g * (t.max() + 1) + t
    return (_clustered(A, scores, g, small_sample) + _clustered(A, scores, t, small_sample)
            - _clustered(A, scores, both, small_sample))


# ------------------------------------- the registered bootstrap, from cluster sums

def cluster_moments(y, X, cluster, weights):
    """Per cluster g: X_g'W X_g and X_g'W y_g, which is all the bootstrap
    needs. Returns them with the number of rows."""
    w = np.asarray(weights, dtype=float)
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    ids, pos = np.unique(cluster, return_inverse=True)
    order = np.argsort(pos, kind="stable")
    bounds = np.searchsorted(pos[order], np.arange(len(ids) + 1))
    xtx = np.empty((len(ids), X.shape[1], X.shape[1]))
    xty = np.empty((len(ids), X.shape[1]))
    for g in range(len(ids)):
        rows = order[bounds[g]:bounds[g + 1]]
        Xw = X[rows] * w[rows, None]
        xtx[g] = X[rows].T @ Xw
        xty[g] = Xw.T @ y[rows]
    return {"xtx": xtx, "xty": xty, "n": len(y)}


def wcr_from_moments(m, j, v, b0=0.0):
    """wild_bootstrap.wcr_test of beta_j = b0, from the cluster sums: the
    same t-statistic, bootstrap t's and p-value."""
    xtx, xty = m["xtx"], m["xty"] - b0 * m["xtx"][:, :, j]
    G, k = xty.shape
    c = G / (G - 1) * (m["n"] - 1) / (m["n"] - k)
    A = np.linalg.inv(xtx.sum(axis=0))
    a_j = A[j]
    beta = A @ xty.sum(axis=0)
    scores = xty - xtx @ beta
    se = np.sqrt(c * ((scores @ a_j) ** 2).sum())
    t = beta[j] / se

    rest = np.delete(np.arange(k), j)
    beta_r = np.linalg.solve(xtx.sum(axis=0)[np.ix_(rest, rest)], xty.sum(axis=0)[rest])
    s_r = xty - xtx[:, :, rest] @ beta_r
    S = s_r.T @ v
    q = v * (s_r @ a_j)[:, None] - ((xtx @ a_j) @ A) @ S
    t_boot = (a_j @ S) / np.sqrt(c * (q ** 2).sum(axis=0))
    return {"t": t, "p": float(np.mean(np.abs(t_boot) > abs(t))), "beta": beta[j] + b0, "se": se}


def wcr_test_and_interval(y, X, cluster, j, weights, n_draws=N_DRAWS, seed=SEED, level=LEVEL, tol=1e-6):
    """The bootstrap p-value of beta_j = 0 and the interval of every b0 not
    rejected at 1 - level, found as stage1.wcr_interval finds it: step out
    from the estimate by SE, 2 SE, 4 SE, ... until rejected, then bisect."""
    m = cluster_moments(y, X, cluster, weights)
    v = wb.webb_weights(m["xty"].shape[0], n_draws, np.random.default_rng(seed))
    base = wcr_from_moments(m, j, v)
    alpha = 1 - level

    def p_at(b0):
        return wcr_from_moments(m, j, v, b0)["p"]

    ends = []
    for sign in (-1, 1):
        inside, step = base["beta"], base["se"]
        outside = inside + sign * step
        while p_at(outside) > alpha:
            inside, step = outside, 2 * step
            outside = base["beta"] + sign * step
        while abs(outside - inside) > tol * base["se"]:
            mid = (inside + outside) / 2
            if p_at(mid) > alpha:
                inside = mid
            else:
                outside = mid
        ends.append(inside)
    return {**base, "ci_lo": ends[0], "ci_hi": ends[1]}


# ------------------------------------------------------------------ the fits

def fit_version(f, version, label, measures, calendar=False, outcome="d_ri", group=None, weather="firewide",
                by_group=False):
    """One version's rows: every measure and the temperature anomaly with
    its estimate, both standard errors, the bootstrap p and interval.

    by_group (version g) fits the rain by vegetation-group model in its two
    forms: each group's slope and the temperature anomaly come from the
    "slopes" form, the difference between slopes from the "difference" form.
    The two forms are one model, which is checked."""
    if group is not None:
        f = f[f["veg_group"] == group].reset_index(drop=True)
    if not by_group:
        X = design(f, measures, calendar=calendar)
        terms = [measure_column(f, m)[0] for m in measures] + ["temp_anomaly"]
        return _rows(f, X, terms, version, label, outcome, group, weather)
    slopes = design(f, measures, calendar=calendar, by_group="slopes")
    gaps = design(f, measures, calendar=calendar, by_group="difference")
    slope_terms = [c for c in slopes.columns if "|" in c and c.split("|")[0] not in ("fire", "ysf", "sev", "cal")]
    gap_terms = [c for c in gaps.columns if "_minus_" in c]
    rows = _rows(f, slopes, slope_terms + ["temp_anomaly"], version, label, outcome, group, weather)
    rows[len(slope_terms):len(slope_terms)] = _rows(f, gaps, gap_terms, version, label, outcome, group, weather)
    est = {r["term"]: r["estimate"] for r in rows}
    for term in gap_terms:
        name, part = term.split("|")
        other = part.split("_minus_")[0]
        if not np.isclose(est[f"{name}|{other}"] - est[f"{name}|{REFERENCE_GROUP}"], est[term], rtol=0, atol=1e-9):
            raise ValueError("the two forms of the rain by group model disagree")
    return rows


def _rows(f, X, terms, version, label, outcome, group, weather):
    """Fit y on X and report the listed terms."""
    cols = list(X.columns)
    Xn, y, w = X.to_numpy(), f[outcome].to_numpy(dtype=float), f["w"].to_numpy(dtype=float)
    if np.linalg.matrix_rank(Xn) < Xn.shape[1]:
        raise ValueError(f"version {version} ({label}): a measure is an exact combination of the indicators")
    cluster, year = f["cluster_id"].to_numpy(), f["summer_year"].to_numpy()
    beta = wls(y, Xn, w)
    one_way = cluster_variance(y, Xn, w, cluster)
    two_way = twoway_variance(y, Xn, w, cluster, year)
    indicators = sum(c.split("|")[0] in ("fire", "ysf", "sev", "cal") for c in cols)
    rows = []
    for term in terms:
        j = cols.index(term)
        boot = wcr_test_and_interval(y, Xn, cluster, j, w)
        if not np.isclose(boot["beta"], beta[j]) or not np.isclose(boot["se"], np.sqrt(one_way[j, j])):
            raise ValueError("the bootstrap's estimate or standard error disagrees with the fit")
        rows.append({"version": version, "label": label, "weather": weather, "outcome": outcome,
                     "sample": group or "all", "term": term, "unit": unit_of(term), "estimate": beta[j],
                     "se_cluster": np.sqrt(one_way[j, j]),
                     "se_twoway": np.sqrt(two_way[j, j]) if two_way[j, j] > 0 else np.nan,
                     "p_wcr": boot["p"], "ci_lo": boot["ci_lo"], "ci_hi": boot["ci_hi"], "n_draws": N_DRAWS,
                     "point_years": len(f), "points": f["point_id"].nunique(),
                     "fires": f["event_id"].nunique(), "clusters": f["cluster_id"].nunique(),
                     "calendar_years": f["summer_year"].nunique(), "columns": len(cols),
                     "indicators_kept": indicators})
    return rows


def sample_table(s, py):
    """How the sample was formed, by vegetation group."""
    ok = s["valid"].fillna(False).astype(bool) & s["is_natural"].fillna(False).astype(bool)
    rows = []
    for name, part, kept in [("all", s, py)] + [(g, s[s["veg_group"] == g], py[py["veg_group"] == g])
                                               for g in sorted(s["veg_group"].unique())]:
        valid = ok[part.index]
        rows.append({"sample": name, "points": part["point_id"].nunique(), "post_fire_summers": len(part),
                     "natural_and_valid": int(valid.sum()),
                     "natural_and_valid_year_2_on": int((valid & (part["rel_year"] >= 2)).sum()),
                     "point_years_in_model": len(kept), "points_in_model": kept["point_id"].nunique(),
                     "fires": kept["event_id"].nunique(), "clusters": kept["cluster_id"].nunique(),
                     "first_year": int(kept["rel_year"].min()), "last_year": int(kept["rel_year"].max()),
                     "mean_change_in_index": float(np.average(kept["d_ri"], weights=kept["w"])),
                     "sd_change_in_index": float(kept["d_ri"].std())})
    return pd.DataFrame(rows)


# -------------------------------------------------- H3's two robustness rows

H3_ROWS = [("registered", "rain_y12_pct", "centre cell; water years ending with summers 1 and 2 (H3 as registered)"),
           ("fire_wide", "rain_y12_firewide", "fire-wide weather; the same two water years"),
           ("from_ignition", "rain_ignition_pct",
            "centre cell; ignition date through September 30 of summer 2's year"),
           ("from_ignition_24_months", "rain_24m_pct",
            "centre cell; the 24 months from the ignition date (second reading)"),
           ("centroid_cell", "rain_y12_centroid_cell",
            "the cell that holds the centroid; the same two water years (added before any result)")]


def h3_rows(fires, measures):
    """Stage 2's main model refitted with each rain measure in turn."""
    import stage2
    fires = fires.sort_values("event_id", ignore_index=True)
    m = measures.set_index("event_id").loc[fires["event_id"]].reset_index()
    y, cluster = fires["fire_effect"].to_numpy(), fires["cluster_id"].to_numpy()
    rows = []
    for name, column, label in H3_ROWS:
        table = stage2.fit(name, y, stage2.design(fires.assign(rain_y12_pct=m[column].to_numpy())), cluster)
        row = table[table["term"] == "rain_per10"].iloc[0]
        rows.append({"row": name, "rain_measure": label, "beta_per10": row["beta"], "se_cr2": row["se_cr2"],
                     "df_bm": row["df_bm"], "p": row["p"], "ci_lo": row["ci_lo"], "ci_hi": row["ci_hi"],
                     "rain_mean": m[column].mean(), "rain_sd": m[column].std(),
                     "correlation_with_registered": float(np.corrcoef(m[column], m["rain_y12_pct"])[0, 1]),
                     "fires": len(fires), "clusters": fires["cluster_id"].nunique()})
    return pd.DataFrame(rows)


def main():
    if RESULTS == result_paths.ARCHIVE:
        raise SystemExit("the rain model belongs to the v2 results: set RESULTS_DIR=data/results_v2")
    out = RESULTS / "rain"
    wy = pd.read_csv(out / "weather_water_year.csv")
    h3_measures = pd.read_csv(out / "h3_rain_measures.csv")
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    s = load_point_summers(con)
    con.close()
    py = add_weights(point_years(s), pd.read_parquet(RESULTS / "ipcw_weights.parquet"))
    frames = {source: add_weather(py, wy, source) for source in ("firewide", "centre")}
    sample = sample_table(s, py)
    print(sample.to_string(index=False))

    rows = []
    for version, label, options in VERSIONS:
        start = time.perf_counter()
        f = frames[options.get("weather", "firewide")]
        rows += fit_version(f, version, label, **options)
        print(f"version {version} ({label}): {time.perf_counter() - start:.0f} s", flush=True)
    table = pd.DataFrame(rows)

    fires = pd.read_csv(RESULTS / "stage1_fire_effects.csv")
    h3 = h3_rows(fires, h3_measures)
    saved = pd.read_csv(RESULTS / "stage2_coefficients.csv")
    saved = saved[(saved["model"] == "main") & (saved["term"] == "rain_per10")].iloc[0]
    gap = max(abs(h3.loc[0, "beta_per10"] - saved["beta"]), abs(h3.loc[0, "p"] - saved["p"]))
    print(f"H3 as registered, refitted here against stage2_coefficients.csv: largest gap {gap:.2e}")

    table.to_csv(out / "rain_model_coefficients.csv", index=False)
    sample.to_csv(out / "rain_model_sample.csv", index=False)
    h3.to_csv(out / "h3_robustness.csv", index=False)
    weather = ROOT / "data" / "raw" / "weather_firewide" / "manifest.json"
    manifest.write(out, manifest.build(
        {"main": WAREHOUSE}, {"nbr_correction": "indexmap", "ndvi": "corrected", "seed": SEED, "draws": N_DRAWS,
                              "weather_firewide_manifest_sha256": manifest.sha256_of(weather)},
        note="Rain model (section 5.5 of the written plan for the second round of analysis; docs/rain_model_spec.md). Exploratory. "
             "Fire-wide weather from data/raw/weather_firewide (see its manifest.json)."))
    show = ["version", "label", "term", "estimate", "se_cluster", "se_twoway", "p_wcr", "ci_lo", "ci_hi",
            "point_years", "clusters"]
    print(table[show].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(h3[["row", "beta_per10", "se_cr2", "df_bm", "p", "ci_lo", "ci_hi", "correlation_with_registered"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
