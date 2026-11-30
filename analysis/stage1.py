"""Stage 1 and H1/H2 (docs/hypotheses.md; decided before the first analysis
was run).

Sample: kept burned points with an observed NBR year-3 RI (ri_y3_nbr).
Model: weighted least squares of ri_y3 on
  severity indicators for classes 2, 3 and 4 (class 1 the reference),
  slope (per degree), northness (per unit, -1 south to +1 north),
  elevation (per 100 m), distance to the fire's edge (per km),
  baseline NDVI (per 0.1),
  and one dummy per fire (no intercept).
Every covariate, the severity indicators too, is centred at its
censoring-weighted sample mean, so a fire's coefficient (its "fire effect")
is its expected year-3 RI for a point at those means.
Weights: the NBR censoring weight at year 3 (analysis/ipcw.py, stabilized and
trimmed). No area weights.

Inference: the hand-coded wild cluster restricted bootstrap
(analysis/wild_bootstrap.py; Webb weights, null imposed, 33 clusters, seed 42),
9,999 draws for H1 (severity 4) and H2 (distance), 999 for the others. Each
coefficient is reported with its CR1 clustered SE, G/(G-1) x (N-1)/(N-K) with K
counting the fire dummies. For H1 and H2 the 95% interval inverts the test:
every b0 whose test of beta = b0 (same Webb draws) has p > 0.05.

Fire-effect SEs (for stage 2's precision weights; also decided then): a
within-fire block bootstrap, 199 draws, seed 42. In each draw every fire
draws as many of its own 2,500 m blocks (sql/intermediate_models.block_ids,
EPSG:3310) as it has, with replacement, and the whole stage 1 is refit with
weight x times drawn. Censoring weights and centring means stay fixed.

Writes data/results/stage1_coefficients.csv and stage1_fire_effects.csv.
Usage: .venv/bin/python analysis/stage1.py

References (docs/references_checked.md):
  Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for
    inference with clustered errors. The Review of Economics and Statistics, 90(3), 414–427.
    https://doi.org/10.1162/rest.90.3.414
  Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian
    Journal of Economics, 56(3), 839–858. (First circulated as Queen's Economics Department
    Working Paper 1315, 2014.)
  Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations.
    The Annals of Statistics, 17(3), 1217–1241. https://doi.org/10.1214/aos/1176347265
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sql"))
sys.path.insert(0, str(ROOT / "analysis"))
from intermediate_models import block_ids, to_albers  # noqa: E402
import wild_bootstrap as wb  # noqa: E402

import config  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
SEED = config.SEED
LEVEL = config.LEVEL
N_DRAWS_FAMILY = config.N_DRAWS_WILD
N_DRAWS_OTHER = config.N_DRAWS_WILD_OTHER
N_DRAWS_BLOCK = config.N_DRAWS_BLOCK
TERMS = {
    "sev2": "severity 2 (vs 1)",
    "sev3": "severity 3 (vs 1)",
    "sev4": "severity 4 (vs 1)",
    "slope": "slope, per degree",
    "northness": "northness, per unit",
    "elev100": "elevation, per 100 m",
    "dist_km": "distance to edge, per km",
    "ndvi01": "baseline NDVI, per 0.1",
}
FAMILY = {"sev4": "H1", "dist_km": "H2"}


# ------------------------------------------------------------------ the data

def load(con):
    """The stage 1 sample with its year-3 censoring weight and EPSG:3310 x, y."""
    df = con.execute("""
        SELECT r.point_id, r.event_id, r.fire_name, r.cluster_id, r.veg_group, r.fire_group,
               r.severity_class, r.slope_deg, r.northness, r.elevation_m, r.dist_to_edge_m,
               r.baseline_ndvi, r.ri_y3_nbr AS ri_y3, s.longitude, s.latitude
        FROM mart_point_recovery AS r JOIN stg_points AS s USING (point_id)
        WHERE r.ri_y3_nbr IS NOT NULL
        ORDER BY r.point_id
    """).df()
    w = pd.read_parquet(RESULTS / "ipcw_weights.parquet")
    w = w.loc[(w["idx"] == "nbr") & (w["rel_year"] == 3), ["point_id", "weight"]]
    df = df.merge(w, on="point_id", how="left", validate="one_to_one")
    if df["weight"].isna().any():
        raise ValueError("a stage 1 point has no year-3 censoring weight")
    xy = to_albers(df)
    return df.assign(x=xy["x"].to_numpy(), y=xy["y"].to_numpy())


def covariates(df):
    """The stage 1 covariates in their reporting units (TERMS)."""
    return pd.DataFrame({
        "sev2": (df["severity_class"] == 2).astype(float),
        "sev3": (df["severity_class"] == 3).astype(float),
        "sev4": (df["severity_class"] == 4).astype(float),
        "slope": df["slope_deg"].astype(float),
        "northness": df["northness"].astype(float),
        "elev100": df["elevation_m"] / 100.0,
        "dist_km": df["dist_to_edge_m"] / 1000.0,
        "ndvi01": df["baseline_ndvi"] / 0.1,
    }, index=df.index)


# ----------------------------------------------------------------- the model

def add_fire_dummies(Z, fire):
    """Z's columns, then one dummy per fire ("fire|<id>", fires sorted)."""
    fire = np.asarray(fire)
    fires = sorted(set(fire))
    D = pd.DataFrame((fire[:, None] == np.array(fires)[None, :]).astype(float),
                     columns=[f"fire|{f}" for f in fires], index=Z.index)
    return pd.concat([Z, D], axis=1)


def design(Z, w, fire):
    """Covariates centred at their weighted means, plus fire dummies."""
    w = np.asarray(w, dtype=float)
    means = Z.mul(w, axis=0).sum() / w.sum()
    return add_fire_dummies(Z - means, fire), means


def wls(y, X, w):
    s = np.sqrt(np.asarray(w, dtype=float))
    beta, *_ = np.linalg.lstsq(np.asarray(X) * s[:, None], np.asarray(y) * s, rcond=None)
    return beta


def coefficient_table(y, X, cluster, w, draws):
    """One row per covariate in draws (term -> number of Webb draws): beta,
    CR1 SE, t and the wild cluster restricted bootstrap p-value."""
    cols = list(X.columns)
    rows = []
    for term, n_draws in draws.items():
        out = wb.wcr_test(y, X.to_numpy(), cluster, cols.index(term), weights=w,
                          n_draws=n_draws, seed=SEED)
        rows.append({"term": term, "beta": out["beta"], "se_cr1": out["se"], "t": out["t"],
                     "p_wcr": out["p"], "n_draws": n_draws})
    return pd.DataFrame(rows)


def wcr_interval(y, X, cluster, j, weights=None, n_draws=N_DRAWS_FAMILY, seed=SEED,
                 level=LEVEL, tol=1e-6):
    """Interval by inverting the WCR test: every b0 whose test of beta_j = b0
    (y - b0 x_j against the same Webb draws) has p > 1 - level. Each end is
    found by stepping out from beta_j in SE, 2 SE, 4 SE, ... until p drops to
    1 - level, then bisecting to tol x SE; the end returned is the last value
    with p above 1 - level."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    v = wb.webb_weights(len(np.unique(cluster)), n_draws, np.random.default_rng(seed))
    base = wb.wcr_test(y, X, cluster, j, weights=weights, v=v)
    alpha = 1 - level

    def p_at(b0):
        return wb.wcr_test(y - b0 * X[:, j], X, cluster, j, weights=weights, v=v)["p"]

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
    return tuple(ends)


# ------------------------------------------------ fire-effect block bootstrap

def within_fire_block_counts(fire, block, n_draws, seed):
    """For each draw, yield how many times each row is in it: every fire
    draws as many of its own blocks as it has, at random with replacement,
    and keeps every row of a drawn block (twice if drawn twice). Fires are
    visited in sorted order and blocks in sorted order within a fire."""
    frame = pd.DataFrame({"fire": np.asarray(fire), "block": np.asarray(block)})
    code = frame.groupby(["fire", "block"], sort=True).ngroup().to_numpy()
    owner = frame.drop_duplicates().sort_values(["fire", "block"])["fire"].to_numpy()
    members = [np.flatnonzero(owner == f) for f in sorted(set(owner))]
    rng = np.random.default_rng(seed)
    for _ in range(n_draws):
        times = np.zeros(len(owner))
        for m in members:
            np.add.at(times, m[rng.integers(0, len(m), len(m))], 1)
        yield times[code]


def fire_effect_draws(y, X, w, fire, block, n_draws, seed, fire_columns):
    """Refit the WLS in every block-bootstrap draw (weight x times drawn);
    returns draws x fire_columns coefficients."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    out = np.empty((n_draws, len(fire_columns)))
    for d, counts in enumerate(within_fire_block_counts(fire, block, n_draws, seed)):
        wc = w * counts
        XW = X * wc[:, None]
        out[d] = np.linalg.solve(X.T @ XW, XW.T @ y)[fire_columns]
    return out


# ------------------------------------------------------------------ the run

def fit_main(df):
    """The stage 1 design and fit on the loaded sample."""
    Z = covariates(df)
    X, means = design(Z, df["weight"], df["event_id"])
    beta = pd.Series(wls(df["ri_y3"], X.to_numpy(), df["weight"]), index=X.columns)
    return X, means, beta


def statsmodels_check(df, X, beta):
    """Largest gap between our point estimates and statsmodels WLS with fire dummies."""
    import statsmodels.api as sm
    ref = sm.WLS(df["ri_y3"].to_numpy(), X, weights=df["weight"].to_numpy()).fit()
    return float(np.abs(ref.params.to_numpy() - beta.to_numpy()).max())


def read_block_size(con):
    """The build's bootstrap block size from int_block_size: the registered
    correlogram rule on the build's own data, or the fixed value of a
    robustness build (decision D10, docs/deviations.md). The table repeats it
    on every correlogram row, so there must be exactly one distinct value."""
    sizes = [r[0] for r in con.execute(
        "SELECT DISTINCT block_size_m FROM int_block_size ORDER BY 1").fetchall()]
    if len(sizes) != 1:
        raise ValueError(f"int_block_size should hold exactly one block size, found {sizes}")
    return float(sizes[0])


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    df = load(con)
    block_size = read_block_size(con)
    fires = con.execute("SELECT event_id, fire_name, cluster_id, veg_group, fire_group, "
                        "rain_y12_pct FROM mart_fire_summary").df()
    con.close()
    y, w, cluster = df["ri_y3"].to_numpy(), df["weight"].to_numpy(), df["cluster_id"].to_numpy()
    print(f"stage 1 sample: {len(df):,} points, {df['event_id'].nunique()} fires, "
          f"{df['cluster_id'].nunique()} clusters; block size {block_size:,.0f} m from the build")

    X, means, beta = fit_main(df)
    print(f"largest gap to statsmodels WLS with fire dummies: {statsmodels_check(df, X, beta):.2e}")

    draws = {t: (N_DRAWS_FAMILY if t in FAMILY else N_DRAWS_OTHER) for t in TERMS}
    start = time.perf_counter()
    table = coefficient_table(y, X, cluster, w, draws)
    repeat = coefficient_table(y, X, cluster, w, {"sev4": N_DRAWS_FAMILY})
    same = repeat["p_wcr"].iloc[0] == table.set_index("term").loc["sev4", "p_wcr"]
    print(f"H1 bootstrap rerun with seed 42 gives the same p-value: {same}")
    cols = list(X.columns)
    for term in FAMILY:
        lo, hi = wcr_interval(y, X.to_numpy(), cluster, cols.index(term), w)
        table.loc[table["term"] == term, ["ci_lo", "ci_hi"]] = lo, hi
    print(f"wild bootstrap and intervals: {time.perf_counter() - start:.1f} s")
    table.insert(1, "label", table["term"].map(TERMS))
    table.insert(2, "hypothesis", table["term"].map(FAMILY).fillna(""))
    table["weighted_mean"] = table["term"].map(means)

    fire_cols = [i for i, c in enumerate(cols) if c.startswith("fire|")]
    block = block_ids(df["x"], df["y"], block_size)
    start = time.perf_counter()
    boot = fire_effect_draws(y, X.to_numpy(), w, df["event_id"].to_numpy(), block,
                             N_DRAWS_BLOCK, SEED, fire_cols)
    print(f"block bootstrap of fire effects: {N_DRAWS_BLOCK} refits, "
          f"{time.perf_counter() - start:.1f} s")
    effects = pd.DataFrame({"event_id": [cols[i].split("|", 1)[1] for i in fire_cols],
                            "fire_effect": beta.iloc[fire_cols].to_numpy(),
                            "se_block": boot.std(axis=0, ddof=1)})
    counts = (pd.DataFrame({"event_id": df["event_id"], "block": block})
              .groupby("event_id", as_index=False)
              .agg(n_points=("block", "size"), n_blocks=("block", "nunique")))
    effects = fires.merge(effects, on="event_id", validate="one_to_one").merge(
        counts, on="event_id", validate="one_to_one")

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "stage1_coefficients.csv", index=False)
    effects.to_csv(RESULTS / "stage1_fire_effects.csv", index=False)
    show = table[["term", "hypothesis", "beta", "se_cr1", "p_wcr", "n_draws", "ci_lo", "ci_hi"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(effects[["fire_name", "veg_group", "fire_group", "fire_effect", "se_block",
                   "n_blocks"]].describe().round(4).to_string())


if __name__ == "__main__":
    main()
