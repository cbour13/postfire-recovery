"""Build the intermediate tables in data/warehouse.duckdb.

Reads the staging tables that run_sql.py builds, using kept points only, and
writes:
  int_control_weights  one entropy-balancing weight per kept control
  int_balance          per fire and covariate: balance before and after weighting
  int_control_trend    per fire, index and summer: the weighted control trend
  int_point_year_ri    per kept point and summer: the NBR and NDVI recovery index
  int_block_size       the controls' correlogram and the block size it sets
  int_thresholds       per fire and index: own, bootstrap SE and pooled thresholds
                       (each fire shrunk toward its vegetation group's pool)
plus report files data/interim/day3b_*.csv.

These steps need optimisation, regression and resampling, so they are Python
rather than SQL. The functions above main() hold the rules and are tested in
tests/test_control_weights.py, test_control_trend.py,
test_threshold_pooling_and_blocks.py and test_balance_and_correlogram_rules.py;
main() only loads, loops over fires and saves.

A fire whose exactly balanced weights leave fewer than 100 effective controls
has its target moved toward its controls' mean just far enough to reach 100
(decided before any analysis result); int_balance records the imbalance that remains. If any fire
still fails (weights miss the target they were given, or fewer than 100
effective controls), the script saves the weights and balance tables, removes
the tables built from them, prints every fire's result and stops with an error.

Usage: .venv/bin/python sql/intermediate_models.py [warehouse [interim_folder]]
(run_sql.py runs it after staging, on its build file and a temporary folder
for the day3b_*.csv files; the defaults are data/warehouse.duckdb and
data/interim).

References (docs/references_checked.md):
  Hainmueller, J. (2012). Entropy balancing for causal effects: A multivariate reweighting
    method to produce balanced samples in observational studies. Political Analysis, 20(1),
    25–46. https://doi.org/10.1093/pan/mpr025
  Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations.
    The Annals of Statistics, 17(3), 1217–1241. https://doi.org/10.1214/aos/1176347265
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
INTERIM = ROOT / "data" / "interim"

INDICES = ("nbr", "ndvi")
COVARIATES = ["elevation_m", "slope_deg", "northness", "baseline_nbr", "forest"]
FOREST_NLCD = (41, 42, 43)
BALANCE_TOL_SD = 0.01       # converged: every weighted mean within 0.01 SD of its target
MIN_EFFECTIVE_N = 100
TREND_PERIODS = ("pretrend", "baseline", "post")
BASELINE_YEARS = (-3, -2, -1)
QUANTILE = 0.10
N_DRAWS = 1000
SEED = 42
CA_ALBERS = "EPSG:3310"     # California Albers, in metres
BIN_WIDTH_M = 250.0
MAX_DIST_M = 5000.0
CORR_CUTOFF = 0.1
YEAR_BINS = [("1-5", 1, 5), ("6-10", 6, 10), ("11-15", 11, 15), ("16+", 16, None)]
DOWNSTREAM = ["int_control_trend", "int_point_year_ri", "int_block_size", "int_thresholds"]
RI_COLUMNS = ["point_id", "event_id", "is_control", "summer_year", "rel_year", "period",
              "ri_nbr", "ri_ndvi"]


# ---------------------------------------------------------------- the rules

def weighted_quantile(values, weights, q):
    """The smallest value whose cumulative normalized weight is at least q."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values, kind="stable")
    return _quantile_sorted(values[order], weights[order], q)


def _quantile_sorted(values, weights, q):
    """weighted_quantile for values already sorted from low to high."""
    cum = np.cumsum(weights) / weights.sum()
    # The 1e-12 absorbs rounding in the running sum, so a cumulative weight
    # that is exactly q on paper counts as reaching q.
    return values[np.searchsorted(cum, q - 1e-12, side="left")]


def effective_n(weights):
    """(sum w)^2 / sum w^2: how many equally weighted controls the weights are worth."""
    w = np.asarray(weights, dtype=float)
    return w.sum() ** 2 / (w ** 2).sum()


def entropy_balance(x, target, tol=1e-10, max_iter=100):
    """Entropy-balancing weights for the rows of x (one row per control).

    Finds the weights closest to equal (maximum entropy) whose weighted mean of
    every column equals target. The weights take the form
    w_i = n * exp(z_i . lam) / sum_j exp(z_j . lam), so they are always
    positive and sum to n. lam minimises log(sum_i exp(z_i . lam)), a convex
    function whose gradient is the weighted mean of z, so at its minimum the
    weighted means hit the target. Newton's method with a backtracking line
    search finds it. Columns are centred on the target and scaled by their SD
    first; that changes nothing about the answer, only the numerics.
    """
    x = np.asarray(x, dtype=float)
    target = np.asarray(target, dtype=float)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - target) / scale

    def log_sum_exp(lam):
        a = z @ lam
        return a.max() + np.log(np.exp(a - a.max()).sum())

    def probs(lam):
        a = z @ lam
        p = np.exp(a - a.max())
        return p / p.sum()

    lam = np.zeros(z.shape[1])
    for _ in range(max_iter):
        p = probs(lam)
        grad = p @ z
        if np.abs(grad).max() < tol:
            break
        hess = z.T @ (z * p[:, None]) - np.outer(grad, grad)
        step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        f0, t = log_sum_exp(lam), 1.0
        while log_sum_exp(lam - t * step) > f0 - 1e-4 * t * (grad @ step) and t > 1e-10:
            t /= 2
        lam = lam - t * step
    return len(x) * probs(lam)


def balance_with_min_effective_n(x, target, min_effective_n, n_steps=60):
    """Entropy balancing that keeps at least min_effective_n effective controls.

    If exact balance already does, returns those weights and share 1.
    Otherwise moves the target along the straight line from the controls'
    unweighted mean (share 0, which gives equal weights) to the real target
    (share 1), and finds by bisection the largest share whose weights still
    have min_effective_n effective controls. Returns (weights, share).
    """
    x = np.asarray(x, dtype=float)
    target = np.asarray(target, dtype=float)
    w = entropy_balance(x, target)
    if effective_n(w) >= min_effective_n:
        return w, 1.0
    start = x.mean(axis=0)
    lo, hi = 0.0, 1.0
    for _ in range(n_steps):
        mid = (lo + hi) / 2
        if effective_n(entropy_balance(x, start + mid * (target - start))) >= min_effective_n:
            lo = mid
        else:
            hi = mid
    return entropy_balance(x, start + lo * (target - start)), lo


def control_trend(df):
    """One fire's control trend for one index.

    df: one row per control point and summer, with point_id, summer_year,
    rel_year, value (the index, above 0) and weight (the control's weight).
    Fits weighted least squares of log(value) on a fixed effect for each
    control point and each summer. Returns one row per summer with
    year_effect (the first summer is the reference, 0), trend =
    exp(year_effect - mean year_effect over rel_year -3, -2, -1), and the
    number of controls observed that summer.
    """
    if (df["value"] <= 0).any():
        raise ValueError("control_trend needs values above 0; drop and count the rest first")
    y = np.log(df["value"].to_numpy(dtype=float))
    w = df["weight"].to_numpy(dtype=float)
    point = pd.factorize(df["point_id"])[0]
    years, year_col = np.unique(df["summer_year"].to_numpy(), return_inverse=True)
    dummies = np.zeros((len(df), len(years)))
    dummies[np.arange(len(df)), year_col] = 1.0

    # Frisch-Waugh-Lovell: subtracting each control's own weighted mean removes
    # its fixed effect. Regressing what is left of log(value) on what is left
    # of the summer dummies gives exactly the summer effects of the full
    # regression with one dummy per control, without building those dummies.
    w_sum = np.bincount(point, weights=w)
    y_left = y - (np.bincount(point, weights=w * y) / w_sum)[point]
    point_means = np.zeros((len(w_sum), len(years)))
    np.add.at(point_means, (point, year_col), w)
    dummies_left = dummies - (point_means / w_sum[:, None])[point]

    # Summer effects are fixed only up to a constant (the point effects absorb
    # it), so the first summer is the reference and its column is left out.
    root_w = np.sqrt(w)
    beta, _, rank, _ = np.linalg.lstsq(dummies_left[:, 1:] * root_w[:, None], y_left * root_w,
                                       rcond=None)
    if rank < len(years) - 1:
        raise ValueError("some summer effects are not identified by the controls")
    effect = np.concatenate([[0.0], beta])

    by_year = df.groupby("summer_year")
    if (by_year["rel_year"].nunique() != 1).any():
        raise ValueError("each summer must have one rel_year within a fire")
    out = pd.DataFrame({
        "summer_year": years,
        "rel_year": by_year["rel_year"].first().loc[years].to_numpy(),
        "year_effect": effect,
        "n_controls_in_year": by_year["point_id"].nunique().loc[years].to_numpy(),
    })
    is_base = out["rel_year"].isin(BASELINE_YEARS)
    if is_base.sum() != len(BASELINE_YEARS):
        raise ValueError("all 3 baseline summers need controls")
    out["trend"] = np.exp(out["year_effect"] - out.loc[is_base, "year_effect"].mean())
    return out[["summer_year", "rel_year", "year_effect", "trend", "n_controls_in_year"]]


def recovery_index(value, baseline, trend):
    """RI = (index(t) / baseline) / trend(t)."""
    return (value / baseline) / trend


def point_year_ri(summers, trends):
    """Recovery index for each point-summer against its own fire's trend.

    summers: point_id, event_id, is_control, summer_year, rel_year, period,
    nbr, ndvi, baseline_nbr, baseline_ndvi. trends: event_id, idx,
    summer_year, trend. A summer with no trend gets a missing RI.
    """
    out = summers.copy()
    for idx in INDICES:
        t = (trends.loc[trends["idx"] == idx, ["event_id", "summer_year", "trend"]]
             .rename(columns={"trend": f"trend_{idx}"}))
        out = out.merge(t, on=["event_id", "summer_year"], how="left", validate="many_to_one")
        out[f"ri_{idx}"] = recovery_index(out[idx], out[f"baseline_{idx}"], out[f"trend_{idx}"])
    return out[RI_COLUMNS]


def block_ids(x, y, size):
    """Label each point by the size x size square it falls in, on a grid whose
    lines sit at multiples of size (metres, EPSG:3310)."""
    cells = np.column_stack([np.floor(np.asarray(x, dtype=float) / size),
                             np.floor(np.asarray(y, dtype=float) / size)]).astype(np.int64)
    return np.unique(cells, axis=0, return_inverse=True)[1].ravel()


def subtract_group_mean(values, groups):
    """Each value minus the plain mean of its group."""
    s = pd.Series(np.asarray(values, dtype=float))
    return (s - s.groupby(np.asarray(groups)).transform("mean")).to_numpy()


def block_bootstrap_counts(blocks, n_draws, seed):
    """For each of n_draws block-bootstrap samples, yield how many times each
    row is in it.

    Each draw picks as many blocks as there are, at random with replacement,
    and keeps every row of each picked block (twice if picked twice), so a
    block is never split: every row gets its block's pick count. Blocks are
    numbered in order of first appearance in `blocks`.
    """
    block = pd.factorize(np.asarray(blocks))[0]
    n_blocks = block.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_draws):
        times_picked = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
        yield times_picked[block]


def block_bootstrap_quantile(values, weights, blocks, q, n_draws, seed):
    """Weighted q-quantile in each of n_draws block-bootstrap samples
    (block_bootstrap_counts). The weights stay fixed; a block picked k times
    counts k times.
    """
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    values = values[order]
    weights = np.asarray(weights, dtype=float)[order]
    draws = np.empty(n_draws)
    for i, counts in enumerate(block_bootstrap_counts(np.asarray(blocks)[order], n_draws, seed)):
        draws[i] = _quantile_sorted(values, weights * counts, q)
    return draws


def correlogram(x, y, values, groups, bin_width=BIN_WIDTH_M, max_dist=MAX_DIST_M):
    """Correlation of values between pairs of points in the same group, by distance bin.

    Bins are [0, bin_width), [bin_width, 2 bin_width), ... up to max_dist.
    Within a bin, the correlation is Pearson's r across all its pairs, with
    each pair counted in both orders (a, b) and (b, a), so it does not depend
    on which point of a pair comes first.
    """
    x, y, values, groups = (np.asarray(a) for a in (x, y, values, groups))
    n_bins = int(round(max_dist / bin_width))
    n, s1, s2, sab = (np.zeros(n_bins) for _ in range(4))
    for g in pd.unique(groups):
        here = groups == g
        gx, gy, gv = x[here], y[here], values[here]
        i, j = np.triu_indices(len(gv), k=1)
        d = np.hypot(gx[i] - gx[j], gy[i] - gy[j])
        near = d < max_dist
        b = (d[near] // bin_width).astype(int)
        a, c = gv[i[near]], gv[j[near]]
        n += np.bincount(b, minlength=n_bins)
        s1 += np.bincount(b, a + c, n_bins)
        s2 += np.bincount(b, a * a + c * c, n_bins)
        sab += np.bincount(b, a * c, n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        # Both orders: 2n values on each side, sharing one mean and variance.
        mean = s1 / (2 * n)
        var = s2 / (2 * n) - mean ** 2
        cov = sab / n - mean ** 2
        corr = cov / var
    lo = bin_width * np.arange(n_bins)
    return pd.DataFrame({"bin_lo_m": lo, "bin_hi_m": lo + bin_width,
                         "n_pairs": n.astype(int), "corr": corr})


def block_size_from_correlogram(cg, cutoff=CORR_CUTOFF, min_size=BIN_WIDTH_M,
                                max_size=MAX_DIST_M):
    """Upper edge of the first bin whose correlation is below cutoff, kept
    between min_size and max_size; max_size if it never drops below."""
    below = cg.loc[cg["corr"] < cutoff, "bin_hi_m"]
    size = below.iloc[0] if len(below) else max_size
    return float(min(max(size, min_size), max_size))


def partial_pool(tau_f, se_f, group, tau_pool):
    """Empirical Bayes shrinkage of each fire's threshold toward its own
    vegetation group's pool (decided after the methods check of the built data: forest and
    shrub thresholds differ systematically, so fires are interchangeable only
    within a group).

    tau_f, se_f, group: one entry per fire (a fire counted k times appears k
    times); tau_pool: {group: that group's pooled threshold}.
    sigma2_between = sum of (tau_f - its group's mean tau_f)^2 / (n - number
    of groups) - mean of SE_f^2, floored at 0: one value shared by the groups
    (with one group, the variance of tau_f with n - 1);
    w_f = sigma2_between / (sigma2_between + SE_f^2);
    tau_hat_f = w_f tau_f + (1 - w_f) tau_pool[group].
    Returns (sigma2_between, w_f, tau_hat_f).
    """
    tau_f = np.asarray(tau_f, dtype=float)
    se2 = np.asarray(se_f, dtype=float) ** 2
    labels, code = np.unique(np.asarray(group), return_inverse=True)
    dof = len(tau_f) - len(labels)
    if dof < 1:
        raise ValueError(f"{len(tau_f)} fire(s) in {len(labels)} group(s): sigma2_between "
                         "needs more fires than groups")
    group_mean = (np.bincount(code, weights=tau_f) / np.bincount(code))[code]
    sigma2 = max(((tau_f - group_mean) ** 2).sum() / dof - se2.mean(), 0.0)
    # With sigma2_between = 0 every fire takes its pool (avoids 0 / 0 when an SE is 0).
    w = sigma2 / (sigma2 + se2) if sigma2 > 0 else np.zeros_like(se2)
    pool = np.array([tau_pool[g] for g in labels[code]], dtype=float)
    return sigma2, w, w * tau_f + (1 - w) * pool


def frozen_pool(tau_f, se_f, group, tau_pool, sigma2):
    """Each fire's threshold shrunk toward a pool fitted on other fires (the
    frozen pipeline for the external test, docs/freeze.md): partial_pool's
    w_f = sigma2 / (sigma2 + SE_f^2) and tau_hat_f = w_f tau_f + (1 - w_f)
    tau_pool[group], with tau_pool and sigma2_between given instead of
    estimated from the fires at hand. The same arithmetic as partial_pool and
    labels.shrink_to_pool, so fires of the 36 get their stored thresholds."""
    tau_f = np.asarray(tau_f, dtype=float)
    se2 = np.asarray(se_f, dtype=float) ** 2
    w = sigma2 / (sigma2 + se2) if sigma2 > 0 else np.zeros_like(se2)
    pool = np.array([tau_pool[g] for g in np.asarray(group)], dtype=float)
    return w * tau_f + (1 - w) * pool


def frozen_weight(se_f, sigma2):
    """frozen_pool's w_f."""
    se2 = np.asarray(se_f, dtype=float) ** 2
    return sigma2 / (sigma2 + se2) if sigma2 > 0 else np.zeros_like(se2)


def frozen_lookup(table, idx, bin_label):
    """({vegetation group: tau_pool}, sigma2_between) for one index and bin
    ("all" for the one threshold per fire) from a frozen pooling table: idx,
    bin, veg_group, tau_pool, sigma2_between. sigma2_between is one value per
    index and bin."""
    rows = table[(table["idx"] == idx) & (table["bin"] == bin_label)]
    if rows.empty:
        raise ValueError(f"the frozen pooling table has no rows for {idx}, {bin_label}")
    sigma2 = rows["sigma2_between"].unique()
    if len(sigma2) != 1:
        raise ValueError(f"the frozen pooling table has {len(sigma2)} sigma2_between values for {idx}, {bin_label}")
    return dict(zip(rows["veg_group"], rows["tau_pool"].astype(float))), float(sigma2[0])


def read_frozen_pooling(path):
    """The frozen pooling table (calibration/frozen/pooling.csv), or None."""
    if path is None:
        return None
    return pd.read_csv(path, dtype={"idx": str, "bin": str, "veg_group": str}, float_precision="round_trip")


# ------------------------------------------------------------- the pipeline

def load_kept_points(con):
    return con.execute(f"""
        SELECT p.point_id, p.event_id, p.fire_name, p.is_control, p.area_weight,
               p.elevation_m, p.slope_deg, p.northness, s.baseline_nbr,
               CASE WHEN p.nlcd_class IN {FOREST_NLCD} THEN 1.0 ELSE 0.0 END AS forest,
               p.longitude, p.latitude
        FROM stg_points AS p JOIN stg_point_screen AS s USING (point_id)
        WHERE s.keep
        ORDER BY p.event_id, p.point_id
    """).df()


def load_veg_groups(con):
    """Each fire's vegetation group (forest or shrubland), from stg_fires."""
    return con.execute("SELECT event_id, veg_group FROM stg_fires").df().set_index(
        "event_id")["veg_group"]


def load_point_summers(con):
    """Kept points' valid, natural summers in the pre-trend, baseline and post periods."""
    return con.execute(f"""
        SELECT s.point_id, p.event_id, p.is_control, s.summer_year, s.rel_year, s.period,
               s.nbr, s.nbr_raw, s.ndvi, s.ndvi_stored, c.baseline_nbr, c.baseline_ndvi
        FROM stg_point_summer AS s
        JOIN stg_points AS p USING (point_id)
        JOIN stg_point_screen AS c USING (point_id)
        WHERE c.keep AND s.valid AND s.is_natural AND s.period IN {TREND_PERIODS}
        ORDER BY s.point_id, s.summer_year
    """).df()


def fit_control_weights(points):
    """Entropy-balancing weights for each fire's kept controls, and the balance table.

    Targets are the area-weighted means of the fire's kept burned points.
    Where exact balance leaves fewer than MIN_EFFECTIVE_N effective controls,
    the target used is moved toward the controls' mean (share_to_target < 1)
    and std_diff_after shows the imbalance left against the real target.
    converged checks the weights against the target they were given.
    Standardized differences divide by the pooled SD,
    sqrt((area-weighted burned variance + unweighted control variance) / 2).
    Returns the weights used, the exactly balanced weights (same rows, for the
    sensitivity check) and the balance table.
    """
    weights, exact_weights, balance = [], [], []
    for event_id, fire in points.groupby("event_id", sort=True):
        burned = fire[~fire["is_control"]]
        ctrl = fire[fire["is_control"]]
        x = ctrl[COVARIATES].to_numpy(dtype=float)
        bx = burned[COVARIATES].to_numpy(dtype=float)
        area = burned["area_weight"].to_numpy(dtype=float)
        target = area @ bx / area.sum()
        exact = entropy_balance(x, target)
        w, share = balance_with_min_effective_n(x, target, MIN_EFFECTIVE_N)
        before, after = x.mean(axis=0), w @ x / w.sum()
        target_used = before + share * (target - before)
        burned_var = area @ (bx - target) ** 2 / area.sum()
        pooled_sd = np.sqrt((burned_var + x.var(axis=0)) / 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            std_before = (before - target) / pooled_sd
            std_after = (after - target) / pooled_sd
            std_vs_used = (after - target_used) / pooled_sd
        converged = bool(np.all(np.abs(std_vs_used) <= BALANCE_TOL_SD))
        ids = ctrl["point_id"].to_numpy()
        weights.append(pd.DataFrame({"event_id": event_id, "point_id": ids, "weight": w}))
        exact_weights.append(pd.DataFrame({"event_id": event_id, "point_id": ids, "weight": exact}))
        balance.append(pd.DataFrame({
            "event_id": event_id, "fire_name": fire["fire_name"].iloc[0], "covariate": COVARIATES,
            "target": target, "target_used": target_used, "share_to_target": share,
            "ctrl_mean_unweighted": before, "ctrl_mean_weighted": after,
            "std_diff_before": std_before, "std_diff_after": std_after,
            "std_diff_vs_target_used": std_vs_used,
            "n_burned": len(burned), "n_controls": len(ctrl), "effective_n": effective_n(w),
            "effective_n_exact": effective_n(exact), "max_weight_share": w.max() / w.sum(),
            "max_weight_share_exact": exact.max() / exact.sum(), "converged": converged,
        }))
    return (pd.concat(weights, ignore_index=True), pd.concat(exact_weights, ignore_index=True),
            pd.concat(balance, ignore_index=True))


def fit_control_trends(summers, weights, inclusion=None, cutoff=0.0):
    """Each fire's control trend for NBR and NDVI, with the same weights for both.

    Control-summers with the index at or below the cutoff can't be logged;
    they are left out of that index's fit and counted. Whether a summer is
    left out is a level rule that decides inclusion. For NBR it reads the
    original value (decision D8, docs/deviations.md): nbr_raw when the frame
    has it (the default), else the index itself. For NDVI it reads the build's
    ndvi, the corrected NDVI in the main build (a sample rule changed before
    any result under it existed, docs/deviations.md; before that change,
    ndvi_stored). inclusion maps each index to its column. cutoff: 0, or
    per index (a dict); a build whose screens are
    translated to the corrected scale passes the map's intercept for NBR, and
    run_sql.py --trend-cutoff raises the NBR cutoff for the robustness builds
    that leave near-zero control summers out. The dropped table carries the
    cutoff each count used.
    """
    if inclusion is None:
        inclusion = {"nbr": "nbr_raw" if "nbr_raw" in summers else "nbr", "ndvi": "ndvi"}
    cutoffs = cutoff if isinstance(cutoff, dict) else {idx: cutoff for idx in INDICES}
    ctrl = summers[summers["is_control"]]
    with_w = ctrl.merge(weights[["point_id", "weight"]], on="point_id", validate="many_to_one")
    assert len(with_w) == len(ctrl), "every kept control needs a weight"
    trends, dropped = [], []
    for event_id, fire in with_w.groupby("event_id", sort=True):
        for idx in INDICES:
            positive = fire[inclusion.get(idx, idx)] > cutoffs.get(idx, 0.0)
            dropped.append({"event_id": event_id, "idx": idx, "n_control_summers": len(fire),
                            "n_dropped_at_or_below_0": int((~positive).sum()),
                            "cutoff": float(cutoffs.get(idx, 0.0))})
            t = control_trend(fire.loc[positive].rename(columns={idx: "value"}))
            trends.append(t.assign(event_id=event_id, idx=idx))
    cols = ["event_id", "idx", "summer_year", "rel_year", "year_effect", "trend",
            "n_controls_in_year"]
    return pd.concat(trends, ignore_index=True)[cols], pd.DataFrame(dropped)


def to_albers(points):
    """point_id, event_id, x, y in EPSG:3310 metres (longitude/latitude are EPSG:4326)."""
    to_m = Transformer.from_crs("EPSG:4326", CA_ALBERS, always_xy=True)
    x, y = to_m.transform(points["longitude"].to_numpy(), points["latitude"].to_numpy())
    return pd.DataFrame({"point_id": points["point_id"].to_numpy(),
                         "event_id": points["event_id"].to_numpy(), "x": x, "y": y})


def fit_block_size(ri, xy):
    """Correlogram of kept controls' mean post-fire ri_nbr, and the block size it sets.

    Each fire's mean control value is subtracted first (decided before any analysis result), so
    differences between fires don't count as spatial correlation. The
    correlogram and block size without that step are kept for information.
    """
    post = ri[ri["is_control"] & (ri["period"] == "post")]
    means = (post.groupby("point_id", as_index=False)["ri_nbr"].mean()
             .merge(xy, on="point_id", validate="one_to_one").dropna(subset=["ri_nbr"]))
    centred = subtract_group_mean(means["ri_nbr"], means["event_id"])
    cg = correlogram(means["x"], means["y"], centred, means["event_id"])
    raw = correlogram(means["x"], means["y"], means["ri_nbr"], means["event_id"])
    size = block_size_from_correlogram(cg)
    table = cg.assign(corr_not_demeaned=raw["corr"], block_size_m=size,
                      block_size_not_demeaned_m=block_size_from_correlogram(raw))
    return table, size


def block_table(table, fixed=None):
    """The int_block_size table with the rule's answer kept as block_size_rule_m
    and block_size_m set to the value the build uses: the rule's, or a fixed
    value from run_sql.py --block-size (robustness build 5; section 5.4 of
    my written plan for the second round of analysis, kept outside the
    repository). Returns (table, size used)."""
    rule = table["block_size_m"]
    size = float(rule.iloc[0]) if fixed is None else float(fixed)
    return table.assign(block_size_rule_m=rule, block_size_m=size), size


def fit_thresholds(ri, weights, xy, block_size, veg_groups, frozen=None):
    """Each fire's own threshold over all post-fire years, its block-bootstrap
    SE, its vegetation group's pool and the shrunk threshold (partial_pool).

    veg_groups: each fire's vegetation group, indexed by event_id. tau_pool[g]
    is the weighted 10th percentile of the control RI of group g's fires. The
    detail table also has, for report only, tau_f recomputed without the
    control-summers whose RI is at or below 0 (the index was at or below 0).
    frozen: a frozen pooling table (read_frozen_pooling), or None. When given,
    tau_pool and sigma2_between come from it (bin "all") instead of from the
    fires at hand, and each fire is shrunk by frozen_pool.
    """
    post = (ri[ri["is_control"] & (ri["rel_year"] >= 1)]
            .merge(weights[["point_id", "weight"]], on="point_id", validate="many_to_one")
            .merge(xy[["point_id", "x", "y"]], on="point_id", validate="many_to_one"))
    post["block"] = block_ids(post["x"], post["y"], block_size)
    post["veg_group"] = post["event_id"].map(veg_groups)
    if post["veg_group"].isna().any():
        raise ValueError("every fire needs a vegetation group")
    out = []
    for idx in INDICES:
        col = f"ri_{idx}"
        rows = post.dropna(subset=[col])
        if frozen is None:
            tau_pool = {g: weighted_quantile(part[col], part["weight"], QUANTILE)
                        for g, part in rows.groupby("veg_group")}
        else:
            tau_pool, sigma2_frozen = frozen_lookup(frozen, idx, "all")
        fires = []
        for event_id, f in rows.groupby("event_id", sort=True):
            draws = block_bootstrap_quantile(f[col], f["weight"], f["block"], QUANTILE, N_DRAWS, SEED)
            positive = f[col] > 0
            fires.append({"event_id": event_id, "veg_group": f["veg_group"].iloc[0], "idx": idx,
                          "tau_f": weighted_quantile(f[col], f["weight"], QUANTILE),
                          "se_f": draws.std(ddof=1), "n_controls": f["point_id"].nunique(),
                          "n_blocks": f["block"].nunique(), "n_control_summers": len(f),
                          "n_at_or_below_0": int((~positive).sum()),
                          "tau_f_without_at_or_below_0": weighted_quantile(
                              f.loc[positive, col], f.loc[positive, "weight"], QUANTILE)})
        fires = pd.DataFrame(fires)
        if frozen is None:
            sigma2, w, tau_hat = partial_pool(fires["tau_f"], fires["se_f"], fires["veg_group"],
                                              tau_pool)
        else:
            sigma2 = sigma2_frozen
            w = frozen_weight(fires["se_f"], sigma2)
            tau_hat = frozen_pool(fires["tau_f"], fires["se_f"], fires["veg_group"], tau_pool, sigma2)
        out.append(fires.assign(tau_pool=fires["veg_group"].map(tau_pool), sigma2_between=sigma2,
                                w_f=w, tau_hat_f=tau_hat, block_size_m=block_size))
    detail = pd.concat(out, ignore_index=True)
    cols = ["event_id", "veg_group", "idx", "tau_f", "se_f", "tau_pool", "sigma2_between", "w_f",
            "tau_hat_f", "n_controls", "block_size_m"]
    return detail[cols], detail


def threshold_by_years(ri, weights):
    """Report only: each fire's weighted 10th percentile of control RI by years since fire."""
    post = (ri[ri["is_control"] & (ri["rel_year"] >= 1)]
            .merge(weights[["point_id", "weight"]], on="point_id", validate="many_to_one"))
    out = []
    for label, lo, hi in YEAR_BINS:
        in_bin = post[(post["rel_year"] >= lo) & ((post["rel_year"] <= hi) if hi else True)]
        for event_id, f in in_bin.groupby("event_id", sort=True):
            for idx in INDICES:
                g = f.dropna(subset=[f"ri_{idx}"])
                out.append({"event_id": event_id, "idx": idx, "years_since_fire": label,
                            "n_controls": g["point_id"].nunique(), "n_control_summers": len(g),
                            "tau": weighted_quantile(g[f"ri_{idx}"], g["weight"], QUANTILE)})
    return pd.DataFrame(out)


def ess_sensitivity(summers, weights, exact_weights, balance, xy, block_size, detail,
                    veg_groups, frozen=None):
    """Report only: thresholds of the fires whose target was moved, had their
    weights been exactly balanced instead.

    Swaps in the exact weights for those fires and reruns their control trend,
    RI and thresholds. Every fire is rerun, because its group's tau_pool and
    sigma2_between use other fires; the block size is kept.
    """
    moved = balance.loc[balance["share_to_target"] < 1, "event_id"].unique()
    assert (weights["point_id"].to_numpy() == exact_weights["point_id"].to_numpy()).all()
    alt = weights.copy()
    swap = alt["event_id"].isin(moved)
    alt.loc[swap, "weight"] = exact_weights.loc[swap, "weight"]
    trends, _ = fit_control_trends(summers, alt)
    _, alt_detail = fit_thresholds(point_year_ri(summers, trends), alt, xy, block_size,
                                   veg_groups, frozen)
    keys = ["event_id", "idx"]
    cols = ["tau_f", "se_f", "w_f", "tau_hat_f", "tau_pool", "sigma2_between"]
    fires = (balance.groupby("event_id", as_index=False)
             .agg(fire_name=("fire_name", "first"), share_to_target=("share_to_target", "first"),
                  effective_n_ess100=("effective_n", "first"),
                  effective_n_exact=("effective_n_exact", "first")))
    out = (detail.loc[detail["event_id"].isin(moved), keys + cols]
           .merge(alt_detail.loc[alt_detail["event_id"].isin(moved), keys + cols],
                  on=keys, suffixes=("_ess100", "_exact"))
           .merge(fires, on="event_id"))
    first = ["event_id", "fire_name", "idx", "share_to_target", "effective_n_ess100",
             "effective_n_exact"]
    return out[first + [f"{c}_{v}" for c in cols for v in ("ess100", "exact")]]


def write_tables(con, tables):
    """Replace each table with its DataFrame, all in one transaction."""
    con.begin()
    try:
        for name, df in tables.items():
            con.register("frame", df)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame")
            con.unregister("frame")
        con.commit()
    except Exception:
        con.rollback()
        raise


def trend_inclusion(con, screen_scale, trend_cutoff=0.0):
    """Which column and cutoff leave control-summers out of the log trend fit
    (run_sql.py --screen-scale): the original NBR at 0 for the main build,
    or at trend_cutoff for the robustness builds that leave near-zero control
    summers out (run_sql.py --trend-cutoff: 0.03 and 0.05, NBR only); the
    corrected value at 0 (corrected-registered) or at the map's intercept, 0
    translated to the corrected scale (corrected-translated)."""
    if trend_cutoff and screen_scale != "original":
        raise ValueError("a trend cutoff is only defined with the screens on the original scale")
    if screen_scale == "original":
        # NDVI reads the build's ndvi on every scale (a sample rule changed before any
        # result under it existed; docs/deviations.md).
        return {"nbr": "nbr_raw", "ndvi": "ndvi"}, {"nbr": float(trend_cutoff), "ndvi": 0.0}
    if screen_scale == "corrected-registered":
        return {"nbr": "nbr", "ndvi": "ndvi"}, {"nbr": 0.0, "ndvi": 0.0}
    if screen_scale == "corrected-translated":
        rows = con.execute("SELECT intercept FROM raw_nbr_calibration").fetchall()
        if len(rows) != 1:
            raise ValueError("raw_nbr_calibration should hold one row")
        return {"nbr": "nbr", "ndvi": "ndvi"}, {"nbr": float(rows[0][0]), "ndvi": 0.0}
    raise ValueError(f"unknown screen scale {screen_scale!r}")


def main(warehouse=WAREHOUSE, interim=INTERIM, block_size=None, screen_scale="original",
         trend_cutoff=0.0, frozen_pooling=None):
    """block_size: None for the registered correlogram rule; a number of metres
    fixes it for a robustness build (run_sql.py --block-size). screen_scale
    and trend_cutoff: which value and cutoff leave control-summers out of the
    trend fit (trend_inclusion). frozen_pooling: the frozen pooling table's
    path for the external test (run_sql.py --frozen-pooling), or None."""
    frozen = read_frozen_pooling(frozen_pooling)
    interim = Path(interim)
    interim.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(warehouse))
    inclusion, cutoff = trend_inclusion(con, screen_scale, trend_cutoff)
    points = load_kept_points(con)
    veg_groups = load_veg_groups(con)
    weights, exact_weights, balance = fit_control_weights(points)

    per_fire = balance.groupby(["event_id", "fire_name"], as_index=False).agg(
        kept_burned=("n_burned", "first"), kept_controls=("n_controls", "first"),
        converged=("converged", "all"), share_to_target=("share_to_target", "first"),
        effective_n=("effective_n", "first"), effective_n_exact=("effective_n_exact", "first"),
        max_weight_share=("max_weight_share", "first"),
        worst_std_diff=("std_diff_after", lambda s: s.abs().max()))
    per_fire.to_csv(interim / "day3b_weights_by_fire.csv", index=False)
    failed = per_fire[~per_fire["converged"] | (per_fire["effective_n"] < MIN_EFFECTIVE_N)]
    if len(failed):
        write_tables(con, {"int_control_weights": weights, "int_balance": balance})
        for name in DOWNSTREAM:
            con.execute(f"DROP TABLE IF EXISTS {name}")
        con.close()
        print(per_fire.sort_values("effective_n").to_string(index=False))
        raise SystemExit(f"STOP: {len(failed)} fire(s) failed balance or have fewer than "
                         f"{MIN_EFFECTIVE_N} effective controls: {', '.join(failed['fire_name'])}")

    summers = load_point_summers(con)
    trends, dropped = fit_control_trends(summers, weights, inclusion, cutoff)
    print(f"trend fit leaves out control-summers with {inclusion['nbr']} at or below "
          f"{cutoff['nbr']:.5f} (NBR) and {inclusion['ndvi']} at or below {cutoff['ndvi']:.5f} (NDVI)")
    ri = point_year_ri(summers, trends)
    xy = to_albers(points)
    block, block_size_rule = fit_block_size(ri, xy)
    block, block_size = block_table(block, block_size)
    thresholds, detail = fit_thresholds(ri, weights, xy, block_size, veg_groups, frozen)
    by_years = threshold_by_years(ri, weights)
    sensitivity = ess_sensitivity(summers, weights, exact_weights, balance, xy, block_size, detail,
                                  veg_groups, frozen)
    nonpositive = (detail[["event_id", "idx", "n_control_summers", "n_at_or_below_0", "tau_f",
                           "tau_f_without_at_or_below_0"]]
                   .merge(dropped, on=["event_id", "idx"], suffixes=("_post", "_trend_fit"))
                   .assign(tau_f_change=lambda d: d["tau_f_without_at_or_below_0"] - d["tau_f"]))

    write_tables(con, {
        "int_control_weights": weights, "int_balance": balance, "int_control_trend": trends,
        "int_point_year_ri": ri, "int_block_size": block, "int_thresholds": thresholds,
    })
    for name in ["int_control_weights", "int_balance", "int_control_trend", "int_point_year_ri",
                 "int_block_size", "int_thresholds"]:
        rows = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        print(f"{name:<24} {rows:>10,} rows")
    con.close()

    dropped.to_csv(interim / "day3b_trend_dropped_at_or_below_0.csv", index=False)
    nonpositive.to_csv(interim / "day3b_nonpositive_sensitivity.csv", index=False)
    detail.to_csv(interim / "day3b_threshold_detail.csv", index=False)
    by_years.to_csv(interim / "day3b_threshold_by_years.csv", index=False)
    sensitivity.to_csv(interim / "day3b_ess_sensitivity.csv", index=False)
    print(f"block size {block_size:,.0f} m ({'fixed by the build' if block_size != block_size_rule else 'the rule'}; "
          f"rule {block_size_rule:,.0f} m, not demeaned: "
          f"{block['block_size_not_demeaned_m'].iloc[0]:,.0f} m); smallest effective n "
          f"{per_fire['effective_n'].min():,.1f}; targets moved for "
          f"{', '.join(per_fire.loc[per_fire['share_to_target'] < 1, 'fire_name'])}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("warehouse", nargs="?", default=WAREHOUSE)
    parser.add_argument("interim", nargs="?", default=INTERIM)
    parser.add_argument("--block-size", type=float, default=None)
    parser.add_argument("--screen-scale", default="original")
    parser.add_argument("--trend-cutoff", type=float, default=0.0)
    parser.add_argument("--frozen-pooling", default=None)
    a = parser.parse_args()
    main(a.warehouse, a.interim, a.block_size, a.screen_scale, a.trend_cutoff, a.frozen_pooling)
