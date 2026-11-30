"""Stage 1 (analysis/stage1.py) and its exploratory checks (analysis/stage1_checks.py).

Stage 1: WLS of year-3 RI on centred covariates plus one dummy per fire, weighted
by the year-3 censoring weight. Every covariate, the severity indicators too, is
centred at its censoring-weighted sample mean (decided before any analysis
result), so a fire's
coefficient is its expected year-3 RI for a point at those means.

Hand-worked centring example (noise-free, y = alpha_f + 0.5 x):
  fire A: x = 0, 2 with weights 1, 1, alpha_A = 1
  fire B: x = 1, 3 with weights 1, 3, alpha_B = 2
  weighted mean of x = (0 + 2 + 1 + 9) / 6 = 2
  fire effects: A = 1 + 0.5 x 2 = 2, B = 2 + 0.5 x 2 = 3; slope 0.5.

Within-fire block bootstrap (decided during the first analysis): in each
draw every fire draws as
many of its own blocks as it has, with replacement; the whole stage 1 is refit
with weight x times drawn. Hand-worked: a fire with two one-point blocks, values
0 and 1, equal weights, no covariates: its effect is 0, 0.5 or 1 with
probabilities 1/4, 1/2, 1/4, so its SD is 1 / (2 sqrt 2) = 0.35355. A fire
with one block always draws it, so its SD is 0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import stage1  # noqa: E402
import stage1_checks  # noqa: E402
import wild_bootstrap as wb  # noqa: E402


def test_centring_makes_fire_effects_expected_ri_at_the_mean():
    Z = pd.DataFrame({"x": [0.0, 2.0, 1.0, 3.0]})
    fire = np.array(["A", "A", "B", "B"])
    w = np.array([1.0, 1.0, 1.0, 3.0])
    y = np.where(fire == "A", 1.0, 2.0) + 0.5 * Z["x"].to_numpy()
    X, means = stage1.design(Z, w, fire)
    assert means["x"] == pytest.approx(2.0)
    beta = pd.Series(stage1.wls(y, X.to_numpy(), w), index=X.columns)
    assert beta["x"] == pytest.approx(0.5)
    assert beta["fire|A"] == pytest.approx(2.0)
    assert beta["fire|B"] == pytest.approx(3.0)


def simulated(n_fires=12, seed=2):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(30, 60, n_fires)
    fire = np.repeat([f"F{k:02d}" for k in range(n_fires)], sizes)
    n = len(fire)
    cluster = np.array([f.replace("F01", "F00") for f in fire])     # two fires share a cluster
    Z = pd.DataFrame({"sev4": rng.integers(0, 2, n).astype(float), "dist": rng.exponential(1, n)})
    shock = pd.Series(rng.normal(scale=0.2, size=n_fires),
                      index=sorted(set(fire)))[fire].to_numpy()
    y = (pd.Series(rng.normal(size=n_fires), index=sorted(set(fire)))[fire].to_numpy()
         - 0.15 * Z["sev4"] + 0.05 * Z["dist"] + shock * Z["dist"] + rng.normal(scale=0.5, size=n))
    w = rng.uniform(0.9, 1.5, n)
    return y.to_numpy(), Z, w, fire, cluster


def test_wls_matches_statsmodels_with_fire_dummies():
    y, Z, w, fire, _ = simulated()
    X, _ = stage1.design(Z, w, fire)
    dummies = pd.get_dummies(fire).astype(float)
    ref = sm.WLS(y, pd.concat([Z, dummies], axis=1), weights=w).fit()
    beta = stage1.wls(y, X.to_numpy(), w)
    np.testing.assert_allclose(beta[:2], ref.params[["sev4", "dist"]], atol=1e-10)


def test_cr1_matches_statsmodels_cluster_se():
    y, Z, w, fire, cluster = simulated()
    X, _ = stage1.design(Z, w, fire)
    ref = sm.WLS(y, X, weights=w).fit(cov_type="cluster",
                                      cov_kwds={"groups": pd.factorize(cluster)[0]})
    out = wb.wcr_test(y, X.to_numpy(), cluster, 1, weights=w, n_draws=9)
    assert out["se"] == pytest.approx(ref.bse["dist"], rel=1e-10)


def test_interval_ends_where_the_test_starts_rejecting():
    y, Z, w, fire, cluster = simulated()
    X, _ = stage1.design(Z, w, fire)
    X = X.to_numpy()
    j, n_draws = 1, 999
    lo, hi = stage1.wcr_interval(y, X, cluster, j, w, n_draws=n_draws, seed=42)
    v = wb.webb_weights(len(np.unique(cluster)), n_draws, np.random.default_rng(42))

    def p_at(b0):
        return wb.wcr_test(y - b0 * X[:, j], X, cluster, j, weights=w, v=v)["p"]

    # Independent answer: a fine grid of tested values.
    base = wb.wcr_test(y, X, cluster, j, weights=w, v=v)
    beta, se = base["beta"], base["se"]
    grid = beta + se * np.linspace(-8, 8, 1601)
    inside = grid[np.array([p_at(b) > 0.05 for b in grid])]
    step = grid[1] - grid[0]
    assert lo == pytest.approx(inside.min(), abs=step)
    assert hi == pytest.approx(inside.max(), abs=step)
    assert p_at(lo + 1e-6 * se) > 0.05 and p_at(lo - 1e-3 * se) <= 0.05
    assert p_at(hi - 1e-6 * se) > 0.05 and p_at(hi + 1e-3 * se) <= 0.05


def test_block_counts_follow_the_rules():
    fire = np.array(["A"] * 5 + ["B"] * 3)
    block = np.array([0, 0, 1, 2, 2, 7, 7, 7])                # B is one block
    for counts in stage1.within_fire_block_counts(fire, block, 50, 42):
        assert (counts[5:] == 1).all()
        assert counts[0] == counts[1] and counts[3] == counts[4]
        assert counts[0] + counts[2] + counts[3] == 3          # A draws its 3 blocks
    first = list(stage1.within_fire_block_counts(fire, block, 5, 42))
    again = list(stage1.within_fire_block_counts(fire, block, 5, 42))
    assert all((a == b).all() for a, b in zip(first, again))


def test_block_bootstrap_sd_hand_worked():
    y = np.array([0.0, 1.0, 5.0, 5.2])
    fire = np.array(["A", "A", "B", "B"])
    block = np.array([0, 1, 2, 2])
    X, _ = stage1.design(pd.DataFrame(index=range(4)), np.ones(4), fire)
    draws = stage1.fire_effect_draws(y, X.to_numpy(), np.ones(4), fire, block,
                                     n_draws=20000, seed=42, fire_columns=[0, 1])
    assert draws[:, 0].std(ddof=1) == pytest.approx(1 / (2 * np.sqrt(2)), abs=0.006)
    # SD 0, tested exactly: every draw of fire B is the same value, (5.0 + 5.2) / 2.
    assert np.ptp(draws[:, 1]) == 0 and draws[0, 1] == pytest.approx(5.1)


def test_block_bootstrap_draw_is_a_weighted_refit():
    y, Z, w, fire, _ = simulated()
    X, _ = stage1.design(Z, w, fire)
    block = (np.arange(len(y)) // 7)
    cols = list(range(2, X.shape[1]))
    draws = stage1.fire_effect_draws(y, X.to_numpy(), w, fire, block, n_draws=3, seed=42,
                                     fire_columns=cols)
    counts = next(stage1.within_fire_block_counts(fire, block, 3, 42))
    keep = counts > 0
    ref = sm.WLS(y[keep], X[keep], weights=(w * counts)[keep]).fit()
    np.testing.assert_allclose(draws[0], ref.params.iloc[2:], atol=1e-10)


def test_group_specific_slopes_are_main_plus_interaction():
    y, Z, w, fire, cluster = simulated()
    forest = np.isin(fire, ["F00", "F01", "F02", "F03", "F04", "F05"]).astype(float)
    Zc = Z - Z.mul(w, axis=0).sum() / w.sum()
    a = stage1_checks.interaction_columns(Zc, forest, ["sev4", "dist"], "difference")
    b = stage1_checks.interaction_columns(Zc, forest, ["sev4", "dist"], "by_group")
    fa = pd.Series(stage1.wls(y, stage1.add_fire_dummies(a, fire).to_numpy(), w),
                   index=stage1.add_fire_dummies(a, fire).columns)
    fb = pd.Series(stage1.wls(y, stage1.add_fire_dummies(b, fire).to_numpy(), w),
                   index=stage1.add_fire_dummies(b, fire).columns)
    for t in ("sev4", "dist"):
        assert fb[f"{t}|shrubland"] == pytest.approx(fa[t], abs=1e-10)
        assert fb[f"{t}|forest"] == pytest.approx(fa[t] + fa[f"{t} x forest"], abs=1e-10)


def test_log_distance_floor():
    out, n_floored = stage1_checks.log_distance(np.array([10.0, 30.0, 100.0, 29.99]))
    np.testing.assert_allclose(out, np.log([30.0, 30.0, 100.0, 30.0]))
    assert n_floored == 2
