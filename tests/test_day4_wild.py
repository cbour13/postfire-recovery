"""Hand-coded wild cluster restricted bootstrap (analysis/wild_bootstrap.py),
checked against a definitional refit, statsmodels and the wildboottest package.

WCR test of beta_j = 0 (Webb weights, null imposed, CRV1 t-statistic with the
small-sample factor G/(G-1) x (N-1)/(N-k)):
  1. fit the restricted model (column j dropped): fitted values and residuals u~
  2. each draw b: y* = restricted fit + v_gb u~ (one Webb weight per cluster),
     refit the full model, t*_b = beta*_j / its CRV1 SE
  3. p = share of draws with |t*_b| > |t|
Observation weights enter by scaling y and X by sqrt(weight) (weighted least
squares as ordinary least squares on scaled data).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import wild_bootstrap as wb  # noqa: E402

WEBB = np.sqrt(np.array([1, 2, 3]) / 2)


def simulated(n_fires=33, seed=7, effect=0.04):
    """Points in fires with a fire fixed effect, a fire-level shock in the error
    and two point-level covariates; x1 has a true effect, x2 none."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(20, 60, n_fires)
    fire = np.repeat(np.arange(n_fires), sizes)
    n = len(fire)
    x1 = rng.normal(size=n) + 0.5 * rng.normal(size=n_fires)[fire]
    x2 = rng.normal(size=n)
    shock = rng.normal(scale=0.3, size=n_fires)[fire] * x1     # x1's effect varies by fire
    y = rng.normal(size=n_fires)[fire] + effect * x1 + shock + rng.normal(size=n)
    dummies = pd.get_dummies(fire, prefix="fire").astype(float)
    X = pd.concat([pd.DataFrame({"x1": x1, "x2": x2}), dummies], axis=1)
    weights = rng.uniform(0.5, 2.0, n)
    return y, X, fire, weights


def brute_force_t(y, X, cluster, j, v):
    """Step 2 done literally: refit by least squares in every draw."""
    Xr = np.delete(X, j, axis=1)
    fit_r, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    fitted, resid = Xr @ fit_r, y - Xr @ fit_r
    ids = np.unique(cluster)
    pos = np.searchsorted(ids, cluster)
    G, (N, k) = len(ids), X.shape
    c = G / (G - 1) * (N - 1) / (N - k)
    A = np.linalg.inv(X.T @ X)
    out = []
    for b in range(v.shape[1]):
        ystar = fitted + v[pos, b] * resid
        beta = A @ X.T @ ystar
        u = ystar - X @ beta
        meat = sum(np.outer(X[pos == g].T @ u[pos == g], X[pos == g].T @ u[pos == g])
                   for g in range(G))
        out.append(beta[j] / np.sqrt(c * (A @ meat @ A)[j, j]))
    return np.array(out)


def test_webb_weights_six_points():
    v = wb.webb_weights(33, 600, np.random.default_rng(1))
    assert v.shape == (33, 600)
    assert np.allclose(np.unique(np.round(v, 12)), np.round(np.r_[-WEBB[::-1], WEBB], 12))


def test_fast_algebra_equals_refitting_every_draw():
    y, X, fire, _ = simulated(n_fires=8)
    X = X.to_numpy()
    v = wb.webb_weights(8, 40, np.random.default_rng(3))
    ours = wb.wcr_test(y, X, fire, j=0, v=v)
    assert np.allclose(ours["t_boot"], brute_force_t(y, X, fire, 0, v), rtol=0, atol=1e-10)


@pytest.mark.parametrize("weighted", [False, True])
def test_t_statistic_equals_statsmodels_cluster_t(weighted):
    """statsmodels' cluster-robust t uses the same correction by default."""
    y, X, fire, w = simulated()
    model = sm.WLS(y, X, weights=w) if weighted else sm.OLS(y, X)
    sm_t = model.fit(cov_type="cluster", cov_kwds={"groups": fire}).tvalues["x1"]
    ours = wb.wcr_test(y, X.to_numpy(), fire, j=0, weights=w if weighted else None,
                       n_draws=9, seed=1)
    assert ours["t"] == pytest.approx(sm_t, rel=1e-10)


def wildboottest_p(y, X, fire, param, seed, n_draws):
    from wildboottest.wildboottest import wildboottest
    res = wildboottest(sm.OLS(y, X), B=n_draws, cluster=fire, param=param,
                       weights_type="webb", impose_null=True, bootstrap_type="11",
                       seed=seed, show=False)
    return float(res.loc[param, "p-value"]), float(res.loc[param, "statistic"])


# Effect 0.04 gives large p-values; 0.15 gives p near 0.005, where Holm decides.
CASES = [(0.04, "x1", 0), (0.04, "x2", 1), (0.15, "x1", 0)]


@pytest.mark.parametrize("effect,param,j", CASES)
def test_same_draws_as_wildboottest_give_the_same_p_value(effect, param, j):
    """wildboottest draws its G x B Webb matrix as rng.choice over G * B values
    reshaped to (G, B), clusters in sorted order; with the same seed our
    p-value must match it exactly."""
    y, X, fire, _ = simulated(effect=effect)
    p_pkg, t_pkg = wildboottest_p(y, X, fire, param, seed=42, n_draws=999)
    ours = wb.wcr_test(y, X.to_numpy(), fire, j=j, n_draws=999, seed=42)
    assert ours["t"] == pytest.approx(t_pkg, rel=1e-8)
    assert ours["p"] == pytest.approx(p_pkg, abs=1e-12)


@pytest.mark.parametrize("effect,param,j", CASES)
def test_independent_draws_agree_within_monte_carlo_error(effect, param, j):
    """Different seeds, 9,999 draws each: the two p-value estimates differ by
    sampling noise only, SE = sqrt(2 p (1 - p) / B); allow 4 SE."""
    y, X, fire, _ = simulated(effect=effect)
    p_pkg, _ = wildboottest_p(y, X, fire, param, seed=11, n_draws=9999)
    ours = wb.wcr_test(y, X.to_numpy(), fire, j=j, n_draws=9999, seed=42)
    p = (p_pkg + ours["p"]) / 2
    se = np.sqrt(2 * p * (1 - p) / 9999)
    assert abs(ours["p"] - p_pkg) <= 4 * se + 1e-4
