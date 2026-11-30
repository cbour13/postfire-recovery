"""CR2 cluster-robust variance with Bell-McCaffrey degrees of freedom
(analysis/cr2.py), for stage 2 (36 fires, 33 clusters).

Weighted least squares beta = M X'W y, M = (X'WX)^-1, residuals e = y - X beta,
hat matrix H = X M X'W. Working variance Theta: the identity, or 1/w when the
weights are inverse variances (clubSandwich's inverse_var = TRUE).
  CR2:  A_g = T_g^1/2 [T_g^1/2 ((I-H) Theta (I-H)')_gg T_g^1/2]^-1/2 T_g^1/2
        V   = M [sum_g X_g'W_g A_g e_g e_g'A_g W_g X_g] M
  BM df for coefficient j: p_g = A_g W_g X_g M c_j on cluster g's rows,
        Omega = P' (I-H) Theta (I-H)' P, df = tr(Omega)^2 / tr(Omega^2).

Hand-worked answers:
  1. Intercept only, every cluster one row: V = s^2/n (the usual variance of a
     mean) and df = n - 1.
  2. Intercept only, G balanced clusters of m rows: V = G/(G-1) sum_g E_g^2 / n^2
     (E_g = cluster g's residual sum) and df = G - 1. With y = (1, 3 | 4, 8 | 2, 6):
     mean 4, E = (-4, 4, 0), V = 1.5 x 32 / 36 = 4/3, df = 2.
Independent answer: R's clubSandwich (coef_test, CR2, Satterthwaite) on
unbalanced data, unweighted and weighted with both working variances, to 1e-6.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import cr2  # noqa: E402


def test_intercept_only_singletons_is_the_variance_of_a_mean():
    y = np.array([2.0, 5.0, 3.0, 9.0, 6.0])
    out = cr2.cr2(y, np.ones((5, 1)), np.arange(5))
    assert out["beta"][0] == pytest.approx(5.0)
    assert out["se"][0] ** 2 == pytest.approx(y.var(ddof=1) / 5, rel=1e-12)
    assert out["df"][0] == pytest.approx(4.0, rel=1e-12)


def test_intercept_only_balanced_clusters():
    y = np.array([1.0, 3.0, 4.0, 8.0, 2.0, 6.0])
    out = cr2.cr2(y, np.ones((6, 1)), np.array([0, 0, 1, 1, 2, 2]))
    assert out["beta"][0] == pytest.approx(4.0)
    assert out["vcov"][0, 0] == pytest.approx(4 / 3, rel=1e-12)
    assert out["df"][0] == pytest.approx(2.0, rel=1e-12)
    t = 4.0 / np.sqrt(4 / 3)
    assert out["t"][0] == pytest.approx(t)
    assert out["p"][0] == pytest.approx(2 * stats.t.sf(t, 2), rel=1e-10)


def test_weights_of_one_change_nothing():
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(20), rng.normal(size=20)])
    y = X @ [1.0, 0.5] + rng.normal(size=20)
    cl = np.repeat(np.arange(10), 2)
    a = cr2.cr2(y, X, cl)
    for inverse_var in (False, True):
        b = cr2.cr2(y, X, cl, weights=np.ones(20), inverse_var=inverse_var)
        np.testing.assert_allclose(b["vcov"], a["vcov"], rtol=1e-12)
        np.testing.assert_allclose(b["df"], a["df"], rtol=1e-12)


def test_inverse_var_equals_unweighted_fit_on_scaled_data():
    """With Theta = 1/w and weights constant within each cluster, WLS CR2 is
    OLS CR2 on y and X scaled by sqrt(w): T_g is then a multiple of the
    identity, so it commutes with S_gg. (When weights vary inside a cluster
    the two square roots differ; clubSandwich, the independent check, uses
    the one in the module docstring.)"""
    rng = np.random.default_rng(4)
    X = np.column_stack([np.ones(24), rng.normal(size=24), rng.normal(size=24)])
    y = X @ [0.2, 1.0, -0.3] + rng.normal(size=24)
    w = np.repeat(rng.uniform(0.5, 3, 8), 3)
    cl = np.repeat(np.arange(8), 3)
    a = cr2.cr2(y, X, cl, weights=w, inverse_var=True)
    s = np.sqrt(w)
    b = cr2.cr2(y * s, X * s[:, None], cl)
    np.testing.assert_allclose(a["vcov"], b["vcov"], rtol=1e-10)
    np.testing.assert_allclose(a["df"], b["df"], rtol=1e-10)


def test_mde_matches_hand_formula():
    se = np.array([0.5, 2.0])
    df = np.array([10.0, 1e9])
    expected = (stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)) * se
    np.testing.assert_allclose(cr2.mde(se, df), expected, rtol=1e-12)
    # Large df: the normal answer, 1.959964 + 0.841621 = 2.801585.
    assert cr2.mde(np.array([1.0]), np.array([1e12]))[0] == pytest.approx(2.801585, abs=1e-6)


def _r_ready():
    if shutil.which("Rscript") is None:
        return False
    check = subprocess.run(["Rscript", "-e", "library(clubSandwich)"], capture_output=True)
    return check.returncode == 0


@pytest.mark.skipif(not _r_ready(), reason="Rscript with clubSandwich not available")
def test_matches_clubsandwich(tmp_path):
    rng = np.random.default_rng(11)
    sizes = [3, 2, 2] + [1] * 30                          # 36 rows, 33 clusters, like stage 2
    cl = np.repeat(np.arange(33), sizes)
    n = len(cl)
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.integers(0, 2, n).astype(float),
                      "x3": rng.integers(0, 2, n).astype(float), "cl": cl,
                      "w": rng.uniform(0.2, 5, n)})
    d["y"] = 0.3 + 0.1 * d["x1"] - 0.2 * d["x2"] + rng.normal(size=n) * (1 + d["x3"])
    X = np.column_stack([np.ones(n), d[["x1", "x2", "x3"]].to_numpy()])
    cases = {"unweighted": dict(weights=None, inverse_var=False),
             "weighted_identity": dict(weights=d["w"].to_numpy(), inverse_var=False),
             "weighted_inverse_var": dict(weights=d["w"].to_numpy(), inverse_var=True)}
    r = cr2.clubsandwich(d, ["x1", "x2", "x3"], "y", "cl", "w", tmp_path)
    for case, kw in cases.items():
        mine = cr2.cr2(d["y"].to_numpy(), X, cl, **kw)
        theirs = r[r["case"] == case].reset_index(drop=True)
        np.testing.assert_allclose(mine["beta"], theirs["beta"], atol=1e-6)
        np.testing.assert_allclose(mine["se"], theirs["se"], atol=1e-6)
        np.testing.assert_allclose(mine["df"], theirs["df"], atol=1e-6)
        np.testing.assert_allclose(mine["p"], theirs["p"], atol=1e-6)
