"""Conley spatial standard errors with a product Bartlett kernel (analysis/conley.py).

Kernel (Conley 1999, decided during the first analysis): pair weight
    K_ij = (1 - |dx|/c)(1 - |dy|/c)   when |dx| < c and |dy| < c, else 0,
a product of one-dimensional Bartlett weights, so the kernel matrix is
positive semi-definite and no variance can come out negative. Pairs whose two
points sit in different vegetation groups get weight 0 (decided before any
analysis result); each
group has its own cutoff c.
Variance: V = bread [sum_i s_i s_i' + sum_{i<j} K_ij (s_i s_j' + s_j s_i')] bread,
with scores s_i = w_i x_i u_i and bread = (X'WX)^-1.

Hand-worked answer (intercept-only OLS, scores = residuals u = (1, -2, 1),
bread = 1/3), points (0, 0), (300, 400), (1000, 0), c = 1000 m:
    K_12 = 0.7 x 0.6 = 0.42; K_13 = 0 (|dx| = c); K_23 = 0.3 x 0.6 = 0.18
    meat = 1 + 4 + 1 + 2(0.42 x -2 + 0.18 x -2) = 3.6, V = 3.6 / 9 = 0.4
  point 3 in another group: meat = 6 + 2(0.42 x -2) = 4.32, V = 0.48
  c = 500: K_12 = 0.4 x 0.2 = 0.08, K_23 = 0: meat = 5.68, V = 5.68 / 9
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import conley  # noqa: E402

XY = np.array([[0.0, 0.0], [300.0, 400.0], [1000.0, 0.0]])
U = np.array([1.0, -2.0, 1.0])
BREAD = np.array([[1 / 3]])


def test_hand_worked_three_points():
    v = conley.vcov(U[:, None], BREAD, XY, 1000.0)
    assert v[0, 0] == pytest.approx(0.4, rel=1e-12)


def test_cross_group_pairs_get_zero_weight():
    groups = np.array(["forest", "forest", "shrubland"])
    v = conley.vcov(U[:, None], BREAD, XY, {"forest": 1000.0, "shrubland": 1000.0}, groups)
    assert v[0, 0] == pytest.approx(0.48, rel=1e-12)


def test_smaller_cutoff():
    v = conley.vcov(U[:, None], BREAD, XY, 500.0)
    assert v[0, 0] == pytest.approx(5.68 / 9, rel=1e-12)


def test_kernel_weights():
    i, j, k = conley.kernel_pairs(XY, 1000.0)
    got = {(a, b): w for a, b, w in zip(i, j, k)}
    assert got == pytest.approx({(0, 1): 0.42, (1, 2): 0.18})


def _random(n=150, seed=5):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 4000, size=(n, 2))
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    y = X @ [1.0, 0.3, -0.2] + rng.normal(size=n)
    groups = np.where(xy[:, 0] < 2000, "forest", "shrubland")
    return xy, X, y, groups


def _dense_kernel(xy, cutoffs, groups):
    dx = np.abs(xy[:, None, 0] - xy[None, :, 0])
    dy = np.abs(xy[:, None, 1] - xy[None, :, 1])
    c = np.array([cutoffs[g] for g in groups])[:, None]
    K = np.clip(1 - dx / c, 0, None) * np.clip(1 - dy / c, 0, None)
    return K * (groups[:, None] == groups[None, :])


def test_tiny_cutoff_is_hc0():
    xy, X, y, _ = _random()
    fit = sm.OLS(y, X).fit(cov_type="HC0")
    scores = X * fit.resid[:, None]
    v = conley.vcov(scores, np.linalg.inv(X.T @ X), xy, 1e-6)
    np.testing.assert_allclose(v, fit.cov_params(), rtol=1e-10)


def test_kd_tree_matches_brute_force():
    xy, X, y, groups = _random()
    cutoffs = {"forest": 700.0, "shrubland": 1300.0}
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    scores = X * u[:, None]
    bread = np.linalg.inv(X.T @ X)
    K = _dense_kernel(xy, cutoffs, groups)
    expected = bread @ scores.T @ K @ scores @ bread
    np.testing.assert_allclose(conley.vcov(scores, bread, xy, cutoffs, groups), expected,
                               rtol=1e-10)


def test_kernel_matrix_is_positive_semidefinite():
    xy, _, _, groups = _random(n=300, seed=8)
    K = _dense_kernel(xy, {"forest": 900.0, "shrubland": 400.0}, groups)
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_within_fire_scores_match_full_dummy_design():
    """Conley variance of the covariates from the weighted within-fire
    (Frisch-Waugh-Lovell) scores equals that block of the full sandwich with
    one dummy per fire."""
    rng = np.random.default_rng(9)
    n = 120
    fire = rng.integers(0, 4, n)
    xy = rng.uniform(0, 3000, size=(n, 2)) + fire[:, None] * 1500
    Z = rng.normal(size=(n, 2))
    w = rng.uniform(0.8, 1.4, n)
    D = (fire[:, None] == np.arange(4)).astype(float)
    X = np.column_stack([Z, D])
    y = Z @ [0.5, -0.4] + D @ [1, 2, 3, 4] + rng.normal(size=n)
    beta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
    u = y - X @ beta
    full_bread = np.linalg.inv(X.T @ (X * w[:, None]))
    full = conley.vcov(X * (w * u)[:, None], full_bread, xy, 800.0)[:2, :2]
    scores, bread = conley.within_scores(Z, u, w, fire)
    np.testing.assert_allclose(conley.vcov(scores, bread, xy, 800.0), full, rtol=1e-9)
