"""The weighted wild cluster restricted bootstrap (analysis/wild_bootstrap.py)
against brute-force weighted refits, written from the textbook recipe
(Cameron, Gelbach and Miller 2008) without the module's algebra
(adapted from the independent check made in the review of the first
analysis):
  1. weighted least squares of y on X without column j (beta_j = 0 imposed):
     fitted values f, residuals r
  2. each draw: one Webb weight v_g per cluster, y* = f + v_g r, weighted
     least squares of y* on the full X, t* = b*_j / its CRV1 SE (weighted
     scores w_i x_i e_i summed by cluster, factor G/(G-1) (N-1)/(N-k))
  3. p = share of draws with |t*| > |t|
Designs: fire fixed effects nested in clusters (the first three fires share
a cluster, the next two another, as in the 36 fires / 33 clusters), weights
varying inside fires; and H4's linear probability model (intercept and a
forest indicator) clustered by 18 fires.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import wild_bootstrap as wb  # noqa: E402


def wls(y, X, w):
    XtW = X.T * w
    return np.linalg.solve(XtW @ X, XtW @ y), np.linalg.inv(XtW @ X)


def crv1_se(X, w, e, cl, bread, j):
    labels = np.unique(cl)
    G, (N, k) = len(labels), X.shape
    meat = np.zeros((k, k))
    for g in labels:
        m = cl == g
        s = (X[m] * (w[m] * e[m])[:, None]).sum(axis=0)
        meat += np.outer(s, s)
    V = G / (G - 1) * (N - 1) / (N - k) * bread @ meat @ bread
    return np.sqrt(V[j, j])


def brute_force(y, X, w, cl, j, V):
    beta, bread = wls(y, X, w)
    t = beta[j] / crv1_se(X, w, y - X @ beta, cl, bread, j)
    Xr = np.delete(X, j, axis=1)
    br, _ = wls(y, Xr, w)
    f, r = Xr @ br, y - Xr @ br
    pos = np.searchsorted(np.unique(cl), cl)
    t_boot = np.empty(V.shape[1])
    for b in range(V.shape[1]):
        ys = f + V[pos, b] * r
        bs, _ = wls(ys, X, w)
        t_boot[b] = bs[j] / crv1_se(X, w, ys - X @ bs, cl, bread, j)
    return t, t_boot


def fixed_effects_data(seed, effect, n_fires=14, n_clusters=11):
    rng = np.random.default_rng(seed)
    fire_cluster = np.r_[0, 0, 0, 1, 1, np.arange(2, n_clusters)]
    fire = np.repeat(np.arange(n_fires), rng.integers(10, 30, n_fires))
    cl = fire_cluster[fire]
    n = len(fire)
    sev4 = (rng.random(n) < 0.3).astype(float)
    x2 = rng.normal(size=n) + rng.normal(size=n_fires)[fire]
    shock = rng.normal(scale=0.3, size=n_clusters)[cl]
    y = (rng.normal(size=n_fires)[fire] + (effect + shock) * sev4 + 0.1 * x2
         + rng.normal(size=n) * (1 + sev4))
    D = (fire[:, None] == np.arange(n_fires)[None, :]).astype(float)
    X = np.column_stack([sev4, x2, D])
    w = rng.uniform(0.5, 2.5, n) * np.where(sev4 > 0, 1.3, 1.0)
    return y, X, w, cl


def lpm_data(seed):
    rng = np.random.default_rng(seed)
    forest_fire = np.r_[np.ones(9), np.zeros(9)]
    fire = np.repeat(np.arange(18), rng.integers(20, 60, 18))
    p_fire = np.clip(0.6 + rng.normal(scale=0.2, size=18) - 0.15 * forest_fire, 0.05, 0.95)
    y = (rng.random(len(fire)) < p_fire[fire]).astype(float)
    X = np.column_stack([np.ones(len(fire)), forest_fire[fire]])
    return y, X, rng.uniform(0.2, 3.0, len(fire)), fire


CASES = [("fixed effects", 1, 0.0, 0), ("fixed effects", 2, 0.3, 0),
         ("fixed effects", 3, 0.6, 1), ("lpm", 4, None, 1), ("lpm", 5, None, 1)]


@pytest.mark.parametrize("design,seed,effect,j", CASES)
def test_weighted_bootstrap_equals_brute_force_refits(design, seed, effect, j):
    y, X, w, cl = fixed_effects_data(seed, effect) if design == "fixed effects" else lpm_data(seed)
    G = len(np.unique(cl))
    V = wb.webb_weights(G, 99, np.random.default_rng(42))
    t, t_boot = brute_force(y, X, w, cl, j, V)
    ours = wb.wcr_test(y, X, cl, j, weights=w, v=V)
    assert ours["t"] == pytest.approx(t, rel=1e-10)
    np.testing.assert_allclose(ours["t_boot"], t_boot, rtol=0, atol=1e-9)
    assert ours["p"] == np.mean(np.abs(t_boot) > abs(t))


def test_weights_matter():
    """Doubling a subset of weights changes the bootstrap (the package this
    replaced ignored weights)."""
    y, X, w, cl = fixed_effects_data(2, 0.3)
    V = wb.webb_weights(len(np.unique(cl)), 99, np.random.default_rng(42))
    a = wb.wcr_test(y, X, cl, 0, weights=w, v=V)
    w2 = w * np.where(np.arange(len(w)) % 3 == 0, 2.0, 1.0)
    b = wb.wcr_test(y, X, cl, 0, weights=w2, v=V)
    _, t_boot = brute_force(y, X, w2, cl, 0, V)
    assert not np.allclose(a["t_boot"], b["t_boot"])
    np.testing.assert_allclose(b["t_boot"], t_boot, rtol=0, atol=1e-9)
