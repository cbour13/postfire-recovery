"""Weighted complementary log-log regression, CR1 cluster variance and the
joint Wald F test (analysis/hazard.py; Part 4C step 2).

Model: P(recover at t | at risk at t) = 1 - exp(-exp(x'beta)), fitted by
weighted maximum likelihood (IRLS). exp(beta_k) is a hazard ratio.
CR1: V = c B (sum_g s_g s_g') B, B = inverse expected information,
s_g = cluster g's summed weighted scores, c = G/(G-1) x (N-1)/(N-K).
Joint test of R beta = 0 (q rows): F = beta'R'(R V R')^-1 R beta / q against
F(q, G - 1).

Hand-worked answers:
  1. Saturated: with only group dummies, each group's fitted probability is its
     weighted mean of y, so beta_g = log(-log(1 - p_g)).
     Group 0: y = (1, 0, 0, 1), w = (1, 2, 1, 1): p = 2/5.
     Group 1: y = (0, 1, 0), w = (1, 1, 2): p = 1/4.
  2. Wald F: beta = (1, 2), V = diag(1, 4), both coefficients tested:
     W = 1 + 1 = 2, F = 1, and P(F(2, d) > f) = (1 + 2 f / d)^(-d/2), so with
     G - 1 = d = 10: p = 1.2^-5.
Independent answers: statsmodels' GLM (binomial, cloglog link, frequency
weights) for the coefficients; R's glm with sandwich::vcovCL (HC1, cluster
adjustment) for the CR1 variance.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import hazard  # noqa: E402


def test_saturated_model_is_the_weighted_group_share():
    y = np.array([1, 0, 0, 1, 0, 1, 0], dtype=float)
    w = np.array([1, 2, 1, 1, 1, 1, 2], dtype=float)
    g = np.array([0, 0, 0, 0, 1, 1, 1])
    X = np.column_stack([g == 0, g == 1]).astype(float)
    beta = hazard.fit_cloglog(X, y, w)
    assert beta == pytest.approx([np.log(-np.log(1 - 2 / 5)), np.log(-np.log(1 - 1 / 4))],
                                 rel=1e-9)


def test_wald_f_hand_answer():
    out = hazard.wald_f(np.array([1.0, 2.0]), np.diag([1.0, 4.0]), [0, 1], df2=10)
    assert out["F"] == pytest.approx(1.0)
    assert out["p"] == pytest.approx(1.2 ** -5, rel=1e-10)


def random_data(seed=5, n_clusters=14, n=3000):
    rng = np.random.default_rng(seed)
    cl = rng.integers(0, n_clusters, n)
    x1 = rng.normal(size=n)
    x2 = rng.integers(0, 2, n).astype(float)
    shock = rng.normal(scale=0.4, size=n_clusters)[cl]
    p = 1 - np.exp(-np.exp(-1.5 + 0.4 * x1 - 0.6 * x2 + shock))
    y = (rng.random(n) < p).astype(float)
    w = rng.uniform(0.3, 4.0, n)
    X = np.column_stack([np.ones(n), x1, x2])
    return X, y, w, cl


def test_coefficients_match_statsmodels():
    import statsmodels.api as sm
    X, y, w, _ = random_data()
    ours = hazard.fit_cloglog(X, y, w)
    fam = sm.families.Binomial(link=sm.families.links.CLogLog())
    theirs = sm.GLM(y, X, family=fam, freq_weights=w).fit(tol=1e-12).params
    assert ours == pytest.approx(theirs, abs=1e-7)


def _r_ready():
    if shutil.which("Rscript") is None:
        return False
    check = subprocess.run(["Rscript", "-e", "library(sandwich)"], capture_output=True)
    return check.returncode == 0


@pytest.mark.skipif(not _r_ready(), reason="Rscript with sandwich not available")
def test_cr1_matches_r_sandwich(tmp_path):
    X, y, w, cl = random_data()
    beta = hazard.fit_cloglog(X, y, w)
    V = hazard.cluster_vcov(X, y, w, beta, cl)
    d = pd.DataFrame({"y": y, "w": w, "cl": cl, "x1": X[:, 1], "x2": X[:, 2]})
    r_beta, r_vcov = hazard.r_check(d, ["x1", "x2"], tmp_path)
    np.testing.assert_allclose(beta, r_beta, atol=1e-7)
    np.testing.assert_allclose(V, r_vcov, rtol=1e-6, atol=1e-12)


def test_cluster_vcov_small_sample_factor():
    """With one row per cluster CR1 is the HC1 sandwich: scaling every
    weight by 2 leaves beta unchanged, halves the bread and quadruples the
    meat, so V is unchanged (N, K and G stay the same)."""
    X, y, w, _ = random_data(n=400)
    cl = np.arange(len(y))
    b1 = hazard.fit_cloglog(X, y, w)
    b2 = hazard.fit_cloglog(X, y, 2 * w)
    assert b1 == pytest.approx(b2, abs=1e-9)
    V1 = hazard.cluster_vcov(X, y, w, b1, cl)
    V2 = hazard.cluster_vcov(X, y, 2 * w, b2, cl)
    np.testing.assert_allclose(V1, V2, rtol=1e-8)
