"""Wild cluster restricted bootstrap (WCR) for one regression coefficient.

Hand-coded, because the wildboottest package (0.3.2) ignores regression
weights (its model.weights is "only a placeholder"), and stage 1 and H4 are
weighted. Checked against wildboottest on unweighted data in
tests/test_wild_bootstrap.py.

Test of beta_j = 0 with Webb weights, null imposed, and a CRV1 t-statistic
with the small-sample factor c = G/(G-1) x (N-1)/(N-k):
  1. restricted fit (column j dropped): fitted values and residuals u~
  2. draw b: y* = restricted fit + v_gb u~ (one Webb weight per cluster g);
     refit the full model; t*_b = beta*_j / its CRV1 SE
  3. two-sided p = share of draws with |t*_b| > |t|
Observation weights enter as weighted least squares: y and X are scaled by
sqrt(weight) and the scaled data are fitted by ordinary least squares.

Step 2 is computed without refitting. With A = (X'X)^-1, a_j its row j and
s_g = X_g'u~_g, beta*_b = beta~ + A S_b where S_b = sum_g v_gb s_g, and
cluster g's contribution to the CRV1 variance of beta*_j is
  q_gb = a_j'X_g'u*_g = v_gb (a_j's_g) - (a_j'X_g'X_g A) S_b.
The test checks this against refitting in every draw.

References (docs/references_checked.md):
  Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for
    inference with clustered errors. The Review of Economics and Statistics, 90(3), 414–427.
    https://doi.org/10.1162/rest.90.3.414
  Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian
    Journal of Economics, 56(3), 839–858. (First circulated as Queen's Economics Department
    Working Paper 1315, 2014.)
"""
import numpy as np

WEBB_VALUES = np.concatenate([-np.sqrt(np.array([3, 2, 1]) / 2), np.sqrt(np.array([1, 2, 3]) / 2)])


def webb_weights(n_clusters, n_draws, rng):
    """n_clusters x n_draws Webb weights (six values, each with probability 1/6),
    drawn in the same layout as wildboottest."""
    return rng.choice(WEBB_VALUES, size=n_clusters * n_draws, replace=True).reshape(
        n_clusters, n_draws)


def _cluster_sums(values, pos, n_clusters):
    out = np.zeros((n_clusters, values.shape[1]))
    np.add.at(out, pos, values)
    return out


def wcr_test(y, X, cluster, j, weights=None, n_draws=9999, seed=42, v=None):
    """WCR p-value for coefficient j. Returns t, p, the bootstrap t's, beta_j
    and its CRV1 SE. v (clusters x draws) overrides the drawn weights."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if weights is not None:
        s = np.sqrt(np.asarray(weights, dtype=float))
        y, X = y * s, X * s[:, None]
    ids = np.unique(cluster)
    pos = np.searchsorted(ids, np.asarray(cluster))
    G, (N, k) = len(ids), X.shape
    c = G / (G - 1) * (N - 1) / (N - k)
    A = np.linalg.inv(X.T @ X)
    a_j = A[j]

    beta = A @ (X.T @ y)
    scores = _cluster_sums(X * (y - X @ beta)[:, None], pos, G)
    se = np.sqrt(c * ((scores @ a_j) ** 2).sum())
    t = beta[j] / se

    Xr = np.delete(X, j, axis=1)
    beta_r, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    resid_r = y - Xr @ beta_r
    s_r = _cluster_sums(X * resid_r[:, None], pos, G)          # G x k

    if v is None:
        v = webb_weights(G, n_draws, np.random.default_rng(seed))
    S = s_r.T @ v                                              # k x B
    numer = a_j @ S
    alpha = s_r @ a_j                                          # G
    M = _cluster_sums(X * (X @ a_j)[:, None], pos, G) @ A      # G x k: a_j'X_g'X_g A
    q = v * alpha[:, None] - M @ S
    t_boot = numer / np.sqrt(c * (q ** 2).sum(axis=0))
    return {"t": t, "p": float(np.mean(np.abs(t_boot) > abs(t))), "t_boot": t_boot,
            "beta": beta[j], "se": se}
