"""Conley (1999) spatial standard errors with a product Bartlett kernel.

Hand-coded, because fixest's vcov_conley (0.14.2) uses a uniform kernel.

Pair weight for points i and j, c the cutoff in metres (EPSG:3310):
    K_ij = (1 - |dx|/c)(1 - |dy|/c)   when |dx| < c and |dy| < c, else 0.
A product of one-dimensional Bartlett weights is positive semi-definite, so no
variance can come out negative; a circular weight 1 - d/c is not in two
dimensions (decided before the first analysis was run). Each vegetation group
has its own cutoff, and a pair whose points are in different groups gets
weight 0, which keeps the guarantee (also decided then). Only pairs inside the cutoff square are visited,
found with a KD-tree.

Variance: V = bread [sum_i s_i s_i' + sum_{i<j} K_ij (s_i s_j' + s_j s_i')] bread,
scores s_i = w_i x_i u_i, bread = (X'WX)^-1, no small-sample factor, compared
with the normal distribution (decided before the first analysis was run).

References (docs/references_checked.md):
  Conley, T. G. (1999). GMM estimation with cross sectional dependence. Journal of
    Econometrics, 92(1), 1–45. https://doi.org/10.1016/S0304-4076(98)00084-0
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def kernel_pairs(xy, cutoff, groups=None):
    """Pairs i < j with a positive weight: arrays i, j, K_ij. cutoff is one
    number, or a dict group -> cutoff when groups is given."""
    xy = np.asarray(xy, dtype=float)
    if groups is None:
        groups = np.zeros(len(xy), dtype=int)
        cutoff = {0: cutoff}
    groups = np.asarray(groups)
    parts = []
    for g, c in cutoff.items():
        rows = np.flatnonzero(groups == g)
        pairs = cKDTree(xy[rows]).query_pairs(c, p=np.inf, output_type="ndarray")
        if len(pairs) == 0:
            continue
        i, j = rows[pairs[:, 0]], rows[pairs[:, 1]]
        dx = np.abs(xy[i, 0] - xy[j, 0])
        dy = np.abs(xy[i, 1] - xy[j, 1])
        k = np.clip(1 - dx / c, 0, None) * np.clip(1 - dy / c, 0, None)
        keep = k > 0
        parts.append((i[keep], j[keep], k[keep]))
    if not parts:
        return np.array([], int), np.array([], int), np.array([])
    return tuple(np.concatenate(a) for a in zip(*parts))


def meat(scores, i, j, k):
    scores = np.asarray(scores, dtype=float)
    cross = scores[i].T @ (scores[j] * k[:, None])
    return scores.T @ scores + cross + cross.T


def vcov(scores, bread, xy, cutoff, groups=None):
    i, j, k = kernel_pairs(xy, cutoff, groups)
    return bread @ meat(scores, i, j, k) @ bread


def within_scores(Z, u, w, fire):
    """Scores and bread for covariates Z in a weighted regression with one
    dummy per fire (Frisch-Waugh-Lovell): Z minus its weighted mean in each
    fire, scores w_i z~_i u_i, bread (Z~'WZ~)^-1."""
    Z = np.asarray(Z, dtype=float)
    w = np.asarray(w, dtype=float)
    frame = pd.DataFrame(Z * w[:, None])
    means = (frame.groupby(np.asarray(fire)).transform("sum").to_numpy()
             / pd.Series(w).groupby(np.asarray(fire)).transform("sum").to_numpy()[:, None])
    Zt = Z - means
    return Zt * (w * np.asarray(u))[:, None], np.linalg.inv(Zt.T @ (Zt * w[:, None]))
