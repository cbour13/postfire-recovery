"""The slow label (decided before any analysis result; settled in the model questions).

Slow = RI at year 3 below a cutoff that best predicts "not recovered by year
15" in the older fires, one cutoff per vegetation group.

Tuning sample: older-fire points with an observed year-3 RI and a settled
year-15 status. Positive = not recovered by 15; spans_15 counts as not
recovered, as in H4's main (upper-bound) run; censored_before_15 is left out
and represented through the weights. Gap-censored points are left out.
Weight = area x the censoring weight at the summer that settled the point's
status (h4.py; analysis/survival.settling_summer).

For each cutoff c on GRID (-1.00 to 1.20 by 0.01; the first model run used
GRID_V1, 0.00 to 1.20, which cut the lower-cutoff rule off at 0 in some
shrubland folds and draws), a point is predicted slow
when ri_y3 < c, and
  J(c) = weighted sensitivity + weighted specificity - 1
       = TP(c) / P - FP(c) / N
with TP, FP the positive and negative weight predicted slow and P, N the
total positive and negative weight (Youden's J).

One-SE rule: SE = SD over 199 cluster-bootstrap draws (seed 42) of J at the
best cutoff, the draws resampling the group's older clusters with statuses
and weights fixed. Among cutoffs with J >= J(best) - SE, take the lowest.

Clusters and copies: in a re-pooling bootstrap draw a cluster drawn k times
counts k times in J and is k separate units in the SE draws.

References (docs/references_checked.md):
  Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). Classification and
    Regression Trees. Wadsworth.
  Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd
    ed.). Springer.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import bootstrap as bs  # noqa: E402
import h4  # noqa: E402
import survival as sv  # noqa: E402

GRID_V1 = np.round(np.arange(121) / 100, 2)
GRID = np.round(np.arange(-100, 121) / 100, 2)
N_DRAWS = 199
SEED = 42
HORIZON = 15


# ----------------------------------------------------------------- J

def weighted_youden(ri, positive, weight, cutoffs):
    """J at each cutoff (module docstring); NaN without both classes."""
    ri, positive, weight = (np.asarray(a, dtype=float) for a in (ri, positive, weight))
    below = ri[:, None] < np.asarray(cutoffs, dtype=float)[None, :]
    P = (weight * positive).sum()
    N = (weight * (1 - positive)).sum()
    if P <= 0 or N <= 0:
        return np.full(len(cutoffs), np.nan)
    tp = (below * (weight * positive)[:, None]).sum(axis=0)
    fp = (below * (weight * (1 - positive))[:, None]).sum(axis=0)
    return tp / P - fp / N


@dataclass
class ClusterSums:
    clusters: np.ndarray     # sorted cluster labels
    tp: np.ndarray           # n_clusters x n_cutoffs: positive weight predicted slow
    fp: np.ndarray           # n_clusters x n_cutoffs: negative weight predicted slow
    p: np.ndarray            # n_clusters: positive weight
    n: np.ndarray            # n_clusters: negative weight


def cluster_sums(ri, positive, weight, cluster, cutoffs):
    """Each cluster's weighted sums, so J for any cluster counts is a matrix product."""
    ri, positive, weight = (np.asarray(a, dtype=float) for a in (ri, positive, weight))
    labels, code = np.unique(np.asarray(cluster), return_inverse=True)
    below = ri[:, None] < np.asarray(cutoffs, dtype=float)[None, :]
    pos_w, neg_w = weight * positive, weight * (1 - positive)
    k = len(labels)
    tp = np.zeros((k, below.shape[1]))
    fp = np.zeros((k, below.shape[1]))
    for c in range(k):
        m = code == c
        tp[c] = (below[m] * pos_w[m, None]).sum(axis=0)
        fp[c] = (below[m] * neg_w[m, None]).sum(axis=0)
    return ClusterSums(labels, tp, fp, np.bincount(code, pos_w, k), np.bincount(code, neg_w, k))


def youden_from_counts(sums, counts):
    """J per row of counts (n_draws x n_clusters: times each cluster counts);
    NaN in a row without both classes."""
    counts = np.atleast_2d(np.asarray(counts, dtype=float))
    P, N = counts @ sums.p, counts @ sums.n
    with np.errstate(invalid="ignore", divide="ignore"):
        j = (counts @ sums.tp) / P[:, None] - (counts @ sums.fp) / N[:, None]
    j[(P <= 0) | (N <= 0)] = np.nan
    return j


def draw_counts(positions, unit_cluster, n_clusters):
    """Times each cluster is drawn per row of unit positions (bs.draw_clusters)."""
    positions = np.asarray(positions)
    rows = np.repeat(np.arange(positions.shape[0]), positions.shape[1])
    counts = np.zeros((positions.shape[0], n_clusters))
    np.add.at(counts, (rows, np.asarray(unit_cluster)[positions.ravel()]), 1)
    return counts


def one_se_choice(j, se):
    """(best index, chosen index): best is the first maximum of J; chosen is
    the lowest cutoff with J >= J(best) - SE."""
    if not np.isfinite(se):
        raise ValueError("the one-SE rule needs a finite SE")
    j = np.asarray(j, dtype=float)
    best = int(np.nanargmax(j))
    chosen = int(np.flatnonzero(j >= j[best] - se)[0])
    return best, chosen


def at_edge(cutoff, grid=GRID):
    return bool(np.isclose(cutoff, grid[0]) or np.isclose(cutoff, grid[-1]))


def tune_cutoff(ri, positive, weight, cluster, cutoffs=GRID, n_draws=N_DRAWS, seed=SEED,
                copies=None):
    """The cutoff for one vegetation group (module docstring).

    cluster: each point's cluster label. copies: cluster label -> times drawn
    (default once each). Returns the curve, the per-cutoff bootstrap SD (for
    the saved curve only), the best and chosen cutoffs and their J, the SE
    used, and the number of SE draws with an undefined J."""
    cutoffs = np.asarray(cutoffs, dtype=float)
    sums = cluster_sums(ri, positive, weight, cluster, cutoffs)
    k = np.array([1 if copies is None else int(copies[c]) for c in sums.clusters])
    curve = youden_from_counts(sums, k[None, :])[0]
    unit_cluster = np.repeat(np.arange(len(sums.clusters)), k)
    positions = bs.draw_clusters(len(unit_cluster), n_draws, seed)
    jb = youden_from_counts(sums, draw_counts(positions, unit_cluster, len(sums.clusters)))
    best = int(np.nanargmax(curve))
    se = float(np.nanstd(jb[:, best], ddof=1))
    best, chosen = one_se_choice(curve, se)
    return {"grid": cutoffs, "curve": curve, "se_curve": np.nanstd(jb, axis=0, ddof=1),
            "best_index": best, "best_cutoff": float(cutoffs[best]), "best_j": float(curve[best]),
            "se": se, "chosen_index": chosen, "chosen_cutoff": float(cutoffs[chosen]),
            "chosen_j": float(curve[chosen]), "n_undefined_draws": int(np.isnan(jb[:, best]).sum()),
            "n_units": len(unit_cluster), "n_points": len(np.asarray(ri)),
            "positive_weight_share": float(sums.p.sum() / (sums.p.sum() + sums.n.sum()))}


# ------------------------------------------------------------ the labels

def slow_labels(ri3, veg, cutoffs, labeled):
    """1.0 slow, 0.0 not, NaN for points without a label."""
    ri3 = np.asarray(ri3, dtype=float)
    c = np.array([cutoffs[v] for v in np.asarray(veg)], dtype=float)
    out = np.where(ri3 < c, 1.0, 0.0)
    out[~np.asarray(labeled, dtype=bool)] = np.nan
    return out


def tuning_weights(status, recovery_upper, ri15, tau15, obs_code, obs_year, area, C,
                   horizon=HORIZON):
    """keep, positive, weight, settle for every point (as h4.H4Data.build, at
    the upper bound, for all severities): keep marks a settled year-15 status;
    weight = area x C at the settling summer (0 where not kept).
    ri15: each point's observed RI at the horizon (NaN if none); tau15: its
    fire's threshold in the 11-15 bin; C: n x T censoring weights."""
    status = np.asarray(status, dtype=object)
    y_rec, keep = h4.outcome(status, "upper")
    n = len(status)
    codes = np.arange(n)
    rec_year = np.asarray(recovery_upper, dtype=int)
    ri15, tau15 = np.asarray(ri15, dtype=float), np.asarray(tau15, dtype=float)
    below = ~np.isnan(ri15) & (ri15 < tau15)
    next_rec = sv.next_observed(obs_code, obs_year, codes, rec_year)
    next15 = sv.next_observed(obs_code, obs_year, codes, np.full(n, horizon))
    settle = sv.settling_summer(keep & (y_rec == 1), rec_year, below, next_rec, next15, horizon)
    if np.any(settle[keep] < 1):
        raise ValueError("a tuning point has no settling summer")
    w = np.zeros(n)
    w[keep] = np.asarray(area, dtype=float)[keep] * np.asarray(C)[keep, settle[keep] - 1]
    if np.any(w[keep] <= 0):
        raise ValueError("a tuning point's settling summer has no censoring weight")
    return keep, 1 - y_rec, w, settle


def shrink_to_pool(tau_f, se_f, veg, tau_pool, sigma2):
    """A fire's own threshold shrunk toward a pool fitted elsewhere (the
    partial pooling of my written plan for the second round of analysis,
    kept outside the repository): w = sigma2 / (sigma2 + SE^2),
    tau = w tau_f + (1 - w) tau_pool[veg]. sigma2 missing or 0 gives the pool,
    as in bs.repool and partial_pool."""
    tau_f = np.asarray(tau_f, dtype=float)
    se2 = np.asarray(se_f, dtype=float) ** 2
    pool = np.array([tau_pool[v] for v in np.asarray(veg)], dtype=float)
    if not np.isfinite(sigma2) or sigma2 <= 0:
        return pool
    w = sigma2 / (sigma2 + se2)
    return w * tau_f + (1 - w) * pool
