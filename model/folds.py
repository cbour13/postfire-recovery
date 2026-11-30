"""Fold assignment (decided before any analysis result; settled in the model questions).

StratifiedGroupKFold on one row per inference cluster, so each fold holds
whole clusters and is balanced in clusters per stratum. Stratum = fire group
x vegetation group; a cluster whose fires fall in more than one stratum
(APPLE_ELDORADO) gets its own stratum, "mixed". Outer: 6 folds x 5 repeats,
seeds 42 to 46. Inner: 5 folds on a training set's clusters, seed 42.

Plain random K-fold on points (the check that ignores fires): KFold with
shuffling, 5 folds, seed 42, for the outer and the inner folds.

References (docs/references_checked.md):
  Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd
    ed.). Springer.
  Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine
    Learning Research, 12, 2825–2830.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold

OUTER_SPLITS = 6
SEEDS = (42, 43, 44, 45, 46)
INNER_SPLITS = 5
INNER_SEED = 42
RANDOM_SPLITS = 5
RANDOM_SEED = 42


def cluster_strata(fires):
    """fires: cluster_id, fire_group, veg_group (one row per fire) -> stratum per cluster."""
    s = fires["fire_group"] + "/" + fires["veg_group"]
    per = s.groupby(fires["cluster_id"]).agg(lambda v: v.iloc[0] if v.nunique() == 1 else "mixed")
    per.index.name = "cluster_id"
    return per.rename("stratum")


def assign_folds(strata, n_splits, seed):
    """Cluster -> fold (0 .. n_splits - 1); strata: cluster -> stratum."""
    strata = strata.sort_index()
    clusters = strata.index.to_numpy()
    fold = pd.Series(-1, index=strata.index, name="fold")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        # The one-cluster "mixed" stratum has fewer members than folds.
        warnings.filterwarnings("ignore", message="The least populated class")
        for k, (_, test) in enumerate(cv.split(np.zeros(len(clusters)), strata.to_numpy(),
                                               groups=clusters)):
            fold.iloc[test] = k
    return fold


def outer_folds(strata, n_splits=OUTER_SPLITS, seeds=SEEDS):
    rows = []
    for r, seed in enumerate(seeds):
        fold = assign_folds(strata, n_splits, seed)
        rows.append(pd.DataFrame({"repeat": r, "seed": seed, "cluster_id": fold.index,
                                  "stratum": strata.sort_index().to_numpy(),
                                  "fold": fold.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def point_splits(point_cluster, strata, n_splits=INNER_SPLITS, seed=INNER_SEED):
    """(train, validation) point positions for folds of the clusters present
    in point_cluster."""
    point_cluster = np.asarray(point_cluster)
    present = strata.loc[np.unique(point_cluster)]
    fold = assign_folds(present, n_splits, seed)
    pf = fold.reindex(point_cluster).to_numpy()
    return [(np.flatnonzero(pf != k), np.flatnonzero(pf == k)) for k in range(n_splits)]


def random_point_folds(n, n_splits=RANDOM_SPLITS, seed=RANDOM_SEED):
    """Fold (0 .. n_splits - 1) of each of n points, plain shuffled KFold."""
    fold = np.empty(n, dtype=int)
    for k, (_, test) in enumerate(KFold(n_splits, shuffle=True, random_state=seed)
                                  .split(np.zeros(n))):
        fold[test] = k
    return fold


def random_point_splits(n, n_splits=RANDOM_SPLITS, seed=RANDOM_SEED):
    """(train, validation) positions for random_point_folds."""
    fold = random_point_folds(n, n_splits, seed)
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(n_splits)]
