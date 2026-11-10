"""Fold assignment (model/folds.py): one row per inference cluster, stratum =
fire group x vegetation group, a cluster mixing strata gets "mixed".

Toy: 12 clusters, 6 in stratum A and 6 in B, 6 folds. sklearn's greedy
StratifiedGroupKFold puts each new cluster in the fold where it least
unbalances the strata, so every fold gets exactly one A and one B.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import folds as fd  # noqa: E402


def test_cluster_strata():
    fires = pd.DataFrame({
        "cluster_id": ["c1", "c2", "c2", "c3", "c3"],
        "fire_group": ["older", "recent", "recent", "recent", "recent"],
        "veg_group": ["forest", "forest", "shrubland", "forest", "forest"],
    })
    s = fd.cluster_strata(fires)
    assert s.to_dict() == {"c1": "older/forest", "c2": "mixed", "c3": "recent/forest"}


def toy_strata():
    return pd.Series(["A"] * 6 + ["B"] * 6, index=[f"k{i:02d}" for i in range(12)])


def test_each_fold_gets_one_of_each_stratum():
    strata = toy_strata()
    for seed in (42, 43):
        fold = fd.assign_folds(strata, 6, seed)
        assert sorted(fold.index) == sorted(strata.index)
        table = pd.crosstab(fold, strata)
        assert (table == 1).all().all()


def test_outer_folds_repeats_and_determinism():
    strata = toy_strata()
    f = fd.outer_folds(strata, n_splits=6, seeds=(42, 43, 44))
    assert list(f.columns) == ["repeat", "seed", "cluster_id", "stratum", "fold"]
    assert f.groupby("repeat")["cluster_id"].nunique().tolist() == [12, 12, 12]
    assert f.groupby(["repeat", "cluster_id"]).size().eq(1).all()
    again = fd.outer_folds(strata, n_splits=6, seeds=(42, 43, 44))
    pd.testing.assert_frame_equal(f, again)
    # different seeds give different assignments
    a = f[f["repeat"] == 0].set_index("cluster_id")["fold"]
    b = f[f["repeat"] == 1].set_index("cluster_id")["fold"]
    assert not a.equals(b)


def test_point_splits_keep_clusters_whole():
    strata = toy_strata()
    point_cluster = np.repeat(strata.index.to_numpy(), 3)
    splits = fd.point_splits(point_cluster, strata, 3, 42)
    seen = np.zeros(len(point_cluster), dtype=int)
    for train, val in splits:
        assert set(point_cluster[train]).isdisjoint(point_cluster[val])
        seen[val] += 1
    assert (seen == 1).all()


def test_random_point_folds():
    # plain KFold on points: every point once, sizes 4, 4, 3, 3, 3 for 17 points
    from sklearn.model_selection import KFold
    fold = fd.random_point_folds(17, 5, 42)
    assert sorted(np.bincount(fold).tolist()) == [3, 3, 3, 4, 4]
    expect = np.empty(17, dtype=int)
    for k, (_, test) in enumerate(KFold(5, shuffle=True, random_state=42).split(np.zeros(17))):
        expect[test] = k
    np.testing.assert_array_equal(fold, expect)
    splits = fd.random_point_splits(17, 5, 42)
    seen = np.zeros(17, dtype=int)
    for train, val in splits:
        assert len(train) + len(val) == 17
        seen[val] += 1
    assert (seen == 1).all()
