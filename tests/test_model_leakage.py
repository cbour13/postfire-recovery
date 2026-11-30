"""No test fire's data touches its fold's cutoffs, thresholds or tuning.

Each test changes everything the test fires carry (features, labels,
weights; on the warehouse also their controls, own thresholds, summers,
year-3 RI, censoring events and area) and checks that the fold's training
side comes out identical. A positive control changes a training fire the
same way and checks that something does move, so the test can't pass by
ignoring every input.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import fit  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
needs_warehouse = pytest.mark.skipif(not WAREHOUSE.exists(), reason="warehouse not built")


def toy_fold(seed=0):
    rng = np.random.default_rng(seed)
    clusters = np.array([f"k{i:02d}" for i in range(14)])
    strata = pd.Series(["A"] * 7 + ["B"] * 7, index=clusters)
    cluster = np.repeat(clusters, 30)
    fire = cluster.copy()
    n = len(cluster)
    X = rng.normal(size=(n, len(fit.FEATURES_A)))
    y = (X[:, 0] + rng.normal(size=n) > 0.3).astype(float)
    w = rng.uniform(0.5, 2, n)
    test = np.isin(cluster, ["k00", "k07"])
    return X, y, w, fire, cluster, strata, ~test, test


def run(X, y, w, fire, cluster, strata, train, test, name, candidates=None):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):          # tiny data: threads only add overhead
        return fit.run_outer_fold(name, X, y, w, fire, cluster, strata, train, test,
                                  candidates=candidates)


@pytest.mark.parametrize("name,candidates", [
    ("logistic_l2", None),
    ("hgb", None),                      # the full grid in use (72 settings)
    ("hgb", [dict(max_iter=20, max_leaf_nodes=7, min_samples_leaf=20, l2_regularization=0.0,
                  learning_rate=0.1),
             dict(max_iter=40, max_leaf_nodes=7, min_samples_leaf=20, l2_regularization=0.0,
                  learning_rate=0.1)]),
])
def test_model_fold_ignores_test_points(name, candidates):
    X, y, w, fire, cluster, strata, train, test = toy_fold()
    base = run(X, y, w, fire, cluster, strata, train, test, name, candidates)
    X2, y2, w2 = X.copy(), y.copy(), w.copy()
    X2[test] = X2[test] * -3 + 5
    y2[test] = 1 - y2[test]
    w2[test] = w2[test] * 9
    pert = run(X2, y2, w2, fire, cluster, strata, train, test, name, candidates)
    assert pert["best"] == base["best"]
    pd.testing.assert_frame_equal(pert["tuning"], base["tuning"])
    np.testing.assert_array_equal(pert["p_train"], base["p_train"])
    # positive control: change one training cluster and the tuning moves
    tr1 = cluster == "k01"
    X3, y3 = X.copy(), y.copy()
    X3[tr1] = X3[tr1] * -3 + 5
    y3[tr1] = 1 - y3[tr1]
    ctrl = run(X3, y3, w, fire, cluster, strata, train, test, name, candidates)
    assert not np.array_equal(ctrl["p_train"], base["p_train"])


def _perturb(eng, fires, con):
    """Change everything these fires carry, in place."""
    e = eng.engine
    e.control_ri.loc[e.control_ri["event_id"].isin(fires), "ri"] += 0.3
    ft = e.fire_thresholds["event_id"].isin(fires)
    e.fire_thresholds.loc[ft, "tau_f"] += 0.2
    e.fire_thresholds.loc[ft, "se_f"] *= 3
    ids = ", ".join(f"'{f}'" for f in fires)
    con.execute(f"UPDATE bs_summers SET ri = ri + 0.5 WHERE event_id IN ({ids})")
    pts_mask = np.isin(eng.fire, list(fires))
    for idx in eng.indices:
        r = eng.refit[idx]
        rows = np.isin(r.fire, list(fires))
        r.y = r.y.copy()
        r.y[rows] = 1 - r.y[rows]
        p = eng.pts[idx]
        obs = pts_mask[p.obs_code]
        p.obs_ri = p.obs_ri.copy()
        p.obs_ri[obs] += 0.5
        eng.ri3[idx] = p.ri_at(3)
        eng.ri15[idx] = p.ri_at(15)
        p.area = p.area.copy()
        p.area[pts_mask] *= 7


def _same(a, b, train_fires, eng):
    for idx in eng.indices:
        for veg in ("forest", "shrubland"):
            x, y = a.cutoffs[idx][veg], b.cutoffs[idx][veg]
            for key in ("best_cutoff", "se", "chosen_cutoff", "n_points"):
                assert x[key] == y[key], (idx, veg, key)
            np.testing.assert_array_equal(x["curve"], y["curve"])
        np.testing.assert_array_equal(a.train_weight[idx], b.train_weight[idx])
    pd.testing.assert_series_equal(a.own_tau.loc[sorted(train_fires)],
                                   b.own_tau.loc[sorted(train_fires)])


@needs_warehouse
def test_fold_labels_ignore_test_fires():
    import duckdb
    import label_engine as le
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng = le.LabelEngine(con, n_draws=49)
    fires = eng.fire_table
    older_forest = fires[(fires.fire_group == "older") & (fires.veg_group == "forest")].index
    older_shrub = fires[(fires.fire_group == "older") & (fires.veg_group == "shrubland")].index
    recent = fires[fires.fire_group == "recent"].index
    test_fires = [older_forest[0], older_shrub[0], recent[0]]
    train_fires = [f for f in fires.index if f not in test_fires]
    base = eng.fold(train_fires)
    assert set(base.own_tau.index) == set(fires.index)
    assert (base.train_weight["nbr"][np.isin(eng.fire, test_fires)] == 0).all()

    con2 = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng2 = le.LabelEngine(con2, n_draws=49)
    _perturb(eng2, test_fires, con2)
    _same(base, eng2.fold(train_fires), train_fires, eng)

    # positive control: the same change to a training older forest fire moves the cutoffs
    con3 = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng3 = le.LabelEngine(con3, n_draws=49)
    _perturb(eng3, [older_forest[1]], con3)
    ctrl = eng3.fold(train_fires)
    assert not np.array_equal(ctrl.cutoffs["nbr"]["forest"]["curve"],
                              base.cutoffs["nbr"]["forest"]["curve"])
    for c in (con, con2, con3):
        c.close()


@needs_warehouse
def test_random_fold_cutoffs_ignore_test_points():
    """The random 5-fold check tunes cutoffs on its training points only."""
    import duckdb
    import label_engine as le
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng = le.LabelEngine(con, indices=("nbr",), n_draws=49)
    rng = np.random.default_rng(0)
    test = rng.uniform(size=len(eng.fire)) < 0.2
    base = eng.full(point_mask=~test)
    p = eng.pts["nbr"]
    eng.ri3["nbr"] = np.where(test, eng.ri3["nbr"] + 0.5, eng.ri3["nbr"])
    p.area = np.where(test, p.area * 7, p.area)
    pert = eng.full(point_mask=~test)
    for veg in ("forest", "shrubland"):
        x, y = base.cutoffs["nbr"][veg], pert.cutoffs["nbr"][veg]
        for key in ("best_cutoff", "se", "chosen_cutoff", "n_points"):
            assert x[key] == y[key], (veg, key)
        np.testing.assert_array_equal(x["curve"], y["curve"])
    # positive control: the same change on training points moves the curve
    eng.ri3["nbr"] = np.where(~test, eng.ri3["nbr"] + 0.5, eng.ri3["nbr"])
    ctrl = eng.full(point_mask=~test)
    assert not np.array_equal(ctrl.cutoffs["nbr"]["forest"]["curve"],
                              base.cutoffs["nbr"]["forest"]["curve"])
    con.close()


# ---- The model validation (docs/model_spec.md, section 9): the fold packs of
# model/validate_v2.py. Changing everything the held-out fires carry leaves
# every training-side array identical, for all four labels: the training
# labels and weights, and each inner split's labels, fitting weights and
# scoring weights (all on training fires). The held-out side does change. A
# positive control changes a training fire the same way and the training side
# moves. The fits read only these arrays and the design rows of the points
# they are given (tests/test_model_v2.py), and never the outcome sample.

@needs_warehouse
def test_fold_pack_ignores_held_out_fires():
    import duckdb
    import compare_models as cm
    import label_engine as le
    import validate_v2 as v2
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng = le.LabelEngine(con, n_draws=49)
    strata, F = cm.make_folds(eng)
    test_fires = sorted(set(F[(F["repeat"] == 0) & (F["fold"] == 0)]["event_id"]))
    base = v2.build_pack(eng, strata, 0, 0, test_fires)

    con2 = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng2 = le.LabelEngine(con2, n_draws=49)
    _perturb(eng2, test_fires, con2)
    pert = v2.build_pack(eng2, strata, 0, 0, test_fires, with_outcome=False)

    def training_side_equal(a, b):
        same = True
        for label in v2.LABELS:
            x, y = a["labels"][label], b["labels"][label]
            tr = x["train"]
            same &= np.array_equal(x["train"], y["train"]) and np.array_equal(x["test"], y["test"])
            same &= np.array_equal(x["y"][tr], y["y"][tr]) and np.array_equal(x["w_train"][tr], y["w_train"][tr])
            for key in ("inner", "inner_registered"):
                for s, t in zip(x[key], y[key]):
                    same &= np.array_equal(s["tr"], t["tr"]) and np.array_equal(s["va"], t["va"])
                    both = np.concatenate([s["tr"], s["va"]])
                    same &= np.array_equal(s["y"][both], t["y"][both])
                    same &= np.array_equal(s["w_fit"][s["tr"]], t["w_fit"][s["tr"]])
                    same &= np.array_equal(s["w_score"][s["va"]], t["w_score"][s["va"]])
        return bool(same)

    assert training_side_equal(base, pert)
    te = base["labels"]["main"]["test"]
    assert not np.array_equal(base["labels"]["main"]["w_test"][te], pert["labels"]["main"]["w_test"][te])
    assert not np.array_equal(base["labels"]["main"]["y"][te], pert["labels"]["main"]["y"][te])

    # positive control: the same change to a training older forest fire moves the training side
    fires = eng.fire_table
    train_older_forest = [f for f in fires[(fires.fire_group == "older") & (fires.veg_group == "forest")].index
                          if f not in test_fires]
    con3 = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng3 = le.LabelEngine(con3, n_draws=49)
    _perturb(eng3, train_older_forest[:1], con3)
    assert not training_side_equal(base, v2.build_pack(eng3, strata, 0, 0, test_fires, with_outcome=False))
    for c in (con, con2, con3):
        c.close()
