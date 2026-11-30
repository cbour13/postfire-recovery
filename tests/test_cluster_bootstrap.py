"""The fire-cluster bootstrap engine (analysis/bootstrap.py; decided before any
analysis result).

Clusters are resampled with replacement. A cluster drawn twice counts twice
everywhere: its fires' control-summers count twice in their vegetation
group's pooled threshold, and its fires' tau_f and SE_f count twice in the
between-fire variance. Each fire's own tau_f and SE_f are read once and reused.

Pooling rule (sql/intermediate_models.partial_pool, after the methods check of
the warehouse rules), per index and years-since-fire bin:
  tau_pool[g]    weighted 10th percentile of group g's control-summers, each
                 weighted by its control weight times its fire's copies
  sigma2_between sum over copies of (tau_f - its group's mean)^2 / (n - groups)
                 - mean over copies of SE_f^2, floored at 0
  w_f            sigma2_between / (sigma2_between + SE_f^2)
  tau_pooled     w_f tau_f + (1 - w_f) tau_pool[g]
When a bin holds no more distinct fires than vegetation groups, sigma2_between
and w_f are missing and every fire keeps its group's pool.

Toy data, index nbr, bin 1-5. Control-summers (RI, weight):
  F1 forest: (0.50, 1), (0.90, 3)      tau_f 0.50, SE_f 0.05
  F2 forest: (0.60, 1), (0.95, 3)      tau_f 0.60, SE_f 0.03
  S1 shrub:  (0.30, 1), (0.70, 3)      tau_f 0.30, SE_f 0.05
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import bootstrap as bs  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"


def toy_controls():
    rows = [("F1", "forest", 0.50, 1.0), ("F1", "forest", 0.90, 3.0),
            ("F2", "forest", 0.60, 1.0), ("F2", "forest", 0.95, 3.0),
            ("S1", "shrubland", 0.30, 1.0), ("S1", "shrubland", 0.70, 3.0)]
    df = pd.DataFrame(rows, columns=["event_id", "veg_group", "ri", "weight"])
    return df.assign(idx="nbr", bin="1-5")


def toy_fire_thresholds():
    return pd.DataFrame({"event_id": ["F1", "F2", "S1"],
                         "veg_group": ["forest", "forest", "shrubland"],
                         "idx": "nbr", "bin": "1-5",
                         "tau_f": [0.50, 0.60, 0.30], "se_f": [0.05, 0.03, 0.05]})


def by_fire(table):
    return table.set_index("event_id")


# ------------------------------------------------------------ re-pooling

def test_repool_each_fire_once():
    """Copies 1, 1, 1.
    Forest pool: values 0.50 (w 1), 0.60 (1), 0.90 (3), 0.95 (3), total 8;
      cumulative share at 0.50 is 1/8 = 0.125 >= 0.10, so tau_pool = 0.50.
    Shrub pool: 0.30 (1/4 >= 0.10), so 0.30.
    sigma2: forest mean 0.55, squares 0.0025 + 0.0025; shrub 0; over n - 2 = 1
      gives 0.005. Mean SE^2 = (0.0025 + 0.0009 + 0.0025) / 3 = 0.0059 / 3.
      sigma2 = 0.005 - 0.0059 / 3 = 0.0091 / 3 = 91 / 30000.
    w_F1 = 91 / (91 + 75), w_F2 = 91 / (91 + 27), w_S1 = 91 / 166
      (SE^2 0.0025 = 75 / 30000, 0.0009 = 27 / 30000).
    tau_pooled: F1 0.50 (own value and pool are both 0.50);
      F2 = (91 * 0.60 + 27 * 0.50) / 118 = 68.1 / 118; S1 0.30.
    """
    out, undefined = bs.repool(toy_fire_thresholds(), toy_controls(),
                               pd.Series({"F1": 1, "F2": 1, "S1": 1}))
    assert undefined == []
    t = by_fire(out)
    assert len(out) == 3
    assert t.loc["F1", "tau_pool"] == pytest.approx(0.50)
    assert t.loc["F2", "tau_pool"] == pytest.approx(0.50)
    assert t.loc["S1", "tau_pool"] == pytest.approx(0.30)
    assert t["sigma2_between"].tolist() == pytest.approx([91 / 30000] * 3)
    assert t.loc["F1", "w_f"] == pytest.approx(91 / 166)
    assert t.loc["F2", "w_f"] == pytest.approx(91 / 118)
    assert t.loc["S1", "w_f"] == pytest.approx(91 / 166)
    assert t.loc["F1", "tau_pooled"] == pytest.approx(0.50)
    assert t.loc["F2", "tau_pooled"] == pytest.approx(68.1 / 118)
    assert t.loc["S1", "tau_pooled"] == pytest.approx(0.30)


def test_repool_duplicated_fire_counts_twice():
    """Copies F1 1, F2 2, S1 1 (F2's cluster drawn twice).
    Forest pool: F2's rows weigh double: 0.50 (1), 0.60 (2), 0.90 (3), 0.95 (6),
      total 12; cumulative share 1/12 at 0.50 (< 0.10), 3/12 at 0.60, so 0.60.
    sigma2 over the copies F1, F2, F2, S1: forest mean (0.5 + 0.6 + 0.6) / 3 =
      1.7 / 3; squares (0.2/3)^2 + 2 (0.1/3)^2 = 0.06 / 9 = 1/150; over
      n - 2 = 2 gives 1/300. Mean SE^2 = (0.0025 + 2 * 0.0009 + 0.0025) / 4 =
      0.0017. sigma2 = 1/300 - 0.0017 = (100 - 51) / 30000 = 49 / 30000.
    w_F1 = 49 / (49 + 75) = 49/124, w_F2 = 49 / (49 + 27) = 49/76, w_S1 = 49/124.
    tau_pooled: F1 = (49 * 0.50 + 75 * 0.60) / 124 = 69.5 / 124;
      F2 = 0.60 (own value and pool are both 0.60); S1 = 0.30.
    The output still has one row per fire.
    """
    out, undefined = bs.repool(toy_fire_thresholds(), toy_controls(),
                               pd.Series({"F1": 1, "F2": 2, "S1": 1}))
    assert undefined == []
    t = by_fire(out)
    assert len(out) == 3
    assert t.loc["F1", "tau_pool"] == pytest.approx(0.60)
    assert t.loc["S1", "tau_pool"] == pytest.approx(0.30)
    assert t["sigma2_between"].tolist() == pytest.approx([49 / 30000] * 3)
    assert t.loc["F1", "w_f"] == pytest.approx(49 / 124)
    assert t.loc["F2", "w_f"] == pytest.approx(49 / 76)
    assert t.loc["S1", "w_f"] == pytest.approx(49 / 124)
    assert t.loc["F1", "tau_pooled"] == pytest.approx(69.5 / 124)
    assert t.loc["F2", "tau_pooled"] == pytest.approx(0.60)
    assert t.loc["S1", "tau_pooled"] == pytest.approx(0.30)


def test_repool_ignores_fires_not_drawn():
    """F2 not drawn: the forest pool is F1's rows alone, 0.50 (1/4 >= 0.10)."""
    out, _ = bs.repool(toy_fire_thresholds(), toy_controls(), pd.Series({"F1": 1, "S1": 1}))
    assert sorted(out["event_id"]) == ["F1", "S1"]
    assert by_fire(out).loc["F1", "tau_pool"] == pytest.approx(0.50)


@pytest.mark.parametrize("copies", [{"F1": 1, "S1": 1}, {"F1": 2, "S1": 1}])
def test_repool_missing_variance(copies):
    """One distinct fire per vegetation group: no between-fire variance can be
    estimated, so sigma2_between and w_f are missing and each fire keeps its
    group's pool: forest 0.50 (F1's rows: 1/4 at 0.50), shrub 0.30. A fire
    drawn twice adds no second fire, so the bin is still undefined."""
    out, undefined = bs.repool(toy_fire_thresholds(), toy_controls(), pd.Series(copies))
    assert undefined == [("nbr", "1-5")]
    t = by_fire(out)
    assert t["sigma2_between"].isna().all()
    assert t["w_f"].isna().all()
    assert t.loc["F1", "tau_pooled"] == pytest.approx(0.50)
    assert t.loc["S1", "tau_pooled"] == pytest.approx(0.30)


# ------------------------------------------------------------ the draws

def test_fire_copies_from_clusters():
    """Clusters C1 = {A, B, C}, C2 = {D}, C3 = {E}. Drawing C1, C1, C3 gives
    A, B and C two copies each, E one, and D none (left out)."""
    fire_cluster = pd.Series({"A": "C1", "B": "C1", "C": "C1", "D": "C2", "E": "C3"})
    copies = bs.fire_copies(["C1", "C1", "C3"], fire_cluster)
    assert copies.sort_index().to_dict() == {"A": 2, "B": 2, "C": 2, "E": 1}


def test_same_seed_same_draws():
    a = bs.draw_clusters(33, n_draws=50, seed=42)
    b = bs.draw_clusters(33, n_draws=50, seed=42)
    c = bs.draw_clusters(33, n_draws=50, seed=43)
    assert a.shape == (50, 33)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.min() >= 0 and a.max() <= 32


def test_plain_bootstrap_same_seed_same_results():
    """The plain engine on a toy statistic (copies of fire A): the estimate uses
    every cluster once, and two runs with seed 42 agree draw for draw."""
    fire_cluster = pd.Series({"A": "C1", "B": "C1", "D": "C2", "E": "C3"})
    stat = lambda sample: {"copies_A": float(sample.copies.get("A", 0))}  # noqa: E731
    r1 = bs.run_plain(stat, fire_cluster, n_draws=40, seed=42)
    r2 = bs.run_plain(stat, fire_cluster, n_draws=40, seed=42)
    assert r1.estimate["copies_A"] == 1.0
    assert r1.draws.equals(r2.draws)
    assert len(r1.draws) == 40


# ------------------------------------------------------------ intervals

def test_percentile_intervals():
    """Draws 1, 2, ..., 999 at 95%. numpy's linear rule puts the 2.5th
    percentile at position 0.025 * 998 = 24.95 (between the 25th and 26th
    values, 25 and 26), so 25.95; the 97.5th at 0.975 * 998 = 973.05, so
    974.05. A missing draw is counted and left out."""
    draws = pd.DataFrame({"x": np.arange(1, 1000, dtype=float),
                          "y": np.r_[np.nan, np.arange(2, 1000, dtype=float)]})
    out = bs.percentile_intervals(draws, level=0.95)
    assert out.loc["x", "lower"] == pytest.approx(25.95)
    assert out.loc["x", "upper"] == pytest.approx(974.05)
    assert out.loc["x", "n_missing"] == 0
    assert out.loc["y", "n_missing"] == 1


# ------------------------------------------- the real warehouse (if built)

needs_warehouse = pytest.mark.skipif(not WAREHOUSE.exists(), reason="warehouse not built")


@pytest.fixture(scope="module")
def engine():
    import duckdb
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    yield bs.ClusterBootstrap(con)
    con.close()


@needs_warehouse
def test_original_sample_reproduces_warehouse_thresholds(engine):
    """Every fire once: re-pooling must give back int_thresholds_binned."""
    out, undefined = engine.repool(engine.all_fires_once())
    assert undefined == []
    day3 = engine.con.execute("SELECT * FROM int_thresholds_binned").df()
    merged = day3.merge(out, on=["event_id", "idx", "bin"], suffixes=("_day3", ""))
    assert len(merged) == len(day3) == len(out)
    for col in ["tau_pool", "sigma2_between", "w_f", "tau_pooled"]:
        assert np.allclose(merged[col], merged[f"{col}_day3"], rtol=0, atol=1e-12), col


@needs_warehouse
def test_original_sample_reproduces_warehouse_recovery(engine):
    """Every fire once, the warehouse's thresholds: the rule must give back
    int_recovery."""
    copies = engine.all_fires_once()
    thresholds, _ = engine.repool(copies)
    ours = engine.recovery(copies, thresholds).drop(columns=["event_id", "copies"])
    day3 = engine.con.execute("SELECT * FROM int_recovery ORDER BY point_id, idx").df()
    assert len(ours) == len(day3)
    pd.testing.assert_frame_equal(ours.reset_index(drop=True), day3[ours.columns],
                                  check_dtype=False)


# ------------------------------- draw isolation (after the review of the first analysis)

DRAW_VIEWS = ("rec_points", "rec_summers", "rec_thresholds", "bs_drawn", "rec_judged",
              "rec_observed", "rec_natural", "rec_result")


@needs_warehouse
def test_a_draw_leaves_no_views_for_the_next(engine):
    """After every draw (and after setup) none of the draw's views or
    registered inputs exist, so the next draw can't read them; each draw's
    outcome covers exactly its own fires."""
    import duckdb
    for name in DRAW_VIEWS:
        with pytest.raises(duckdb.CatalogException):
            engine.con.execute(f"SELECT * FROM {name} LIMIT 1")
    all_once = engine.all_fires_once()
    first, _ = engine.repool(all_once)
    out1 = engine.recovery(all_once, first)
    few = all_once.iloc[:3]
    second, _ = engine.repool(few)
    out2 = engine.recovery(few, second)
    assert set(out1["event_id"]) == set(all_once.index)
    assert set(out2["event_id"]) == set(few.index)
    for name in DRAW_VIEWS:
        with pytest.raises(duckdb.CatalogException):
            engine.con.execute(f"SELECT * FROM {name} LIMIT 1")
    ours = out2.drop(columns=["event_id", "copies"]).reset_index(drop=True)
    again = engine.recovery(few, second).drop(columns=["event_id", "copies"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(ours, again)
