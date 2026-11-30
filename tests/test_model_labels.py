"""The slow label (model/labels.py): weighted Youden's J, the one-SE rule,
the cluster bootstrap behind its SE, the tuning weights and the
test-fire threshold for the own-threshold label.

Toy for J (ri, positive = not recovered by 15, weight):
  A 0.2 pos 2   B 0.4 pos 1   C 0.5 neg 1   D 0.7 pos 1   E 0.8 neg 3
  positive weight 4, negative weight 4; slow = ri < cutoff
  cutoff 0.10: none slow                      sens 0,   FP 0   -> J 0
  cutoff 0.30: A                              sens 2/4, FP 0   -> J 0.5
  cutoff 0.45: A B                            sens 3/4, FP 0   -> J 0.75
  cutoff 0.50: A B (C = 0.5 is not < 0.5)     -> J 0.75
  cutoff 0.60: A B C                          sens 3/4, FP 1/4 -> J 0.5
  cutoff 0.75: A B C D                        sens 1,   FP 1/4 -> J 0.75
  cutoff 0.90: all                            sens 1,   FP 1   -> J 0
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
import labels as lb  # noqa: E402

RI = np.array([0.2, 0.4, 0.5, 0.7, 0.8])
POS = np.array([1, 1, 0, 1, 0])
W = np.array([2.0, 1.0, 1.0, 1.0, 3.0])
CUTS = np.array([0.10, 0.30, 0.45, 0.50, 0.60, 0.75, 0.90])


def test_grid_v1():
    assert len(lb.GRID_V1) == 121
    assert lb.GRID_V1[0] == 0.0 and lb.GRID_V1[-1] == 1.2
    assert lb.GRID_V1[37] == 0.37


def test_grid():
    # -1.00 to 1.20 by 0.01 (decided after the first model run)
    assert len(lb.GRID) == 221
    assert lb.GRID[0] == -1.0 and lb.GRID[-1] == 1.2
    assert lb.GRID[100] == 0.0 and lb.GRID[137] == 0.37


def test_weighted_youden_toy():
    j = lb.weighted_youden(RI, POS, W, CUTS)
    np.testing.assert_allclose(j, [0, 0.5, 0.75, 0.75, 0.5, 0.75, 0])


def test_weighted_youden_needs_both_classes():
    assert np.isnan(lb.weighted_youden(RI, np.ones(5), W, CUTS)).all()


# Clusters for the bootstrap: X = {A, C}, Y = {B, E} (D left out).
#   cutoff 0.45: X tp 2 fp 0, Y tp 1 fp 0; P = 2 + 1, N = 1 + 3
#   cutoff 0.60: X tp 2 fp 1 (C), Y tp 1 fp 0
#   counts (1, 1) at 0.60: sens 3/3, FP 1/4 -> J 0.75
#   counts (2, 0): sens 4/4, FP 2/2 -> J 0
#   counts (0, 2): sens 2/2, FP 0/6 -> J 1
SUB = [0, 2, 1, 4]
CL = np.array(["X", "X", "Y", "Y"])


def test_cluster_sums_and_counts():
    sums = lb.cluster_sums(RI[SUB], POS[SUB], W[SUB], CL, np.array([0.45, 0.60]))
    assert list(sums.clusters) == ["X", "Y"]
    np.testing.assert_allclose(sums.tp, [[2, 2], [1, 1]])
    np.testing.assert_allclose(sums.fp, [[0, 1], [0, 0]])
    np.testing.assert_allclose(sums.p, [2, 1])
    np.testing.assert_allclose(sums.n, [1, 3])
    j = lb.youden_from_counts(sums, np.array([[1, 1], [2, 0], [0, 2]]))
    np.testing.assert_allclose(j[:, 1], [0.75, 0, 1])
    np.testing.assert_allclose(j[:, 0], [1, 1, 1])


def test_counts_with_no_negatives_are_undefined():
    sums = lb.cluster_sums(np.array([0.2, 0.3]), np.array([1, 1]), np.ones(2),
                           np.array(["X", "Y"]), np.array([0.5]))
    assert np.isnan(lb.youden_from_counts(sums, np.array([[1, 1]]))).all()


def test_draw_counts():
    # units X, X, Y (X drawn twice in the sample); positions -> counts per cluster
    unit_cluster = np.array([0, 0, 1])
    positions = np.array([[0, 1, 2], [2, 2, 2], [0, 0, 1]])
    np.testing.assert_array_equal(lb.draw_counts(positions, unit_cluster, 2),
                                  [[2, 1], [0, 3], [3, 0]])


def test_one_se_picks_the_lower_cutoff():
    cuts = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    j = np.array([0.10, 0.40, 0.55, 0.60, 0.58])
    # best 0.4 (J 0.60); SE 0.06 -> J >= 0.54: 0.3, 0.4, 0.5 -> lowest 0.3
    assert lb.one_se_choice(j, 0.06) == (3, 2)
    # SE 0.04 -> J >= 0.56: 0.4, 0.5 -> lowest is the best itself
    assert lb.one_se_choice(j, 0.04) == (3, 3)
    # ties for the best: the first (lowest) one; SE 0 keeps it
    assert lb.one_se_choice(np.array([0.2, 0.6, 0.6, 0.3]), 0.0) == (1, 1)
    with pytest.raises(ValueError):
        lb.one_se_choice(j, np.nan)


def test_one_se_does_not_need_contiguity():
    # J dips below the bar between the lowest qualifying cutoff and the best;
    # the rule as decided takes the lowest cutoff that qualifies.
    j = np.array([0.0, 0.57, 0.50, 0.60])
    assert lb.one_se_choice(j, 0.05) == (3, 1)


def test_tune_cutoff_point_estimate_with_copies():
    # copies X 2, Y 1: at 0.60 TP 2*2 + 1 = 5 of P 5; FP 2*1 = 2 of N 2*1 + 3 = 5
    # -> J = 1 - 0.4 = 0.6
    res = lb.tune_cutoff(RI[SUB], POS[SUB], W[SUB], CL, cutoffs=np.array([0.45, 0.60]),
                         n_draws=20, seed=42, copies={"X": 2, "Y": 1})
    np.testing.assert_allclose(res["curve"], [1.0, 0.6])
    assert res["best_index"] == 0 and res["best_cutoff"] == 0.45
    assert res["n_units"] == 3


def test_tune_cutoff_se_is_sd_of_j_at_best_over_draws():
    cuts = np.array([0.45, 0.60, 0.75])
    res = lb.tune_cutoff(RI, POS, W, np.array(["X", "Y", "X", "Z", "Y"]), cutoffs=cuts,
                         n_draws=50, seed=7)
    sums = lb.cluster_sums(RI, POS, W, np.array(["X", "Y", "X", "Z", "Y"]), cuts)
    import bootstrap as bs
    positions = bs.draw_clusters(3, 50, 7)
    counts = lb.draw_counts(positions, np.arange(3), 3)
    jb = lb.youden_from_counts(sums, counts)[:, res["best_index"]]
    assert res["se"] == pytest.approx(np.nanstd(jb, ddof=1))
    assert res["n_undefined_draws"] == int(np.isnan(jb).sum())
    best, chosen = lb.one_se_choice(res["curve"], res["se"])
    assert res["chosen_index"] == chosen and res["chosen_cutoff"] == cuts[chosen]
    assert res["chosen_j"] == res["curve"][chosen]


def test_edge_flag():
    assert lb.at_edge(0.0, lb.GRID_V1) and lb.at_edge(1.2, lb.GRID_V1)
    assert not lb.at_edge(0.37, lb.GRID_V1)
    assert lb.at_edge(-1.0) and lb.at_edge(1.2) and not lb.at_edge(0.0)


def test_slow_labels():
    ri = np.array([0.3, 0.5, np.nan, 0.6, 0.6])
    veg = np.array(["forest", "forest", "forest", "shrubland", "shrubland"])
    labeled = np.array([True, True, False, True, False])
    slow = lb.slow_labels(ri, veg, {"forest": 0.5, "shrubland": 0.7}, labeled)
    # forest 0.3 < 0.5 yes, 0.5 < 0.5 no; shrub 0.6 < 0.7 yes; unlabeled NaN
    np.testing.assert_array_equal(slow[[0, 1, 3]], [1.0, 0.0, 1.0])
    assert np.isnan(slow[[2, 4]]).all()


# Tuning weights (as h4.H4Data.build, all severities, upper bound).
# Observed every year 1-20 except P1's 14 and 15; C = 1 unless noted; tau15 0.7.
#   P0 recovered_by_15, R 10, C(11) 2, area 1        -> keep, pos 0, settle 11, w 2
#   P1 spans_15, R 16, 15 not observed, C(16) 5      -> keep, pos 1, settle 16, w 5
#   P2 not_recovered_by_15, RI15 0.5 < 0.7, C(15) 4, area 2   -> pos 1, settle 15, w 8
#   P3 not_recovered_by_15 (R 18), RI15 0.8, C(16) 1.5, area 2 -> pos 1, settle 16, w 3
#   P4 censored_before_15, P5 too_recent              -> left out
#   P6 recovered_by_15, R 3 (severity 1), C(4) 1.25   -> pos 0, settle 4, w 1.25
def test_tuning_weights_toy():
    n, T = 7, 20
    obs = [(i, t) for i in range(n) for t in range(1, T + 1) if not (i == 1 and t in (14, 15))]
    obs_code = np.array([o[0] for o in obs])
    obs_year = np.array([o[1] for o in obs])
    C = np.ones((n, T))
    C[0, 10], C[1, 15], C[2, 14], C[3, 15], C[6, 3] = 2, 5, 4, 1.5, 1.25
    status = np.array(["recovered_by_15", "spans_15", "not_recovered_by_15",
                       "not_recovered_by_15", "censored_before_15", "too_recent",
                       "recovered_by_15"], dtype=object)
    rec_upper = np.array([10, 16, 0, 18, 0, 0, 3])
    ri15 = np.array([1.0, np.nan, 0.5, 0.8, 1.0, 1.0, 1.0])
    area = np.array([1, 1, 2, 2, 1, 1, 1], dtype=float)
    keep, pos, w, settle = lb.tuning_weights(status, rec_upper, ri15, np.full(n, 0.7),
                                             obs_code, obs_year, area, C)
    np.testing.assert_array_equal(keep, [1, 1, 1, 1, 0, 0, 1])
    np.testing.assert_array_equal(pos[keep], [0, 1, 1, 1, 0])
    np.testing.assert_array_equal(settle[keep], [11, 16, 15, 16, 4])
    np.testing.assert_allclose(w[keep], [2, 5, 8, 3, 1.25])
    assert (w[~keep] == 0).all()


def test_shrink_to_pool():
    # w = 0.01 / (0.01 + 0.01) = 0.5 -> 0.85; w = 0.01 / (0.01 + 0.04) = 0.2 -> 0.68
    tau = lb.shrink_to_pool([0.8, 0.6], [0.1, 0.2], ["forest", "shrubland"],
                            {"forest": 0.9, "shrubland": 0.7}, 0.01)
    np.testing.assert_allclose(tau, [0.85, 0.68])
    for sigma2 in (0.0, np.nan):
        tau = lb.shrink_to_pool([0.8, 0.6], [0.1, 0.2], ["forest", "shrubland"],
                                {"forest": 0.9, "shrubland": 0.7}, sigma2)
        np.testing.assert_allclose(tau, [0.9, 0.7])


def test_shrink_to_pool_matches_partial_pool():
    from intermediate_models import partial_pool
    tau_f = np.array([0.80, 0.95, 0.90, 0.60, 0.70, 0.66])
    se_f = np.array([0.03, 0.05, 0.02, 0.04, 0.06, 0.03])
    group = np.array(["forest"] * 3 + ["shrubland"] * 3)
    pools = {"forest": 0.88, "shrubland": 0.67}
    sigma2, _, tau_hat = partial_pool(tau_f, se_f, group, pools)
    np.testing.assert_allclose(lb.shrink_to_pool(tau_f, se_f, group, pools, sigma2), tau_hat)


WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
needs_warehouse = pytest.mark.skipif(not WAREHOUSE.exists(), reason="warehouse not built")


@needs_warehouse
def test_tuning_weights_reproduce_h4_on_its_sample():
    import duckdb
    import h4
    from points4c import Points, warehouse_outcomes
    import pandas as pd
    sys.path.insert(0, str(ROOT / "model"))
    import paths
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    # The model reads the new results' censoring weights; before the switch to
    # them this test took the analysis default, the archived results.
    weights = pd.read_parquet(paths.IPCW_WEIGHTS)
    pts = Points(con, ipcw=weights.loc[weights["idx"] == "nbr", ["point_id", "rel_year", "weight"]])
    thr = con.execute("SELECT event_id, idx, bin, tau_pooled FROM int_thresholds_binned").df()
    out = pts.outcomes(warehouse_outcomes(con))
    h = h4.H4Data(pts)
    d = h.build(out, thr, pts.ipcw, "upper")
    keep, pos, w, settle = lb.tuning_weights(out["year15_status"], out["recovery_upper"],
                                             h.ri15, h.tau15(thr), pts.obs_code, pts.obs_year,
                                             pts.area, pts.ipcw)
    sample = keep & h.sample
    np.testing.assert_array_equal(np.flatnonzero(sample), d["code"])
    np.testing.assert_allclose(w[sample], d["w"])
    np.testing.assert_array_equal(pos[sample], 1 - d["y"])
    np.testing.assert_array_equal(settle[sample], d["settle"])
    con.close()
