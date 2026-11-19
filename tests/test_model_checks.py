"""model/checks_v2.py: five checks of the Nov 9 to 10 run, rerun for the
chosen model and two comparison models (docs/model_spec.md, section 12.2).
Written before the code.

Hand-worked:
  A model's row rebuilt from set A's columns. Set A in order: sev2, sev3,
    sev4, elevation, slope, northness, distance to edge, baseline NDVI, log
    acres, forest. Row r = 0, 1, 0, 100, 10, 0.5, 200, 0.6, 9, 1 (severity
    class 3, a forest fire).
    Logistic: the row itself.
    Interaction logistic: the row, then each of the eight point-level values
    times the forest indicator: 0, 1, 0, 100, 10, 0.5, 200, 0.6. With forest
    0 those eight are all 0.
    Constrained boosting: ordered severity 1 + sev2 + 2 x sev3 + 3 x sev4 =
    3, then the seven other columns: 100, 10, 0.5, 200, 0.6, 9, 1. The
    indicators 0, 0, 0 give class 1 and 0, 0, 1 give class 4.
  Splits. Fires P and Q older, R and S recent: the older-to-recent split
    holds out R and S. Regions north (P, Q), sierra (R), socal (S): three
    splits holding out P and Q, then R, then S, in the regions' sorted order.
  One split against severity. Per-fire scores of a model 0.5, 0.2, 0.6 and
    of severity 0.3, 0.4, 0.6 in fires F, G (forest) and H (shrubland):
    means 0.4333 and 0.4333, difference 0; ahead in 1 of 3 fires (a tie is
    not ahead); forest means 0.35 and 0.35; shrubland 0.6 and 0.6.
  Setting from its printed name. "C=0.1" is the L2 candidate with C 0.1.
  Gap of the random folds. Random-fold scores 0.50, 0.40 (mean 0.45) against
    grouped-fold scores 0.30, 0.40, 0.50 (mean 0.40): gap +0.05.
  A split where an inner tuning split cannot be built (added Nov 18 after
    the censoring model failed to converge in one inner split of two
    splits). Severity and the logistic have one setting and need no inner
    split, so they run. The interaction logistic and constrained boosting
    are tuned on the inner splits, so they run only when all five exist.
  Means over regions. Model a ran in regions X, Y and Z with differences
    from severity of 0.1, 0.2 and 0.3: mean 0.2 over its three regions.
    Model b ran in X and Y with 0.3 and 0.5 and was not run in Z: mean 0.4
    over its two regions. Over the regions where every model ran (X and Y):
    a 0.15, b 0.4.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import checks_v2 as ck  # noqa: E402
import explain as ex  # noqa: E402
import features as ft  # noqa: E402
import fit  # noqa: E402
import fit_v2 as f2  # noqa: E402

ROW = np.array([[0, 1, 0, 100, 10, 0.5, 200, 0.6, 9, 1]], dtype=float)


def test_rows_rebuilt_from_set_a_by_hand():
    assert np.array_equal(ck.expand("logistic", ROW), ROW)
    x = ck.expand("logistic_x", ROW)[0]
    assert x.tolist() == [0, 1, 0, 100, 10, 0.5, 200, 0.6, 9, 1, 0, 1, 0, 100, 10, 0.5, 200, 0.6]
    shrub = ROW.copy()
    shrub[0, 9] = 0
    assert ck.expand("logistic_x", shrub)[0][10:].tolist() == [0] * 8
    assert ck.expand("hgb_mono", ROW)[0].tolist() == [3, 100, 10, 0.5, 200, 0.6, 9, 1]
    for indicators, cls in (([0, 0, 0], 1), ([1, 0, 0], 2), ([0, 0, 1], 4)):
        z = ROW.copy()
        z[0, :3] = indicators
        assert ck.expand("hgb_mono", z)[0][0] == cls


def test_rebuilt_columns_are_in_each_models_own_order():
    names = {m: f2.columns(m, ft.SET_A) for m in ("logistic", "logistic_x", "hgb_mono")}
    assert names["logistic_x"][10:] == [f"{c}|x|forest" for c in ft.SET_A[:8]]
    assert names["hgb_mono"] == [f2.ORDERED_SEVERITY] + ft.SET_A[3:]
    for m, cols in names.items():
        assert ck.expand(m, ROW).shape[1] == len(cols)


def test_splits_by_fire_group_and_by_region():
    fires = pd.DataFrame({"fire_group": ["older", "older", "recent", "recent"]}, index=["P", "Q", "R", "S"])
    assert ck.older_recent_split(fires) == ["R", "S"]
    regions = pd.Series({"P": "north", "Q": "north", "R": "sierra", "S": "socal"})
    assert ck.region_splits(regions) == [("north", ["P", "Q"]), ("sierra", ["R"]), ("socal", ["S"])]


def test_registered_region_counts_are_required():
    good = pd.Series(["north"] * 10 + ["sierra"] * 9 + ["central"] * 5 + ["socal"] * 12)
    ck.check_regions(good)
    with pytest.raises(SystemExit):
        ck.check_regions(pd.Series(["north"] * 11 + ["sierra"] * 8 + ["central"] * 5 + ["socal"] * 12))


def test_one_split_against_severity_by_hand():
    per_fire = pd.DataFrame({"model": [0.5, 0.2, 0.6], "severity": [0.3, 0.4, 0.6]}, index=["F", "G", "H"])
    veg = {"F": "forest", "G": "forest", "H": "shrubland"}
    r = ck.against_severity(per_fire["model"], per_fire["severity"], veg)
    assert r["fires"] == 3 and r["fires_ahead"] == 1
    assert r["score"] == pytest.approx(1.3 / 3) and r["severity"] == pytest.approx(1.3 / 3) and r["minus_severity"] == pytest.approx(0.0)
    assert r["score_forest"] == pytest.approx(0.35) and r["severity_forest"] == pytest.approx(0.35)
    assert r["score_shrubland"] == pytest.approx(0.6) and r["minus_severity_shrubland"] == pytest.approx(0.0)


def test_a_fire_without_a_score_is_left_out_of_both_sides():
    r = ck.against_severity(pd.Series({"F": 0.5, "G": np.nan}), pd.Series({"F": 0.3, "G": 0.9}), {"F": "forest", "G": "forest"})
    assert r["fires"] == 1 and r["score"] == pytest.approx(0.5) and r["severity"] == pytest.approx(0.3)


def test_random_inner_splits_stay_inside_the_training_points():
    train = np.array([3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610])      # positions of a fold's training points
    splits = ck.random_inner_positions(train)
    assert len(splits) == 5
    seen = np.concatenate([va for _, va in splits])
    assert sorted(seen.tolist()) == train.tolist()                              # every training point validates once
    for tr, va in splits:
        assert set(tr) | set(va) == set(train.tolist()) and not set(tr) & set(va)


def test_random_folds_are_the_registered_ones():
    import folds as fd
    labeled = np.array([True, False] * 50)
    fold = ck.random_fold_of_point(labeled)
    assert (fold[~labeled] == -1).all()
    assert np.array_equal(fold[labeled], fd.random_point_folds(50))


def test_setting_from_its_printed_name():
    assert ck.setting("logistic", "") == {}
    assert ck.setting("logistic_x", "C=0.1") == {"C": 0.1}
    for model in ("logistic_x", "hgb_mono"):
        for cand in f2.candidates(model):
            assert ck.setting(model, fit.label(cand)) == cand
    with pytest.raises(ValueError):
        ck.setting("logistic_x", "C=7")


def test_feature_groups_of_set_a():
    g = ck.feature_groups()
    assert g["severity"] == ([0, 1, 2], "within")
    assert g["log_acres"] == ([8], "across") and g["forest"] == ([9], "across")
    assert g["dist_to_edge_m"] == ([6], "within")
    assert list(g) == ["severity", "elevation_m", "slope_deg", "northness", "dist_to_edge_m", "baseline_ndvi", "log_acres", "forest"]


def test_shuffling_forest_across_fires_keeps_the_products_consistent():
    Z = np.vstack([ROW, ROW, ROW, ROW])
    Z[2:, 9] = 0                                         # fires F (forest) and G (shrubland), two points each
    fire = np.array(["F", "F", "G", "G"])
    seen = []
    for seed in range(20):
        swapped = Z.copy()
        swapped[:, [9]] = ex.permute_across_fires(Z[:, [9]], fire, np.random.default_rng(seed))
        x = ck.expand("logistic_x", swapped)
        assert np.array_equal(x[:, 10:], swapped[:, :8] * swapped[:, [9]])
        seen.append(tuple(swapped[:, 9]))
    assert len(set(seen)) == 2                           # both orders occur, so the swap is exercised


def test_gap_of_the_random_folds():
    assert ck.gap([0.50, 0.40], [0.30, 0.40, 0.50]) == pytest.approx(0.05)


def test_distance_values_are_weighted_quantiles():
    x, w = np.arange(1.0, 101.0), np.ones(100)
    grid = ck.distance_values(x, w)
    assert len(grid) == 25 and grid[0] == pytest.approx(2.5) and grid[-1] == pytest.approx(98.5)
    assert np.all(np.diff(grid) > 0)


def test_baseline_ndvi_values_are_built_the_same_way():
    x, w = np.arange(1.0, 101.0) / 100, np.ones(100)
    grid = ck.quantile_values(x, w)
    assert len(grid) == 25 and grid[0] == pytest.approx(0.025) and grid[-1] == pytest.approx(0.985)
    assert np.array_equal(ck.distance_values(x, w), grid)
    assert ck.PD_QUANTILE_FEATURES == ("dist_to_edge_m", "baseline_ndvi")


def test_the_note_of_a_cell_that_was_not_run_gives_the_reason():
    note = ck.not_run_note([{"inner": 2, "reason": "logistic fit did not converge", "validation_fires": ["a"]}])
    assert "inner split 2" in note and "censoring model" in note and "no censoring event" in note and "left empty" in note


def test_rows_are_rebuilt_by_the_fitting_module():
    assert np.array_equal(ck.expand("logistic_x", ROW), f2.expand("logistic_x", ROW))
    assert np.array_equal(ck.expand("hgb_mono", ROW), f2.expand("hgb_mono", ROW))


def test_a_tuned_model_needs_every_inner_split():
    whole = {"inner_failed": []}
    short = {"inner_failed": [{"inner": 2, "reason": "logistic fit did not converge"}]}
    for model in ("severity", "logistic"):
        assert ck.can_run(model, whole) and ck.can_run(model, short)
    for model in ("logistic_x", "hgb_mono"):
        assert ck.can_run(model, whole) and not ck.can_run(model, short)


def test_means_over_regions_by_hand():
    S = pd.DataFrame({"check": ["region"] * 6, "split": ["X", "Y", "Z", "X", "Y", "Z"], "model": ["a"] * 3 + ["b"] * 3,
                      "minus_severity": [0.1, 0.2, 0.3, 0.3, 0.5, np.nan],
                      "not_run": [np.nan] * 5 + ["an inner tuning split could not be built"]})
    t = ck.region_means(S, ["minus_severity"]).set_index(["over", "model"])
    own, common = "regions where the model ran", "regions where every model ran"
    assert t.loc[(own, "a"), "regions"] == 3 and t.loc[(own, "a"), "minus_severity"] == pytest.approx(0.2)
    assert t.loc[(own, "b"), "regions"] == 2 and t.loc[(own, "b"), "minus_severity"] == pytest.approx(0.4)
    assert t.loc[(common, "a"), "regions"] == 2 and t.loc[(common, "a"), "minus_severity"] == pytest.approx(0.15)
    assert t.loc[(common, "b"), "minus_severity"] == pytest.approx(0.4)
