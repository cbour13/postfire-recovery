"""analysis/export_tableau.py: the Tableau export (added after the results).
Nothing is estimated; these tests check how saved values are put together.
Written before the code.

Chosen before the code was written:
  risk, 36 fires    the mean of each labeled point's 5 out-of-fold
                    predictions (one per repeat of the 6-fold split)
  no label          blank risk for the training fires' unlabeled points (no
                    out-of-fold prediction exists); the external fires keep
                    the frozen fit's prediction on every point
  slow label        the frozen cutoffs for all 56 fires; the slow share is
                    weighted by area x the year-3 censoring weight
  index and years   NBR; severity curves for years 1 to 16

Added later (top20_in_fire):
  ranking           predicted_risk and label_weight as in points.csv (for
                    the training fires, the mean prediction and the
                    full-data weight, not each validation repeat)
  crossing point    False: True only for points wholly inside the budget
  unlabeled         blank

Hand-worked:
  assemble_repeat   4 points, folds ([0, 2], [0.1, 0.3]) and ([1], [0.2]):
                    [0.1, 0.2, 0.3, blank]; a point in two folds of one
                    repeat is an error.
  mean_over_repeats [0.2, 0.4, blank] and [0.4, 0.7, blank]: [0.3, 0.55,
                    blank]; a point predicted in one repeat and not another
                    is an error.
  weighted_share    slow [1, 0, 1, blank], weights [1, 2, 1, 5]: the blank
                    point is left out, (1 + 1) / (1 + 2 + 1) = 0.5.
  composition       recent fires last observable in years 6 and 8 (ignition
                    2020 and 2018, last summer 2026): years 1 to 6 all fires,
                    7 and 8 older and some recent fires, 9 on older only.
  external_lead     fire A logistic 0.30, severity 0.20: +0.10; fire B
                    logistic blank (no slow points): blank.
  performance       validation from the severity row and the logistic row on
                    set A (set B left out); external from the severity and
                    logistic rows (logistic_x left out); 2 x 2 x 3 = 12 rows.
  curve_rows        severity curve years 5, 6 and 17 and one older_recent
                    row: years 5 and 6 kept, with the bars of bins 1-5 and
                    6-10.
  check_names       against fires A "X" and B "Y": a table naming B "Z"
                    gives one problem; a table with an unknown fire C and
                    without B gives two.
  polygon_parts     a unit square with a stray 5-unit line (one MTBS
                    outline collapsed by the 30 m simplification): the
                    square alone, area 1; a plain polygon is unchanged.
  top_in_fire       budget 20% of each fire's labeled weight.
                    Fire A: risks 0.9, 0.8, 0.7, 0.6, 0.5, weights 1, 1, 2,
                    3, 3 (total 10, budget 2): the first two use exactly 2,
                    so True, True, then False x 3. Fire A also has two
                    unlabeled points, one with a risk (as in the external
                    fires) and one without (as in the training fires): both
                    blank, and neither counts toward the fire's weight.
                    Fire B: risks 0.4, 0.3, 0.2, weights 0.5, 2, 2.5 (total
                    5, budget 1): 0.4 uses 0.5; 0.3 crosses the line (0.5 of
                    its 2 inside), so False; True, False, False.
                    Fire C: risks 0.6, 0.5, 0.5, 0.1, weights 0.5, 1, 1, 7.5
                    (total 10, budget 2): 0.6 uses 0.5; the two tied 0.5
                    points are one group of weight 2 crossing the line (1.5
                    inside), so both False; True, False, False, False.
                    A labeled point without a risk or a weight is an error.
  budget_shares     fire B with slow 0, 1, 1: shares 1, 0.25, 0; recall
                    0.25 x 2 / (2 + 2.5) = 1/9, the same as
                    model/scores.py budget_recall.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import export_tableau as ex  # noqa: E402


def test_assemble_repeat_places_each_fold():
    got = ex.assemble_repeat(4, [(np.array([0, 2]), np.array([0.1, 0.3])), (np.array([1]), np.array([0.2]))])
    assert got[:3].tolist() == [0.1, 0.2, 0.3]
    assert np.isnan(got[3])


def test_assemble_repeat_refuses_a_point_in_two_folds():
    with pytest.raises(ValueError):
        ex.assemble_repeat(2, [(np.array([0]), np.array([0.1])), (np.array([0]), np.array([0.2]))])


def test_mean_over_repeats():
    got = ex.mean_over_repeats([np.array([0.2, 0.4, np.nan]), np.array([0.4, 0.7, np.nan])])
    assert got[:2] == pytest.approx([0.3, 0.55], abs=1e-15)
    assert np.isnan(got[2])


def test_mean_over_repeats_refuses_a_point_missing_from_one_repeat():
    with pytest.raises(ValueError):
        ex.mean_over_repeats([np.array([0.2, np.nan]), np.array([0.4, 0.5])])


def test_weighted_share_leaves_out_unlabeled_points():
    assert ex.weighted_share(np.array([1, 0, 1, np.nan]), np.array([1, 2, 1, 5.0])) == pytest.approx(0.5, abs=1e-15)


def test_composition():
    got = [ex.composition(t, [6, 8]) for t in (1, 6, 7, 8, 9, 16)]
    assert got == ["all fires", "all fires", "older and some recent fires", "older and some recent fires",
                   "older fires only", "older fires only"]


def test_external_lead():
    by_fire = pd.DataFrame({"event_id": ["A", "B", "A", "B"], "model": ["logistic", "logistic", "severity", "severity"],
                            "recall_20": [0.30, np.nan, 0.20, 0.10]})
    got = ex.external_lead(by_fire)
    assert got["A"] == pytest.approx(0.10, abs=1e-15)
    assert np.isnan(got["B"])


def test_performance_rows():
    primary = pd.DataFrame({"model": ["severity", "logistic", "logistic"], "set": ["-", "A", "B"],
                            "recall_10": [0.1, 0.2, 9.0], "recall_20": [0.3, 0.4, 9.0], "recall_30": [0.5, 0.6, 9.0]})
    scores = pd.DataFrame({"model": ["severity", "logistic", "logistic_x"], "fires": [20, 20, 20],
                           "recall_10": [0.11, 0.21, 9.0], "recall_20": [0.31, 0.41, 9.0], "recall_30": [0.51, 0.61, 9.0]})
    got = ex.performance_rows(primary, scores, training_fires=36)
    assert len(got) == 12
    key = got.set_index(["test", "model", "budget_pct"])["recall"]
    assert key[("validation", "logistic", 20)] == 0.4
    assert key[("validation", "severity", 30)] == 0.5
    assert key[("external", "logistic", 10)] == 0.21
    assert key[("external", "severity", 20)] == 0.31
    assert (got["recall"] != 9.0).all()
    assert set(got.loc[got["test"] == "validation", "fires"]) == {36}
    assert set(got.loc[got["test"] == "external", "fires"]) == {20}


def test_curve_rows_keeps_years_1_to_16_and_attaches_bars():
    curves = pd.DataFrame({"curve": ["severity", "severity", "severity", "older_recent_standardized"],
                           "veg_group": ["forest"] * 4, "group": ["4", "4", "4", "older"],
                           "rel_year": [5, 6, 17, 5], "median": [0.5, 0.6, 0.9, 0.7],
                           "lower": [0.4, 0.5, 0.8, 0.6], "upper": [0.6, 0.7, 1.0, 0.8],
                           "n_missing_draws": [0, 0, 0, 0], "n_fires": [19, 19, 8, 9], "n_points": [10, 9, 2, 50]})
    bars = pd.DataFrame({"veg_group": ["forest"] * 4, "bin": ["1-5", "6-10", "11-15", "16+"],
                         "median_tau_pooled": [0.91, 0.89, 0.90, 0.86], "n_fires": [19, 19, 9, 9]})
    got = ex.curve_rows(curves, bars, last_year=16)
    assert got["years_since_fire"].tolist() == [5, 6]
    assert got["severity_class"].tolist() == [4, 4]
    assert got["bar"].tolist() == [0.91, 0.89]
    assert got["bar_bin"].tolist() == ["1-5", "6-10"]


def test_check_names():
    ref = pd.DataFrame({"event_id": ["A", "B"], "fire_name": ["X", "Y"]})
    good = pd.DataFrame({"event_id": ["A", "A", "B"], "fire_name": ["X", "X", "Y"]})
    renamed = pd.DataFrame({"event_id": ["A", "B"], "fire_name": ["X", "Z"]})
    unknown = pd.DataFrame({"event_id": ["A", "C"], "fire_name": ["X", "W"]})
    assert ex.check_names(ref, {"good": good}) == []
    assert len(ex.check_names(ref, {"renamed": renamed})) == 1
    assert len(ex.check_names(ref, {"unknown": unknown})) == 2


def test_polygon_parts_drops_stray_lines():
    from shapely.geometry import GeometryCollection, LineString, Polygon
    square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    got = ex.polygon_parts(GeometryCollection([square, LineString([(2, 0), (7, 0)])]))
    assert got.geom_type in ("Polygon", "MultiPolygon")
    assert got.area == 1.0
    assert got.length == 4.0
    assert ex.polygon_parts(square).equals(square)


def test_top_in_fire():
    nan = np.nan
    risk = [0.9, 0.8, 0.7, 0.6, 0.5, 0.95, nan,
            0.4, 0.3, 0.2,
            0.6, 0.5, 0.5, 0.1]
    weight = [1, 1, 2, 3, 3, nan, nan,
              0.5, 2, 2.5,
              0.5, 1, 1, 7.5]
    labeled = [True] * 5 + [False, False] + [True] * 7
    fire = ["A"] * 7 + ["B"] * 3 + ["C"] * 4
    got = ex.top_in_fire(risk, weight, labeled, fire)
    assert str(got.dtype) == "boolean"
    assert got.tolist() == [True, True, False, False, False, pd.NA, pd.NA,
                            True, False, False,
                            True, False, False, False]


def test_top_in_fire_refuses_a_labeled_point_without_risk_or_weight():
    with pytest.raises(ValueError):
        ex.top_in_fire([0.5, np.nan], [1.0, 1.0], [True, True], ["A", "A"])
    with pytest.raises(ValueError):
        ex.top_in_fire([0.5, 0.4], [1.0, np.nan], [True, True], ["A", "A"])


def test_budget_shares_match_the_scoring_code():
    risk, weight, slow = np.array([0.4, 0.3, 0.2]), np.array([0.5, 2, 2.5]), np.array([0, 1, 1])
    shares = ex.budget_shares(risk, weight)
    assert shares.tolist() == [1.0, 0.25, 0.0]
    recall = (shares * weight * slow).sum() / (weight * slow).sum()
    assert recall == pytest.approx(1 / 9, abs=1e-15)
    assert recall == pytest.approx(ex.sc.budget_recall(risk, slow, weight, 0.20), abs=1e-15)
