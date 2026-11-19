"""model/report_v2.py: the tables of the Phase 8 validation report
(docs/model_spec.md, sections 6 to 8). Written before the code.

Hand-worked:
  Scores of one task. Two held-out fires of five equal-weight points, budget
    20% (one point). Fire F, predictions 0.9, 0.8, 0.3, 0.2, 0.1, labels 1, 0,
    1, 0, 0: recall 0.5. Fire G, predictions 0.1, 0.9, 0.5, 0.4, 0.3, labels
    1, 0, 0, 0, 0: recall 0. Primary score 0.25. F is a forest fire and G a
    shrubland fire: 0.5 and 0.
    Stable points only, with F's third point unstable: F has four points and
    one slow point left; 20% of four points is 0.8 of the top point, which is
    the slow one, so recall is 0.8; G unchanged: mean 0.4. (The first draft
    said 1.0 and 0.5, forgetting that the budget takes only 0.8 of that
    point; corrected before any code existed.)
    Outcome score, sample = F's first four points and all of G, positives
    0, 1, 1, 0 in F and 0, 1, 0, 0, 0 in G, every weight 1: in F 20% of four
    points is 0.8 of the top point, which is not positive: 0; in G the top
    point (0.9) is positive: 1.0. Mean 0.5.
  Differences before rounding. Fold means 0.3646 and 0.2854 differ by 0.0792,
    which prints as 0.079; rounding first would give 0.365 - 0.285 = 0.080.
  Weighted 2 by 2 table. Weights 1, 2, 3, 4 with first label 1, 1, 0, 0 and
    second label 1, 0, 1, 0: both 0.1, first only 0.2, second only 0.3,
    neither 0.4.
  Single-feature AUC within fires. Fire F: feature 1, 2, 3, 4 with labels 0,
    0, 1, 1 gives 1.0; fire G: feature 1, 2, 3, 4 with labels 1, 0, 1, 0
    gives 0.25 (of the four slow/not-slow pairs only (3, 2) has the slow
    point higher). Mean over fires 0.625.
  Test-to-train ratio. Folds with 5, 6, 5, 6, 5, 6 test clusters of 33: mean
    5.5, ratio 5.5 / 27.5 = 0.2.
  Fold-to-fold standard deviation (check added Nov 18 after the results were
    seen, at Christian's request). Three folds, ratio 0.2. Logistic 0.30,
    0.40, 0.50: mean 0.40, SD 0.10 (deviations -0.1, 0, 0.1; squares sum to
    0.02; divided by 2 is 0.01). Its standard error in the rule's form is
    sqrt(1/3 + 0.2) x 0.10 = 0.0730297. Interaction logistic 0.35, 0.45,
    0.61: mean 0.47, SD sqrt((0.0144 + 0.0004 + 0.0196) / 2) = sqrt(0.0172)
    = 0.1311488. Constrained boosting 0.44, 0.46, 0.48: mean 0.46, SD 0.02.
    Severity 0.20, 0.25, 0.30: mean 0.25, SD 0.05; logistic minus severity
    is 0.10, 0.15, 0.20: mean 0.15, SD 0.05, standard error of the difference
    sqrt(1/3 + 0.2) x 0.05 = 0.0365148.
    Logistic against the interaction logistic: the means differ by 0.07,
    smaller than the logistic's SD (0.10) and than the other's (0.1311).
    Logistic against constrained boosting: 0.06, smaller than the logistic's
    SD (0.10) but not than constrained boosting's (0.02).
  Step 2 of the choice read on one feature set for every model (a side
    table added Nov 18 after the results were seen; the rule itself compares
    each model on its own chosen set). Three folds, ratio 0.2, so the
    standard error is sqrt(1/3 + 0.2) = 0.7302967 times the best model's SD.
    Set B: severity mean 0.25, logistic and L2 logistic 0.40, interaction
    logistic 0.47 (SD 0.1311488), the two boosting models 0.46. Best: the
    interaction logistic; standard error 0.0957775; bar 0.3742225; the first
    model in order at or above the bar is the logistic (0.40).
    Set C: logistic and L2 logistic 0.31, interaction logistic 0.41, the two
    boosting models 0.46 (SD 0.02). Best: constrained boosting (the earlier
    of the two tied); standard error 0.0146059; bar 0.4453941; severity
    0.25, the logistic models 0.31 and the interaction logistic 0.41 are all
    below it, so step 2 lands on constrained boosting.
  The lead by vegetation group and fire group (a table added Nov 18 for the
    model card, from each fire's score averaged over the repeats). Fires F
    and G, forest and older, score 0.5 and 0.2 against severity's 0.4 and
    0.3: means 0.35 and 0.35, lead 0, ahead in 1 of 2. Fires H and I,
    shrubland and recent, score 0.6 and 0.1 against 0.2 and 0.1: means 0.35
    and 0.15, lead +0.2, ahead in 1 of 2 (a tie is not ahead).
  Shares of the labeled burned area (a table added Nov 18 for the model
    card). Two forest points with weights 1 and 3, the first slow, the second
    unstable: slow share 1/4 = 0.25, unstable share 3/4 = 0.75. Two shrubland
    points with weights 2 and 2, both slow, neither unstable: 1.0 and 0. All
    four: slow (1 + 2 + 2) / 8 = 0.625, unstable 3/8 = 0.375. A point without
    a label is left out.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import report_v2 as rp  # noqa: E402

FIRE = np.array(["F"] * 5 + ["G"] * 5)
P = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1, 0.9, 0.5, 0.4, 0.3])
Y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=float)
VEG = {"F": "forest", "G": "shrubland"}


def test_task_scores_by_hand():
    s = rp.task_scores(P, Y, np.ones(10), FIRE, VEG)
    assert s["main"] == pytest.approx(0.25) and s["main_forest"] == pytest.approx(0.5) and s["main_shrubland"] == 0.0
    unstable = np.zeros(10, dtype=bool)
    unstable[2] = True
    assert rp.task_scores(P[~unstable], Y[~unstable], np.ones(9), FIRE[~unstable], VEG)["main"] == pytest.approx(0.4)
    keep = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1], dtype=bool)
    positive = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 0], dtype=float)
    o = rp.task_scores(P[keep], positive[keep], np.ones(9), FIRE[keep], VEG)
    assert o["main"] == pytest.approx(0.5) and o["recall_20"] == pytest.approx(0.5)
    assert set(o) >= {"recall_10", "recall_30", "recall_40", "auc_within"}


def test_differences_are_taken_before_rounding():
    folds = pd.DataFrame({"a": [0.3646] * 4, "b": [0.2854] * 4})
    d = rp.mean_difference(folds["a"], folds["b"])
    assert d == pytest.approx(0.0792) and f"{d:.3f}" == "0.079"
    assert f"{round(folds['a'].mean(), 3) - round(folds['b'].mean(), 3):.3f}" == "0.080"


def test_weighted_two_by_two():
    t = rp.two_by_two(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert t == pytest.approx({"both": 0.1, "first_only": 0.2, "second_only": 0.3, "neither": 0.4})


def test_single_feature_auc_by_hand():
    fire = np.array(["F"] * 4 + ["G"] * 4)
    x = np.array([1.0, 2, 3, 4, 1, 2, 3, 4])
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0], dtype=float)
    assert rp.feature_auc(x, y, np.ones(8), fire) == pytest.approx(0.625)


def test_ratio_by_hand():
    folds = pd.DataFrame({"repeat": 0, "fold": np.repeat(np.arange(6), [5, 6, 5, 6, 5, 6]),
                          "cluster_id": [f"c{i}" for i in range(33)]})
    assert rp.test_to_train_ratio(folds, 33) == pytest.approx(0.2)


# ---- Added on Nov 18 (docs/model_spec.md, section 11). Written before the code.
# Hand-worked:
#   Older against recent. In the two-fire example, F is an older fire and G a
#     recent one: the score over older fires is 0.5 and over recent fires 0.
#   Leaving one fire out. Per-fire differences from severity of 0.10, 0.02,
#     -0.01 and 0.30: mean 0.1025. Without the fourth fire the mean of the
#     other three is 0.036667, the smallest; without the third it is 0.14, the
#     largest.
#   Holm's family. Tests of sets A, B and C are adjusted together; a test of
#     "C0" (C without soil, a secondary row) is reported unadjusted and does
#     not enter the family. With one model and p-values 0.01 (A), 0.04 (B),
#     0.03 (C): adjusted 0.03, 0.06 (the larger of 2 x 0.03 and 0.04), 0.06.

def test_scores_by_fire_group():
    s = rp.task_scores(P, Y, np.ones(10), FIRE, VEG, {"F": "older", "G": "recent"})
    assert s["main_older"] == pytest.approx(0.5) and s["main_recent"] == 0.0


def test_leave_one_fire_out_by_hand():
    d = pd.Series({"F1": 0.10, "F2": 0.02, "F3": -0.01, "F4": 0.30})
    r = rp.leave_one_fire_out(d)
    assert r["mean"] == pytest.approx(0.1025)
    assert r["smallest"] == pytest.approx(0.036667, abs=1e-6) and r["smallest_without"] == "F4"
    assert r["largest"] == pytest.approx(0.14) and r["largest_without"] == "F3"


def test_holm_family_leaves_out_the_secondary_set():
    out = pd.DataFrame({"model": ["severity", "logistic", "logistic", "logistic", "logistic"],
                        "set": ["-", "A", "B", "C", "C0"], "p": [np.nan, 0.01, 0.04, 0.03, 0.001]})
    adj = rp.holm_in_family(out)
    assert adj.iloc[1:4].tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(adj.iloc[0]) and np.isnan(adj.iloc[4])


def _three_folds():
    cols = {("severity", "-"): [0.20, 0.25, 0.30], ("logistic", "A"): [0.30, 0.40, 0.50],
            ("logistic_l2", "A"): [0.30, 0.40, 0.50], ("logistic_x", "A"): [0.35, 0.45, 0.61],
            ("hgb_mono", "A"): [0.44, 0.46, 0.48], ("hgb", "A"): [0.44, 0.46, 0.48]}
    W = pd.DataFrame(cols, index=pd.MultiIndex.from_tuples([(0, 0), (0, 1), (0, 2)], names=["repeat", "fold"]))
    W.columns = pd.MultiIndex.from_tuples(W.columns, names=["model", "set"])
    return W


def test_fold_to_fold_sd_beside_the_standard_errors():
    t = rp.fold_sd_table(_three_folds(), 0.2).set_index("model")
    assert t.loc["logistic", "mean"] == pytest.approx(0.40)
    assert t.loc["logistic", "sd_across_folds"] == pytest.approx(0.10)
    assert t.loc["logistic", "se_of_mean"] == pytest.approx(0.0730297, abs=1e-7)
    assert t.loc["logistic_x", "sd_across_folds"] == pytest.approx(0.1311488, abs=1e-7)
    assert t.loc["hgb_mono", "sd_across_folds"] == pytest.approx(0.02)
    assert t.loc["severity", "sd_across_folds"] == pytest.approx(0.05)
    assert t.loc["logistic", "minus_severity"] == pytest.approx(0.15)
    assert t.loc["logistic", "se_of_difference"] == pytest.approx(0.0365148, abs=1e-7)
    assert np.isnan(t.loc["severity", "minus_severity"])


def test_difference_in_mean_against_the_fold_to_fold_sd():
    t = rp.fold_sd_pairs(_three_folds()).set_index("second")
    assert list(t.index) == ["logistic_x", "hgb_mono"] and (t["first"] == "logistic").all()
    assert t.loc["logistic_x", "difference_in_mean"] == pytest.approx(0.07)
    assert t.loc["logistic_x", "smaller_than_sd_first"] and t.loc["logistic_x", "smaller_than_sd_second"]
    assert t.loc["hgb_mono", "difference_in_mean"] == pytest.approx(0.06)
    assert t.loc["hgb_mono", "smaller_than_sd_first"] and not t.loc["hgb_mono", "smaller_than_sd_second"]


def test_step_two_read_on_one_feature_set_for_every_model():
    idx = pd.MultiIndex.from_tuples([(0, 0), (0, 1), (0, 2)], names=["repeat", "fold"])
    boost = [0.44, 0.46, 0.48]
    cols = {("severity", "-"): [0.20, 0.25, 0.30],
            ("logistic", "B"): [0.30, 0.40, 0.50], ("logistic_l2", "B"): [0.30, 0.40, 0.50],
            ("logistic_x", "B"): [0.35, 0.45, 0.61], ("hgb_mono", "B"): boost, ("hgb", "B"): boost,
            ("logistic", "C"): [0.30, 0.31, 0.32], ("logistic_l2", "C"): [0.30, 0.31, 0.32],
            ("logistic_x", "C"): [0.40, 0.41, 0.42], ("hgb_mono", "C"): boost, ("hgb", "C"): boost}
    W = pd.DataFrame(cols, index=idx)
    W.columns = pd.MultiIndex.from_tuples(W.columns, names=["model", "set"])
    t = rp.step_two_on_each_set(W, 0.2).set_index("set")
    assert list(t.index) == ["B", "C"]                    # a set without every model's column is left out
    assert t.loc["B", "best"] == "logistic_x" and t.loc["B", "chosen"] == "logistic"
    assert t.loc["B", "se"] == pytest.approx(0.0957775, abs=1e-7) and t.loc["B", "bar"] == pytest.approx(0.3742225, abs=1e-7)
    assert t.loc["C", "best"] == "hgb_mono" and t.loc["C", "chosen"] == "hgb_mono"
    assert t.loc["C", "se"] == pytest.approx(0.0146059, abs=1e-7) and t.loc["C", "bar"] == pytest.approx(0.4453941, abs=1e-7)
    assert t.loc["C", "mean_logistic"] == pytest.approx(0.31) and t.loc["C", "margin_logistic"] == pytest.approx(0.31 - 0.4453941, abs=1e-7)


def test_lead_by_vegetation_and_fire_group_by_hand():
    by_fire = pd.DataFrame({"event_id": ["F", "G", "H", "I"], "veg_group": ["forest", "forest", "shrubland", "shrubland"],
                            "fire_group": ["older", "older", "recent", "recent"], "severity": [0.4, 0.3, 0.2, 0.1],
                            "logistic": [0.5, 0.2, 0.6, 0.1]})
    t = rp.lead_by_group(by_fire, ["logistic"]).set_index(["veg_group", "fire_group"])
    a, b = t.loc[("forest", "older")], t.loc[("shrubland", "recent")]
    assert (a["model"], a["fires"], a["fires_ahead"]) == ("logistic", 2, 1)
    assert a["severity"] == pytest.approx(0.35) and a["score"] == pytest.approx(0.35) and a["minus_severity"] == pytest.approx(0.0)
    assert (b["fires"], b["fires_ahead"]) == (2, 1)
    assert b["severity"] == pytest.approx(0.15) and b["score"] == pytest.approx(0.35) and b["minus_severity"] == pytest.approx(0.2)


def test_shares_of_the_labeled_burned_area_by_hand():
    lab = pd.DataFrame({"veg_group": ["forest", "forest", "shrubland", "shrubland", "forest"],
                        "labeled_nbr": [True, True, True, True, False], "slow_nbr": [1.0, 0.0, 1.0, 1.0, np.nan],
                        "weight_nbr": [1.0, 3.0, 2.0, 2.0, 0.0], "unstable": [False, True, False, False, False]})
    t = rp.label_share_table(lab).set_index("veg_group")
    assert t.loc["forest", ["labeled_points", "slow_points", "unstable_points"]].tolist() == [2, 1, 1]
    assert t.loc["forest", "slow_share"] == pytest.approx(0.25) and t.loc["forest", "unstable_share"] == pytest.approx(0.75)
    assert t.loc["shrubland", "slow_share"] == pytest.approx(1.0) and t.loc["shrubland", "unstable_share"] == pytest.approx(0.0)
    assert t.loc["all", "labeled_points"] == 4 and t.loc["all", "slow_share"] == pytest.approx(0.625)
    assert t.loc["all", "unstable_share"] == pytest.approx(0.375)
