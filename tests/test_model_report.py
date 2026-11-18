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
