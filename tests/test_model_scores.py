"""Scores (model/scores.py): within-fire budget recall with the fractional
tie split, weighted ROC AUC, the weighted Brier score and the fire averages.

Budget toy (one fire; score, slow, weight):
  P1 0.9 slow 10   P2 0.5 slow 20   P3 0.5 not 20   P4 0.1 slow 50
  total weight 100, slow weight 80
  budget 20% = 20: P1 (10), then 10 of the tied P2 + P3 (40) -> a quarter of
       its slow 20 = 5 -> caught 15, recall 15/80 = 0.1875
  budget 40% = 40: P1, then 30/40 of the tie -> 15 -> 25/80 = 0.3125
  budget 60% = 60: P1 and the tie (50), then 10/50 of P4 -> 10 -> 40/80 = 0.5
  budget 10% = 10: exactly P1 -> 10/80 = 0.125
  Without the tie (P2 0.6 above P3 0.5) at 20%: P1, half of P2 -> 20/80 = 0.25;
  with P3 above P2: 10/80 = 0.125. The tie split gives their mean, 0.1875.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import scores as sc  # noqa: E402

S = np.array([0.9, 0.5, 0.5, 0.1])
Y = np.array([1, 1, 0, 1])
W = np.array([10.0, 20.0, 20.0, 50.0])


def test_budget_recall_tie_split():
    assert sc.budget_recall(S, Y, W, 0.20) == pytest.approx(0.1875)
    assert sc.budget_recall(S, Y, W, 0.40) == pytest.approx(0.3125)
    assert sc.budget_recall(S, Y, W, 0.60) == pytest.approx(0.5)
    assert sc.budget_recall(S, Y, W, 0.10) == pytest.approx(0.125)


def test_budget_recall_without_ties():
    assert sc.budget_recall(np.array([0.9, 0.6, 0.5, 0.1]), Y, W, 0.20) == pytest.approx(0.25)
    assert sc.budget_recall(np.array([0.9, 0.5, 0.6, 0.1]), Y, W, 0.20) == pytest.approx(0.125)


def test_budget_recall_order_free_and_no_slow():
    perm = [3, 1, 0, 2]
    assert sc.budget_recall(S[perm], Y[perm], W[perm], 0.20) == pytest.approx(0.1875)
    assert np.isnan(sc.budget_recall(S, np.zeros(4), W, 0.20))
    assert sc.budget_recall(S, Y, W, 1.0) == pytest.approx(1.0)


# AUC toy: slow 0.8 (w 2), 0.4 (w 1); not slow 0.6 (w 1), 0.4 (w 3)
#   pairs: 2*1 + 2*3 + 0 + 1*3*0.5 (tie) = 9.5 of 3 * 4 = 12 -> 0.791667
def test_weighted_auc_with_tie():
    s = np.array([0.8, 0.4, 0.6, 0.4])
    y = np.array([1, 1, 0, 0])
    w = np.array([2.0, 1.0, 1.0, 3.0])
    assert sc.weighted_auc(s, y, w) == pytest.approx(9.5 / 12)
    assert np.isnan(sc.weighted_auc(s, np.ones(4), w))


def test_weighted_brier():
    # (1 * 0.2^2 + 3 * 0.3^2) / 4 = 0.0775
    assert sc.weighted_brier(np.array([0.2, 0.7]), np.array([0, 1]), np.array([1.0, 3.0])) \
        == pytest.approx(0.0775)


def test_fire_table_and_summary():
    # fire a: the budget toy; fire b: no slow area (left out of recall and AUC);
    # fire c: two points, slow one ranked first: recall at 20% = 10/20 of its slow
    #   weight (budget 0.2 * 50 = 10 of the slow point's 20) = 0.5, AUC 1
    p = np.r_[S, 0.3, 0.2, 0.7, 0.4]
    y = np.r_[Y, 0, 0, 1, 0]
    w = np.r_[W, 5.0, 5.0, 20.0, 30.0]
    fire = np.array(["a"] * 4 + ["b"] * 2 + ["c"] * 2)
    t = sc.fire_table(p, y, w, fire)
    assert list(t.index) == ["a", "b", "c"]
    assert t.loc["a", "recall_20"] == pytest.approx(0.1875)
    assert np.isnan(t.loc["b", "recall_20"]) and np.isnan(t.loc["b", "auc"])
    assert t.loc["c", "recall_20"] == pytest.approx(0.5)
    assert t.loc["c", "auc"] == pytest.approx(1.0)
    assert t.loc["a", "slow_share"] == pytest.approx(0.8)
    assert t.loc["c", "brier"] == pytest.approx((20 * 0.09 + 30 * 0.16) / 50)
    s = sc.summarize(t, p, y, w)
    assert s["main"] == pytest.approx((0.1875 + 0.5) / 2)
    assert s["n_fires"] == 3 and s["n_no_slow"] == 1 and s["n_all_slow"] == 0
    assert s["auc_within"] == pytest.approx((t.loc["a", "auc"] + 1.0) / 2)
    assert s["auc_pooled"] == pytest.approx(sc.weighted_auc(p, y, w))
    assert s["brier_pooled"] == pytest.approx(sc.weighted_brier(p, y, w))
    assert set(sc.BUDGETS) == {0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40}
    assert s["recall_40"] == pytest.approx(np.nanmean(t["recall_40"]))
