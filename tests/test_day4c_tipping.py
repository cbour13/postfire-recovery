"""Tipping point for management censoring (analysis/management.py, step 5d).

A point censored before year 15 at year c, not recovered by c, is imputed
with q = P(recovered by 15 | not by c) = 1 - S(15) / S(c) from its severity x
vegetation group's weighted Kaplan-Meier (S(0) = 1). Management-censored
points get q (1 - delta), capped to [0, 1]; points censored by reburn or a
gap get q. Points whose status by 15 is known keep it.

Hand-worked:
  S(1..15) with S(3) = 0.8, S(15) = 0.4: c = 3 -> q = 1 - 0.4/0.8 = 0.5;
  c = 0 -> q = 1 - 0.4 = 0.6.
  y = (1, 0, ?, ?), area = (1, 2, 1, 1), q = (., ., 0.4, 0.6), managed = (., ., yes, no):
  delta = 0.5: (1, 0, 0.2, 0.6) -> share 1.8 / 5 = 0.36
  delta = -1:  (1, 0, 0.8, 0.6) -> 2.4 / 5 = 0.48
  delta = -2 with q = 0.6 for the managed point: 1.8 -> capped at 1.
Flip search: the nearest delta on each side of 0 where the conclusion changes,
by a grid then bisection; for "delta < 0.3" it is 0.3 above and none below.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import management as mg  # noqa: E402


def test_conditional_rate():
    S = np.linspace(0.9, 0.4, 15)
    S[2] = 0.8
    q = mg.conditional_rate(S, np.array([3, 0]), horizon=15)
    assert q == pytest.approx([0.5, 0.6])


def test_imputed_outcome_and_share():
    y = np.array([1.0, 0.0, np.nan, np.nan])
    known = np.array([True, True, False, False])
    q = np.array([np.nan, np.nan, 0.4, 0.6])
    managed = np.array([False, False, True, False])
    area = np.array([1.0, 2.0, 1.0, 1.0])
    y_half = mg.impute(y, known, q, managed, 0.5)
    assert y_half == pytest.approx([1, 0, 0.2, 0.6])
    assert (area * y_half).sum() / area.sum() == pytest.approx(0.36)
    assert mg.impute(y, known, q, managed, -1.0) == pytest.approx([1, 0, 0.8, 0.6])
    q2 = np.array([np.nan, np.nan, 0.6, 0.6])
    assert mg.impute(y, known, q2, managed, -2.0)[2] == pytest.approx(1.0)


def test_flip_search():
    up, down = mg.find_flips(lambda d: d < 0.3, lo=-1.0, hi=1.0, step=0.1, tol=1e-6)
    assert up == pytest.approx(0.3, abs=1e-5)
    assert down is None
