"""Holm's adjustment (analysis/holm.py; docs/hypotheses.md).

p_adj(k) = max over j <= k of min(1, (m - j + 1) p(j)), p sorted ascending,
reported in the original order.

Hand-worked, m = 5, p = (0.01, 0.04, 0.03, 0.005, 0.5):
  sorted 0.005, 0.01, 0.03, 0.04, 0.5
  x 5, 4, 3, 2, 1 -> 0.025, 0.04, 0.09, 0.08, 0.5
  running max     -> 0.025, 0.04, 0.09, 0.09, 0.5
  original order  -> (0.04, 0.09, 0.09, 0.025, 0.5); rejected at 5%: the 1st and 4th.
Independent answer: statsmodels' multipletests(method="holm").
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import holm  # noqa: E402


def test_hand_answer():
    adj = holm.holm(np.array([0.01, 0.04, 0.03, 0.005, 0.5]))
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.025, 0.5])
    assert (adj <= 0.05).tolist() == [True, False, False, True, False]


def test_capped_at_one():
    assert holm.holm(np.array([0.4, 0.6])).tolist() == pytest.approx([0.8, 0.8])


def test_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(4).uniform(0, 0.2, 7)
    assert holm.holm(p) == pytest.approx(multipletests(p, method="holm")[1], rel=1e-12)


def test_bootstrap_p_of_zero_enters_at_its_bound():
    assert holm.bootstrap_p(0.0, 9999) == (pytest.approx(1 / 9999), True)
    assert holm.bootstrap_p(0.03, 9999) == (0.03, False)
