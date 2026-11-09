"""Holm-adjusted p-values that are only bounds (analysis/holm.py).

A bootstrap p with no draw as extreme enters at its upper bound 1/B. An
adjusted p(k) = max over j <= k of min(1, (m - j + 1) p(j)) is then only a
bound too when the maximum comes from a bounded p alone; if an exact p
reaches the same maximum, the value is exact.

Hand-worked, m = 5, the family's p-values (H1 a bound of 1/9,999, H4 exactly
1/9,999):
  sorted H1, H4, H3 0.66, H5 0.854, H2 0.964
  scaled 5/9999 (bound), 4/9999, 1.98 -> 1, ...
  running max 5/9999 (bound), 5/9999 (bound: from H1 alone), 1, 1, 1
  shown "<= 0.0005" for H1 and H4, "1" for the others.
Second case, m = 2: p = 0.0001 (bound), 0.01 -> 0.0002 (bound), 0.01 (exact).
Third, m = 2: p = 0.01 (bound), 0.02 -> scaled 0.02 (bound), 0.02 (exact):
  0.02 (bound), then 0.02 reached by the exact p, so exact.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import holm  # noqa: E402


def test_bound_carries_into_the_adjusted_p():
    p = np.array([1 / 9999, 0.964, 0.66, 1 / 9999, 0.854])
    bound = np.array([True, False, False, False, False])
    adj, adj_bound = holm.holm_with_bounds(p, bound)
    assert adj == pytest.approx([5 / 9999, 1, 1, 5 / 9999, 1])
    assert adj_bound.tolist() == [True, False, False, True, False]
    text = [holm.p_text(a, b) for a, b in zip(adj, adj_bound)]
    assert text == ["<= 0.0005", "1", "1", "<= 0.0005", "1"]


def test_an_exact_p_that_dominates_is_exact():
    adj, adj_bound = holm.holm_with_bounds(np.array([0.0001, 0.01]), np.array([True, False]))
    assert adj == pytest.approx([0.0002, 0.01])
    assert adj_bound.tolist() == [True, False]


def test_an_exact_p_reaching_the_same_maximum_is_exact():
    adj, adj_bound = holm.holm_with_bounds(np.array([0.01, 0.02]), np.array([True, False]))
    assert adj == pytest.approx([0.02, 0.02])
    assert adj_bound.tolist() == [True, False]


def test_p_text():
    assert holm.p_text(1 / 9999, True) == "<= 0.0001"
    assert holm.p_text(0.0531, False) == "0.053"
    assert holm.p_text(0.66007, False) == "0.66"
