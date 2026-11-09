"""Weighted 10th percentile and entropy-balancing control weights.

Weighted percentile definition (Part B): the smallest value whose cumulative
normalized weight is at least q.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from intermediate_models import effective_n, entropy_balance, weighted_quantile  # noqa: E402


def test_quantile_equal_weights_1_to_10():
    values = np.arange(1, 11)
    # Value 1 alone already holds 0.10 of the weight.
    assert weighted_quantile(values, np.ones(10), 0.10) == 1
    assert weighted_quantile(values, np.ones(10), 0.50) == 5


def test_quantile_one_value_carries_most_weight():
    values = [1, 2, 3, 4, 5]
    # Normalized weights 0.01, 0.01, 0.01, 0.96, 0.01: cumulative 0.03 before 4, 0.99 at 4.
    assert weighted_quantile(values, [1, 1, 1, 96, 1], 0.10) == 4
    # Heavy weight on the smallest value: 50/54 >= 0.10 at value 1.
    assert weighted_quantile(values, [50, 1, 1, 1, 1], 0.10) == 1


def test_quantile_sorts_values_and_carries_their_weights():
    # Sorted: 1 (0.05), 2 (0.15), 3 (0.80); cumulative 0.05, 0.20, 1.00.
    assert weighted_quantile([3, 1, 2], [8, 0.5, 1.5], 0.10) == 2


def test_effective_n():
    assert effective_n(np.ones(4)) == pytest.approx(4.0, abs=1e-12)
    # (0.5 + 0.5 + 1.5 + 1.5)^2 / (0.25 + 0.25 + 2.25 + 2.25) = 16 / 5
    assert effective_n([0.5, 0.5, 1.5, 1.5]) == pytest.approx(3.2, abs=1e-12)


def test_entropy_balance_matches_targets():
    x = np.array([
        [1, 0, 0.30, 1200], [2, 0, 0.10, 900], [3, 1, 0.45, 1500], [4, 1, 0.50, 1700],
        [5, 0, 0.20, 1100], [6, 1, 0.60, 1300], [7, 0, 0.25, 800], [8, 1, 0.55, 1600],
        [9, 1, 0.40, 1000], [10, 0, 0.35, 1400],
    ], dtype=float)
    target = np.array([6.0, 0.65, 0.42, 1350.0])
    w = entropy_balance(x, target)
    assert np.all(w > 0)
    assert w.sum() == pytest.approx(len(x), abs=1e-9)
    np.testing.assert_allclose(w @ x / w.sum(), target, rtol=0, atol=1e-6)


def test_entropy_balance_known_answer_one_binary_covariate():
    # Max entropy with one binary covariate: equal weights within each group,
    # group totals set by the target. 4 * 0.25 / 2 = 0.5 and 4 * 0.75 / 2 = 1.5.
    w = entropy_balance(np.array([[0.0], [0.0], [1.0], [1.0]]), np.array([0.75]))
    np.testing.assert_allclose(w, [0.5, 0.5, 1.5, 1.5], rtol=0, atol=1e-9)


def test_entropy_balance_target_at_unweighted_mean_gives_equal_weights():
    x = np.array([[1.0, 10.0], [2.0, 30.0], [3.0, 20.0], [6.0, 40.0]])
    w = entropy_balance(x, x.mean(axis=0))
    np.testing.assert_allclose(w, np.ones(4), rtol=0, atol=1e-9)


def test_entropy_balance_cannot_reach_target_outside_controls():
    # No weighting of values 1 to 3 has a mean of 5, so balance must fail.
    w = entropy_balance(np.array([[1.0], [2.0], [3.0]]), np.array([5.0]))
    assert abs(w @ np.array([1.0, 2.0, 3.0]) / w.sum() - 5.0) > 0.01
