"""Rules decided after the first run of the intermediate models, before any
analysis result.

1. If exact balance leaves a fire with fewer than 100 effective controls, its
   target moves along the straight line toward its controls' mean, just far
   enough that the effective number of controls is 100. Fires that reach 100
   with exact balance keep it.
2. The correlogram subtracts each fire's mean control RI before computing
   correlations.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from intermediate_models import (  # noqa: E402
    balance_with_min_effective_n, correlogram, effective_n, entropy_balance, subtract_group_mean,
)


def binary_case():
    # 1,000 controls, 50 of them forest (5%); the burned target is 90% forest.
    x = np.zeros((1000, 1))
    x[:50] = 1.0
    return x, np.array([0.9])


def test_exact_balance_in_binary_case_leaves_fewer_than_100():
    # Equal weights within each group, so effective n = 1 / (p^2/50 + (1 - p)^2/950).
    x, target = binary_case()
    expected = 1 / (0.9 ** 2 / 50 + 0.1 ** 2 / 950)
    assert expected < 100
    assert effective_n(entropy_balance(x, target)) == pytest.approx(expected, abs=1e-6)


def test_constrained_balance_ends_at_100_effective_controls():
    x, target = binary_case()
    w, share = balance_with_min_effective_n(x, target, 100)
    assert effective_n(w) == pytest.approx(100, abs=0.5)
    assert np.all(w > 0) and w.sum() == pytest.approx(1000, abs=1e-9)
    # Known answer: 1 / (p^2/50 + (1 - p)^2/950) = 100 gives 20 p^2 - 2 p - 8.5 = 0,
    # so p = (2 + sqrt(684)) / 40 = 0.70384, reached by moving the target
    # (p - 0.05) / (0.90 - 0.05) = 0.76922 of the way from the controls' mean.
    p = (2 + np.sqrt(684)) / 40
    assert w @ x[:, 0] / w.sum() == pytest.approx(p, abs=1e-3)
    assert share == pytest.approx((p - 0.05) / 0.85, abs=1e-3)


def test_constrained_balance_several_covariates():
    rng = np.random.default_rng(5)
    x = np.column_stack([rng.normal(0, 1, 400), rng.binomial(1, 0.2, 400)])
    target = np.array([1.5, 0.8])
    assert effective_n(entropy_balance(x, target)) < 100
    w, share = balance_with_min_effective_n(x, target, 100)
    assert 0 < share < 1
    assert effective_n(w) == pytest.approx(100, abs=0.5)
    assert np.all(w > 0) and w.sum() == pytest.approx(400, abs=1e-9)
    # The weighted means sit on the line from the controls' mean to the target.
    moved = x.mean(axis=0) + share * (target - x.mean(axis=0))
    np.testing.assert_allclose(w @ x / w.sum(), moved, rtol=0, atol=1e-6)


def test_constrained_balance_is_exact_when_not_binding():
    rng = np.random.default_rng(3)
    x = np.column_stack([rng.normal(0, 1, 500), rng.uniform(0, 1, 500)])
    target = x.mean(axis=0) + np.array([0.1, 0.02])
    w, share = balance_with_min_effective_n(x, target, 100)
    assert share == 1.0
    assert effective_n(w) >= 100
    np.testing.assert_array_equal(w, entropy_balance(x, target))
    np.testing.assert_allclose(w @ x / w.sum(), target, rtol=0, atol=1e-6)


# Fire G1 sits around 2 and G2 around -2. Within each fire, the two points of
# each close pair (100 m apart) lie on opposite sides of the fire's mean.
X = np.array([0, 100, 10000, 10100, 0, 100, 20000, 20100], dtype=float)
VALUES = np.array([3.0, 1.0, 1.0, 3.0, -1.0, -3.0, -3.0, -1.0])
FIRES = np.array(["G1"] * 4 + ["G2"] * 4)


def test_subtract_fire_mean():
    np.testing.assert_allclose(subtract_group_mean(VALUES, FIRES), [1, -1, -1, 1, 1, -1, -1, 1],
                               rtol=0, atol=1e-12)


def test_demeaning_removes_correlation_from_differences_between_fires():
    zeros = np.zeros(len(X))
    # Raw pairs (3,1), (1,3), (-1,-3), (-3,-1), both orders: mean 0, variance 5,
    # covariance 3, so r = 0.6 although every close pair disagrees within its fire.
    raw = correlogram(X, zeros, VALUES, FIRES)
    assert raw["corr"].iloc[0] == pytest.approx(0.6, abs=1e-12)
    centred = correlogram(X, zeros, subtract_group_mean(VALUES, FIRES), FIRES)
    assert centred["corr"].iloc[0] == pytest.approx(-1.0, abs=1e-12)
