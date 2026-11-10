"""Calibration and explanation (model/explain.py).

Calibration toy (logit of the predicted risk x, label y, weight w):
  x = -1: y = 1 weight 1, y = 0 weight 3 -> observed share 0.25
  x = +1: y = 1 weight 3, y = 0 weight 1 -> observed share 0.75
  Fitting y on a + b x with two x values reproduces both shares exactly:
  a - b = logit 0.25 = -ln 3, a + b = ln 3 -> a = 0, slope b = ln 3 = 1.098612.
  Calibration-in-the-large (slope fixed at 1, x as offset) solves
  sum w (y - expit(a + x)) = 0; the toy is symmetric, so a = 0.
  All x = 0 (risk 0.5) with weighted share 0.75: intercept logit 0.75 = ln 3;
  the slope is undefined (x doesn't vary).

Reliability bins toy: risk 0.1 0.2 0.6 0.8, slow 0 1 1 1, equal weight, 2
  bins. Each point's weight midpoint as a share of the total: 1/8, 3/8, 5/8,
  7/8 -> bins 0 0 1 1. Bin 0: mean risk 0.15, observed 0.5; bin 1: 0.7, 1.0.

Weighted rank correlation toy: x 1 2 3, y 1 3 2 (ranks equal the values).
  Equal weights: means 2, 2; covariance (1 + 0 + 0) / 3 = 1/3; variances
  2/3 -> r = 0.5. Weights 2 1 1: means 7/4; deviations x -0.75 0.25 1.25,
  y -0.75 1.25 0.25; covariance (2 x 0.5625 + 0.3125 + 0.3125) / 4 = 0.4375;
  variances (2 x 0.5625 + 0.0625 + 1.5625) / 4 = 0.6875 -> r = 0.636364.

Standardized mean difference toy: slow x 1, 3; not slow x 0, 2.
  Equal weights: means 2 and 1, variances 1 and 1 -> (2 - 1) / 1 = 1.
  Slow weights 3, 1: mean 1.5, variance (3 x 0.25 + 2.25) / 4 = 0.75 ->
  0.5 / sqrt((0.75 + 1) / 2) = 0.534522.

Partial dependence toys: predict = x0 * x1 with x1 = 1, 3: equal weights ->
  PD(x0 = 0.5) = 0.5 x 2 = 1, PD(2) = 4; weights 3, 1 -> mean x1 1.5 ->
  PD(2) = 3. Severity as three indicators: predict = 0.1 + 0.2 s2 + 0.3 s3 +
  0.6 s4 -> PD at classes 1 to 4 = 0.1, 0.3, 0.4, 0.7.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import explain as ex  # noqa: E402
import scores as sc  # noqa: E402

LN3 = np.log(3)


def calib_toy():
    x = np.array([-1.0, -1.0, 1.0, 1.0])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    w = np.array([1.0, 3.0, 3.0, 1.0])
    return 1 / (1 + np.exp(-x)), y, w


def test_calibration_slope_and_intercept():
    p, y, w = calib_toy()
    r = ex.calibration(p, y, w)
    assert r["slope"] == pytest.approx(LN3, abs=1e-8)
    assert r["intercept"] == pytest.approx(0.0, abs=1e-8)


def test_calibration_constant_risk():
    p = np.full(4, 0.5)
    y = np.array([1.0, 0.0, 1.0, 1.0])
    r = ex.calibration(p, y, np.ones(4))
    assert r["intercept"] == pytest.approx(LN3, abs=1e-8)
    assert np.isnan(r["slope"])


def test_calibration_one_class_is_undefined():
    r = ex.calibration(np.array([0.2, 0.4]), np.zeros(2), np.ones(2))
    assert np.isnan(r["intercept"]) and np.isnan(r["slope"])


def test_reliability_bins():
    t = ex.reliability_bins(np.array([0.1, 0.2, 0.6, 0.8]), np.array([0, 1, 1, 1.0]),
                            np.ones(4), n_bins=2)
    np.testing.assert_allclose(t["mean_risk"], [0.15, 0.7])
    np.testing.assert_allclose(t["observed"], [0.5, 1.0])
    np.testing.assert_allclose(t["weight"], [2, 2])


def test_weighted_rank_corr():
    x, y = np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0])
    assert ex.weighted_rank_corr(x, y, np.ones(3)) == pytest.approx(0.5)
    assert ex.weighted_rank_corr(x, y, np.array([2.0, 1.0, 1.0])) == pytest.approx(0.636364,
                                                                                 abs=1e-6)
    assert np.isnan(ex.weighted_rank_corr(np.ones(3), y, np.ones(3)))


def test_weighted_smd():
    x = np.array([1.0, 3.0, 0.0, 2.0])
    slow = np.array([1, 1, 0, 0])
    assert ex.weighted_smd(x, slow, np.ones(4)) == pytest.approx(1.0)
    assert ex.weighted_smd(x, slow, np.array([3.0, 1.0, 1.0, 1.0])) == pytest.approx(
        0.534522, abs=1e-6)


def test_partial_dependence():
    X = np.array([[0.0, 1.0], [0.0, 3.0]])
    f = lambda Z: Z[:, 0] * Z[:, 1]  # noqa: E731
    np.testing.assert_allclose(ex.partial_dependence(f, X, np.ones(2), [0], [[0.5], [2.0]]),
                               [1.0, 4.0])
    np.testing.assert_allclose(ex.partial_dependence(f, X, np.array([3.0, 1.0]), [0], [[2.0]]),
                               [3.0])
    S = np.zeros((3, 3))
    g = lambda Z: 0.1 + 0.2 * Z[:, 0] + 0.3 * Z[:, 1] + 0.6 * Z[:, 2]  # noqa: E731
    np.testing.assert_allclose(ex.partial_dependence(g, S, np.ones(3), [0, 1, 2],
                                                     ex.SEVERITY_PATTERNS), [0.1, 0.3, 0.4, 0.7])
    assert (S == 0).all()      # the input isn't changed


def test_permute_within_keeps_rows_together_and_fires_apart():
    rng = np.random.default_rng(0)
    fire = np.array(["a"] * 3 + ["b"] * 3)
    V = np.column_stack([np.arange(6.0), 10 * np.arange(6.0)])
    P = ex.permute_within(V, fire, rng)
    assert sorted(P[:3, 0]) == [0, 1, 2] and sorted(P[3:, 0]) == [3, 4, 5]
    np.testing.assert_array_equal(P[:, 1], 10 * P[:, 0])       # columns move together
    const = np.array([7.0, 7, 7, 2, 2, 2])
    np.testing.assert_array_equal(ex.permute_within(const, fire, rng), const)


def test_permute_across_fires():
    rng = np.random.default_rng(1)
    fire = np.array(["a", "a", "b", "b", "b", "c"])
    v = np.array([1.0, 1, 2, 2, 2, 3])
    P = ex.permute_across_fires(v, fire, rng)
    per = {f: set(P[fire == f]) for f in "abc"}
    assert all(len(s) == 1 for s in per.values())                   # still one value per fire
    assert sorted(s.pop() for s in per.values()) == [1, 2, 3]
    with pytest.raises(ValueError):
        ex.permute_across_fires(np.array([1.0, 2, 2, 2, 2, 3]), fire, rng)


def test_permutation_importance():
    # predict = column 0; column 1 is unused noise; column 2 is constant within fire.
    # One fire of 5 points, the single slow point ranks first: recall at 20% = 1.
    X = np.column_stack([[5.0, 4, 3, 2, 1], [0.3, 0.1, 0.5, 0.2, 0.4], [1.0] * 5])
    y = np.array([1.0, 0, 0, 0, 0])
    w = np.ones(5)
    fire = np.array(["f"] * 5)
    score = lambda p: {"all": float(np.nanmean(  # noqa: E731
        sc.fire_table(p, y, w, fire, (0.2,))["recall_20"]))}
    groups = {"x0": ([0], "within"), "noise": ([1], "within"), "const": ([2], "within")}
    t = ex.permutation_importance(lambda Z: Z[:, 0], X, fire, groups, score, 20, 42)
    t = t.set_index("feature")
    assert (t["base"] == 1.0).all()
    assert t.loc["noise", "importance"] == 0 and t.loc["const", "importance"] == 0
    assert 0 < t.loc["x0", "importance"] <= 1
    again = ex.permutation_importance(lambda Z: Z[:, 0], X, fire, groups, score, 20, 42)
    np.testing.assert_array_equal(again["importance"], t.reset_index()["importance"])


def test_weighted_quantiles():
    # equal weights: midpoints of cumulative weight 1/8, 3/8, 5/8, 7/8 -> the
    # median sits halfway between 2 and 3; quantile 1/8 is the first value
    q = ex.weighted_quantiles(np.array([4.0, 1, 3, 2]), np.ones(4), [0.125, 0.5, 0.875])
    np.testing.assert_allclose(q, [1.0, 2.5, 4.0])
    # weight 3 on the value 1: midpoints 1.5/6, 3.5/6, 4.5/6, 5.5/6 -> median at 1.5/6 to
    # 3.5/6 interpolates 1 to 2 by (0.5 - 0.25) / (0.5833 - 0.25) = 0.75 -> 1.75
    q = ex.weighted_quantiles(np.array([1.0, 2, 3, 4]), np.array([3.0, 1, 1, 1]), [0.5])
    np.testing.assert_allclose(q, [1.75])
