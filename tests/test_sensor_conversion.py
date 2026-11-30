"""extract/sensor_conversion.py: the candidate conversions between satellites
(the written plan for the second round of analysis, kept outside the
repository, section 5.1), written before the code.

D is the older satellite minus the reference, M their mean. Candidates, in
order: pooled line D = a + b M; pooled natural cubic spline in M with knots
at the 5th, 35th, 65th and 95th percentiles of M; one line per vegetation
group; one spline per group. The map solves older - y = h((older + y) / 2)
for y: in closed form for a line, numerically for a curve.

Hand-worked:
  Natural cubic spline basis (Hastie et al., eq. 5.4-5.5) with knots 0, 1,
  2, 3: N1 = 1, N2 = x, N3 = d1 - d3, N4 = d2 - d3,
  d_k(x) = [(x - k)+^3 - (x - 3)+^3] / (3 - k).
    x = 2.5: d1 = 15.625 / 3 = 5.208333, d2 = 3.375 / 2 = 1.6875, d3 = 0.125,
             N3 = 5.083333, N4 = 1.5625
    x = 0.5: d1 = 0.125 / 3 = 0.041667, d2 = d3 = 0: N3 = 0.041667, N4 = 0
    x = 4, 5, 6: N3 = (63/3 - 7), (117/3 - 19), (189/3 - 37) = 14, 20, 26,
             linear beyond the last knot (slope 6), as a natural spline must be
  Map of a line a = 0.02, b = 0.1: c = -0.02 / 1.05 = -0.019048, d = 0.95 / 1.05
    = 0.904762 (tests/test_calibration_file.py); the numeric solve must agree.
  Map of the curve h(M) = 0.1 M^2 at older = 0.5: y = 0.5 - 0.1 ((0.5 + y) / 2)^2,
    fixed point y = 0.476177 (0.476177 -> M = 0.488089, 0.1 M^2 = 0.023823).
  Chain: f57 y = -0.02 + 1.05 x and f78 y = -0.03 + 1.1 x give
    g5(0.5) = -0.03 + 1.1 x (-0.02 + 0.525) = -0.03 + 0.5555 = 0.5255.
  Even-count medians of 0.1, 0.4, 0.2, 0.3: lower middle 0.2, upper 0.3,
    mean of the two 0.25.
  Corrected summer: scenes L5 0.5, L7 0.5, L5 0.6 with g5(x) = x + 0.01 and
    g7(x) = x + 0.02 give 0.51, 0.52, 0.61, median 0.52; two scenes are not a
    valid summer.
  Selection: the first candidate in order whose tests all pass.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import sensor_conversion as sc  # noqa: E402


def test_natural_spline_basis_by_hand():
    knots = np.array([0.0, 1.0, 2.0, 3.0])
    B = sc.natural_spline_basis(np.array([2.5, 0.5, 4.0, 5.0, 6.0]), knots)
    assert B.shape == (5, 4)
    assert B[:, 0].tolist() == [1.0] * 5
    assert B[:, 1].tolist() == [2.5, 0.5, 4.0, 5.0, 6.0]
    assert B[0, 2] == pytest.approx(5.083333, abs=1e-6) and B[0, 3] == pytest.approx(1.5625)
    assert B[1, 2] == pytest.approx(0.041667, abs=1e-6) and B[1, 3] == 0.0
    assert B[2:, 2].tolist() == pytest.approx([14.0, 20.0, 26.0])


def test_spline_fit_recovers_a_line_exactly():
    m = np.linspace(0.1, 0.9, 50)
    d = 0.02 + 0.1 * m
    curve = sc.fit_spline(d, m)
    assert curve(np.array([0.2, 0.5, 0.8])) == pytest.approx(0.02 + 0.1 * np.array([0.2, 0.5, 0.8]), abs=1e-10)
    assert curve.knots == pytest.approx(np.percentile(m, [5, 35, 65, 95]))


def test_numeric_map_agrees_with_the_closed_form_for_a_line():
    line = sc.fit_line(np.array([0.02 + 0.1 * x for x in (0.1, 0.5, 0.9)]), np.array([0.1, 0.5, 0.9]))
    older = np.array([0.1, 0.5, 0.9])
    closed = -0.02 / 1.05 + 0.95 / 1.05 * older
    assert sc.map_values(line, older) == pytest.approx(closed, abs=1e-12)
    assert sc.invert(line, older) == pytest.approx(closed, abs=1e-9)


def test_numeric_map_of_a_curve_by_hand():
    h = lambda m: 0.1 * np.asarray(m) ** 2  # noqa: E731
    y = sc.invert(h, np.array([0.5]))
    assert y == pytest.approx([0.476177], abs=1e-5)
    assert abs(0.5 - y[0] - h((0.5 + y[0]) / 2)) < 1e-9


def test_monotone_check():
    assert sc.strictly_increasing(lambda x: 0.1 + 0.9 * np.asarray(x), 0.0, 1.0)
    assert not sc.strictly_increasing(lambda x: np.sin(4 * np.asarray(x)), 0.0, 1.0)


def test_chain_by_hand():
    f57 = lambda x: -0.02 + 1.05 * np.asarray(x)  # noqa: E731
    f78 = lambda x: -0.03 + 1.1 * np.asarray(x)   # noqa: E731
    g5 = sc.chain(f57, f78)
    assert g5(np.array([0.5])) == pytest.approx([0.5255], abs=1e-12)


def test_even_count_median_conventions():
    v = np.array([0.1, 0.4, 0.2, 0.3])
    assert sc.median_by(v, "lower") == pytest.approx(0.2)
    assert sc.median_by(v, "upper") == pytest.approx(0.3)
    assert sc.median_by(v, "mean") == pytest.approx(0.25)
    assert sc.median_by(np.array([0.3, 0.1, 0.2]), "mean") == pytest.approx(0.2)


def test_corrected_summer_by_hand():
    maps = {"L5": lambda x: np.asarray(x) + 0.01, "L7": lambda x: np.asarray(x) + 0.02}
    value, n = sc.corrected_summer(np.array([0.5, 0.5, 0.6]), np.array(["L5", "L7", "L5"]), maps, "mean")
    assert value == pytest.approx(0.52) and n == 3
    value, n = sc.corrected_summer(np.array([0.5, 0.5]), np.array(["L5", "L7"]), maps, "mean")
    assert np.isnan(value) and n == 2


def test_held_out_gaps_leave_one_cluster_or_year_out():
    # Two clusters with different offsets; a pooled line fitted on one maps the other.
    pairs = pd.DataFrame({"older": [0.5, 0.3, 0.7, 0.4, 0.6], "newer": [0.48, 0.28, 0.68, 0.37, 0.57],
                          "veg_group": ["forest"] * 5, "cluster_id": ["c1", "c1", "c1", "c2", "c2"],
                          "summer": [2013, 2013, 2013, 2014, 2014]})
    gaps = sc.held_out_gaps(pairs, "pooled_line", "cluster_id")
    assert gaps == pytest.approx([-0.01, -0.01, -0.01, 0.01, 0.01], abs=1e-12)
    assert sc.held_out_gaps(pairs, "pooled_line", "summer") == pytest.approx(gaps, abs=1e-12)


def test_select_first_passing_candidate():
    results = pd.DataFrame({"candidate": sc.CANDIDATES, "passed": [False, False, True, True]})
    assert sc.select(results) == "group_lines"
    results["passed"] = False
    assert sc.select(results) is None
