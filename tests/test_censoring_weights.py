"""Censoring weights (analysis/ipcw.py; the model and its timing decided before
any analysis result).

One discrete-time logistic model of the record ending by reburn or
management. Row t of a point asks: the point's record was natural through
summer t - 1; is summer t still natural? (shifted by one, decided before any
analysis result).
  censor_reason none:        rows 1 .. last natural summer L, no event
  reburn or management:      rows 1 .. L + 1, the event in row L + 1
                             (L = 0 when the record ends before year 1)
Gap and end-of-data censoring are not modeled. prev_ri is the RI of the
latest observed summer before t; with none observed yet, prev_ri = 0 and
none_yet = 1 (gaps carry the last observed RI forward).

Weight for a point still natural at summer t:
  W(t) = product over rows s = 1 .. t of P(no event | numerator) / P(no event | full)
Trimmed at the 1st and 99th percentiles of all point-year weights.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import ipcw  # noqa: E402


def points_frame(rows):
    return pd.DataFrame(rows, columns=["point_id", "censor_reason", "last_natural", "last_year"])


def ri_frame(rows):
    return pd.DataFrame(rows, columns=["point_id", "rel_year", "ri"])


# ------------------------------------------------------------ the rows

def test_build_rows_by_hand():
    """P1: record runs to the end (year 4); year 2 is a gap.
         rows 1-4, no event; prev_ri 0 (none yet), 0.5, 0.5 (gap carried), 0.7.
    P2: managed after summer 2; year 1 is a gap.
         rows 1-3, event in row 3; prev_ri 0, 0 (both none yet), 0.6.
    P3: reburned before year 1 (L = 0): one row, the event, none yet."""
    points = points_frame([("P1", "none", 4, 4), ("P2", "management", 2, 5),
                           ("P3", "reburn", 0, 5)])
    observed = ri_frame([("P1", 1, 0.5), ("P1", 3, 0.7), ("P1", 4, 0.8), ("P2", 2, 0.6)])
    rows = ipcw.build_rows(points, observed).set_index(["point_id", "rel_year"])

    p1 = rows.loc["P1"]
    assert p1.index.tolist() == [1, 2, 3, 4]
    assert p1["event"].tolist() == [0, 0, 0, 0]
    assert p1["prev_ri"].tolist() == pytest.approx([0.0, 0.5, 0.5, 0.7])
    assert p1["none_yet"].tolist() == [1, 0, 0, 0]
    assert p1["natural"].tolist() == [True] * 4

    p2 = rows.loc["P2"]
    assert p2.index.tolist() == [1, 2, 3]
    assert p2["event"].tolist() == [0, 0, 1]
    assert p2["prev_ri"].tolist() == pytest.approx([0.0, 0.0, 0.6])
    assert p2["none_yet"].tolist() == [1, 1, 0]
    assert p2["natural"].tolist() == [True, True, False]

    p3 = rows.loc["P3"]
    assert p3.index.tolist() == [1]
    assert p3["event"].tolist() == [1]
    assert p3["none_yet"].tolist() == [1]
    assert p3["natural"].tolist() == [False]


def test_year_bins():
    assert ipcw.year_bin([1, 2, 3, 5, 6, 10, 11, 15, 16, 24]).tolist() == [
        "1-2", "1-2", "3-5", "3-5", "6-10", "6-10", "11-15", "11-15", "16+", "16+"]


# ------------------------------------------------------------ the weights

def ten_points():
    """A ends before year 1; B and C after summer 1; D after summer 2;
    E to J run to the end of the data (year 3).
    Row 1: 10 at risk, 1 event (A)      hazard 1/10
    Row 2:  9 at risk, 2 events (B, C)  hazard 2/9
    Row 3:  7 at risk, 1 event (D)      hazard 1/7
    Share still natural: year 1 9/10, year 2 7/10, year 3 6/10."""
    pts = [("A", "management", 0, 3), ("B", "reburn", 1, 3), ("C", "management", 1, 3),
           ("D", "management", 2, 3)] + [(p, "none", 3, 3) for p in "EFGHIJ"]
    return ipcw.build_rows(points_frame(pts), ri_frame([]))


def year_dummies(rows):
    return pd.get_dummies(rows["rel_year"]).to_numpy(dtype=float)


def test_no_covariates_weight_is_one_over_share_uncensored():
    """One indicator per year and no other covariate, unstabilized (numerator 1):
    the fitted hazards are the shares above, so the weight at year t is
    1 / (share still natural at t): 10/9, 10/7, 10/6."""
    rows = ten_points()
    X = year_dummies(rows)
    beta = ipcw.fit_logistic(X, rows["event"].to_numpy(), np.zeros(X.shape[1]))
    h = ipcw.predict(X, beta)
    assert h[rows["rel_year"].to_numpy() == 2][0] == pytest.approx(2 / 9)
    w = ipcw.cumulative_weights(rows, h_full=h)
    natural = rows[rows["natural"]].assign(w=w[rows["natural"].to_numpy()])
    expected = {1: 10 / 9, 2: 10 / 7, 3: 10 / 6}
    for _, r in natural.iterrows():
        assert r["w"] == pytest.approx(expected[r["rel_year"]])


def test_same_numerator_and_denominator_gives_one():
    rows = ten_points()
    X = year_dummies(rows)
    h = ipcw.predict(X, ipcw.fit_logistic(X, rows["event"].to_numpy(), np.zeros(X.shape[1])))
    w = ipcw.cumulative_weights(rows, h_full=h, h_num=h)
    assert np.allclose(w, 1.0, rtol=0, atol=1e-12)


def test_penalty_keeps_zero_event_fire_finite():
    """100 rows, no events, one penalized column (lambda 0.01). Unpenalized,
    the coefficient runs to minus infinity; penalized, it solves the score
    equation 100 * sigmoid(beta) + 0.01 * beta = 0. By hand: at -7.23,
    100 * 7.240e-4 - 0.0723 = +0.0001; at -7.232, 0.072255 - 0.07232 =
    -0.00007; so the root is about -7.231."""
    X = np.ones((100, 1))
    beta = ipcw.fit_logistic(X, np.zeros(100), np.array([0.01]))
    assert np.isfinite(beta[0])
    score = 100 / (1 + np.exp(-beta[0])) + 0.01 * beta[0]
    assert score == pytest.approx(0.0, abs=1e-8)
    assert beta[0] == pytest.approx(-7.231, abs=0.002)


def test_trim_at_1st_and_99th_percentiles():
    """1, 2, ..., 100. numpy's linear rule: 1st percentile at position
    0.01 * 99 = 0.99, so 1.99; 99th at 98.01, so 99.01. Only 1 and 100 change."""
    w = np.arange(1, 101, dtype=float)
    trimmed, lo, hi = ipcw.trim(w)
    assert lo == pytest.approx(1.99) and hi == pytest.approx(99.01)
    assert trimmed[0] == pytest.approx(1.99) and trimmed[-1] == pytest.approx(99.01)
    assert np.array_equal(trimmed[1:-1], w[1:-1])
    assert (trimmed != w).mean() == pytest.approx(0.02)
