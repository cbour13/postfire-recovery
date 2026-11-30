"""analysis/h4.py's pieces that had no known-answer test (a finding of the
code audit at the start of the second round of analysis): outcome(),
share_difference(), pipeline_p() and the estimate part of test_h4().

Hand-worked:
  outcome: statuses recovered_by_15, not_recovered_by_15, spans_15,
    censored_before_15. Upper bound: y = 1, 0, 0, 0 and the fourth is left
    out; lower bound: spans_15 counts as recovered, y = 1, 0, 1, 0.
  share_difference: y = 1, 0, 1, 1; w = 1, 1, 2, 1; forest = 1, 1, 0, 0:
    forest (1 x 1 + 1 x 0) / 2 = 0.5; shrubland (2 x 1 + 1 x 1) / 3 = 1; -0.5.
  pipeline_p: draws -0.3, -0.2, -0.1, 0.1, NaN: 3/4 at or below 0, 1/4 at or
    above, 2 x 1/4 = 0.5; draws -1, -1: 2 x 0 = 0; draws -1, 1: 2 x 1/2 = 1.
  test_h4's estimate: forest fire F1 (y 1 w 2; y 0 w 1), F2 (y 1 w 1; y 0 w 1):
    forest share (2 + 1) / 5 = 0.6; shrubland S1 (y 1 w 1; y 1 w 1), S2
    (y 0 w 2): 2 / 4 = 0.5; the forest coefficient of the weighted linear
    probability model with an intercept is the difference, 0.1.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import h4  # noqa: E402


def test_outcome_by_bound():
    status = ["recovered_by_15", "not_recovered_by_15", "spans_15", "censored_before_15"]
    y, keep = h4.outcome(status, "upper")
    assert y.tolist() == [1, 0, 0, 0] and keep.tolist() == [True, True, True, False]
    y, keep = h4.outcome(status, "lower")
    assert y.tolist() == [1, 0, 1, 0] and keep.tolist() == [True, True, True, False]


def test_share_difference_by_hand():
    assert h4.share_difference([1, 0, 1, 1], [1, 1, 2, 1], [1, 1, 0, 0]) == pytest.approx(-0.5)


def test_pipeline_p_by_hand():
    assert h4.pipeline_p([-0.3, -0.2, -0.1, 0.1, np.nan]) == pytest.approx(0.5)
    assert h4.pipeline_p([-1.0, -1.0]) == 0.0
    assert h4.pipeline_p([-1.0, 1.0]) == pytest.approx(1.0)


def test_test_h4_estimate_and_shares():
    d = {"y": np.array([1, 0, 1, 0, 1, 1, 0], dtype=float),
         "w": np.array([2, 1, 1, 1, 1, 1, 2], dtype=float),
         "fire": np.array(["F1", "F1", "F2", "F2", "S1", "S1", "S2"]),
         "forest": np.array([1, 1, 1, 1, 0, 0, 0], dtype=float)}
    res = h4.test_h4(d, n_draws=99, seed=42, interval=False)
    assert res["forest_share"] == pytest.approx(0.6)
    assert res["shrubland_share"] == pytest.approx(0.5)
    assert res["estimate"] == pytest.approx(0.1, abs=1e-12)
    assert (res["n_points"], res["n_fires"], res["n_draws"]) == (7, 4, 99)
    assert 0.0 <= res["p"] <= 1.0 and "ci_lo" not in res
