"""The LandTrendr year-1 subset quoted in docs/findings.md
(analysis/landtrendr.year1_subset): per fire, main run only, points
LandTrendr calls recovered in year 1 that we call recovered in a later year,
and the share of them at severity 1 or 2.

Hand-worked, fire X:
  LT 1, ours 3, sev 1   in
  LT 1, ours 5, sev 4   in
  LT 1, ours 1, sev 2   out (same year)
  LT 1, ours none, sev 2  out (not recovered by ours)
  LT 2, ours 4, sev 1   out (LandTrendr year 2)
  LT 1, ours 6, sev 1, sensitivity run   out (not the main run)
  -> 2 points, 1 at severity 1-2, share 0.5. Fire Y has none: 0 points.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import landtrendr  # noqa: E402


def test_year1_subset_by_hand():
    points = pd.DataFrame({
        "fire_name": ["X"] * 6 + ["Y"],
        "run": ["main"] * 5 + ["recovery_threshold_1", "main"],
        "point_id": ["a", "b", "c", "d", "e", "f", "g"],
        "lt_year": [1, 1, 1, 1, 2, 1, 3],
        "ours_year": [3, 5, 1, np.nan, 4, 6, 4]})
    severity = pd.Series({"a": 1, "b": 4, "c": 2, "d": 2, "e": 1, "f": 1, "g": 2})
    out = landtrendr.year1_subset(points, severity).set_index("fire_name")
    assert out.loc["X", "n_points"] == 2
    assert out.loc["X", "n_severity_1_2"] == 1
    assert out.loc["X", "share_severity_1_2"] == pytest.approx(0.5)
    assert out.loc["Y", "n_points"] == 0
    assert np.isnan(out.loc["Y", "share_severity_1_2"])
