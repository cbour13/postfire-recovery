"""Stage 2 helpers (analysis/stage2.py; decided during the first analysis).

Pre-fire RI slope per fire: the area-weighted mean RI of the fire's kept
burned points in each year -6 to -1, then the least-squares slope of those six
means on the year (each year counts once), in RI per year.
Hand-worked: fire A's means fall linearly, 1.05 at year -6 to 1.00 at year -1,
so its slope is -0.01. Year -6 has two points, RI 1.00 (area weight 3) and
1.20 (area weight 1): area-weighted mean (3.00 + 1.20) / 4 = 1.05, while the
plain mean (1.10) would give another slope. Fire B is flat at 1: slope 0.

Stage 2 design: intercept, rain_y12_pct / 10 (per 10 points of normal),
forest indicator, recent indicator, in that order.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import stage2  # noqa: E402


def test_prefire_slope_hand_worked():
    years = [-6, -6, -5, -4, -3, -2, -1]
    ri_a = [1.00, 1.20, 1.04, 1.03, 1.02, 1.01, 1.00]
    area_a = [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    panel = pd.DataFrame({
        "event_id": ["A"] * 7 + ["B"] * 6,
        "rel_year": years + [-6, -5, -4, -3, -2, -1],
        "ri": ri_a + [1.0] * 6,
        "area_weight": area_a + [2.0] * 6,
    })
    slopes = stage2.prefire_slopes(panel)
    assert slopes["A"] == pytest.approx(-0.01, abs=1e-12)
    assert slopes["B"] == pytest.approx(0.0, abs=1e-12)


def test_design_columns_and_units():
    fires = pd.DataFrame({"rain_y12_pct": [80.0, 125.0], "veg_group": ["forest", "shrubland"],
                          "fire_group": ["older", "recent"]})
    X = stage2.design(fires)
    assert list(X.columns) == ["intercept", "rain_per10", "forest", "recent"]
    np.testing.assert_allclose(X.to_numpy(), [[1, 8.0, 1, 0], [1, 12.5, 0, 1]])
