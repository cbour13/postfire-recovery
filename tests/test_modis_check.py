"""extract/modis_check.py: the MODIS end-to-end check of the NBR correction
(check c in section 5.2 of the written plan for the second round of analysis,
kept outside the repository), written before the code. MODIS and Landsat
differ in bands and pixels, so only change over time is tested: the
difference Landsat
minus MODIS per fire and summer, regressed on fire effects, a year trend, an
indicator for 2013 onward (the step) and one for 2012.

Hand-worked:
  ring pixels: an annulus 1 to 5 km around a 2 km square; centres at
    (1.5, 0) km from the square's edge, (7, 0) km, (0, 0) km (inside the
    square) and (3, 3) km; a burned polygon covers (1.5, 0). Kept: (3, 3) only
    among those four, plus (-3, 0) km which is in the ring and unburned.
  step design, two fires, 2011 to 2014: columns fire|A, fire|B, trend
    (year - 2001), post2013, y2012; the 2012 row has y2012 = 1 and post2013 = 0,
    2013 and 2014 have post2013 = 1; without the trend the column is absent.
  verdict: 90% interval inside +-0.01 passes; 95% interval excluding 0 with
    the estimate beyond +-0.01 fails; anything else is inconclusive.
  Landsat 5 share flag: coefficient x 0.3 beyond +-0.005 with a 95% interval
    excluding 0.
  indices from reflectance counts: NBR (nir - swir) / (nir + swir), the
    scale factor cancels: nir 3000, swir 1000 gives 0.5; NDVI red 1000, nir 3000
    gives 0.5.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import modis_check as mc  # noqa: E402


def test_ring_pixels_by_hand():
    square = Polygon([(-1000, -1000), (1000, -1000), (1000, 1000), (-1000, 1000)])
    ring = square.buffer(5000).difference(square.buffer(1000))
    burned = [Point(2500, 0).buffer(300)]
    centres = pd.DataFrame({"x": [2500.0, 8000.0, 0.0, 4000.0, -4000.0],
                            "y": [0.0, 0.0, 0.0, 4000.0, 0.0]})
    keep = mc.ring_pixels(centres, ring, burned)
    assert keep.tolist() == [False, False, False, True, True]


def test_step_design_by_hand():
    frame = pd.DataFrame({"event_id": ["A"] * 4 + ["B"] * 4, "summer": [2011, 2012, 2013, 2014] * 2})
    X = mc.step_design(frame, trend=True)
    assert list(X.columns) == ["fire|A", "fire|B", "trend", "post2013", "y2012"]
    assert X["fire|A"].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    assert X["trend"].tolist() == [10, 11, 12, 13] * 2
    assert X["post2013"].tolist() == [0, 0, 1, 1] * 2
    assert X["y2012"].tolist() == [0, 1, 0, 0] * 2
    assert list(mc.step_design(frame, trend=False).columns) == ["fire|A", "fire|B", "post2013", "y2012"]


def test_year_effects_design_by_hand():
    frame = pd.DataFrame({"event_id": ["A", "A", "B", "B"], "summer": [2001, 2002, 2001, 2002],
                          "l5_share": [1.0, 0.5, 0.8, 0.2]})
    X = mc.l5_share_design(frame)
    assert list(X.columns) == ["fire|A", "fire|B", "year|2002", "l5_share"]
    assert X["year|2002"].tolist() == [0, 1, 0, 1]
    assert X["l5_share"].tolist() == [1.0, 0.5, 0.8, 0.2]


@pytest.mark.parametrize("est, ci90, ci95, expected", [
    (0.002, (-0.006, 0.009), (-0.008, 0.012), "pass"),
    (0.015, (0.008, 0.022), (0.006, 0.024), "fail"),
    (0.012, (-0.001, 0.025), (-0.004, 0.028), "inconclusive"),
    (0.004, (-0.011, 0.019), (-0.014, 0.022), "inconclusive"),
    (0.006, (0.002, 0.010), (0.001, 0.011), "pass"),
])
def test_step_verdict(est, ci90, ci95, expected):
    assert mc.step_verdict(est, ci90, ci95) == expected


def test_l5_share_flag():
    assert mc.l5_share_flag(0.02, (0.005, 0.035)) == (0.006, True)
    assert mc.l5_share_flag(0.02, (-0.005, 0.045)) == (0.006, False)
    assert mc.l5_share_flag(0.01, (0.002, 0.018)) == (0.003, False)


def test_indices_from_counts():
    assert mc.nbr_from_counts(np.array([3000.0]), np.array([1000.0])) == pytest.approx([0.5])
    assert mc.ndvi_from_counts(np.array([1000.0]), np.array([3000.0])) == pytest.approx([0.5])


def test_ring_mean_equal_weight():
    pixels = pd.DataFrame({"nbr": [0.2, 0.4, np.nan], "ndvi": [0.5, 0.7, 0.9]})
    out = mc.ring_mean(pixels)
    assert out == {"modis_nbr": pytest.approx(0.3), "n_nbr": 2, "modis_ndvi": pytest.approx(0.7), "n_ndvi": 3}
