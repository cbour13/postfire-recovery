"""model/features.py: the predictors of feature sets B and C (docs/model_spec.md,
section 3). Written before the code.

Hand-worked:
  Eastness = sin(aspect) x sin(slope): aspect 90, slope 30 gives 0.5; aspect
    270 gives -0.5; aspect 0 or 180 gives 0; flat ground gives 0.
  Pre-fire NBR slope: summers -3, -2, -1 with NBR 0.40, 0.44, 0.48 rise by
    0.04 a year. Six summers 0.50, 0.52, 0.51, 0.55, 0.53, 0.56 at years -6
    to -1: mean year -3.5, mean NBR 0.528333; the products (year - mean) x
    (NBR - mean) are 0.070833, 0.0125, 0.009167, 0.010833, 0.0025 and
    0.079167, sum 0.185; sum of squared year deviations 17.5; slope
    0.185 / 17.5 = 0.0105714. (The first draft of this file said 0.175 and
    0.01, an addition slip found by redoing the sum before any code existed.)
    A summer that is not valid is
    left out: with year -5 invalid in the first example (value 9.9) the slope
    is still 0.04.
  Land cover: classes 42, 42, 52, 43, 42 with 42 the most common: indicators
    nlcd_43 = 0, 0, 0, 1, 0 and nlcd_52 = 0, 0, 1, 0, 0, none for 42.
  Fire climate: water years 1991 to 1995 with 100, 200, 300, 400, 500 mm and
    10, 11, 12, 13, 14 deg C; a fire that ignites in 1994 uses 1991 to 1993:
    200 mm and 11 deg C; one that ignites in 1996 uses all five: 300 and 12.
  Severity raster, 30 m pixels (0 outside any burn, 1 unburned to low, 2 low,
    3 moderate, 4 high, 5 increased greenness, 6 no data):
        row 0:  4 4 4 4 6
        row 1:  4 4 4 4 3
        row 2:  3 4 4 4 3
        row 3:  3 3 4 4 1
        row 4:  3 3 3 5 0
    Distance to the nearest unburned or low pixel (classes 1, 2, 5 or 0):
      pixel (1, 1): nearest are (3, 4) and (4, 3), 2 rows and 3 columns away:
        30 x sqrt(13) = 108.167 m;
      pixel (3, 3): (3, 4) is beside it and (4, 3) below it: 30 m;
      pixel (2, 2): (3, 4), (4, 3): 30 x sqrt(5) = 67.082 m;
      pixel (3, 4) itself qualifies: 0. Class 6 at (0, 4) does not qualify.
    High-severity patch: the class-4 pixels are rows 0 and 1 columns 0 to 3
      (8), row 2 columns 1 to 3 (3), row 3 columns 2 and 3 (2): 13 pixels, all
      touching: 13 x 0.09 = 1.17 ha for any point on them; a point on class 3
      gets 0. Two class-4 pixels touching only by a corner are one patch.
  Pixel of a coordinate: grid origin (1000, 5000), 30 m pixels: x 1075, y
    4940 is column 2 (1060 to 1090), row 2 (4940 is the top of row 2).
  Interaction design: point features a and b, fire-level feature f, forest:
    columns a, b, f, forest, a|x|forest, b|x|forest; a row with a = 2, forest
    = 1 has a|x|forest = 2, with forest = 0 it has 0. f is not interacted.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import features as ft  # noqa: E402

RASTER = np.array([[4, 4, 4, 4, 6],
                   [4, 4, 4, 4, 3],
                   [3, 4, 4, 4, 3],
                   [3, 3, 4, 4, 1],
                   [3, 3, 3, 5, 0]], dtype=np.uint8)


def test_eastness_by_hand():
    out = ft.eastness(np.array([90.0, 270.0, 0.0, 180.0, 90.0]), np.array([30.0, 30.0, 30.0, 30.0, 0.0]))
    assert out == pytest.approx([0.5, -0.5, 0.0, 0.0, 0.0], abs=1e-12)


def test_prefire_slope_by_hand():
    s = pd.DataFrame({"point_id": ["p"] * 4 + ["q"] * 6,
                      "rel_year": [-5, -3, -2, -1, -6, -5, -4, -3, -2, -1],
                      "valid": [False, True, True, True] + [True] * 6,
                      "nbr": [9.9, 0.40, 0.44, 0.48, 0.50, 0.52, 0.51, 0.55, 0.53, 0.56]})
    out = ft.prefire_slopes(s)
    assert out["p"] == pytest.approx(0.04, abs=1e-12) and out["q"] == pytest.approx(0.0105714, abs=1e-7)
    assert ft.slope_per_year([-3, -2, -1], [0.40, 0.44, 0.48]) == pytest.approx(0.04)
    assert np.isnan(ft.slope_per_year([-1], [0.4]))


def test_land_cover_indicators_by_hand():
    out = ft.nlcd_columns(pd.Series([42, 42, 52, 43, 42]))
    assert list(out.columns) == ["nlcd_43", "nlcd_52"]
    assert out["nlcd_43"].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0] and out["nlcd_52"].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    fixed = ft.nlcd_columns(pd.Series([52, 71]), classes=[43, 52, 71])
    assert list(fixed.columns) == ["nlcd_43", "nlcd_52", "nlcd_71"] and fixed["nlcd_43"].tolist() == [0.0, 0.0]


def test_fire_climate_by_hand():
    wy = pd.DataFrame({"event_id": ["F"] * 5 + ["G"] * 5, "water_year": list(range(1991, 1996)) * 2,
                       "rain_mm": [100.0, 200, 300, 400, 500] * 2, "mean_temp_c": [10.0, 11, 12, 13, 14] * 2})
    out = ft.fire_climate(wy, pd.Series({"F": 1994, "G": 1996}))
    assert out.loc["F", ["fire_precip_mm", "fire_tmean_c", "climate_years"]].tolist() == [200.0, 11.0, 3]
    assert out.loc["G", ["fire_precip_mm", "fire_tmean_c", "climate_years"]].tolist() == [300.0, 12.0, 5]
    with pytest.raises(ValueError):
        ft.fire_climate(wy, pd.Series({"F": 1991}))          # no water year before the fire


def test_distance_to_unburned_or_low_by_hand():
    rows, cols = np.array([1, 3, 2, 3]), np.array([1, 3, 2, 4])
    d = ft.distance_to_unburned_low_m(RASTER, rows, cols, check_window=False)
    assert d == pytest.approx([30 * np.sqrt(13), 30.0, 30 * np.sqrt(5), 0.0], abs=1e-9)
    assert ft.qualifies(RASTER).tolist()[0] == [False] * 5          # class 6 does not qualify
    assert ft.qualifies(RASTER)[4].tolist() == [False, False, False, True, True]


def test_distance_stops_when_the_window_is_too_small():
    arr = np.full((5, 5), 4, dtype=np.uint8)
    arr[0, 0] = 1                       # the only qualifying pixel is as far as the window's edge
    with pytest.raises(ValueError, match="window"):
        ft.distance_to_unburned_low_m(arr, np.array([4]), np.array([4]))
    assert ft.distance_to_unburned_low_m(arr, np.array([1]), np.array([0])) == pytest.approx([30.0])


def test_high_severity_patch_by_hand():
    rows, cols = np.array([0, 3, 2, 4]), np.array([0, 3, 0, 4])
    assert ft.high_severity_patch_ha(RASTER, rows, cols, check_window=False) == pytest.approx([1.17, 1.17, 0.0, 0.0])
    corner = np.zeros((4, 4), dtype=np.uint8)
    corner[1, 1] = corner[2, 2] = 4
    assert ft.high_severity_patch_ha(corner, np.array([1]), np.array([1])) == pytest.approx([0.18])
    with pytest.raises(ValueError, match="window"):
        ft.high_severity_patch_ha(RASTER, np.array([0]), np.array([0]))      # the patch touches the edge


def test_pixel_of_a_coordinate():
    col, row = ft.pixel_of(np.array([1075.0]), np.array([4940.0]), (30.0, 0.0, 1000.0, 0.0, -30.0, 5000.0))
    assert (col[0], row[0]) == (2, 2)


def test_interaction_design_by_hand():
    df = pd.DataFrame({"a": [2.0, 3.0], "b": [1.0, 5.0], "f": [7.0, 8.0], "forest": [1.0, 0.0]})
    out, names = ft.with_interactions(df, ["a", "b", "f", "forest"], fire_level=["f", "forest"])
    assert names == ["a", "b", "f", "forest", "a|x|forest", "b|x|forest"]
    assert out["a|x|forest"].tolist() == [2.0, 0.0] and out["b|x|forest"].tolist() == [1.0, 0.0]


def test_feature_sets_nest():
    sets = ft.feature_sets(["nlcd_43", "nlcd_52"], soil=False)
    assert set(sets["A"]) < set(sets["B"]) < set(sets["C"])
    assert sets["A"] == ["sev2", "sev3", "sev4", "elevation_m", "slope_deg", "northness", "dist_to_edge_m",
                         "baseline_ndvi", "log_acres", "forest"]
    added_b = [c for c in sets["B"] if c not in sets["A"]]
    assert added_b == ["nlcd_43", "nlcd_52", "baseline_nbr", "prefire_nbr_slope", "eastness",
                       "dist_unburned_low_m", "high_sev_patch_ha", "fire_precip_mm", "fire_tmean_c"]
    assert [c for c in sets["C"] if c not in sets["B"]] == ["prism_ppt_mm", "prism_tmean_c"]
    assert ft.FIRE_LEVEL == ["log_acres", "forest", "fire_precip_mm", "fire_tmean_c"]


# ---- Soil water storage (docs/model_spec.md, section 11, Nov 18, 2026;
# Christian's ruling before any model result). Written before the code.
# Hand-worked: soil values 5.0, none, 0.0, 12.5 give soil_awc 5.0, 0.0, 0.0,
# 12.5 and soil_awc_missing 0, 1, 0, 0: no value is filled in and no point is
# dropped. With soil, set C is B plus the two PRISM normals plus the two soil
# columns, and "C0" is C without soil. Both soil columns are point-level, so
# the interaction model multiplies each by the forest indicator.

def test_soil_columns_by_hand():
    out = ft.soil_columns(pd.Series([5.0, np.nan, 0.0, 12.5]))
    assert out["soil_awc"].tolist() == [5.0, 0.0, 0.0, 12.5]
    assert out["soil_awc_missing"].tolist() == [0.0, 1.0, 0.0, 0.0]


def test_feature_sets_with_soil():
    sets = ft.feature_sets(["nlcd_43"], soil=True)
    assert list(sets) == ["A", "B", "C0", "C"]
    assert sets["C0"] == sets["B"] + ["prism_ppt_mm", "prism_tmean_c"]
    assert sets["C"] == sets["C0"] + ["soil_awc", "soil_awc_missing"]
    assert "C0" not in ft.feature_sets(["nlcd_43"], soil=False)
    assert "soil_awc" not in ft.FIRE_LEVEL and "soil_awc_missing" not in ft.FIRE_LEVEL


# ---------------------------------------------------------------------------
# Reading a coarse grid at the sample points (added Nov 18 for the soil layer,
# docs/model_spec.md, section 11). The sample points sit at the centres of
# 30 m pixels, and about 1 in 40 of them falls exactly on the line between
# two 800 m soil cells, where no single cell holds the point. Reading: a
# point inside a cell takes that cell's value; a point on a line between
# cells takes the mean of the cells that meet there (two on a line, four at a
# corner), over those that have a value.
#
# Hand-worked grid: 800 m cells, left edge x = 0, top edge y = 1600.
#     row 0 (y from 800 to 1600):  1   2
#     row 1 (y from 0 to 800):     3   4
# with a ring of cells around it so that every point's neighbours exist:
# the window is 4 x 4 with left edge -800 and top edge 2400, the ring = 9.
# ---------------------------------------------------------------------------

SOIL_GRID = (800.0, 0.0, -800.0, 0.0, -800.0, 2400.0)
SOIL_ARR = np.array([[9, 9, 9, 9],
                     [9, 1, 2, 9],
                     [9, 3, 4, 9],
                     [9, 9, 9, 9]], dtype=float)


def test_grid_value_inside_a_cell():
    v = ft.grid_value_at([400.0, 1200.0, 1500.0], [1200.0, 1200.0, 100.0], SOIL_ARR, SOIL_GRID)
    assert v.tolist() == [1.0, 2.0, 4.0]
    assert ft.cells_sharing([400.0], [1200.0], SOIL_GRID).tolist() == [1]


def test_grid_value_on_a_line_between_two_cells():
    # x = 800 is the line between the two columns; y = 800 the line between the rows
    v = ft.grid_value_at([800.0, 1200.0], [1200.0, 800.0], SOIL_ARR, SOIL_GRID)
    assert v.tolist() == [1.5, 3.0]                     # (1 + 2) / 2 and (2 + 4) / 2
    assert ft.cells_sharing([800.0, 1200.0], [1200.0, 800.0], SOIL_GRID).tolist() == [2, 2]


def test_grid_value_at_a_corner_of_four_cells():
    v = ft.grid_value_at([800.0], [800.0], SOIL_ARR, SOIL_GRID)
    assert v.tolist() == [2.5]                          # (1 + 2 + 3 + 4) / 4
    assert ft.cells_sharing([800.0], [800.0], SOIL_GRID).tolist() == [4]


def test_grid_value_line_is_judged_within_a_centimetre():
    # 4 mm from the line counts as on it (rounding noise); 2 cm away does not
    v = ft.grid_value_at([800.004, 800.02], [1200.0, 1200.0], SOIL_ARR, SOIL_GRID)
    assert v.tolist() == [1.5, 2.0]


def test_grid_value_skips_cells_without_a_value():
    arr = SOIL_ARR.copy()
    arr[1, 2] = np.nan                                  # the cell holding 2 has no value
    v = ft.grid_value_at([800.0, 1200.0, 800.0], [1200.0, 1200.0, 800.0], arr, SOIL_GRID)
    assert v[0] == 1.0                                  # on the line: only the cell with a value
    assert np.isnan(v[1])                               # inside the empty cell
    assert v[2] == pytest.approx(8 / 3)                 # corner: (1 + 3 + 4) / 3


def test_grid_value_refuses_a_point_whose_cells_leave_the_window():
    with pytest.raises(ValueError):
        ft.grid_value_at([-800.0], [1200.0], SOIL_ARR, SOIL_GRID)      # on the window's left edge
    with pytest.raises(ValueError):
        ft.grid_value_at([5000.0], [1200.0], SOIL_ARR, SOIL_GRID)
