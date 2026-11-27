"""Risk maps from the frozen logistic on set A (Nov 25, after the results;
extract/risk_map_pixels.py and analysis/risk_maps.py). Written before the code.

Christian's rulings of Nov 25:
  pixels      only pixels that could have been sample points and pass the
              screens get a prediction; every other pixel inside the perimeter
              keeps its reason, drawn as "not assessed"
  check       at every stored point: raw inputs identical, distance to the edge
              within 1e-6 m, risk within 1e-12; a failure stops that fire
  cells       3 x 3 squares on the MTBS grid
  medians     the composite and the scene exports, as the points were made
  side test   the faster route after the pilot passes; only a comparison table
  display     one colour scale for the four fires, proposed before he sees them

Christian's ruling of Nov 26 (colour scale):
  ramp        risk 0 to 1, linear, one scale for every fire; the blue ramp is
              replaced by a multi-colour sequential ramp, pale yellow through
              orange to dark red-purple, lightness changing steadily, told
              apart under simulated colour-blind vision; not assessed stays a
              neutral grey clearly apart from every colour; outside the
              perimeter stays transparent

Hand-worked:
  prefire_summers  ignition 2003-09-03: year -1 is 2003 (after August 31), so
                   years -6 to -1 are 1998 to 2003; 2018-08-06: 2012 to 2017;
                   2010-08-31: 2004 to 2009; 2010-09-01: 2005 to 2010.
  scene_tasks      the satellites the stored medians used (L5 1995-2011, L7
                   1999-2012, L8 2013-2026, L9 2022-2026): 1998-2003 gives L5
                   x 6 and L7 x 5 = 11; 2012-2017 gives L7 2012 and L8 2013 to
                   2017 = 6; 2019-2024 gives L8 x 6 and L9 2022-2024 = 9.
  grid_index       pixelCoordinates (12367.5, 50089.5) -> column 12367, row
                   50089; (-0.5, 3.5) -> column -1, row 3.
  chunks           4,500 ids in chunks of 2,000: 2,000, 2,000, 500.
  row_bands        rows 10 to 19 in 3 bands: [None, 13), [13, 16), [16, None);
                   one band is unbounded both ways.
  grid_corners     MTBS origin (-2362425, 3267405), 30 m: column 12367, row
                   50089, 3 wide, 2 high: upper left (-1991415, 1764735),
                   lower right (-1991325, 1764675).
  side_index       scale s: lon 10.5 s, lat -3.25 s -> column 10, row -4; in a
                   window starting at column 8 whose top edge is row index 0:
                   image column 2, image row 0 - 1 - (-4) = 3.
  reasons          one pixel per rule, in the rules' order (class, water,
                   sampling area, screens, missing input).
  cells            pixels (0,0) 0.2, (1,0) 0.4, (2,2) none, (3,0) 0.9,
                   (-1,5) none: cell (0,0) 3 pixels, 2 predicted, mean 0.3,
                   share 2/3; cell (1,0) 1, 1, 0.9, 1; cell (-1,1) 1, 0,
                   blank, 0.
  ramp (Nov 25)    the interpolation with the 13 stops of the Nov 25 blue ramp
                   passed in, at k/12: risk 0 -> #cde2fb, 1 -> #0d366b, 0.5 ->
                   #3987e5 (stop 6); 0.125 -> halfway from #b7d3f6 (183, 211,
                   246) to #9ec5f4 (158, 197, 244): (170.5, 204, 245) -> (171,
                   204, 245), halves rounded up.
  ramp (Nov 26)    11 stops at k/10, matplotlib's "inferno" read from 1.0 down
                   to 0.15 in 10 equal steps: risk 0 -> #fcffa4 (252, 255,
                   164); 1 -> #2b0b57 (43, 11, 87); 0.5 -> stop 5 #d54a41
                   (213, 74, 65); 0.05 -> halfway from #fcffa4 to #f4df53
                   (244, 223, 83): (248, 239, 123.5) -> (248, 239, 124); 0.75
                   -> halfway from #952667 (149, 38, 103) to #721a6e (114, 26,
                   110): (131.5, 32, 106.5) -> (132, 32, 107).
  rgba             predicted pixel: ramp colour, opaque; not assessed:
                   #c5c5c5 (197, 197, 197), opaque; outside: alpha 0.
  compare          exact columns must be equal (blank equals blank); distance
                   0.5e-6 m off passes, 2e-6 fails; risk 1e-13 off passes,
                   2e-12 fails; a stored point with no pixel fails.
  geometric mean   baseline NDVI 0.5, 0.4, 0.8: (0.5 x 0.4 x 0.8)^(1/3) =
                   0.16^(1/3) = 0.5428835233189813.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "analysis"))
import risk_map_pixels as rp  # noqa: E402
import risk_maps as rm  # noqa: E402


# ------------------------------------------------------------ copies of frozen code

def _segment(path, name):
    import ast
    text = Path(path).read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


@pytest.mark.parametrize("name", ["ee_region", "severity_classes_image"])
def test_copies_of_sample_points_are_unchanged(name):
    assert _segment(ROOT / "extract" / "risk_map_pixels.py", name) == _segment(ROOT / "extract" / "sample_points.py", name)


@pytest.mark.parametrize("name", ["sensors_for", "scene_indices", "summer_scenes", "count_or_zero", "summer_image",
                                  "SENSORS", "RED_ADJUST", "NIR_ADJUST"])
def test_copies_of_ndvi_annual_are_unchanged(name):
    assert _segment(ROOT / "extract" / "risk_map_pixels.py", name) == _segment(ROOT / "extract" / "ndvi_annual.py", name)


@pytest.mark.parametrize("name", ["NLCD_YEAR", "CA_ALBERS", "POINTS_PER_CLASS"])
def test_constants_of_sample_points_are_unchanged(name):
    assert _segment(ROOT / "extract" / "risk_map_pixels.py", name) == _segment(ROOT / "extract" / "sample_points.py", name)


# ------------------------------------------------------------ summers, tasks, grid

def test_prefire_summers():
    assert rp.prefire_summers("2003-09-03") == [1998, 1999, 2000, 2001, 2002, 2003]
    assert rp.prefire_summers("2018-08-06") == [2012, 2013, 2014, 2015, 2016, 2017]
    assert rp.prefire_summers("2010-08-31") == [2004, 2005, 2006, 2007, 2008, 2009]
    assert rp.prefire_summers("2010-09-01") == [2005, 2006, 2007, 2008, 2009, 2010]


def test_scene_tasks():
    got = rp.scene_tasks(range(1998, 2004))
    assert got == [("L5", y) for y in range(1998, 2004)] + [("L7", y) for y in range(1999, 2004)]
    assert rp.scene_tasks(range(2012, 2018)) == [("L7", 2012)] + [("L8", y) for y in range(2013, 2018)]
    assert len(rp.scene_tasks(range(2019, 2025))) == 9


def test_grid_index():
    col, row = rp.grid_index(np.array([12367.5, -0.5]), np.array([50089.5, 3.5]))
    assert col.tolist() == [12367, -1] and row.tolist() == [50089, 3]


def test_pixel_id_is_unique_and_readable():
    assert rp.pixel_id("CA1", 50089, 12367) == "CA1_p050089_012367"


def test_chunks():
    got = rp.chunks([f"p{i}" for i in range(4500)], 2000)
    assert [len(c) for c in got] == [2000, 2000, 500]
    assert got[1][0] == "p2000"


def test_row_bands():
    assert rp.row_bands(10, 19, 3) == [(None, 13), (13, 16), (16, None)]
    assert rp.row_bands(10, 19, 1) == [(None, None)]


def test_check_out_refuses_paths_outside_the_risk_maps_folder():
    assert rp.check_out(rp.OUT / "work" / "x.parquet") == (rp.OUT / "work" / "x.parquet").resolve()
    for bad in (ROOT / "data" / "results_v2" / "x.csv", ROOT / "data" / "exports" / "tableau" / "x.csv", rp.OUT / ".." / "x"):
        with pytest.raises(SystemExit):
            rp.check_out(bad)


def test_grid_corners():
    got = rm.grid_corners(col0=12367, row0=50089, width=3, height=2, origin=(-2362425, 3267405), pixel=30)
    assert got["upper_left"] == (-1991415, 1764735)
    assert got["upper_right"] == (-1991325, 1764735)
    assert got["lower_right"] == (-1991325, 1764675)
    assert got["lower_left"] == (-1991415, 1764675)


def test_side_index():
    s = 0.00026949458523585647
    col, row = rp.side_grid_index(np.array([10.5 * s]), np.array([-3.25 * s]), s)
    assert col.tolist() == [10] and row.tolist() == [-4]
    i, j = rp.side_window_index(col, row, col0=8, row_top=0)
    assert i.tolist() == [2] and j.tolist() == [3]


# ------------------------------------------------------------ reasons

def test_reason_codes_follow_the_rules_order():
    nan = np.nan
    perim = pd.DataFrame({
        "severity":   [0,    5,    6,    nan,  2,    3,    3,     4,     1,         2,     3,    4],
        "not_water":  [1,    0,    1,    1,    0,    1,    1,     1,     1,         1,     1,    1],
        "eligible":   [False, False, False, False, False, False, False, False, True, True, True, True],
        "in_prior":   [False] * 5 + [True, False, False] + [False] * 4,
        "in_private": [False] * 6 + [True, False] + [False] * 4,
        "drop_reason": [None] * 8 + ["low_nbr", None, None, "private_forest"],
        "complete":   [False] * 8 + [True, False, True, True],
    })
    got = rm.reason_names(perim)
    assert got.tolist() == ["mtbs_class_0", "mtbs_class_5", "mtbs_class_6", "no_mtbs_value", "water",
                            "prior_fire_area", "private_area", "outside_sampling_area_other",
                            "low_nbr", "input_missing", "predicted", "private_forest"]
    assert set(rm.REASONS.values()) == set(range(len(rm.REASONS)))
    assert rm.REASONS["predicted"] == 0


def test_reason_codes_refuse_an_eligible_pixel_of_another_class():
    perim = pd.DataFrame({"severity": [5], "not_water": [1], "eligible": [True], "in_prior": [False],
                          "in_private": [False], "drop_reason": [None], "complete": [True]})
    with pytest.raises(ValueError):
        rm.reason_names(perim)


# ------------------------------------------------------------ cells

def test_cell_table():
    px = pd.DataFrame({"col": [0, 1, 2, 3, -1], "row": [0, 0, 2, 0, 5],
                       "risk": [0.2, 0.4, np.nan, 0.9, np.nan]})
    got = rm.cell_table(px).set_index(["cell_col", "cell_row"])
    assert got.loc[(0, 0), "perimeter_pixels"] == 3 and got.loc[(0, 0), "predicted_pixels"] == 2
    assert got.loc[(0, 0), "mean_risk"] == pytest.approx(0.3, abs=1e-15)
    assert got.loc[(0, 0), "share_predicted"] == pytest.approx(2 / 3, abs=1e-15)
    assert got.loc[(1, 0)].tolist() == [1, 1, 0.9, 1.0]
    assert got.loc[(-1, 1), "perimeter_pixels"] == 1 and got.loc[(-1, 1), "predicted_pixels"] == 0
    assert np.isnan(got.loc[(-1, 1), "mean_risk"]) and got.loc[(-1, 1), "share_predicted"] == 0
    assert len(got) == 3


def test_cell_square():
    sq = rm.cell_square(cell_col=4122, cell_row=16696, origin=(-2362425, 3267405), pixel=30)
    assert sq.bounds == (-2362425 + 4122 * 90, 3267405 - 16697 * 90, -2362425 + 4123 * 90, 3267405 - 16696 * 90)


# ------------------------------------------------------------ colours

BLUE_NOV25 = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
              "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def test_ramp_interpolation_with_the_nov25_stops():
    got = rm.ramp_rgb(np.array([0.0, 1.0, 0.5, 0.125]), BLUE_NOV25)
    assert got.tolist() == [[205, 226, 251], [13, 54, 107], [57, 135, 229], [171, 204, 245]]
    with pytest.raises(ValueError):
        rm.ramp_rgb(np.array([1.2]), BLUE_NOV25)


def test_ramp():
    got = rm.ramp_rgb(np.array([0.0, 1.0, 0.5, 0.05, 0.75]))
    assert got.tolist() == [[252, 255, 164], [43, 11, 87], [213, 74, 65], [248, 239, 124], [132, 32, 107]]
    with pytest.raises(ValueError):
        rm.ramp_rgb(np.array([-0.01]))
    assert len(rm.RAMP) == 11 and rm.SCALE == {"min": 0.0, "max": 1.0}


def test_ramp_stops_are_matplotlibs_inferno():
    import matplotlib
    from matplotlib.colors import to_hex
    cm = matplotlib.colormaps["inferno"]
    assert [to_hex(cm(t)) for t in np.linspace(1.0, 0.15, 11)] == rm.RAMP


def test_display_rgba():
    risk = np.array([[0.5, np.nan], [np.nan, 0.0]])
    code = np.array([[0, 11], [255, 0]], dtype=np.uint8)
    got = rm.display_rgba(code, risk)
    assert got[0, 0].tolist() == [213, 74, 65, 255]
    assert got[0, 1].tolist() == [197, 197, 197, 255]
    assert got[1, 0, 3] == 0
    assert got[1, 1].tolist() == [252, 255, 164, 255]


def test_display_rgba_refuses_a_predicted_pixel_without_risk():
    with pytest.raises(ValueError):
        rm.display_rgba(np.array([[0]], dtype=np.uint8), np.array([[np.nan]]))


# ------------------------------------------------------------ the check

def test_compare():
    stored = pd.DataFrame({"point_id": ["A", "B", "C"], "elevation_m": [100, 200, 300], "drop_reason": [None, "low_nbr", None],
                           "dist_to_edge_m": [10.0, 20.0, 30.0], "risk": [0.1, np.nan, 0.3]})
    good = stored.assign(dist_to_edge_m=[10.0, 20.0 + 0.5e-6, 30.0], risk=[0.1 + 1e-13, np.nan, 0.3])
    table, passed = rm.compare(stored, good, exact=["elevation_m", "drop_reason"], tolerance={"dist_to_edge_m": 1e-6, "risk": 1e-12})
    assert passed
    t = table.set_index("column")
    assert t.loc["dist_to_edge_m", "compared"] == 3 and t.loc["dist_to_edge_m", "max_abs_diff"] == pytest.approx(0.5e-6, abs=1e-12)
    assert t.loc["risk", "compared"] == 2      # blank against blank is not a comparison of values
    for bad in (good.assign(dist_to_edge_m=[10.0, 20.0 + 2e-6, 30.0]), good.assign(risk=[0.1, np.nan, 0.3 + 2e-12]),
                good.assign(elevation_m=[100, 201, 300]), good.assign(drop_reason=[None, "low_ndvi", None]),
                good.assign(risk=[0.1, 0.2, 0.3]), good.iloc[:2]):
        assert not rm.compare(stored, bad, exact=["elevation_m", "drop_reason"],
                              tolerance={"dist_to_edge_m": 1e-6, "risk": 1e-12})[1]


# ------------------------------------------------------------ screens and model on pixel tables

def _tiny_tables():
    """Two forest pixels of a fire ignited 2010-07-16 (years -6 to -1 are 2004
    to 2009; 2007 to 2009 the baseline). Pixel A: every summer valid, corrected
    NDVI 0.5, 0.4, 0.8 in the baseline, raw NBR 0.3 throughout. Pixel B: the
    2008 summer has 2 clear scenes, so its baseline is incomplete."""
    ids = ["F_p000001_000001", "F_p000001_000002"]
    raw_points = pd.DataFrame({"point_id": ids, "event_id": "F", "fire_name": "X", "fire_group": "older",
                               "veg_group": "forest", "ignition_date": pd.Timestamp("2010-07-16"), "is_control": False,
                               "severity_class": [3, 4], "elevation_m": [1500, 1600], "slope_deg": [20, 0],
                               "aspect_deg": [0, 90], "nlcd_class": [42, 42], "dist_to_edge_m": [250.0, 30.0]})
    summers = range(2004, 2010)
    ps = pd.DataFrame([{"point_id": p, "summer_year": y, "ndvi": 0.6, "nbr": 0.3,
                        "clear_scenes": 2 if (p == ids[1] and y == 2008) else 5,
                        "n_l5": 3, "n_l7": 2, "n_l8": 0, "n_l9": 0, "sensor_era": "L5/L7"} for p in ids for y in summers])
    base = {2007: 0.5, 2008: 0.4, 2009: 0.8}
    cor = pd.DataFrame([{"point_id": p, "summer_year": y, "nbr_bandmap": 0.3, "ndvi_bandmap": base.get(y, 0.6),
                         "clear_scenes_corrected": 5, "candidate": "pooled"} for p in ids for y in summers])
    own = pd.DataFrame({"point_id": ids, "owner_agency": "USFS", "owner_level": "Federal",
                        "owner_group_raw": "US Forest Service", "owner_group": "forest_service"})
    return raw_points, ps, cor, own


def test_screen_runs_the_frozen_sql_unchanged():
    raw_points, ps, cor, own = _tiny_tables()
    cal = pd.DataFrame({"intercept": [0.02163515], "slope": [0.97795456], "last_summer": [2012], "switch_on": [True]})
    sw = pd.DataFrame({"nbr_correction": ["indexmap"], "ndvi": ["corrected"], "groups": [None]})
    got = rm.screen(raw_points, ps, cor, own, cal, sw).set_index("point_id")
    a, b = got.index
    assert bool(got.loc[a, "keep"]) and got.loc[a, "drop_reason"] is None
    assert got.loc[a, "baseline_ndvi"] == pytest.approx(0.5428835233189813, abs=1e-15)
    assert got.loc[a, "northness"] == pytest.approx(np.sin(np.radians(20)), abs=1e-15)
    assert got.loc[b, "northness"] == 0.0
    assert not bool(got.loc[b, "keep"]) and got.loc[b, "drop_reason"] == "baseline_incomplete"
    assert np.isnan(got.loc[b, "baseline_ndvi"])


def test_predict_matches_the_frozen_numbers_by_hand():
    frozen = ROOT / "data" / "frozen" / "model"
    if not (frozen / "final_fit.joblib").exists():
        pytest.skip("the frozen model is not on this machine")
    raw = pd.DataFrame({"severity_class": [3, 1], "elevation_m": [1500, 400], "slope_deg": [20, 5],
                        "northness": [0.342, -0.05], "dist_to_edge_m": [250.0, 900.0], "baseline_ndvi": [0.54, 0.31],
                        "fire_acres": [9614, 22845], "veg_group": ["forest", "shrubland"]})
    got = rm.predict(raw)
    table = pd.read_csv(frozen / "final_fit_numbers.csv", float_precision="round_trip").set_index("term")
    x = np.array([[0, 1, 0, 1500, 20, 0.342, 250.0, 0.54, np.log(9614), 1],
                  [0, 0, 0, 400, 5, -0.05, 900.0, 0.31, np.log(22845), 0]])
    cols = [c for c in table.index if c != "intercept"]
    z = (x - table.loc[cols, "mean"].to_numpy()) / table.loc[cols, "sd"].to_numpy()
    by_hand = 1 / (1 + np.exp(-(table.loc["intercept", "coefficient"] + z @ table.loc[cols, "coefficient"].to_numpy())))
    assert got == pytest.approx(by_hand, abs=1e-12)


# ------------------------------------------------------------ files

def test_geotiff_round_trip(tmp_path):
    from PIL import Image
    a = np.array([[0.25, -9999.0, 0.5], [0.75, 1.0, -9999.0]], dtype=np.float32)
    path = tmp_path / "r.tif"
    rm.write_geotiff(path, a, upper_left=(-1991415.0, 1764735.0), pixel=30.0, epsg=5070, nodata=-9999,
                     description="test", metadata={"sample": "training"})
    im = Image.open(path)
    assert im.mode == "F" and im.size == (3, 2)
    assert np.array_equal(np.asarray(im), a)
    tags = im.tag_v2
    assert tuple(tags[33550]) == (30.0, 30.0, 0.0)
    assert tuple(tags[33922]) == (0.0, 0.0, 0.0, -1991415.0, 1764735.0, 0.0)
    keys = tuple(tags[34735])
    assert keys[:4] == (1, 1, 0, 4) and (3072, 0, 1, 5070) in [keys[i:i + 4] for i in range(4, len(keys), 4)]
    assert tags[42113] == "-9999"
    assert "training" in tags[42112]
    codes = np.array([[0, 11, 255]], dtype=np.uint8)
    rm.write_geotiff(tmp_path / "c.tif", codes, upper_left=(0.0, 0.0), pixel=30.0, epsg=5070, nodata=255,
                     description="codes", metadata={})
    back = Image.open(tmp_path / "c.tif")
    assert back.mode == "L" and np.array_equal(np.asarray(back), codes)


def test_labels():
    assert rm.label("training")["in_sample"] is True
    assert rm.label("external")["in_sample"] is False
    assert "in-sample" in rm.label("training")["prediction"]
    assert "out-of-sample" in rm.label("external")["prediction"]
    with pytest.raises(ValueError):
        rm.label("other")


def test_geojson_rounds_to_6_decimals():
    from shapely.geometry import Polygon
    feature = rm.geojson_feature(Polygon([(0.12345678, 1.0), (1.0, 1.0), (1.0, 2.0)]), {"a": 1, "b": np.nan})
    assert feature["geometry"]["coordinates"][0][0] == [0.123457, 1.0]
    assert feature["properties"] == {"a": 1, "b": None}
    json.dumps(feature)
