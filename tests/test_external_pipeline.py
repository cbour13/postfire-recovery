"""The frozen pipeline for the external test (run_external.py, docs/freeze.md).
Written before the code.

Hand-worked:
  Paths. With no PIPELINE_ variable set, every extraction path is the one the
    scripts always used: extract/fires.csv, data/raw/fires_table.csv,
    data/interim/sampling_areas.gpkg, data/raw/points.csv, data/raw/landsat,
    data/raw/scenes, data/raw/weather, data/raw/point_ownership.csv,
    data/warehouse.duckdb for the raw load and docs/figures. With
    PIPELINE_OUT = X and PIPELINE_FIRES = F they are F, X/raw/..., X/interim/...,
    X/warehouse_raw.duckdb and X/figures; the input layers stay data/external
    and the FACTS code table data/interim/facts_management_codes.csv.
  Output guard. data/results_external/run1 is accepted. data/results_external
    itself, data/results_v2/x, data/results/x, data/x and a path that climbs
    back out with .. are refused.
  Frozen pooling. tau_f 0.80, SE 0.10, sigma2 0.03, pool 0.90: w = 0.03 /
    (0.03 + 0.01) = 0.75, tau = 0.75 x 0.80 + 0.25 x 0.90 = 0.825. sigma2 0
    gives the pool, 0.90. Given the sigma2_between partial_pool computes, the
    frozen rule returns partial_pool's thresholds bit for bit, and
    labels.shrink_to_pool returns the same.
  Frozen censoring model. One free term (years 1 to 2, coefficient -2) and
    fire F's effect +1. A row of fire F: hazard 1 / (1 + e) = 0.268941. A row
    of a new fire G, whose fire column stays 0: 1 / (1 + e^2) = 0.119203.
    With a numerator hazard of 0.1, G's weight is 0.9 / 0.880797 = 1.021801;
    capped at 1.01 it is 1.01.
  Counts. A fire ignited in 2010 has summers 2003 to 2026 at every point,
    24, so its 2,000 points give 48,000 point-summers; one ignited in 2002
    has 32 and 64,000.
  Labels. Cutoffs forest 0.61, shrubland 0.15. A forest point at 0.50 is slow
    and one at 0.61 is not; a shrubland point at 0.10 is slow and one at 0.20
    is not; a point with no year-3 index, or gap-censored, has no label.
  Intervals by test inversion need at least 3 clusters: with 2, every Webb
    draw's statistic takes one of 36 values and no p-value can fall to 0.05.
  The linear predictor in padded blocks. X = [[1, 2], [3, 4], [5, 6]] and
    beta = (1, -1) give -1, -1, -1, in blocks of 2 rows (the last padded with
    a zero row) as in one product.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "sql"))
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "external_test"))
import frozen_pipeline as fp  # noqa: E402
import intermediate_models as im  # noqa: E402
import pipeline_paths as pp  # noqa: E402


# ------------------------------------------------------------------- paths

def test_paths_default_to_the_historical_ones():
    p = pp.paths_for({})
    assert p["FIRES_CSV"] == ROOT / "extract" / "fires.csv"
    assert p["RAW"] == ROOT / "data" / "raw" and p["INTERIM"] == ROOT / "data" / "interim"
    assert p["RAW_WAREHOUSE"] == ROOT / "data" / "warehouse.duckdb" and p["BUILT_WAREHOUSE"] == p["RAW_WAREHOUSE"]
    assert p["FIGURES"] == ROOT / "docs" / "figures"
    assert p["SCENE_INTEGRITY_OUT"] == ROOT / "data" / "results_v2" / "scene_integrity"
    assert p["EXTERNAL_LAYERS"] == ROOT / "data" / "external"
    assert p["FACTS_CODES_CSV"] == ROOT / "data" / "interim" / "facts_management_codes.csv"


def test_paths_follow_the_pipeline_variables(tmp_path):
    out, fires = tmp_path / "run", tmp_path / "fires.csv"
    p = pp.paths_for({"PIPELINE_OUT": str(out), "PIPELINE_FIRES": str(fires)})
    assert p["FIRES_CSV"] == fires and p["RAW"] == out / "raw" and p["INTERIM"] == out / "interim"
    assert p["RAW_WAREHOUSE"] == out / "warehouse_raw.duckdb" and p["FIGURES"] == out / "figures"
    assert p["BUILT_WAREHOUSE"] == out / "warehouse.duckdb"
    assert p["SCENE_INTEGRITY_OUT"] == out / "checks" / "scene_integrity"
    assert p["EXTERNAL_LAYERS"] == ROOT / "data" / "external"
    assert p["FACTS_CODES_CSV"] == ROOT / "data" / "interim" / "facts_management_codes.csv"


def test_the_module_constants_are_the_defaults_without_variables():
    code = ("import sys; sys.path.insert(0, 'extract'); import pipeline_paths as pp; "
            "print(pp.POINTS_CSV, pp.AREAS_GPKG, pp.SCENES_DIR, pp.RAW_WAREHOUSE, sep='|')")
    env = {k: v for k, v in __import__("os").environ.items() if not k.startswith("PIPELINE_")}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip().split("|") == [str(ROOT / "data" / "raw" / "points.csv"),
                                             str(ROOT / "data" / "interim" / "sampling_areas.gpkg"),
                                             str(ROOT / "data" / "raw" / "scenes"),
                                             str(ROOT / "data" / "warehouse.duckdb")]


# ------------------------------------------------------------------- guard

def test_output_guard():
    assert fp.check_out(ROOT / "data" / "results_external" / "run1") == ROOT / "data" / "results_external" / "run1"
    for bad in (ROOT / "data" / "results_external", ROOT / "data" / "results_v2" / "x", ROOT / "data" / "results" / "x",
                ROOT / "data" / "x", ROOT / "data" / "results_external" / ".." / "results_v2" / "x"):
        with pytest.raises(SystemExit):
            fp.check_out(bad)


# --------------------------------------------------------- frozen pooling

def test_frozen_pool_by_hand():
    tau = im.frozen_pool([0.80, 0.80], [0.10, 0.10], ["forest", "forest"], {"forest": 0.90}, 0.03)
    assert tau.tolist() == pytest.approx([0.825, 0.825])
    assert im.frozen_pool([0.80], [0.10], ["forest"], {"forest": 0.90}, 0.0).tolist() == [0.90]


def test_frozen_pool_equals_partial_pool_and_shrink_to_pool():
    import labels as lb
    tau_f = np.array([0.81, 0.77, 0.92, 0.64, 0.70, 0.59])
    se_f = np.array([0.02, 0.05, 0.03, 0.04, 0.06, 0.01])
    group = np.array(["forest", "forest", "forest", "shrubland", "shrubland", "shrubland"])
    pool = {"forest": 0.85, "shrubland": 0.66}
    sigma2, _, tau_hat = im.partial_pool(tau_f, se_f, group, pool)
    assert sigma2 > 0
    frozen = im.frozen_pool(tau_f, se_f, group, pool, sigma2)
    assert np.array_equal(frozen, tau_hat)
    assert np.array_equal(lb.shrink_to_pool(tau_f, se_f, group, pool, sigma2), tau_hat)


def test_frozen_pooling_table_lookup():
    table = pd.DataFrame({"idx": ["nbr", "nbr"], "bin": ["1-5", "1-5"], "veg_group": ["forest", "shrubland"],
                          "tau_pool": [0.9, 0.7], "sigma2_between": [0.01, 0.01]})
    pools, sigma2 = im.frozen_lookup(table, "nbr", "1-5")
    assert pools == {"forest": 0.9, "shrubland": 0.7} and sigma2 == 0.01
    with pytest.raises(ValueError):
        im.frozen_lookup(table.assign(sigma2_between=[0.01, 0.02]), "nbr", "1-5")


# ---------------------------------------------------- frozen censoring

def test_frozen_censoring_hazards_and_weights_by_hand():
    # Two rows in years 1 to 2 at severity 1, Forest Service land, forest, slope 0, distance 0,
    # no RI yet observed coded 0: only the bin and the fire columns can be non-zero.
    rows = pd.DataFrame({"event_id": ["F", "G"], "bin": ["1-2", "1-2"], "severity_class": [1, 1],
                         "owner_group": ["forest_service"] * 2, "veg_group": ["forest"] * 2, "slope_deg": [0.0, 0.0],
                         "dist_to_edge_m": [0.0, 0.0], "prev_ri": [0.0, 0.0], "none_yet": [0.0, 0.0]})
    X = fp.frozen_design(rows, ["F"])
    assert list(X.columns)[-1] == "fire_F" and X["fire_F"].tolist() == [1.0, 0.0]
    beta = np.zeros(X.shape[1])
    beta[list(X.columns).index("bin_1-2")], beta[-1] = -2.0, 1.0
    h = fp.hazard(X.to_numpy(), beta)
    assert h == pytest.approx([1 / (1 + np.e), 1 / (1 + np.e ** 2)], abs=1e-12)
    w = fp.capped_weights(pd.Series(["G"]), h[1:], np.array([0.1]), 0.5, 2.0)
    assert w == pytest.approx([0.9 / (1 - 1 / (1 + np.e ** 2))], abs=1e-12)
    assert w[0] == pytest.approx(1.021801, abs=1e-6)
    assert fp.capped_weights(pd.Series(["G"]), h[1:], np.array([0.1]), 0.5, 1.01).tolist() == [1.01]


# ------------------------------------------------------------- counts

def test_expected_counts_by_hand():
    fires = pd.DataFrame({"event_id": ["A", "B"], "ignition_date": ["2010-07-16", "2002-09-22"]})
    c = fp.expected_counts(fires)
    assert c == {"fires": 2, "points": 4000, "point_summers": 48000 + 64000}


# ------------------------------------------------------------- labels

def test_labels_by_hand():
    ri3 = np.array([0.50, 0.61, 0.10, 0.20, np.nan, 0.30])
    veg = np.array(["forest", "forest", "shrubland", "shrubland", "forest", "shrubland"])
    reason = np.array([None, None, None, None, None, "gap"], dtype=object)
    labeled, y = fp.labels(ri3, veg, reason, {"forest": 0.61, "shrubland": 0.15})
    assert labeled.tolist() == [True, True, True, True, False, False]
    assert y[labeled].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert np.isnan(y[~labeled]).all()


def test_interval_needs_three_clusters():
    assert not fp.interval_possible(2) and fp.interval_possible(3) and fp.interval_possible(18)


def test_linear_predictor_in_padded_blocks():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    beta = np.array([1.0, -1.0])
    assert fp.linear_predictor(X, beta, 2).tolist() == [-1.0, -1.0, -1.0]
    assert fp.linear_predictor(X, beta, 5).tolist() == [-1.0, -1.0, -1.0]
    assert fp.hazard(X, beta, 2) == pytest.approx(1 / (1 + np.e ** 1) * np.ones(3), abs=1e-12)


def test_a_lone_polygon_is_written_as_a_one_part_multipolygon(tmp_path):
    # The sampling-area layers are always MultiPolygon, as in the 36-fire file, so a short fire
    # list whose perimeters are all simple polygons gets the same geometry type (docs/freeze.md).
    import geopandas as gpd
    import shapely
    square = shapely.Polygon([(0, 0), (30, 0), (30, 30), (0, 30)])
    path = tmp_path / "a.gpkg"
    gpd.GeoDataFrame({"event_id": ["A"]}, geometry=[square], crs="EPSG:3310").to_file(
        path, layer="perimeter", driver="GPKG", engine="pyogrio", promote_to_multi=True)
    back = gpd.read_file(path, layer="perimeter").geometry.iloc[0]
    assert back.geom_type == "MultiPolygon" and len(back.geoms) == 1
    assert shapely.get_coordinates(back).tolist() == shapely.get_coordinates(square).tolist()
    src = (ROOT / "extract" / "prepare_sampling_areas.py").read_text()
    assert 'engine="pyogrio", promote_to_multi=True)' in src
