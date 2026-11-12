"""Landsat 5 minus Landsat 7 on all 36 fires (extract/landsat5_check.py), on
hand-worked toys.

Pairing (nbr_calibration.sensor_pairs, the calibration's rules). Fire F, ignited
2005. q1 (control) 2005: L5 3 clear scenes, L7 4: a pair. q2 (burned) 2005: its
own fire year, dropped by the rule; q2 2004: a pair. q3 2005: L7 has 2 clear
scenes, not usable. Sampled 8, usable 7, dropped by the rule 2; pairs q1 2005
and q2 2004, in that order.

Gaps (q1 2005). Stored NDVI L5 0.61, L7 0.63: gap -0.02, level 0.62. NBR L5
0.40, L7 0.42: gap -0.02, level 0.41; with the NBR map's slope 0.9 applied to
both, the gap is 0.9 x -0.02 = -0.018 (the intercept cancels).

Landsat 5 share of clear scenes. 2005: (n_l5, n_l7) = (2, 1) and (0, 3): 2 of 6
= 1/3. 2010: (4, 0) and (0, 0): 4 of 4 = 1. 2012 is after 2011: left out.

Rule: |mean gap| 0.005 or less passes; over 0.005 fails, for either index.

Single-sensor check. Stored p1 2005 has only Landsat 5 scenes (3): its stored
NDVI 0.61 and NBR 0.40 must equal the sampled Landsat 5 values (gaps 0). Stored
p1 2006 has n_l5 2 and n_l7 2; sampled L7 2006 has 1 clear scene: of 4
sensor-summers, 3 counts match.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import landsat5_check as l5  # noqa: E402
import nbr_calibration as nc  # noqa: E402


def row(p, s, y, clear, nbr, ndvi, ndvi_ols):
    return {"point_id": p, "sensor": s, "summer": y, "clear": clear, "nbr_raw": nbr,
            "ndvi_raw": ndvi, "ndvi_ols": ndvi_ols}


def toy():
    values = pd.DataFrame([
        row("q1", "L5", 2005, 3, 0.40, 0.60, 0.61), row("q1", "L7", 2005, 4, 0.42, 0.62, 0.63),
        row("q2", "L5", 2005, 5, 0.10, 0.30, 0.31), row("q2", "L7", 2005, 5, 0.12, 0.32, 0.33),
        row("q2", "L5", 2004, 5, 0.50, 0.70, 0.71), row("q2", "L7", 2004, 5, 0.49, 0.69, 0.70),
        row("q3", "L5", 2005, 4, 0.30, 0.50, 0.51), row("q3", "L7", 2005, 2, 0.31, 0.52, 0.53)])
    points = pd.DataFrame({"point_id": ["q1", "q2", "q3"], "event_id": ["F"] * 3,
                           "is_control": [True, False, True], "reburn_year": [np.nan] * 3,
                           "mgmt_year": [np.nan] * 3, "prev_fire_year": [np.nan] * 3})
    fires = pd.DataFrame({"event_id": ["F"], "veg_group": ["forest"], "cluster_id": ["F"],
                          "ignition_year": [2005]})
    return values, points, fires


def test_sensor_pairs_landsat_5_and_7():
    pairs, counts = nc.sensor_pairs(*toy(), "L5", "L7")
    assert list(zip(pairs["point_id"], pairs["summer"])) == [("q1", 2005), ("q2", 2004)]
    q1 = pairs.iloc[0]
    assert (q1["nbr_raw_l5"], q1["nbr_raw_l7"], q1["ndvi_ols_l5"], q1["ndvi_ols_l7"]) == (0.40, 0.42, 0.61, 0.63)
    assert (q1["clear_l5"], q1["clear_l7"], q1["cluster_id"], q1["is_control"]) == (3, 4, "F", True)
    assert counts == {"sampled": 8, "usable": 7, "dropped_by_rule": 2}


def test_gaps():
    pairs, _ = nc.sensor_pairs(*toy(), "L5", "L7")
    g = l5.gaps(pairs, nbr_slope=0.9).iloc[0]
    assert g["ndvi_gap"] == pytest.approx(-0.02) and g["ndvi_level"] == pytest.approx(0.62)
    assert g["nbr_gap"] == pytest.approx(-0.02) and g["nbr_level"] == pytest.approx(0.41)
    assert g["nbr_gap_mapped"] == pytest.approx(-0.018)


def test_landsat5_share():
    stored = pd.DataFrame({"summer_year": [2005, 2005, 2010, 2010, 2012],
                           "n_l5": [2, 0, 4, 0, 0], "n_l7": [1, 3, 0, 0, 5]})
    share = l5.landsat5_share(stored).set_index("summer_year")
    assert share.index.tolist() == [2005, 2010]
    assert share.loc[2005, "share_l5"] == pytest.approx(1 / 3)
    assert share.loc[2010, "share_l5"] == pytest.approx(1.0)
    assert share.loc[2005, "clear_scenes"] == 6 and share.loc[2010, "point_summers"] == 2


@pytest.mark.parametrize("ndvi, nbr, ok", [
    ({"forest": -0.005, "shrubland": 0.0049}, {"forest": 0.001, "shrubland": -0.002}, True),
    ({"forest": -0.0051, "shrubland": 0.0}, {"forest": 0.0, "shrubland": 0.0}, False),
    ({"forest": 0.0, "shrubland": 0.0}, {"forest": 0.0, "shrubland": 0.006}, False),
])
def test_rule(ndvi, nbr, ok):
    passed, failures = l5.rule(ndvi, nbr)
    assert passed is ok and (len(failures) == 0) is ok


def test_single_sensor_check():
    stored = pd.DataFrame({"point_id": ["p1", "p1"], "summer_year": [2005, 2006], "ndvi": [0.61, 0.55],
                           "nbr": [0.40, 0.35], "n_l5": [3, 2], "n_l7": [0, 2]})
    values = pd.DataFrame([
        row("p1", "L5", 2005, 3, 0.40, 0.60, 0.61), row("p1", "L7", 2005, 0, np.nan, np.nan, np.nan),
        row("p1", "L5", 2006, 2, 0.36, 0.56, 0.57), row("p1", "L7", 2006, 1, 0.34, 0.53, 0.54)])
    r = l5.single_sensor_check(values, stored)
    assert (r["sensor_summers"], r["counts_match"]) == (4, 3)
    assert r["single_sensor_summers"] == 1
    assert r["max_ndvi_diff"] == pytest.approx(0.0) and r["max_nbr_diff"] == pytest.approx(0.0)
