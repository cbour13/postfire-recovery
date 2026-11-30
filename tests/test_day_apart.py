"""extract/day_apart.py (the day-apart check of the amendment to the written
plan for the second round of analysis, kept outside the repository, section
5.4):
observations of the same point by Landsat 7 and Landsat 8 within one day of
each other, 2013 to 2016. With at least 5,000 such pairs across at least 10
fires the selected candidate is refitted on them and its held-out gaps are
reported beside the main fit's; the selection does not change. Written before
the code.

Hand-worked:
  Pairing. Point P: Landsat 7 on June 10 and June 26, 2013, Landsat 8 on June
    11 and June 18: one pair (June 10 with June 11; the others are 7, 8 and 15
    days apart). Point Q: Landsat 7 on July 2, Landsat 8 on July 1 and July 3:
    two pairs. Point R: Landsat 7 on June 10, 2012 and Landsat 8 none: no pair;
    a 2017 pair is outside 2013 to 2016.
  A scene with a negative NIR is left out, as everywhere else.
  Drop rules. Q reburned in 2013: its pairs go.
  Thresholds: 5,000 pairs across 10 fires is enough; 4,999 pairs, or 9 fires,
    is not.
  Fit on scene pairs. If every Landsat 8 band is exactly 0.02 + 0.9 x the
    Landsat 7 band of its pair, the lines are c = 0.02, d = 0.9.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "analysis"))
import band_calibration as bc  # noqa: E402
import day_apart as da  # noqa: E402


def scenes():
    rows = [("P", 2013, "L7", "2013-06-10", 0.10, 0.40, 0.20), ("P", 2013, "L7", "2013-06-26", 0.11, 0.41, 0.21),
            ("P", 2013, "L8", "2013-06-11", 0.11, 0.38, 0.20), ("P", 2013, "L8", "2013-06-18", 0.12, 0.39, 0.21),
            ("Q", 2013, "L7", "2013-07-02", 0.10, 0.40, 0.20), ("Q", 2013, "L8", "2013-07-01", 0.11, 0.38, 0.20),
            ("Q", 2013, "L8", "2013-07-03", 0.11, 0.38, 0.20),
            ("R", 2012, "L7", "2012-06-10", 0.10, 0.40, 0.20),
            ("P", 2017, "L7", "2017-06-10", 0.10, 0.40, 0.20), ("P", 2017, "L8", "2017-06-11", 0.11, 0.38, 0.20),
            ("P", 2014, "L7", "2014-06-10", 0.10, -0.01, 0.20), ("P", 2014, "L8", "2014-06-11", 0.11, 0.38, 0.20)]
    t = pd.DataFrame(rows, columns=["point_id", "summer", "satellite", "date", "red", "nir", "swir2"])
    t["date"] = pd.to_datetime(t["date"])
    return t


def info(reburn_q=np.nan):
    return pd.DataFrame({"point_id": ["P", "Q", "R"], "event_id": ["F1", "F2", "F3"], "veg_group": ["forest", "shrubland", "forest"],
                         "cluster_id": ["F1", "F2", "F3"], "is_control": [True, True, True], "ignition_year": [2005] * 3,
                         "reburn_year": [np.nan, reburn_q, np.nan], "mgmt_year": [np.nan] * 3, "prev_fire_year": [np.nan] * 3})


def test_pairing_within_one_day_by_hand():
    pairs = da.day_apart_pairs(scenes(), info())
    assert sorted(zip(pairs["point_id"], pairs["date_older"].dt.strftime("%m-%d"), pairs["date_newer"].dt.strftime("%m-%d"))) == [
        ("P", "06-10", "06-11"), ("Q", "07-02", "07-01"), ("Q", "07-02", "07-03")]
    assert pairs["summer"].tolist() == [2013, 2013, 2013]
    p = pairs[pairs["point_id"] == "P"].iloc[0]
    assert (p["red_older"], p["red_newer"], p["nir_older"], p["nir_newer"]) == (0.10, 0.11, 0.40, 0.38)
    assert set(pairs.columns) >= {"veg_group", "cluster_id", "event_id"}


def test_drop_rules_apply():
    pairs = da.day_apart_pairs(scenes(), info(reburn_q=2013.0))
    assert pairs["point_id"].tolist() == ["P"]


@pytest.mark.parametrize("n_pairs, n_fires, expected", [(5000, 10, True), (4999, 10, False), (5000, 9, False), (80000, 30, True)])
def test_thresholds(n_pairs, n_fires, expected):
    assert da.enough(n_pairs, n_fires) is expected


def test_lines_from_scene_pairs_recover_an_exact_map():
    rng = np.random.default_rng(3)
    n = 40
    pairs = pd.DataFrame({"point_id": [f"p{i}" for i in range(n)], "summer": [2013 + i % 4 for i in range(n)],
                          "veg_group": ["forest"] * 20 + ["shrubland"] * 20, "cluster_id": ["A"] * 20 + ["B"] * 20})
    for b in bc.BANDS:
        pairs[f"{b}_older"] = rng.uniform(0.05, 0.5, n)
        pairs[f"{b}_newer"] = 0.02 + 0.9 * pairs[f"{b}_older"]
    lines, _ = bc.fit_lines(pairs, by_group=False)
    assert lines["pooled"]["nir"].c == pytest.approx(0.02, abs=1e-9) and lines["pooled"]["nir"].d == pytest.approx(0.9, abs=1e-9)


def test_held_out_gaps_can_fit_on_other_pairs():
    # Lines fitted on day-apart scene pairs (an exact 0.02 + 0.9 x map), held-out
    # gaps evaluated on summer medians whose Landsat 8 side follows the same
    # map: every gap is 0.
    rng = np.random.default_rng(4)
    rows = []
    for i in range(8):
        cluster = "A" if i < 4 else "B"
        for k in range(3):
            base = {"red": rng.uniform(0.05, 0.2), "nir": rng.uniform(0.2, 0.5), "swir2": rng.uniform(0.1, 0.3)}
            common = {"point_id": f"p{i}", "summer": 2013 + i % 2, "event_id": cluster, "cluster_id": cluster,
                      "veg_group": "forest" if cluster == "A" else "shrubland"}
            rows.append({**common, "satellite": "L7", **base})
            rows.append({**common, "satellite": "L8", **{b: 0.02 + 0.9 * v for b, v in base.items()}})
    scenes_ = pd.DataFrame(rows)
    point_info = scenes_.drop_duplicates("point_id")[["point_id", "event_id", "veg_group", "cluster_id"]].assign(is_control=True)
    pairs = bc.pairs_from_medians(bc.index_medians(scenes_), "L7", "L8", point_info)
    older = scenes_[scenes_["satellite"] == "L7"].merge(point_info, on=["point_id", "event_id", "veg_group", "cluster_id"])
    fit_pairs = pd.DataFrame({"cluster_id": ["A", "A", "B", "B"] * 5, "summer": [2013, 2014] * 10, "veg_group": ["forest", "forest", "shrubland", "shrubland"] * 5})
    for b in bc.BANDS:
        fit_pairs[f"{b}_older"] = rng.uniform(0.05, 0.5, len(fit_pairs))
        fit_pairs[f"{b}_newer"] = 0.02 + 0.9 * fit_pairs[f"{b}_older"]
    reference = pairs[["point_id", "summer", "nbr_newer", "ndvi_newer"]]
    gaps = bc.held_out_gaps(pairs, older, reference, candidate_by_group=False, by="cluster_id", fit_pairs=fit_pairs)
    assert np.abs(gaps["gap_nbr"]).max() < 1e-9 and np.abs(gaps["gap_ndvi"]).max() < 1e-9
