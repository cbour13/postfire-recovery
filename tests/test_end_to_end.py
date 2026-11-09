"""End to end on small made-up raw tables: the real staging SQL, then the real
pipeline functions from sql/intermediate_models.py and sql/recovery_models.py.

Fire F1 ignites 2018-07-15, so summer 2018 straddles the fire, the baseline
is 2015 to 2017 (years -3 to -1) and the post-fire summers are 2019 to 2026
(years 1 to 8). Every point has NBR 0.4 and NDVI 0.5 unless a case changes it.
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from helpers import insert, new_db, run_staging, summer_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from intermediate_models import (COVARIATES, fit_control_trends, fit_control_weights,  # noqa: E402
                                 load_kept_points, load_point_summers, point_year_ri)
from recovery_models import recovery_for_fires  # noqa: E402

IGNITION = date(2018, 7, 15)
SUMMERS = range(2012, 2027)      # years -6 to -1, the straddling 2018, then 1 to 8
STAGING = ("stg_fires", "stg_points", "stg_point_summer", "stg_point_screen")


def fire_db(points, summers):
    """raw_ tables for fire F1 with the given points and summers, staged."""
    con = new_db()
    insert(con, "raw_fires_table", [{"event_id": "F1", "fire_name": "F1",
                                     "ignition_date": IGNITION, "fire_group": "recent",
                                     "veg_group": "forest"}])
    for p in points:
        insert(con, "raw_points", [{"event_id": "F1", "ignition_date": IGNITION,
                                    "fire_group": "recent", "veg_group": "forest",
                                    "nlcd_class": 42, **p}])
    insert(con, "raw_point_summer", summers)
    run_staging(con, *STAGING)
    return con


def flat_thresholds(tau):
    return pd.DataFrame([{"event_id": "F1", "idx": idx, "bin": b, "tau": tau}
                         for idx in ("nbr", "ndvi") for b in ("1-5", "6-10", "11-15", "16+")])


def test_management_after_last_summer_is_end_of_data():
    # Managed on Sep 15, 2026, after the last summer of data: the record is
    # whole. NBR RI 0.5 (below 0.8) in years 1 to 7, 1.0 (above) in year 8,
    # whose second summer isn't seen: not recovered, censored at 7.
    con = fire_db([{"point_id": "B1", "is_control": False, "severity_class": 4,
                    "mgmt_date": date(2026, 9, 15), "mgmt_year": 2026}],
                  summer_rows("B1", SUMMERS, changes={y: {"nbr": 0.2} for y in range(2019, 2026)}))
    assert con.execute("SELECT last_natural_summer, censor_reason FROM stg_points").fetchone() \
        == (2026, "none")
    ri = point_year_ri(load_point_summers(con), pd.DataFrame(
        [{"event_id": "F1", "idx": idx, "summer_year": y, "trend": 1.0}
         for idx in ("nbr", "ndvi") for y in SUMMERS]))
    con.register("int_point_year_ri", ri)
    recovery_for_fires(con, ["F1"], flat_thresholds(0.8))
    got = con.execute("SELECT recovered, censor_year, censor_reason FROM rec_result "
                      "WHERE idx = 'nbr'").fetchone()
    assert got == (False, 7, "end_of_data")


# The NBR year effect g of each summer: 1 before the fire, then 0.8, 1.1, 0.9,
# 1.25 in years 1 to 4 and 1 again. A control with level a has NBR a x g, so
# the control trend is exactly g. WILD values would move the trend if used.
G = {**{y: 1.0 for y in SUMMERS}, 2019: 0.8, 2020: 1.1, 2021: 0.9, 2022: 1.25}
WILD = 0.05


def control_summers(point_id, a, changes=None):
    return summer_rows(point_id, SUMMERS, changes={
        **{y: {"nbr": a * G[y]} for y in SUMMERS}, **(changes or {})})


@pytest.fixture(scope="module")
def pipeline():
    points = [
        {"point_id": "C1", "is_control": True},
        {"point_id": "C2", "is_control": True},
        {"point_id": "C3_GAP_2020", "is_control": True},
        {"point_id": "C4_DEVELOPED", "is_control": True, "nlcd_class": 22},
        # Reburned on 2022-07-01: the natural record ends after summer 2021.
        {"point_id": "C5_REBURN_2022", "is_control": True, "reburn_date": date(2022, 7, 1),
         "reburn_year": 2022},
        {"point_id": "B1", "is_control": False, "severity_class": 4},
        {"point_id": "B2_BASELINE_GAP", "is_control": False, "severity_class": 4},
    ]
    summers = (control_summers("C1", 0.5) + control_summers("C2", 0.3)
               + control_summers("C3_GAP_2020", 0.4, {2020: {"clear_scenes": 2, "nbr": WILD}})
               + control_summers("C4_DEVELOPED", 0.4, {y: {"nbr": 0.9} for y in range(2019, 2027)})
               + control_summers("C5_REBURN_2022", 0.4, {y: {"nbr": WILD} for y in range(2022, 2027)})
               + summer_rows("B1", SUMMERS, changes={2019: {"nbr": 0.2}})
               + summer_rows("B2_BASELINE_GAP", SUMMERS, changes={2016: {"clear_scenes": 2}}))
    con = fire_db(points, summers)
    kept = load_point_summers(con)
    weights = pd.DataFrame({"point_id": ["C1", "C2", "C3_GAP_2020", "C5_REBURN_2022"],
                            "weight": 1.0})
    trends, _ = fit_control_trends(kept, weights)
    ri = point_year_ri(kept, trends)
    yield kept, trends, ri
    con.close()


def test_only_kept_points_and_valid_natural_summers_enter(pipeline):
    kept, _, ri = pipeline
    assert set(kept["point_id"]) == {"C1", "C2", "C3_GAP_2020", "C5_REBURN_2022", "B1"}
    assert set(ri["point_id"]) == set(kept["point_id"])
    assert 2020 not in set(kept.loc[kept["point_id"] == "C3_GAP_2020", "summer_year"])
    # Summer 2018 straddles the ignition; only pre-trend, baseline and post summers count.
    assert 2018 not in set(kept["summer_year"])
    assert set(kept["period"]) == {"pretrend", "baseline", "post"}


def test_control_drops_out_from_the_year_it_burns(pipeline):
    kept, trends, _ = pipeline
    c5 = kept.loc[kept["point_id"] == "C5_REBURN_2022", "summer_year"]
    assert c5.max() == 2021
    n = trends[trends["idx"] == "nbr"].set_index("summer_year")["n_controls_in_year"]
    assert (n[2019], n[2020], n[2021], n[2022], n[2023]) == (4, 3, 4, 3, 3)


def test_trend_and_ri_ignore_dropped_points_gaps_and_unnatural_summers(pipeline):
    _, trends, ri = pipeline
    nbr = trends[trends["idx"] == "nbr"].set_index("summer_year")["trend"]
    for year in (2015, 2016, 2017, 2019, 2020, 2021, 2022, 2023):
        assert nbr[year] == pytest.approx(G[year], abs=1e-9), year
    # B1: (0.2 / 0.4) / 0.8 = 0.625 in year 1.
    b1 = ri[ri["point_id"] == "B1"].set_index("rel_year")
    assert b1.loc[1, "ri_nbr"] == pytest.approx(0.625, abs=1e-9)
    assert b1.loc[2, "ri_nbr"] == pytest.approx(1 / 1.1, abs=1e-9)


def test_balancing_targets_are_area_weighted_burned_means():
    # Burned: B1 (area weight 3; 1,000 m, slope 30 facing north, NLCD 42, NBR
    # 0.6) and B2 (area weight 1; 2,000 m, slope 30 facing south, NLCD 52, NBR
    # 0.2). Northness = cos(aspect) sin(30) = 0.5 and -0.5. Targets, weighted 3:1
    # (unweighted in brackets): elevation 1,250 (1,500), slope 30 (30),
    # northness 0.25 (0), baseline NBR 0.5 (0.4), forest 0.75 (0.5).
    burned = [
        {"point_id": "B1", "is_control": False, "severity_class": 4, "area_weight": 3.0,
         "elevation_m": 1000, "slope_deg": 30, "aspect_deg": 0, "nlcd_class": 42},
        {"point_id": "B2", "is_control": False, "severity_class": 1, "area_weight": 1.0,
         "elevation_m": 2000, "slope_deg": 30, "aspect_deg": 180, "nlcd_class": 52},
    ]
    # Forest is NLCD 41 to 43 only.
    nlcd = {"K41": 41, "K42": 42, "K43": 43, "K52": 52, "K71": 71, "K90": 90}
    controls = [{"point_id": pid, "is_control": True, "elevation_m": 900 + 100 * i,
                 "slope_deg": 10 * i, "aspect_deg": 0, "nlcd_class": code}
                for i, (pid, code) in enumerate(nlcd.items())]
    summers = (summer_rows("B1", SUMMERS, nbr=0.6) + summer_rows("B2", SUMMERS, nbr=0.2)
               + [r for pid in nlcd for r in summer_rows(pid, SUMMERS, nbr=0.3 + 0.05 * int(pid[1]))])
    con = fire_db(burned + controls, summers)
    points = load_kept_points(con)
    forest = points.set_index("point_id")["forest"]
    assert forest.to_dict() == {"B1": 1.0, "B2": 0.0, "K41": 1.0, "K42": 1.0, "K43": 1.0,
                                "K52": 0.0, "K71": 0.0, "K90": 0.0}
    _, _, balance = fit_control_weights(points)
    target = balance.set_index("covariate")["target"]
    assert list(target.index) == COVARIATES
    assert target["elevation_m"] == pytest.approx(1250)
    assert target["slope_deg"] == pytest.approx(30)
    assert target["northness"] == pytest.approx(0.25)
    assert target["baseline_nbr"] == pytest.approx(0.5)
    assert target["forest"] == pytest.approx(0.75)
    con.close()
