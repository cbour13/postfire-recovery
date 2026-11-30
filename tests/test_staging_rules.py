"""Staging changes made during the warehouse build.

Northness = cos(aspect) x sin(slope), in degrees, and flat ground gets 0.
Points on developed or farm land (NLCD 21 to 24, 81, 82) are dropped, burned
and control alike, and that reason is checked before every other screen
(since the review of the built data, all but private_forest; see
test_point_ownership.py).

The screen cases use the same fire timing as test_screens.py: ignition
2010-07-15, so the baseline is 2007 to 2009 and years -6 to -1 are 2004 to 2009.
"""
from datetime import date

import pytest

from helpers import insert, new_db, run_staging, summer_rows

IGNITION = date(2010, 7, 15)
WINDOW = range(2004, 2010)  # years -6 to -1

# point_id -> (slope_deg, aspect_deg)
SLOPES = {
    "A0_S30": (30, 0),
    "A180_S90": (90, 180),
    "A90_S45": (45, 90),
    "FLAT_A0": (0, 0),
    "FLAT_A90": (0, 90),
    "FLAT_A180": (0, 180),
    "FLAT_A270": (0, 270),
}

# point_id -> (is_control, nlcd_class, changes to the default summer values)
LAND = {
    **{f"DEV_{c}": (False, c, {}) for c in (21, 22, 23, 24, 81, 82)},
    **{f"CTRL_DEV_{c}": (True, c, {}) for c in (21, 22, 23, 24, 81, 82)},
    # Fails baseline_incomplete too; developed_or_farm is checked first.
    "DEV_AND_GAP": (False, 21, {2008: {"clear_scenes": 2}}),
    # Fails low_ndvi too; developed_or_farm is checked first.
    "FARM_AND_LOWNDVI": (True, 82, {y: {"ndvi": 0.1} for y in WINDOW}),
    # Shrub/scrub (52) is not developed or farm land.
    "SHRUB_CLEAN": (False, 52, {}),
    "SHRUB_LOWNDVI": (False, 52, {y: {"ndvi": 0.1} for y in WINDOW}),
    "FOREST_CLEAN": (True, 42, {}),
}


@pytest.fixture(scope="module")
def db():
    con = new_db()
    insert(con, "raw_points", [{"point_id": p, "event_id": "F1", "ignition_date": IGNITION,
                                "is_control": False, "severity_class": 3,
                                "slope_deg": s, "aspect_deg": a}
                               for p, (s, a) in SLOPES.items()])
    for point_id, (is_control, nlcd, changes) in LAND.items():
        insert(con, "raw_points", [{"point_id": point_id, "event_id": "F1",
                                    "ignition_date": IGNITION, "is_control": is_control,
                                    "severity_class": None if is_control else 3,
                                    "slope_deg": 10, "aspect_deg": 0, "nlcd_class": nlcd}])
        insert(con, "raw_point_summer", summer_rows(point_id, WINDOW, changes=changes))
    run_staging(con, "stg_points", "stg_point_summer", "stg_point_screen")
    yield con
    con.close()


def northness(con):
    return dict(con.execute("SELECT point_id, northness FROM stg_points").fetchall())


def reason(con, point_id):
    return con.execute("SELECT keep, drop_reason FROM stg_point_screen WHERE point_id = ?",
                       [point_id]).fetchone()


def test_northness_aspect_0_slope_30_is_half(db):
    assert northness(db)["A0_S30"] == pytest.approx(0.5, abs=1e-12)


def test_northness_aspect_180_slope_90_is_minus_1(db):
    assert northness(db)["A180_S90"] == pytest.approx(-1.0, abs=1e-12)


def test_northness_aspect_90_slope_45_is_0(db):
    assert northness(db)["A90_S45"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("point_id", ["FLAT_A0", "FLAT_A90", "FLAT_A180", "FLAT_A270"])
def test_northness_flat_is_0_for_any_aspect(db, point_id):
    assert northness(db)[point_id] == 0.0


@pytest.mark.parametrize("nlcd", [21, 22, 23, 24, 81, 82])
def test_developed_or_farm_burned_point_dropped(db, nlcd):
    assert reason(db, f"DEV_{nlcd}") == (False, "developed_or_farm")


@pytest.mark.parametrize("nlcd", [21, 22, 23, 24, 81, 82])
def test_developed_or_farm_control_dropped(db, nlcd):
    assert reason(db, f"CTRL_DEV_{nlcd}") == (False, "developed_or_farm")


@pytest.mark.parametrize("point_id", ["DEV_AND_GAP", "FARM_AND_LOWNDVI"])
def test_developed_or_farm_checked_first(db, point_id):
    assert reason(db, point_id) == (False, "developed_or_farm")


def test_shrub_52_unaffected(db):
    assert reason(db, "SHRUB_CLEAN") == (True, None)
    assert reason(db, "SHRUB_LOWNDVI") == (False, "low_ndvi")


def test_forest_control_kept(db):
    assert reason(db, "FOREST_CLEAN") == (True, None)
