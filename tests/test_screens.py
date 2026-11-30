"""Baseline and screens.

Every point here uses the same fire timing: ignition 2010-07-15, so summer
2010 straddles, year -1 = 2009, the baseline is 2007 to 2009, the pre-trend is
2004 to 2006, and the 6 pre-fire summers (years -6 to -1) are 2004 to 2009.
Summers outside that window get extreme values (NDVI and NBR of -1) so any
leak into a mean or a baseline would trip a screen.
"""
import sys
from datetime import date
from pathlib import Path

import pytest

from helpers import insert, new_db, run_staging, summer_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from intermediate_models import load_kept_points  # noqa: E402

IGNITION = date(2010, 7, 15)
WINDOW = range(2004, 2010)      # years -6 to -1
BASELINE = (2007, 2008, 2009)   # years -3 to -1
OUTSIDE = [2001, 2002, 2003, 2010, 2011, 2012, 2013]

# point_id -> (is_control, changes to the default in-window summer values:
# ndvi 0.5, nbr 0.4, clear_scenes 5)
CASES = {
    "CLEAN": (False, {}),
    "B1": (False, {2007: {"nbr": 0.2}, 2008: {"nbr": 0.4}, 2009: {"nbr": 0.8}}),
    "B2": (False, {2008: {"clear_scenes": 2}}),
    "B3_NBR": (False, {2008: {"nbr": -0.01}}),
    "B3_NDVI": (False, {2008: {"ndvi": -0.01}}),
    # Extra case from the original project plan (kept outside the repository):
    # "a point with any baseline summer at or below 0 is dropped".
    "B3_NBR_ZERO": (False, {2008: {"nbr": 0.0}}),
    # Confirmed after the review of the built data: failing only on NDVI (a
    # baseline NDVI of exactly 0, every NBR value fine) drops the point from
    # both analyses.
    "B3_NDVI_ZERO_ONLY": (False, {2008: {"ndvi": 0.0}}),
    "S1_LOW": (False, {y: {"ndvi": 0.19} for y in WINDOW}),
    # Exactly 0.20: 2004 is a gap (and would pull the mean down if counted);
    # the other 5 NDVI values add to exactly 1.0, so the mean is exactly 0.2
    # in floating point too.
    "S1_EDGE": (False, {2004: {"clear_scenes": 2, "ndvi": 0.0},
                        2005: {"ndvi": 0.125}, 2006: {"ndvi": 0.125},
                        2007: {"ndvi": 0.25}, 2008: {"ndvi": 0.25}, 2009: {"ndvi": 0.25}}),
    "S2_LOW": (False, {y: {"nbr": 0.09} for y in WINDOW}),
    # Exactly 0.10: same idea, 5 valid NBR values adding to exactly 0.5.
    "S2_EDGE": (False, {2004: {"clear_scenes": 2, "nbr": 0.0},
                        2005: {"nbr": 0.0625}, 2006: {"nbr": 0.0625},
                        2007: {"nbr": 0.125}, 2008: {"nbr": 0.125}, 2009: {"nbr": 0.125}}),
    # Order: each fails two screens; only the first in the list is recorded.
    "ORDER_INCOMPLETE_LOWNDVI": (False, {**{y: {"ndvi": 0.1} for y in WINDOW},
                                         2008: {"ndvi": 0.1, "clear_scenes": 2}}),
    "ORDER_NBR_NDVI": (False, {2008: {"nbr": -0.01, "ndvi": -0.01}}),
    "ORDER_NDVI_LOWNDVI": (False, {**{y: {"ndvi": 0.1} for y in WINDOW},
                                   2008: {"ndvi": -0.01}}),
    "ORDER_LOWNDVI_LOWNBR": (False, {y: {"ndvi": 0.1, "nbr": 0.05} for y in WINDOW}),
    # Controls are screened the same way.
    "CTRL_CLEAN": (True, {}),
    "CTRL_LOW": (True, {y: {"ndvi": 0.19} for y in WINDOW}),
}


@pytest.fixture(scope="module")
def db():
    con = new_db()
    for point_id, (is_control, changes) in CASES.items():
        insert(con, "raw_points", [{"point_id": point_id, "event_id": "F1",
                                    "ignition_date": IGNITION, "is_control": is_control,
                                    "severity_class": None if is_control else 3}])
        insert(con, "raw_point_summer", summer_rows(point_id, WINDOW, changes=changes))
        insert(con, "raw_point_summer", summer_rows(point_id, OUTSIDE, ndvi=-1.0, nbr=-1.0))
    run_staging(con, "stg_points", "stg_point_summer", "stg_point_screen")
    yield con
    con.close()


def screen(con, point_id):
    cur = con.execute("SELECT * FROM stg_point_screen WHERE point_id = ?", [point_id])
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    assert len(rows) == 1, f"{point_id}: expected one row, got {len(rows)}"
    return dict(zip(cols, rows[0]))


def test_one_row_per_point(db):
    n, n_distinct = db.execute("SELECT count(*), count(DISTINCT point_id) FROM stg_point_screen").fetchone()
    assert n == n_distinct == len(CASES)


def test_clean_point_uses_only_the_6_pre_fire_summers(db):
    s = screen(db, "CLEAN")
    assert s["keep"] is True and s["drop_reason"] is None
    assert s["n_valid_pre6"] == 6
    assert s["mean6_ndvi"] == pytest.approx(0.5, abs=1e-12)
    assert s["mean6_nbr"] == pytest.approx(0.4, abs=1e-12)
    assert s["baseline_ndvi"] == pytest.approx(0.5, abs=1e-12)


def test_b1_geometric_mean_baseline(db):
    s = screen(db, "B1")
    assert s["baseline_nbr"] == pytest.approx(0.4, abs=1e-12)
    assert s["keep"] is True


def test_b2_gap_in_baseline_drops_point(db):
    s = screen(db, "B2")
    assert s["keep"] is False
    assert s["drop_reason"] == "baseline_incomplete"
    assert s["baseline_nbr"] is None and s["baseline_ndvi"] is None


def test_b3_negative_baseline_nbr_drops_point(db):
    s = screen(db, "B3_NBR")
    assert s["keep"] is False
    assert s["drop_reason"] == "baseline_nonpositive_nbr"
    assert s["baseline_nbr"] is None


def test_b3_negative_baseline_ndvi_drops_point(db):
    s = screen(db, "B3_NDVI")
    assert s["keep"] is False
    assert s["drop_reason"] == "baseline_nonpositive_ndvi"
    assert s["baseline_ndvi"] is None


def test_b3_zero_baseline_nbr_drops_point(db):
    s = screen(db, "B3_NBR_ZERO")
    assert s["drop_reason"] == "baseline_nonpositive_nbr"


def test_b3_failing_only_on_ndvi_drops_point_from_both_analyses(db):
    s = screen(db, "B3_NDVI_ZERO_ONLY")
    assert (s["keep"], s["drop_reason"]) == (False, "baseline_nonpositive_ndvi")
    assert s["baseline_nbr"] == pytest.approx(0.4)   # NBR alone would pass
    assert s["baseline_ndvi"] is None
    # The NBR pipeline reads kept points only, so it never sees this point.
    assert "B3_NDVI_ZERO_ONLY" not in set(load_kept_points(db)["point_id"])
    assert "CLEAN" in set(load_kept_points(db)["point_id"])


def test_s1_mean_ndvi_below_020_drops(db):
    s = screen(db, "S1_LOW")
    assert s["mean6_ndvi"] == pytest.approx(0.19, abs=1e-12)
    assert s["keep"] is False and s["drop_reason"] == "low_ndvi"


def test_s1_mean_ndvi_exactly_020_kept(db):
    s = screen(db, "S1_EDGE")
    assert s["n_valid_pre6"] == 5
    assert s["mean6_ndvi"] == 0.2
    assert s["keep"] is True and s["drop_reason"] is None


def test_s2_mean_nbr_below_010_drops(db):
    s = screen(db, "S2_LOW")
    assert s["mean6_nbr"] == pytest.approx(0.09, abs=1e-12)
    assert s["keep"] is False and s["drop_reason"] == "low_nbr"


def test_s2_mean_nbr_exactly_010_kept(db):
    s = screen(db, "S2_EDGE")
    assert s["n_valid_pre6"] == 5
    assert s["mean6_nbr"] == 0.1
    assert s["keep"] is True and s["drop_reason"] is None


@pytest.mark.parametrize("point_id, first_reason", [
    ("ORDER_INCOMPLETE_LOWNDVI", "baseline_incomplete"),
    ("ORDER_NBR_NDVI", "baseline_nonpositive_nbr"),
    ("ORDER_NDVI_LOWNDVI", "baseline_nonpositive_ndvi"),
    ("ORDER_LOWNDVI_LOWNBR", "low_ndvi"),
])
def test_only_first_drop_reason_recorded(db, point_id, first_reason):
    s = screen(db, point_id)
    assert s["keep"] is False
    assert s["drop_reason"] == first_reason


def test_controls_screened_like_burned_points(db):
    assert screen(db, "CTRL_CLEAN")["keep"] is True
    s = screen(db, "CTRL_LOW")
    assert s["keep"] is False and s["drop_reason"] == "low_ndvi"
