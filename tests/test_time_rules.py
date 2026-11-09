"""Time rules: which summer straddles the fire, year -1, year 1, baseline,
pre-trend, and which summers are valid.

Summer t is June 1 to August 31 of year t. Summer t straddles the fire if
ignition falls in it; year -1 is the last summer that ended before ignition;
year 1 is the first summer that starts after it.
"""
from datetime import date

import pytest

from helpers import insert, new_db, run_staging, summer_rows

IGNITIONS = {
    "T1": date(2008, 6, 21),
    "T2": date(2003, 10, 25),
    "T3": date(2010, 5, 31),
    "T4": date(2010, 6, 1),
    "T5": date(2010, 8, 31),
    "T6": date(2010, 9, 1),
}


@pytest.fixture(scope="module")
def db():
    con = new_db()
    for case, ignition in IGNITIONS.items():
        insert(con, "raw_points", [{"point_id": case, "event_id": f"F_{case}",
                                    "ignition_date": ignition, "is_control": False,
                                    "severity_class": 3}])
        insert(con, "raw_point_summer", summer_rows(case, range(ignition.year - 8, ignition.year + 4)))

    # V1: same fire timing as T1; summer 2005 has 2 clear scenes, 2006 has 3.
    insert(con, "raw_points", [{"point_id": "V1", "event_id": "F_V1",
                                "ignition_date": date(2008, 6, 21), "is_control": False,
                                "severity_class": 3}])
    insert(con, "raw_point_summer", summer_rows("V1", [2005, 2006],
                                                changes={2005: {"clear_scenes": 2},
                                                         2006: {"clear_scenes": 3}}))

    run_staging(con, "stg_points", "stg_point_summer")
    yield con
    con.close()


def years_in(con, point_id, period):
    rows = con.execute("SELECT summer_year FROM stg_point_summer "
                       "WHERE point_id = ? AND period = ? ORDER BY summer_year",
                       [point_id, period]).fetchall()
    return [r[0] for r in rows]


def year_at(con, point_id, rel_year):
    rows = con.execute("SELECT summer_year FROM stg_point_summer "
                       "WHERE point_id = ? AND rel_year = ?", [point_id, rel_year]).fetchall()
    assert len(rows) == 1, f"{point_id}: expected one summer at rel_year {rel_year}, got {rows}"
    return rows[0][0]


def rel_year_of(con, point_id, summer_year):
    return con.execute("SELECT rel_year FROM stg_point_summer "
                       "WHERE point_id = ? AND summer_year = ?", [point_id, summer_year]).fetchone()[0]


def test_t1_june_21_fire_straddles_its_summer(db):
    assert years_in(db, "T1", "straddle") == [2008]
    assert rel_year_of(db, "T1", 2008) is None
    assert year_at(db, "T1", -1) == 2007
    assert year_at(db, "T1", 1) == 2009
    assert years_in(db, "T1", "baseline") == [2005, 2006, 2007]
    assert years_in(db, "T1", "pretrend") == [2002, 2003, 2004]
    # Summers before the pre-trend get no rel_year.
    assert years_in(db, "T1", "other_pre") == [2000, 2001]
    assert rel_year_of(db, "T1", 2001) is None


def test_t2_october_fire_has_no_straddle(db):
    assert years_in(db, "T2", "straddle") == []
    assert year_at(db, "T2", -1) == 2003
    assert year_at(db, "T2", 1) == 2004
    assert years_in(db, "T2", "baseline") == [2001, 2002, 2003]
    assert years_in(db, "T2", "pretrend") == [1998, 1999, 2000]


def test_t3_may_31_fire_has_no_straddle(db):
    assert years_in(db, "T3", "straddle") == []
    assert year_at(db, "T3", -1) == 2009
    assert year_at(db, "T3", 1) == 2010


def test_t4_june_1_fire_straddles(db):
    assert years_in(db, "T4", "straddle") == [2010]
    assert year_at(db, "T4", -1) == 2009
    assert year_at(db, "T4", 1) == 2011


def test_t5_august_31_fire_straddles(db):
    assert years_in(db, "T5", "straddle") == [2010]
    assert year_at(db, "T5", 1) == 2011


def test_t6_september_1_fire_has_no_straddle(db):
    assert years_in(db, "T6", "straddle") == []
    assert year_at(db, "T6", -1) == 2010
    assert year_at(db, "T6", 1) == 2011


def test_post_years_count_up_from_1(db):
    post = db.execute("SELECT summer_year, rel_year FROM stg_point_summer "
                      "WHERE point_id = 'T1' AND period = 'post' ORDER BY summer_year").fetchall()
    assert post == [(2009, 1), (2010, 2), (2011, 3)]


def test_v1_two_clear_scenes_is_a_gap_three_is_valid(db):
    valid = dict(db.execute("SELECT summer_year, valid FROM stg_point_summer "
                            "WHERE point_id = 'V1'").fetchall())
    assert valid == {2005: False, 2006: True}


def test_no_point_summer_rows_lost(db):
    raw = db.execute("SELECT count(*) FROM raw_point_summer").fetchone()[0]
    stg = db.execute("SELECT count(*) FROM stg_point_summer").fetchone()[0]
    assert stg == raw
