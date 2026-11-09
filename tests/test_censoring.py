"""Censoring: the last summer of a point's natural record.

A reburn or management event dated on or before August 31 of year Y ends the
natural record after summer Y - 1; one dated later in Y ends it after summer
Y; one known only by year ends it after summer Y - 1. The earliest end wins.
When a reburn and a management event end it at the same summer (decided Nov
8), the earlier-dated event gives the reason; same-day and year-only ties go
to management. No event: the record runs to the last summer, 2026.
"""
from datetime import date

import pytest

from helpers import insert, new_db, run_staging, summer_rows

IGNITION = date(2010, 7, 15)

# point_id -> (is_control, reburn_date, reburn_year, mgmt_date, mgmt_year)
CASES = {
    "C1": (False, date(2014, 7, 15), 2014, None, None),
    "C2": (False, date(2014, 8, 31), 2014, None, None),
    "C3": (False, date(2014, 9, 1), 2014, None, None),
    "C4": (False, None, 2014, None, None),
    "C5": (False, date(2016, 10, 1), 2016, date(2015, 5, 1), 2015),
    "C6": (False, None, None, None, None),
    # Extra cases. Management known only by year (brief, rule for both kinds).
    "MGMT_YEAR_ONLY": (False, None, None, None, 2015),
    # Controls are censored the same way.
    "CTRL_C1": (True, date(2014, 7, 15), 2014, None, None),
    # Ties: both events end the record after summer 2014 (decided Nov 8).
    "TIE_REBURN_FIRST": (False, date(2015, 3, 1), 2015, date(2015, 7, 1), 2015),
    "TIE_MGMT_FIRST": (False, date(2015, 7, 1), 2015, date(2015, 3, 1), 2015),
    "TIE_SAME_DAY": (False, date(2015, 4, 1), 2015, date(2015, 4, 1), 2015),
    "TIE_REBURN_YEAR_ONLY": (False, None, 2015, date(2015, 4, 1), 2015),
}


@pytest.fixture(scope="module")
def db():
    con = new_db()
    for point_id, (is_control, r_date, r_year, m_date, m_year) in CASES.items():
        insert(con, "raw_points", [{"point_id": point_id, "event_id": "F1",
                                    "ignition_date": IGNITION, "is_control": is_control,
                                    "severity_class": None if is_control else 3,
                                    "reburn_date": r_date, "reburn_year": r_year,
                                    "mgmt_date": m_date, "mgmt_year": m_year}])
    insert(con, "raw_point_summer", summer_rows("C1", range(2011, 2017)))
    run_staging(con, "stg_points", "stg_point_summer")
    yield con
    con.close()


def censor(con, point_id):
    return con.execute("SELECT last_natural_summer, censor_reason FROM stg_points "
                       "WHERE point_id = ?", [point_id]).fetchone()


def test_c1_reburn_mid_summer(db):
    assert censor(db, "C1") == (2013, "reburn")


def test_c2_reburn_on_august_31(db):
    assert censor(db, "C2") == (2013, "reburn")


def test_c3_reburn_on_september_1(db):
    assert censor(db, "C3") == (2014, "reburn")


def test_c4_reburn_known_only_by_year(db):
    assert censor(db, "C4") == (2013, "reburn")


def test_c5_earliest_event_wins(db):
    assert censor(db, "C5") == (2014, "management")


def test_c6_no_event_runs_to_2026(db):
    assert censor(db, "C6") == (2026, "none")


def test_management_known_only_by_year(db):
    assert censor(db, "MGMT_YEAR_ONLY") == (2014, "management")


def test_controls_censored_like_burned_points(db):
    assert censor(db, "CTRL_C1") == (2013, "reburn")


@pytest.mark.parametrize("point_id, reason", [
    ("TIE_REBURN_FIRST", "reburn"),
    ("TIE_MGMT_FIRST", "management"),
    ("TIE_SAME_DAY", "management"),
    ("TIE_REBURN_YEAR_ONLY", "management"),
])
def test_tie_goes_to_earlier_dated_event_else_management(db, point_id, reason):
    assert censor(db, point_id) == (2014, reason)


def test_natural_flag_ends_after_last_natural_summer(db):
    is_natural = dict(db.execute("SELECT summer_year, is_natural FROM stg_point_summer "
                                 "WHERE point_id = 'C1'").fetchall())
    assert is_natural == {2011: True, 2012: True, 2013: True,
                       2014: False, 2015: False, 2016: False}
