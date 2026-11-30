"""Censoring: the last summer of a point's natural record.

A reburn or management event dated on or before August 31 of year Y ends the
natural record after summer Y - 1; one dated later in Y ends it after summer
Y; one known only by year ends it after summer Y - 1. The earliest end wins.
When a reburn and a management event end it at the same summer (decided
before any analysis result), the earlier-dated event gives the reason;
same-day and year-only ties go to management. No event: the record runs to
the last summer, 2026.

After the review of the built data: a reburn or management event dated on or
before the fire's ignition date is ignored. An event that would end the
record at or after the last summer of data (2026) leaves it whole:
censor_reason 'none'.
"""
from datetime import date
from pathlib import Path

import pytest

from helpers import insert, new_db, run_staging, summer_rows

SQL_TESTS = Path(__file__).resolve().parents[1] / "sql" / "tests"

IGNITION = date(2010, 7, 15)

# point_id -> (is_control, reburn_date, reburn_year, mgmt_date, mgmt_year)
CASES = {
    "C1": (False, date(2014, 7, 15), 2014, None, None),
    "C2": (False, date(2014, 8, 31), 2014, None, None),
    "C3": (False, date(2014, 9, 1), 2014, None, None),
    "C4": (False, None, 2014, None, None),
    "C5": (False, date(2016, 10, 1), 2016, date(2015, 5, 1), 2015),
    "C6": (False, None, None, None, None),
    # Extra cases. Management known only by year (the original project plan,
    # kept outside the repository: one rule for both kinds).
    "MGMT_YEAR_ONLY": (False, None, None, None, 2015),
    # Controls are censored the same way.
    "CTRL_C1": (True, date(2014, 7, 15), 2014, None, None),
    # Ties: both events end the record after summer 2014 (decided before any
    # analysis result).
    "TIE_REBURN_FIRST": (False, date(2015, 3, 1), 2015, date(2015, 7, 1), 2015),
    "TIE_MGMT_FIRST": (False, date(2015, 7, 1), 2015, date(2015, 3, 1), 2015),
    "TIE_SAME_DAY": (False, date(2015, 4, 1), 2015, date(2015, 4, 1), 2015),
    "TIE_REBURN_YEAR_ONLY": (False, None, 2015, date(2015, 4, 1), 2015),
    "TIE_MGMT_YEAR_ONLY": (False, date(2015, 3, 1), 2015, None, 2015),
    # Events dated on or before ignition (2010-07-15) are ignored (after the
    # review of the built data).
    "PRE_REBURN_ON_IGNITION": (False, date(2010, 7, 15), 2010, None, None),
    "PRE_MGMT_DAY_BEFORE": (False, None, None, date(2010, 7, 14), 2010),
    "PRE_MGMT_THEN_REBURN": (False, date(2014, 7, 15), 2014, date(2009, 5, 1), 2009),
    # The day after ignition counts: dated on or before August 31 of 2010, so
    # the record ends after summer 2009 (no natural post-fire summer).
    "MGMT_DAY_AFTER": (False, None, None, date(2010, 7, 16), 2010),
    # Events after the last summer of data (after the review of the built data).
    "MGMT_SEP_15_2026": (False, None, None, date(2026, 9, 15), 2026),
    "MGMT_AUG_31_2026": (False, None, None, date(2026, 8, 31), 2026),
    "REBURN_YEAR_ONLY_2027": (False, None, 2027, None, None),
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
    ("TIE_MGMT_YEAR_ONLY", "management"),   # a dated reburn against year-only management
])
def test_tie_goes_to_earlier_dated_event_else_management(db, point_id, reason):
    assert censor(db, point_id) == (2014, reason)


def test_natural_flag_ends_after_last_natural_summer(db):
    is_natural = dict(db.execute("SELECT summer_year, is_natural FROM stg_point_summer "
                                 "WHERE point_id = 'C1'").fetchall())
    assert is_natural == {2011: True, 2012: True, 2013: True,
                       2014: False, 2015: False, 2016: False}


@pytest.mark.parametrize("point_id, expected", [
    ("PRE_REBURN_ON_IGNITION", (2026, "none")),
    ("PRE_MGMT_DAY_BEFORE", (2026, "none")),
    ("PRE_MGMT_THEN_REBURN", (2013, "reburn")),
    ("MGMT_DAY_AFTER", (2009, "management")),
])
def test_events_dated_on_or_before_ignition_are_ignored(db, point_id, expected):
    assert censor(db, point_id) == expected


@pytest.mark.parametrize("point_id, expected", [
    ("MGMT_SEP_15_2026", (2026, "none")),       # ends after summer 2026: the record is whole
    ("MGMT_AUG_31_2026", (2025, "management")), # ends after summer 2025, inside the data
    ("REBURN_YEAR_ONLY_2027", (2026, "none")),  # would end after 2026: capped, whole
])
def test_event_after_last_summer_leaves_record_whole(db, point_id, expected):
    assert censor(db, point_id) == expected


def test_sql_check_finds_year_only_events_in_the_ignition_year():
    # sql/tests/no_year_only_event_in_ignition_year.sql must return exactly the
    # events known only by year that fall in the fire's ignition year (2010).
    con = new_db()
    insert(con, "raw_fires_table", [{"event_id": "F1", "ignition_date": IGNITION}])
    for point_id, r_date, r_year, m_date, m_year in [
        ("YEAR_ONLY_REBURN_2010", None, 2010, None, None),
        ("YEAR_ONLY_MGMT_2010", None, None, None, 2010),
        ("DATED_REBURN_2010", date(2010, 9, 1), 2010, None, None),
        ("YEAR_ONLY_REBURN_2012", None, 2012, None, None),
    ]:
        insert(con, "raw_points", [{"point_id": point_id, "event_id": "F1",
                                    "ignition_date": IGNITION, "is_control": False,
                                    "reburn_date": r_date, "reburn_year": r_year,
                                    "mgmt_date": m_date, "mgmt_year": m_year}])
    run_staging(con, "stg_fires", "stg_points")
    found = con.execute((SQL_TESTS / "no_year_only_event_in_ignition_year.sql").read_text()
                        ).fetchall()
    assert sorted((r[0], r[3]) for r in found) == [("YEAR_ONLY_MGMT_2010", "management"),
                                                   ("YEAR_ONLY_REBURN_2010", "reburn")]
    con.close()
