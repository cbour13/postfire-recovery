"""The marts, run as the real SQL in sql/marts/ on small made-up tables.

Staging is the real SQL on made-up raw_ tables; the intermediate tables the
marts read are written by hand, so each mart rule has a hand-worked answer.

mart_point_recovery.rain_y12_pct: mean rain as a percent of normal over the
two water years that end with post-fire summers 1 and 2; NULL unless both
exist. mart_fire_summary.share_recovered_y5_nbr: area-weighted share
recovered by year 5 (recovery_upper <= 5) among points whose year-5 status is
known (recovered with upper <= 5 or lower > 5, or not recovered and censored
at 5 or later). share_censored_*_nbr: not recovered and censored by that
reason, as an area-weighted share of all kept burned points.
"""
from datetime import date
from pathlib import Path

import pytest

from helpers import insert, new_db, run_staging, summer_rows

MARTS_DIR = Path(__file__).resolve().parents[1] / "sql" / "marts"
SUMMERS = range(2010, 2027)

# Fire F1 ignites 2018-07-15: years 1 and 2 are summers 2019 and 2020, so water
# years 2019 and 2020. F2 ignites 2018-03-01, before June 1: years 1 and 2 are
# 2018 and 2019. F3 is like F1 but has no water year 2020.
FIRES = {"F1": date(2018, 7, 15), "F2": date(2018, 3, 1), "F3": date(2018, 7, 15)}
RAIN = {"F1": {2018: 50.0, 2019: 80.0, 2020: 120.0, 2021: 300.0},
        "F2": {2017: 10.0, 2018: 50.0, 2019: 80.0, 2020: 999.0},
        "F3": {2019: 80.0, 2021: 300.0}}

# F1's burned points: area weight, NBR outcome
# (recovered, lower, upper, censor_year, censor_reason, still_not_recovered).
OUTCOMES = {
    "P1": (1.0, (True, 3, 3, None, None, 0)),         # recovered by 5
    "P2": (2.0, (True, 4, 7, None, None, 0)),         # interval spans 5: unknown at 5
    "P3": (3.0, (True, 6, 8, None, None, 0)),         # recovered after 5
    "P4": (4.0, (False, None, None, 5, "end_of_data", 1)),  # not recovered at 5
    "P5": (5.0, (False, None, None, 4, "reburn", None)),    # censored before 5: unknown
    "P6": (6.0, (True, 5, 5, None, None, 0)),         # recovered in 5
    "P7": (7.0, (True, 2, 5, None, None, 0)),         # interval ends at 5
    "P8": (8.0, (False, None, None, 6, "gap", None)),  # censored by a gap after 5
}

TABLES = {
    "stg_weather_water_year": "event_id VARCHAR, water_year BIGINT, rain_mm DOUBLE, "
                              "mean_temp_c DOUBLE, rain_pct_normal DOUBLE",
    "int_point_year_ri": "point_id VARCHAR, event_id VARCHAR, is_control BOOLEAN, "
                         "summer_year BIGINT, rel_year BIGINT, period VARCHAR, "
                         "ri_nbr DOUBLE, ri_ndvi DOUBLE",
    "int_thresholds_binned": "event_id VARCHAR, idx VARCHAR, bin VARCHAR, tau_pooled DOUBLE",
    "int_year_bins": "bin VARCHAR, rel_year_lo BIGINT, rel_year_hi BIGINT",
    "int_recovery": "point_id VARCHAR, idx VARCHAR, recovered BOOLEAN, recovery_lower BIGINT, "
                    "recovery_upper BIGINT, censor_year BIGINT, censor_reason VARCHAR, "
                    "still_not_recovered INTEGER, year15_status VARCHAR",
    "int_disturbance_flags": "point_id VARCHAR, event_id VARCHAR, is_control BOOLEAN, "
                             "first_disturbance_year BIGINT",
    "int_balance": "event_id VARCHAR, effective_n DOUBLE",
}


@pytest.fixture(scope="module")
def db():
    con = new_db()
    for event_id, ignition in FIRES.items():
        insert(con, "raw_fires_table", [{"event_id": event_id, "fire_name": event_id,
                                         "ignition_date": ignition, "acres": 1000,
                                         "fire_group": "recent", "veg_group": "forest"}])
    points = {"F1": list(OUTCOMES), "F2": ["Q1"], "F3": ["R1"]}
    for event_id, ids in points.items():
        for pid in ids:
            weight = OUTCOMES[pid][0] if pid in OUTCOMES else 1.0
            insert(con, "raw_points", [{"point_id": pid, "event_id": event_id,
                                        "ignition_date": FIRES[event_id], "is_control": False,
                                        "severity_class": 4, "area_weight": weight,
                                        "fire_group": "recent", "veg_group": "forest",
                                        "nlcd_class": 42}])
            insert(con, "raw_point_ownership", [{
                "point_id": pid, "owner_group_raw": "US Forest Service",
                "owner_group": "forest_service"}])
            insert(con, "raw_point_summer", summer_rows(pid, SUMMERS))
    run_staging(con, "stg_fires", "stg_points", "stg_point_summer", "stg_point_screen")
    for table, cols in TABLES.items():
        con.execute(f"CREATE TABLE {table} ({cols})")
    insert(con, "stg_weather_water_year",
           [{"event_id": e, "water_year": y, "rain_pct_normal": v}
            for e, by_year in RAIN.items() for y, v in by_year.items()])
    insert(con, "int_recovery", [
        {"point_id": pid, "idx": "nbr", "recovered": r, "recovery_lower": lo,
         "recovery_upper": up, "censor_year": cy, "censor_reason": why,
         "still_not_recovered": still, "year15_status": "too_recent"}
        for pid, (_, (r, lo, up, cy, why, still)) in OUTCOMES.items()])
    for name in ("mart_point_recovery", "mart_fire_summary"):
        con.execute((MARTS_DIR / f"{name}.sql").read_text())
    yield con
    con.close()


def fire_value(con, column, event_id="F1"):
    return con.execute(f"SELECT {column} FROM mart_fire_summary WHERE event_id = ?",
                       [event_id]).fetchone()[0]


@pytest.mark.parametrize("event_id, expected", [
    ("F1", 100.0),   # water years 2019 and 2020: (80 + 120) / 2
    ("F2", 65.0),    # water years 2018 and 2019: (50 + 80) / 2
    ("F3", None),    # water year 2020 missing
])
def test_rain_y12_pct(db, event_id, expected):
    got = db.execute("SELECT DISTINCT rain_y12_pct FROM mart_point_recovery WHERE event_id = ?",
                     [event_id]).fetchall()
    assert got == [(expected,)]
    assert fire_value(db, "rain_y12_pct", event_id) == expected


def test_share_recovered_by_year_5(db):
    # Known at year 5: P1, P3, P4, P6, P7, P8 (weights 1 + 3 + 4 + 6 + 7 + 8 = 29);
    # P2 spans 5 and P5 was censored at 4. Recovered by 5: P1, P6, P7 (14).
    assert fire_value(db, "share_recovered_y5_nbr") == pytest.approx(14 / 29)


def test_share_recovered_at_end(db):
    # still_not_recovered 0 or 1: P1, P2, P3, P6, P7 (19) recovered and P4 (4) not.
    assert fire_value(db, "share_recovered_end_nbr") == pytest.approx(19 / 23)


def test_censoring_shares(db):
    # All kept burned points weigh 36 in all: reburn P5 (5), gap P8 (8), no management.
    assert fire_value(db, "share_censored_reburn_nbr") == pytest.approx(5 / 36)
    assert fire_value(db, "share_censored_management_nbr") == 0.0
    assert fire_value(db, "share_censored_gap_nbr") == pytest.approx(8 / 36)


def test_point_recovery_carries_ownership(db):
    got = db.execute("SELECT DISTINCT owner_group, is_forest_service FROM mart_point_recovery"
                     ).fetchall()
    assert got == [("forest_service", True)]
