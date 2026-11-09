"""Weather: daily temperature in deg C, water years, and rain as a percent of
each fire's 1991 to 2020 water-year mean.

Water years run October 1 to September 30 and are named by the year they end.
"""
from datetime import date

import pytest

from helpers import insert, new_db, run_staging, weather_row


def build(rows):
    con = new_db()
    insert(con, "raw_weather", rows)
    run_staging(con, "stg_weather_daily", "stg_weather_water_year")
    return con


def test_w1_kelvin_to_celsius():
    con = build([weather_row("F1", date(2000, 1, 15), tmmn=283.15, tmmx=293.15)])
    row = con.execute("SELECT date, tmin_c, tmax_c, tmean_c FROM stg_weather_daily").fetchone()
    assert row[0] == date(2000, 1, 15)
    assert row[1] == pytest.approx(10.0, abs=1e-9)
    assert row[2] == pytest.approx(20.0, abs=1e-9)
    assert row[3] == pytest.approx(15.0, abs=1e-9)


def test_w2_water_year_boundaries():
    # Each day gets a different amount, so the sums show which water year it landed in.
    con = build([
        weather_row("F1", date(2019, 9, 30), pr=1.0),
        weather_row("F1", date(2019, 10, 1), pr=10.0),
        weather_row("F1", date(2020, 9, 30), pr=100.0),
    ])
    rain = dict(con.execute("SELECT water_year, rain_mm FROM stg_weather_water_year").fetchall())
    assert rain == {2019: 1.0, 2020: 110.0}


def test_w3_rain_equal_to_normal_is_100_percent():
    # Two fires with different normals, so the mean must be taken per fire.
    # One rainy day per water year: fire F1 gets 1, 2, ..., 30 mm over water
    # years 1991 to 2020 (mean 15.5), F2 twice that (mean 31). Water year 1990
    # is outside the normal period and gets a huge value that must be ignored.
    rows = []
    for fire, scale in (("F1", 1.0), ("F2", 2.0)):
        rows.append(weather_row(fire, date(1990, 1, 15), pr=1000.0))
        for wy in range(1991, 2021):
            rows.append(weather_row(fire, date(wy, 1, 15), pr=scale * (wy - 1990)))
        rows.append(weather_row(fire, date(2021, 1, 15), pr=scale * 15.5))
    con = build(rows)
    pct = dict(con.execute("SELECT event_id, rain_pct_normal FROM stg_weather_water_year "
                           "WHERE water_year = 2021").fetchall())
    assert pct["F1"] == pytest.approx(100.0, abs=1e-9)
    assert pct["F2"] == pytest.approx(100.0, abs=1e-9)
