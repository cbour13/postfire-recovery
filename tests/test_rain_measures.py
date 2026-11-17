"""analysis/rain_measures.py: the weather measures of the rain model
(docs/rain_model_spec.md, sections 1, 2 and 5). Written before the code.

Hand-worked or taken from the source:
  Extraterrestrial radiation: FAO-56 Example 8, 3 September (day 246) at
    20 degrees south: Ra = 32.2 MJ m-2 day-1, 13.1 mm/day.
  Hargreaves (FAO-56 Equation 52) with Tmin 15 and Tmax 30 on that day:
    0.0023 x (22.5 + 17.8) x sqrt(15) x 13.14 = 0.358988 x 13.14 = 4.72 mm/day;
    Tmax below Tmin gives 0.
  Water year: September 30, 2010 is in 2010; October 1, 2010 in 2011.
  Three water years of constant rain, 1, 2 and 3 mm a day (365, 730 and 1,095
    mm; no leap day), normals over the first two: percent of normal 66.667,
    133.333, 200. October to April has 212 days: 212, 424, 636 mm, the same
    percents. With the same evapotranspiration every year, precipitation minus
    evapotranspiration standardized on the first two years is -0.70711,
    +0.70711, +2.12132 (mean 547.5 less E, SD 258.094). Temperatures 1 degree
    higher in the third year: anomaly 0, 0, +1.
  A fire's day: the mean over its cells of each variable, and of each cell's
    own evapotranspiration.
  Rain from the ignition date: ignition June 23, 2008 with summer 2 in 2010
    gives the window June 23, 2008 to September 30, 2010; the 24-month reading
    June 23, 2008 to June 22, 2010. Shifted windows end on September 30 of
    1991 to 2020 but only when they start inside the record (from 1990-10-01):
    ends 1993 to 2020, 28 windows, the fire's own window among them, as the
    registered water-year normal includes the fire's own years.
  Percent of normal for a window: with 30 mm on the first day of every month
    and nothing else, every window from June 23 to September 30 two years on
    holds the same 27 first days (810 mm) whatever the leap days, so the
    percent is 100. Doubling the rain inside the 2021 to 2023 window only,
    which no window of the normal overlaps, gives 200.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import rain_measures as rm  # noqa: E402


def test_extraterrestrial_radiation_fao_example_8():
    assert rm.ra_mj(-20.0, 246) == pytest.approx(32.2, abs=0.05)
    assert rm.ra_mm(-20.0, 246) == pytest.approx(13.1, abs=0.05)


def test_hargreaves_by_hand():
    assert rm.hargreaves(15.0, 30.0, -20.0, 246) == pytest.approx(4.72, abs=0.02)
    assert rm.hargreaves(20.0, 10.0, -20.0, 246) == 0.0


def test_water_year():
    assert rm.water_year(pd.to_datetime(["2010-09-30", "2010-10-01"])).tolist() == [2010, 2011]


def daily(rates=(1.0, 2.0, 3.0), warm_last=1.0):
    days = pd.date_range("2000-10-01", "2003-09-30")
    wy = rm.water_year(days)
    pr = np.select([wy == 2001, wy == 2002, wy == 2003], rates)
    return pd.DataFrame({"event_id": "F", "date": days, "pr_mm": pr, "tmin_c": 10.0 + (wy == 2003) * warm_last,
                         "tmax_c": 20.0 + (wy == 2003) * warm_last, "et0_mm": 2.0})


def test_water_year_measures_by_hand():
    m = rm.water_year_measures(daily(), normal_years=(2001, 2002)).set_index("water_year")
    assert m["rain_mm"].tolist() == [365.0, 730.0, 1095.0]
    assert m["pct"].tolist() == pytest.approx([66.6667, 133.3333, 200.0], abs=1e-3)
    assert m["octapr_mm"].tolist() == [212.0, 424.0, 636.0]
    assert m["pct_octapr"].tolist() == pytest.approx([66.6667, 133.3333, 200.0], abs=1e-3)
    assert m["p_minus_et0_z"].tolist() == pytest.approx([-0.70711, 0.70711, 2.12132], abs=1e-4)
    assert m["temp_anomaly"].tolist() == pytest.approx([0.0, 0.0, 1.0])


def test_fire_day_means_by_hand():
    cells = pd.DataFrame({"event_id": "F", "date": pd.to_datetime(["2001-07-01"] * 2), "lat": [35.0, 36.0],
                          "pr_mm": [0.0, 4.0], "tmin_c": [10.0, 12.0], "tmax_c": [20.0, 30.0]})
    out = rm.fire_day_means(cells).iloc[0]
    assert (out["pr_mm"], out["tmin_c"], out["tmax_c"], out["n_cells"]) == (2.0, 11.0, 25.0, 2)
    each = [rm.hargreaves(10.0, 20.0, 35.0, 182), rm.hargreaves(12.0, 30.0, 36.0, 182)]
    assert out["et0_mm"] == pytest.approx(np.mean(each))


def test_ignition_windows_by_hand():
    assert rm.ignition_window(pd.Timestamp("2008-06-23"), 2010) == (pd.Timestamp("2008-06-23"), pd.Timestamp("2010-09-30"))
    assert rm.two_year_window(pd.Timestamp("2008-06-23")) == (pd.Timestamp("2008-06-23"), pd.Timestamp("2010-06-22"))
    shifts = rm.shifted_windows(pd.Timestamp("2008-06-23"), pd.Timestamp("2010-09-30"), record_start=pd.Timestamp("1990-10-01"))
    assert len(shifts) == 28 and shifts[0] == (pd.Timestamp("1991-06-23"), pd.Timestamp("1993-09-30"))
    assert shifts[-1] == (pd.Timestamp("2018-06-23"), pd.Timestamp("2020-09-30"))
    leap = rm.shifted_windows(pd.Timestamp("2008-02-29"), pd.Timestamp("2009-09-30"), record_start=pd.Timestamp("1990-10-01"))
    assert leap[0][0] == pd.Timestamp("1991-02-28")


def test_window_percent_of_normal():
    days = pd.date_range("1990-10-01", "2026-09-30")
    pr = pd.Series(np.where(days.day == 1, 30.0, 0.0), index=days)
    start, end = pd.Timestamp("2021-06-23"), pd.Timestamp("2023-09-30")
    assert pr[start:end].sum() == 810.0
    assert rm.window_pct(pr, start, end) == pytest.approx(100.0)
    pr[(days >= start) & (days <= end)] *= 2
    assert rm.window_pct(pr, start, end) == pytest.approx(200.0)


def test_centre_check_by_hand():
    """Fire F's centre cell (1, 0) is among its cells and differs from the
    stored series on one of three days, by 1.1 degrees of minimum temperature.
    Fire G's centre cell is not among its cells."""
    days = pd.to_datetime(["2000-01-01", "2000-01-02", "2000-01-03"])
    cells = pd.DataFrame({"event_id": ["F"] * 6 + ["G"] * 3, "date": list(days) * 3, "col": [1] * 3 + [2] * 3 + [5] * 3,
                          "row": 0, "pr_mm": [0.0, 1.0, 2.0] * 3, "tmin_c": [5.0, 6.0, 7.0] * 3, "tmax_c": [15.0, 16.0, 17.0] * 3})
    stored = pd.DataFrame({"event_id": ["F"] * 3 + ["G"] * 3, "date": list(days) * 2, "pr_mm": [0.0, 1.0, 2.0] * 2,
                           "tmin_c": [5.0, 6.0, 8.1] + [5.0, 6.0, 7.0], "tmax_c": [15.0, 16.0, 17.0] * 2})
    out = rm.centre_check(cells, stored, {"F": (1, 0), "G": (9, 9)}).set_index("event_id")
    assert bool(out.loc["F", "centre_cell_in_firewide"]) and not bool(out.loc["G", "centre_cell_in_firewide"])
    assert out.loc["F", "days_compared"] == 3 and out.loc["F", "days_differing"] == 1
    assert out.loc["F", "first_differing"] == pd.Timestamp("2000-01-03")
    assert out.loc["F", "max_abs_gap_tmin_c"] == pytest.approx(1.1) and out.loc["F", "max_abs_gap_pr_mm"] == 0.0


def test_centroid_cell_rows_by_hand():
    """Fire F's centroid cell is (1, 0) and fire G's is (5, 0): of each fire's
    cells only that one is kept."""
    cells = pd.DataFrame({"event_id": ["F", "F", "G", "G"], "col": [1, 2, 5, 6], "row": [0, 0, 0, 0], "pr_mm": [1.0, 2.0, 3.0, 4.0]})
    out = rm.centroid_cell_rows(cells, {"F": (1, 0), "G": (5, 0)})
    assert out["pr_mm"].tolist() == [1.0, 3.0]
