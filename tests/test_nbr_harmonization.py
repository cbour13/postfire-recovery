"""NBR harmonization in the warehouse (decided Nov 10): stg_point_summer maps
Landsat 5 and 7 summers (through last_summer) to Landsat 8 equivalents with
the line fitted by extract/nbr_calibration.py, behind run_sql.py's switch (on
by default), and keeps the raw value in nbr_raw.

Hand-worked toy: map intercept 0.02, slope 0.9, last_summer 2012. Raw NBR 0.4
-> 0.02 + 0.9 x 0.4 = 0.38 in 2011 and 2012; 2013 stays 0.4; a missing NBR
stays missing; NDVI is never changed (0.5). Switch off: every summer keeps 0.4.
"""
import sys
from datetime import date
from pathlib import Path

import pytest

from helpers import insert, new_db, run_staging, summer_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_sql  # noqa: E402


def build(switch_on, calibration=True):
    con = new_db()
    insert(con, "raw_points", [{"point_id": "P", "event_id": "F", "ignition_date": date(2010, 7, 15),
                                "is_control": False, "severity_class": 3}])
    insert(con, "raw_point_summer", summer_rows("P", [2011, 2012, 2013, 2014],
                                                changes={2014: {"nbr": None}}))
    if calibration:
        insert(con, "raw_nbr_calibration", [{"intercept": 0.02, "slope": 0.9, "last_summer": 2012,
                                             "switch_on": switch_on}])
    run_staging(con, "stg_points", "stg_point_summer")
    rows = con.execute("SELECT summer_year, nbr, nbr_raw, ndvi FROM stg_point_summer "
                       "ORDER BY summer_year").fetchall()
    con.close()
    return {year: (nbr, raw, ndvi) for year, nbr, raw, ndvi in rows}


def test_mapped_through_last_summer():
    r = build(switch_on=True)
    assert r[2011][0] == pytest.approx(0.38) and r[2012][0] == pytest.approx(0.38)
    assert r[2013][0] == pytest.approx(0.4)


def test_raw_value_kept_and_ndvi_unchanged():
    r = build(switch_on=True)
    assert all(r[y][1] == pytest.approx(0.4) for y in (2011, 2012, 2013))
    assert all(r[y][2] == pytest.approx(0.5) for y in r)


def test_missing_nbr_stays_missing():
    r = build(switch_on=True)
    assert r[2014][0] is None and r[2014][1] is None


def test_switch_off_leaves_nbr_raw():
    r = build(switch_on=False)
    assert all(r[y][0] == pytest.approx(0.4) for y in (2011, 2012, 2013))


def test_no_calibration_row_leaves_nbr_raw():
    # The real build always loads one row (sql/tests/nbr_calibration_applied.sql checks it).
    r = build(switch_on=True, calibration=False)
    assert all(r[y][0] == pytest.approx(0.4) for y in (2011, 2012, 2013))


def test_load_calibration(tmp_path):
    path = tmp_path / "map.csv"
    path.write_text("intercept,slope,last_summer,line_a,line_b,n_pairs,summers\n"
                    "0.02,0.9,2012,-0.02,0.1,100,2013-2016\n")
    con = new_db()
    run_sql.load_nbr_calibration(con, True, path)
    assert con.execute("SELECT intercept, slope, last_summer, switch_on FROM raw_nbr_calibration").fetchall() \
        == [(0.02, 0.9, 2012, True)]
    # map_groups (run_sql.py --nbr-map-groups, robustness build 7) is NULL by
    # default: the map applies to every vegetation group.
    assert con.execute("SELECT map_groups FROM raw_nbr_calibration").fetchall() == [(None,)]
    run_sql.load_nbr_calibration(con, False, path)
    assert con.execute("SELECT switch_on FROM raw_nbr_calibration").fetchall() == [(False,)]
    con.close()


def test_output_paths_with_the_switch_off():
    assert run_sql.output_path(0.10, None) == run_sql.WAREHOUSE
    assert run_sql.output_path(0.10, None, harmonize_nbr=False) == ROOT / "data" / "warehouse_rawnbr.duckdb"
    assert (run_sql.output_path(0.05, None, harmonize_nbr=False)
            == ROOT / "data" / "warehouse_nbr005_rawnbr.duckdb")
    with pytest.raises(SystemExit):
        run_sql.output_path(0.10, run_sql.WAREHOUSE, harmonize_nbr=False)
