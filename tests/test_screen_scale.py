"""Inclusion screens on original values, outcomes on corrected values
(decision D8, docs/deviations.md, and section 5.4 of the written plan for the
second round of analysis, kept outside the repository), written before the
SQL and build changes.

The NBR map in the fixture is Landsat 8 = 0.02 + 0.9 x stored, applied to
summers through 2012; every summer here is 2004 to 2009 (ignition 2010-07-15,
baseline 2007 to 2009), so every NBR value is mapped.

Hand-worked points (NDVI 0.5 everywhere; NBR 0.4 unless changed):
  RAW_ZERO     baseline 2008 raw NBR -0.01, mapped 0.02 + 0.9 x -0.01 = 0.011.
               Original scale: dropped (baseline_nonpositive_nbr).
               Corrected, registered cutoffs: 0.011 > 0, kept.
               Corrected, translated cutoffs (0 becomes 0.02): 0.011 <= 0.02, dropped.
  RAW_LOW      every pre-fire summer raw NBR 0.09, mapped 0.101.
               Original: mean 0.09 < 0.10, dropped (low_nbr).
               Registered: 0.101 >= 0.10, kept.
               Translated (0.10 becomes 0.02 + 0.9 x 0.10 = 0.11): 0.101 < 0.11, dropped.
  RAW_SMALL    baseline 2008 raw NBR 0.01, mapped 0.029: kept on every scale
               (0.029 > 0.02 under the translated cutoff too; the 6-summer mean
               is well above every low_nbr cutoff).
  CLEAN        raw 0.4 everywhere, mapped 0.38: kept; its baseline_nbr, which the
               recovery index divides by, is the geometric mean of the mapped
               values, 0.38.
"""
import sys
from datetime import date
from pathlib import Path

import pytest

from helpers import insert, insert_switches, new_db, run_staging, summer_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_sql  # noqa: E402

IGNITION = date(2010, 7, 15)
WINDOW = range(2004, 2010)
MAP = (0.02, 0.9)
CASES = {
    "CLEAN": {},
    "RAW_ZERO": {2008: {"nbr": -0.01}},
    "RAW_LOW": {y: {"nbr": 0.09} for y in WINDOW},
    "RAW_SMALL": {2008: {"nbr": 0.01}},
}


def build(screen_scale):
    con = new_db()
    # The fixture's "corrected" NBR is the index-level line (build 10's setting).
    insert_switches(con, "indexmap", "stored")
    insert(con, "raw_nbr_calibration", [{"intercept": MAP[0], "slope": MAP[1], "last_summer": 2012,
                                         "switch_on": True}])
    for point_id, changes in CASES.items():
        insert(con, "raw_points", [{"point_id": point_id, "event_id": "F1", "ignition_date": IGNITION,
                                    "is_control": False, "severity_class": 3}])
        insert(con, "raw_point_summer", summer_rows(point_id, WINDOW, changes=changes))
    run_staging(con, "stg_points", "stg_point_summer")
    con.execute(run_sql.staging_sql("stg_point_screen.sql", screen_scale=screen_scale, calibration=MAP))
    rows = con.execute("SELECT point_id, keep, drop_reason, baseline_nbr FROM stg_point_screen").fetchall()
    con.close()
    return {r[0]: r[1:] for r in rows}


def test_original_scale_is_the_default_and_reads_raw_values():
    out = build("original")
    assert out["RAW_ZERO"][:2] == (False, "baseline_nonpositive_nbr")
    assert out["RAW_LOW"][:2] == (False, "low_nbr")
    assert out["RAW_SMALL"][0] and out["CLEAN"][0]
    assert out["CLEAN"][2] == pytest.approx(0.38, abs=1e-12)      # the mapped geometric mean
    assert run_sql.staging_sql("stg_point_screen.sql") == run_sql.staging_sql("stg_point_screen.sql",
                                                                               screen_scale="original")


def test_corrected_registered_cutoffs_keep_the_mapped_points():
    out = build("corrected-registered")
    assert out["RAW_ZERO"][0] and out["RAW_LOW"][0] and out["RAW_SMALL"][0]


def test_corrected_translated_cutoffs():
    out = build("corrected-translated")
    assert out["RAW_ZERO"][:2] == (False, "baseline_nonpositive_nbr")
    assert out["RAW_LOW"][:2] == (False, "low_nbr")
    assert out["RAW_SMALL"][0] and out["CLEAN"][0]


def test_translated_cutoffs_in_the_sql_text():
    sql = run_sql.staging_sql("stg_point_screen.sql", screen_scale="corrected-translated",
                              calibration=(0.02163514824889975, 0.9779545608507764))
    assert "pre.min_baseline_nbr  <= 0.02164" in sql
    assert "pre.mean6_nbr  < 0.11943" in sql          # 0.02164 + 0.97795 x 0.10
    sql = run_sql.staging_sql("stg_point_screen.sql", nbr_screen=0.05, screen_scale="corrected-translated",
                              calibration=(0.02163514824889975, 0.9779545608507764))
    assert "pre.mean6_nbr  < 0.07053" in sql          # 0.02164 + 0.97795 x 0.05
    with pytest.raises(SystemExit):
        run_sql.staging_sql("stg_point_screen.sql", screen_scale="sideways")


def test_output_paths_with_a_screen_scale():
    assert run_sql.output_path(0.10, None, screen_scale="original") == run_sql.WAREHOUSE
    assert (run_sql.output_path(0.10, None, screen_scale="corrected-translated")
            == ROOT / "data" / "warehouse_screens-translated.duckdb")
    assert (run_sql.output_path(0.05, None, screen_scale="corrected-registered")
            == ROOT / "data" / "warehouse_nbr005_screens-registered.duckdb")
    with pytest.raises(SystemExit):
        run_sql.output_path(0.10, run_sql.WAREHOUSE, screen_scale="corrected-registered")
