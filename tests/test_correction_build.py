"""run_sql.py's correction switches (plan brief amendment 1, 5.5):
--nbr-correction bandmap|indexmap|none, --ndvi corrected|stored and
--correction-groups, the five index columns of stg_point_summer, the screens
on the original values and the SQL test sql/tests/corrections_applied.sql.
Written before the code.

Hand-worked (raw NBR 0.4 and NDVI 0.5 in every summer; the Nov 10 line
0.02 + 0.9 x stored through 2012; the band correction's medians 0.37 for NBR
and 0.45 for NDVI):
  indexmap, stored NDVI, forest fires only (the Phase 3 build 7 values): the
    forest point's nbr is 0.38 in 2012 and 0.4 in 2013, the shrubland point's
    0.4 in both; ndvi is 0.5 everywhere.
  indexmap, corrected NDVI, every fire (the main build since Christian's Q12
    decisions of Nov 16): nbr 0.38 in 2012 and 0.4 in 2013, ndvi 0.45 in
    every summer; nbr_raw 0.4, ndvi_stored 0.5.
  indexmap, corrected, forest only (build 7): the forest point 0.38 in 2012
    and ndvi 0.45; the shrubland point 0.4 and 0.5, its original values.
  bandmap for both indices on every fire (not adopted for NBR; kept as an
    option): nbr 0.37 and ndvi 0.45 for both points in every summer;
    nbr_indexmap 0.38 in 2012 and 0.4 in 2013.
  bandmap, corrected, forest only: the forest point 0.37 and 0.45, the
    shrubland point 0.4 and 0.5.
  Screens on the original values: a point whose stored NDVI is 0.5 but whose
    corrected NDVI is 0.15 in every pre-fire summer is kept (the screens read
    ndvi_stored), and its baseline_ndvi is the corrected geometric mean, 0.15;
    with the screens on the corrected scale it is dropped as low_ndvi.
  Clip rule (Christian's Q13, Nov 16): the corrected NDVI is clipped to -1 to
    1, one rule for every corrected point-summer value. Corrected values of
    1.0170, -1.2, 0.45 and exactly 1.0 become 1.0, -1.0, 0.45 and 1.0 in
    ndvi_bandmap and in ndvi; raw_point_summer_corrected keeps the unclipped
    1.0170; a missing corrected value stays missing; the range test
    (sql/tests/ndvi_in_range.sql, unchanged) then returns no row.
  Output names: warehouse (main: indexmap and corrected NDVI),
    warehouse_ndvistored (builds 6 and 10, the same build now), warehouse_rawnbr
    (build 4), warehouse_corrforest (build 7), warehouse_nbrbandmap (band
    lines for NBR too).
"""
import sys
from datetime import date
from pathlib import Path

import pytest

from helpers import insert, insert_switches, new_db, run_staging, summer_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_sql  # noqa: E402

LINE = (0.02, 0.9)
TEST_SQL = (ROOT / "sql" / "tests" / "corrections_applied.sql").read_text()


def build(nbr_correction, ndvi, groups, summers=range(2010, 2014), ignition=date(2015, 7, 1),
          corrected=(0.37, 0.45), with_screen=False, screen_scale="original"):
    con = new_db()
    insert_switches(con, nbr_correction, ndvi, groups)
    insert(con, "raw_nbr_calibration", [{"intercept": LINE[0], "slope": LINE[1], "last_summer": 2012, "switch_on": True}])
    for point_id, event_id, group in (("PF", "F", "forest"), ("PS", "S", "shrubland")):
        insert(con, "raw_points", [{"point_id": point_id, "event_id": event_id, "veg_group": group,
                                    "ignition_date": ignition, "is_control": False, "severity_class": 3,
                                    "nlcd_class": 42}])
        insert(con, "raw_point_summer", summer_rows(point_id, summers))
        insert(con, "raw_point_summer_corrected", [{"point_id": point_id, "summer_year": y, "nbr_bandmap": corrected[0],
                                                    "ndvi_bandmap": corrected[1], "clear_scenes_corrected": 5,
                                                    "candidate": "test"} for y in summers])
    run_staging(con, "stg_points", "stg_point_summer")
    if with_screen:
        con.execute(run_sql.staging_sql("stg_point_screen.sql", screen_scale=screen_scale, calibration=LINE))
    return con


def values(con):
    rows = con.execute("SELECT point_id, summer_year, nbr, ndvi, nbr_raw, nbr_indexmap, nbr_bandmap, ndvi_stored, "
                       "ndvi_bandmap FROM stg_point_summer ORDER BY 1, 2").fetchall()
    return {(r[0], r[1]): r[2:] for r in rows}


def test_indexmap_on_forest_fires_only_keeps_the_phase_3_values():
    con = build("indexmap", "stored", ("forest",))
    v = values(con)
    assert v[("PF", 2012)][0] == pytest.approx(0.38) and v[("PF", 2013)][0] == 0.4
    assert v[("PS", 2012)][0] == 0.4 and v[("PS", 2013)][0] == 0.4
    assert all(r[1] == 0.5 for r in v.values())
    assert con.execute(TEST_SQL).fetchall() == []


def test_main_build_is_indexmap_nbr_and_corrected_ndvi():
    con = build("indexmap", "corrected", None)
    v = values(con)
    for (point, year), (nbr, ndvi, nbr_raw, nbr_indexmap, nbr_bandmap, ndvi_stored, ndvi_bandmap) in v.items():
        assert nbr == pytest.approx(0.38 if year <= 2012 else 0.4) and ndvi == 0.45
        assert nbr_raw == 0.4 and ndvi_stored == 0.5
    assert con.execute(TEST_SQL).fetchall() == []
    con = build("indexmap", "corrected", ("forest",))
    v = values(con)
    assert v[("PF", 2012)][0] == pytest.approx(0.38) and v[("PF", 2012)][1] == 0.45
    assert v[("PS", 2012)][:2] == (0.4, 0.5)
    assert con.execute(TEST_SQL).fetchall() == []


def test_bandmap_for_both_indices_on_every_fire():
    con = build("bandmap", "corrected", None)
    v = values(con)
    for key, (nbr, ndvi, nbr_raw, nbr_indexmap, nbr_bandmap, ndvi_stored, ndvi_bandmap) in v.items():
        assert nbr == 0.37 and ndvi == 0.45 and nbr_raw == 0.4 and ndvi_stored == 0.5
        assert nbr_bandmap == 0.37 and ndvi_bandmap == 0.45
        assert nbr_indexmap == pytest.approx(0.38 if key[1] <= 2012 else 0.4)
    assert con.execute(TEST_SQL).fetchall() == []


def test_bandmap_on_forest_fires_only():
    con = build("bandmap", "corrected", ("forest",))
    v = values(con)
    assert v[("PF", 2011)][:2] == (0.37, 0.45) and v[("PS", 2011)][:2] == (0.4, 0.5)
    assert con.execute(TEST_SQL).fetchall() == []


def test_sql_test_catches_a_wrong_choice():
    con = build("bandmap", "corrected", None)
    con.execute("UPDATE stg_point_summer SET nbr = nbr_raw WHERE point_id = 'PF' AND summer_year = 2011")
    problems = con.execute(TEST_SQL).fetchall()
    assert [p[0] for p in problems] == ["nbr is not what the switches say"]


def test_screens_read_stored_ndvi_and_baselines_use_corrected():
    con = build("bandmap", "corrected", None, summers=range(2009, 2015), corrected=(0.37, 0.15), with_screen=True)
    rows = con.execute("SELECT point_id, keep, drop_reason, baseline_ndvi, baseline_nbr, mean6_ndvi FROM stg_point_screen "
                       "ORDER BY 1").fetchall()
    for point_id, keep, reason, baseline_ndvi, baseline_nbr, mean6_ndvi in rows:
        assert keep is True and reason is None
        assert baseline_ndvi == pytest.approx(0.15) and baseline_nbr == pytest.approx(0.37)
        assert mean6_ndvi == pytest.approx(0.5)
    con = build("bandmap", "corrected", None, summers=range(2009, 2015), corrected=(0.37, 0.15), with_screen=True,
                screen_scale="corrected-registered")
    reasons = con.execute("SELECT drop_reason FROM stg_point_screen").fetchall()
    assert all(r[0] == "low_ndvi" for r in reasons)


def test_corrected_ndvi_is_clipped_to_minus_one_and_one():
    range_sql = (ROOT / "sql" / "tests" / "ndvi_in_range.sql").read_text()
    con = new_db()
    insert_switches(con, "indexmap", "corrected", None)
    insert(con, "raw_nbr_calibration", [{"intercept": LINE[0], "slope": LINE[1], "last_summer": 2012, "switch_on": True}])
    insert(con, "raw_points", [{"point_id": "P", "event_id": "F", "veg_group": "forest", "ignition_date": date(2015, 7, 1),
                                "is_control": False, "severity_class": 3, "nlcd_class": 42}])
    insert(con, "raw_point_summer", summer_rows("P", range(2009, 2014), changes={2009: {"ndvi": None, "nbr": None, "clear_scenes": 0}}))
    corrected = {2010: 1.0170, 2011: -1.2, 2012: 0.45, 2013: 1.0}
    insert(con, "raw_point_summer_corrected", [{"point_id": "P", "summer_year": y, "nbr_bandmap": 0.37, "ndvi_bandmap": v,
                                                "clear_scenes_corrected": 5, "candidate": "test"} for y, v in corrected.items()])
    run_staging(con, "stg_points", "stg_point_summer")
    rows = {r[0]: r[1:] for r in con.execute("SELECT summer_year, ndvi, ndvi_bandmap FROM stg_point_summer").fetchall()}
    assert rows == {2009: (None, None), 2010: (1.0, 1.0), 2011: (-1.0, -1.0), 2012: (0.45, 0.45), 2013: (1.0, 1.0)}
    assert con.execute("SELECT ndvi_bandmap FROM raw_point_summer_corrected WHERE summer_year = 2010").fetchone()[0] == 1.0170
    assert con.execute(TEST_SQL).fetchall() == []
    assert con.execute(range_sql).fetchall() == []
    con.execute("UPDATE stg_point_summer SET ndvi_bandmap = 1.0170, ndvi = 1.0170 WHERE summer_year = 2010")
    assert "ndvi_bandmap is not the corrected value clipped to -1 to 1" in [p[0] for p in con.execute(TEST_SQL).fetchall()]
    assert len(con.execute(range_sql).fetchall()) == 1


def test_output_names_and_main_specification():
    assert (run_sql.DEFAULT_NBR_CORRECTION, run_sql.DEFAULT_NDVI) == ("indexmap", "corrected")
    assert run_sql.output_path(0.10, None) == run_sql.WAREHOUSE
    assert run_sql.output_path(0.10, None, "indexmap", "corrected") == run_sql.WAREHOUSE
    assert run_sql.output_path(0.10, None, "indexmap", "stored") == ROOT / "data" / "warehouse_ndvistored.duckdb"
    assert run_sql.output_path(0.10, None, "none", "corrected") == ROOT / "data" / "warehouse_rawnbr.duckdb"
    assert run_sql.output_path(0.10, None, "bandmap", "corrected") == ROOT / "data" / "warehouse_nbrbandmap.duckdb"
    assert run_sql.output_path(0.10, None, groups=("forest",)) == ROOT / "data" / "warehouse_corrforest.duckdb"
    assert run_sql.main_specification(0.10, "indexmap", "corrected", None, "original")
    assert not run_sql.main_specification(0.10, "indexmap", "corrected", None, "original", groups=("forest",))
    assert not run_sql.main_specification(0.10, "indexmap", "stored", None, "original")
    assert not run_sql.main_specification(0.10, "bandmap", "corrected", None, "original")
    with pytest.raises(SystemExit):
        run_sql.output_path(0.10, run_sql.WAREHOUSE, "indexmap", "stored")
    with pytest.raises(SystemExit):
        run_sql.groups_sql(("grass",))
    assert run_sql.groups_sql(None) == "NULL::VARCHAR[]" and run_sql.groups_sql(("forest",)) == "['forest']::VARCHAR[]"
