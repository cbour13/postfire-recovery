"""run_sql.py's correction switches (the amendment to the written plan for the
second round of analysis, kept outside the repository, section 5.5):
--nbr-correction bandmap|indexmap|none, --ndvi corrected|stored and
--correction-groups, the five index columns of stg_point_summer, the screens
on the original values and the SQL test sql/tests/corrections_applied.sql.
Written before the code.

Hand-worked (raw NBR 0.4 and NDVI 0.5 in every summer; the index-level line
0.02 + 0.9 x stored through 2012; the band correction's medians 0.37 for NBR
and 0.45 for NDVI):
  indexmap, stored NDVI, forest fires only (the Phase 3 build 7 values): the
    forest point's nbr is 0.38 in 2012 and 0.4 in 2013, the shrubland point's
    0.4 in both; ndvi is 0.5 everywhere.
  indexmap, corrected NDVI, every fire (the main build since the corrections
    were adopted after no band candidate qualified): nbr 0.38 in 2012 and 0.4
    in 2013, ndvi 0.45 in every summer; nbr_raw 0.4, ndvi_stored 0.5.
  indexmap, corrected, forest only (build 7): the forest point 0.38 in 2012
    and ndvi 0.45; the shrubland point 0.4 and 0.5, its original values.
  bandmap for both indices on every fire (not adopted for NBR; kept as an
    option): nbr 0.37 and ndvi 0.45 for both points in every summer;
    nbr_indexmap 0.38 in 2012 and 0.4 in 2013.
  bandmap, corrected, forest only: the forest point 0.37 and 0.45, the
    shrubland point 0.4 and 0.5.
  Screens (the later change of rule, the decision on entry B1; this
    paragraph and its tests replace the earlier expectation that the NDVI
    screens read ndvi_stored): the NDVI screens read the build's corrected
    NDVI, the NBR screens the original NBR.
    - Stored NDVI 0.5, corrected NDVI 0.15 in every pre-fire summer: dropped
      as low_ndvi (0.15 < 0.20), with mean6_ndvi 0.15.
    - Stored NDVI 0.15, corrected 0.45: kept, with mean6_ndvi 0.45.
    - Stored NDVI 0.5 but corrected -0.05 in baseline summer 2013: dropped as
      baseline_nonpositive_ndvi. Stored -0.05 in 2013 but corrected 0.45: kept.
    - NBR is untouched by the rule: raw NBR 0.4 with a band-corrected NBR of
      0.05 is kept (mean6_nbr 0.4, baseline_nbr 0.05); with the screens on the
      corrected scale it is dropped as low_nbr.
    - A build on stored NDVI (builds 6 and 10) reads the stored NDVI, because
      that is its NDVI: stored 0.5, corrected 0.15, kept.
    - Corrections on forest fires only (build 7): the forest point reads its
      corrected NDVI 0.15 and is dropped; the shrubland point keeps its stored
      0.5 and is kept.
  Clip rule (docs/deviations.md): the corrected NDVI is clipped to -1 to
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
          corrected=(0.37, 0.45), with_screen=False, screen_scale="original", stored_changes=None,
          corrected_ndvi_by_year=None):
    con = new_db()
    insert_switches(con, nbr_correction, ndvi, groups)
    insert(con, "raw_nbr_calibration", [{"intercept": LINE[0], "slope": LINE[1], "last_summer": 2012, "switch_on": True}])
    for point_id, event_id, group in (("PF", "F", "forest"), ("PS", "S", "shrubland")):
        insert(con, "raw_points", [{"point_id": point_id, "event_id": event_id, "veg_group": group,
                                    "ignition_date": ignition, "is_control": False, "severity_class": 3,
                                    "nlcd_class": 42}])
        insert(con, "raw_point_summer", summer_rows(point_id, summers, changes=stored_changes))
        insert(con, "raw_point_summer_corrected", [{"point_id": point_id, "summer_year": y, "nbr_bandmap": corrected[0],
                                                    "ndvi_bandmap": (corrected_ndvi_by_year or {}).get(y, corrected[1]),
                                                    "clear_scenes_corrected": 5, "candidate": "test"} for y in summers])
    run_staging(con, "stg_points", "stg_point_summer")
    if with_screen:
        con.execute(run_sql.staging_sql("stg_point_screen.sql", screen_scale=screen_scale, calibration=LINE))
    return con


def values(con):
    rows = con.execute("SELECT point_id, summer_year, nbr, ndvi, nbr_raw, nbr_indexmap, nbr_bandmap, ndvi_stored, "
                       "ndvi_bandmap FROM stg_point_summer ORDER BY 1, 2").fetchall()
    return {(r[0], r[1]): r[2:] for r in rows}


def test_indexmap_on_forest_fires_only_maps_forest_nbr_and_keeps_stored_ndvi():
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


PRE = range(2009, 2015)          # ignition 2015: baseline 2012 to 2014, six pre-fire summers 2009 to 2014


def screen_rows(con):
    rows = con.execute("SELECT point_id, keep, drop_reason, baseline_ndvi, baseline_nbr, mean6_ndvi, mean6_nbr "
                       "FROM stg_point_screen ORDER BY 1").fetchall()
    return {r[0]: r[1:] for r in rows}


def test_ndvi_screens_read_corrected_ndvi():
    low = screen_rows(build("indexmap", "corrected", None, summers=PRE, corrected=(0.37, 0.15), with_screen=True))
    for keep, reason, baseline_ndvi, baseline_nbr, mean6_ndvi, mean6_nbr in low.values():
        assert (keep, reason) == (False, "low_ndvi")
        assert mean6_ndvi == pytest.approx(0.15) and baseline_ndvi == pytest.approx(0.15)
    stored_low = {y: {"ndvi": 0.15} for y in PRE}
    high = screen_rows(build("indexmap", "corrected", None, summers=PRE, with_screen=True, stored_changes=stored_low))
    for keep, reason, baseline_ndvi, baseline_nbr, mean6_ndvi, mean6_nbr in high.values():
        assert keep is True and reason is None
        assert mean6_ndvi == pytest.approx(0.45) and baseline_ndvi == pytest.approx(0.45)


def test_nonpositive_baseline_screen_reads_corrected_ndvi():
    out = screen_rows(build("indexmap", "corrected", None, summers=PRE, with_screen=True,
                            corrected_ndvi_by_year={2013: -0.05}))
    assert all(r[:2] == (False, "baseline_nonpositive_ndvi") and r[2] is None for r in out.values())
    kept = screen_rows(build("indexmap", "corrected", None, summers=PRE, with_screen=True,
                             stored_changes={2013: {"ndvi": -0.05}}))
    assert all(r[0] is True and r[1] is None for r in kept.values())


def test_nbr_screens_still_read_original_nbr():
    out = screen_rows(build("bandmap", "corrected", None, summers=PRE, corrected=(0.05, 0.45), with_screen=True))
    for keep, reason, baseline_ndvi, baseline_nbr, mean6_ndvi, mean6_nbr in out.values():
        assert keep is True and reason is None
        assert mean6_nbr == pytest.approx(0.4) and baseline_nbr == pytest.approx(0.05)
    out = screen_rows(build("bandmap", "corrected", None, summers=PRE, corrected=(0.05, 0.45), with_screen=True,
                            screen_scale="corrected-registered"))
    assert all(r[:2] == (False, "low_nbr") for r in out.values())


def test_stored_ndvi_build_and_forest_only_build_read_their_own_ndvi():
    stored = screen_rows(build("indexmap", "stored", None, summers=PRE, corrected=(0.37, 0.15), with_screen=True))
    assert all(r[0] is True and r[4] == pytest.approx(0.5) for r in stored.values())
    forest = screen_rows(build("indexmap", "corrected", ("forest",), summers=PRE, corrected=(0.37, 0.15),
                               with_screen=True))
    assert forest["PF"][:2] == (False, "low_ndvi") and forest["PF"][4] == pytest.approx(0.15)
    assert forest["PS"][0] is True and forest["PS"][4] == pytest.approx(0.5)


def test_the_screen_file_has_no_read_of_stored_ndvi():
    sql = run_sql.staging_sql("stg_point_screen.sql")
    code = "\n".join(line.split("--")[0] for line in sql.splitlines())
    assert "ndvi_stored" not in code and "min(nbr_raw)" in code and "avg(nbr_raw)" in code
    assert "min(ndvi)" in code and "avg(ndvi)" in code
    assert run_sql.INCLUSION_READS == ("min(nbr_raw)", "avg(nbr_raw)")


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
