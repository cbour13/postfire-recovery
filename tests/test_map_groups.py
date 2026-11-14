"""run_sql.py --nbr-map-groups (robustness build 7, added by Christian on Nov
12 after the Phase 2 results): the NBR map applied only to fires whose
vegetation group is listed, the other fires staying on raw NBR, everything
else as the main build. Written before the code.

Hand-worked: two burned points with raw NBR 0.4 in every summer 2010 to 2013,
one in a forest fire (F) and one in a shrubland fire (S); the fixture map is
Landsat 8 = 0.02 + 0.9 x stored through 2012, so a mapped 0.4 is 0.38.
  map_groups NULL (every group, the main build): both points 0.38 in 2012, 0.4
    in 2013.
  map_groups ['forest']: the forest point 0.38 in 2012 and 0.4 in 2013; the
    shrubland point 0.4 in both, equal to nbr_raw.
The calibration SQL test (sql/tests/nbr_calibration_applied.sql) returns no
row in either case. Such a build goes to data/warehouse_mapforest.duckdb and
never replaces the main warehouse.
"""
import sys
from datetime import date
from pathlib import Path

import pytest

from helpers import insert, new_db, run_staging, summer_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_sql  # noqa: E402

MAP = (0.02, 0.9)


def build(map_groups):
    con = new_db()
    con.execute(f"INSERT INTO raw_nbr_calibration VALUES ({MAP[0]}, {MAP[1]}, 2012, TRUE, "
                f"{run_sql.map_groups_sql(map_groups)})")
    for point_id, event_id, group in (("PF", "F", "forest"), ("PS", "S", "shrubland")):
        insert(con, "raw_points", [{"point_id": point_id, "event_id": event_id, "veg_group": group,
                                    "ignition_date": date(2015, 7, 1), "is_control": False, "severity_class": 3}])
        insert(con, "raw_point_summer", summer_rows(point_id, range(2010, 2014)))
    run_staging(con, "stg_points", "stg_point_summer")
    rows = con.execute("SELECT point_id, summer_year, nbr, nbr_raw FROM stg_point_summer "
                       "WHERE summer_year IN (2012, 2013) ORDER BY 1, 2").fetchall()
    problems = con.execute((ROOT / "sql" / "tests" / "nbr_calibration_applied.sql").read_text()).fetchall()
    con.close()
    return {(r[0], r[1]): (r[2], r[3]) for r in rows}, problems


def test_map_applies_to_every_group_by_default():
    values, problems = build(None)
    assert values[("PF", 2012)][0] == pytest.approx(0.38) and values[("PS", 2012)][0] == pytest.approx(0.38)
    assert values[("PF", 2013)][0] == 0.4 and values[("PS", 2013)][0] == 0.4
    assert problems == []


def test_map_applies_to_forest_fires_only_when_asked():
    values, problems = build(("forest",))
    assert values[("PF", 2012)][0] == pytest.approx(0.38)
    assert values[("PS", 2012)] == (0.4, 0.4)
    assert values[("PF", 2013)][0] == 0.4 and values[("PS", 2013)][0] == 0.4
    assert problems == []


def test_map_groups_sql_literals():
    assert run_sql.map_groups_sql(None) == "NULL::VARCHAR[]"
    assert run_sql.map_groups_sql(("forest",)) == "['forest']::VARCHAR[]"
    assert run_sql.map_groups_sql(("forest", "shrubland")) == "['forest', 'shrubland']::VARCHAR[]"
    with pytest.raises(SystemExit):
        run_sql.map_groups_sql(("grass",))


def test_output_paths_for_a_group_restricted_map():
    assert run_sql.output_path(0.10, None, map_groups=("forest",)) == ROOT / "data" / "warehouse_mapforest.duckdb"
    assert not run_sql.main_specification(0.10, True, None, "original", map_groups=("forest",))
    assert run_sql.main_specification(0.10, True, None, "original", map_groups=None)
    with pytest.raises(SystemExit):
        run_sql.output_path(0.10, run_sql.WAREHOUSE, map_groups=("forest",))
