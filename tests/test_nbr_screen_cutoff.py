"""The optional NBR screen cutoff in run_sql.py (robustness check h).

1. The default (0.10) runs sql/staging/stg_point_screen.sql unchanged, and
   every other staging file is unchanged at any cutoff.
2. Another cutoff changes only the low_nbr comparison.
3. On toy points whose six pre-fire summers all have NBR 0.07, 0.12 or 0.4
   (NDVI 0.5): at 0.10 the 0.07 point is dropped as low_nbr; at 0.05 it is
   kept; at 0.15 the 0.12 point is dropped too.
4. Output paths: the default build replaces data/warehouse.duckdb; another
   cutoff goes to data/warehouse_nbr005.duckdb (or the --out path), never
   to the main warehouse.
"""
import sys
from datetime import date
from pathlib import Path

import pytest

from helpers import insert, new_db, run_staging, summer_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_sql  # noqa: E402

WINDOW = range(2004, 2010)


def test_default_cutoff_runs_the_file_unchanged():
    for name in run_sql.STAGING_FILES:
        text = (run_sql.STAGING_DIR / name).read_text()
        assert run_sql.staging_sql(name) == text
        if name != "stg_point_screen.sql":
            assert run_sql.staging_sql(name, 0.05) == text


def test_other_cutoff_changes_only_the_low_nbr_line():
    old = (run_sql.STAGING_DIR / "stg_point_screen.sql").read_text().splitlines()
    new = run_sql.staging_sql("stg_point_screen.sql", 0.05).splitlines()
    changed = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(old) == len(new) and len(changed) == 1
    assert "< 0.10" in changed[0][0] and "< 0.05" in changed[0][1]
    assert "low_nbr" in changed[0][1]


@pytest.mark.parametrize("cutoff, kept", [(0.10, {"N12", "N40"}), (0.05, {"N07", "N12", "N40"}),
                                          (0.15, {"N40"})])
def test_cutoff_on_toy_points(cutoff, kept):
    con = new_db()
    for pid, nbr in (("N07", 0.07), ("N12", 0.12), ("N40", 0.4)):
        insert(con, "raw_points", [{"point_id": pid, "event_id": "F1",
                                    "ignition_date": date(2010, 7, 15), "is_control": False,
                                    "severity_class": 3}])
        insert(con, "raw_point_summer",
               summer_rows(pid, WINDOW, changes={y: {"nbr": nbr} for y in WINDOW}))
    run_staging(con, "stg_points", "stg_point_summer")
    con.execute(run_sql.staging_sql("stg_point_screen.sql", cutoff))
    rows = con.execute("SELECT point_id, keep, drop_reason FROM stg_point_screen").fetchall()
    assert {p for p, keep, _ in rows if keep} == kept
    assert all(reason == "low_nbr" for _, keep, reason in rows if not keep)


def test_output_paths():
    assert run_sql.output_path(0.10, None) == run_sql.WAREHOUSE
    assert run_sql.output_path(0.05, None) == ROOT / "data" / "warehouse_nbr005.duckdb"
    assert run_sql.output_path(0.15, None) == ROOT / "data" / "warehouse_nbr015.duckdb"
    with pytest.raises(SystemExit):
        run_sql.output_path(0.05, run_sql.WAREHOUSE)
