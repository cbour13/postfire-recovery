"""The main build's kept sample must equal the archived warehouse's, point
for point (plan brief v13, 5.4). run_sql.kept_sample_mismatches compares a
build's stg_point_screen with data/interim/archive_kept_points.csv (point_id,
keep, exported from data/archive_v1/warehouse.duckdb) and returns the points
that differ. Hand-worked: three points, one kept here but not in the archive.
"""
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_sql  # noqa: E402


def test_mismatches_by_hand(tmp_path):
    archive = tmp_path / "archive_kept_points.csv"
    archive.write_text("point_id,keep\np1,true\np2,false\np3,true\n")
    con = duckdb.connect()
    con.execute("CREATE TABLE stg_point_screen (point_id VARCHAR, keep BOOLEAN)")
    con.execute("INSERT INTO stg_point_screen VALUES ('p1', true), ('p2', true), ('p3', true)")
    bad = run_sql.kept_sample_mismatches(con, archive)
    assert bad["point_id"].tolist() == ["p2"]
    assert bad["keep"].tolist() == [True] and bad["keep_archive"].tolist() == [False]
    con.execute("UPDATE stg_point_screen SET keep = false WHERE point_id = 'p2'")
    assert run_sql.kept_sample_mismatches(con, archive).empty
