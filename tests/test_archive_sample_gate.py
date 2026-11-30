"""The main build's kept sample must equal the archived warehouse's, point
for point (the written plan for the second round of analysis, kept outside
the repository, section 5.4). run_sql.kept_sample_mismatches compares a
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


# ---- The kept-sample check (the build stops if it fails) after the change of
# rule (the decision on entry B1; docs/deviations.md). The NDVI inclusion
# screens read the corrected NDVI, so the main build's kept sample no longer
# equals the archive's. New expectation, committed before any rebuild: it
# equals the archive's except for exactly the 21 points of the read-only count,
# calibration/ndvi_screen_changes.csv (15 enter, 6 leave), each in the listed
# direction. Written before the code.
# Hand-worked: the archive keeps p1, p3 and p4 and drops p2; the build keeps
# p1, p2 and p4 and drops p3. So p2 enters and p3 leaves.
#   Listed {p2: enters, p3: leaves}: no problem.
#   Listed {p2: enters}: p3 changed but is not listed.
#   Listed {p2: enters, p3: leaves, p4: leaves}: p4 is listed but did not change.
#   Listed {p2: leaves, p3: leaves}: p2 moved the other way.

def _build_and_archive(tmp_path):
    archive = tmp_path / "archive_kept_points.csv"
    archive.write_text("point_id,keep\np1,true\np2,false\np3,true\np4,true\n")
    con = duckdb.connect()
    con.execute("CREATE TABLE stg_point_screen (point_id VARCHAR, keep BOOLEAN)")
    con.execute("INSERT INTO stg_point_screen VALUES ('p1', true), ('p2', true), ('p3', false), ('p4', true)")
    return run_sql.kept_sample_mismatches(con, archive)


def test_gate_passes_on_exactly_the_listed_changes(tmp_path):
    bad = _build_and_archive(tmp_path)
    assert bad["point_id"].tolist() == ["p2", "p3"]
    assert run_sql.sample_gate_problems(bad, {"p2": "enters", "p3": "leaves"}).empty


def test_gate_names_every_departure_from_the_list(tmp_path):
    bad = _build_and_archive(tmp_path)
    p = run_sql.sample_gate_problems(bad, {"p2": "enters"})
    assert p[["point_id", "problem"]].values.tolist() == [["p3", "leaves but is not listed"]]
    p = run_sql.sample_gate_problems(bad, {"p2": "enters", "p3": "leaves", "p4": "leaves"})
    assert p[["point_id", "problem"]].values.tolist() == [["p4", "listed as leaves but did not change"]]
    p = run_sql.sample_gate_problems(bad, {"p2": "leaves", "p3": "leaves"})
    assert p[["point_id", "problem"]].values.tolist() == [["p2", "listed as leaves but enters"]]
    p = run_sql.sample_gate_problems(bad, {})
    assert p["point_id"].tolist() == ["p2", "p3"]


def test_the_list_is_the_21_points_of_the_count():
    import pandas as pd
    listed = pd.read_csv(run_sql.NDVI_SCREEN_CHANGES_CSV)
    assert len(listed) == 21 and listed["point_id"].is_unique
    counts = listed.groupby(["change", "kind"]).size().to_dict()
    assert counts == {("enters", "burned"): 3, ("enters", "control"): 12, ("leaves", "burned"): 2, ("leaves", "control"): 4}
    assert listed["fire_name"].nunique() == 4 and listed["cluster_id"].nunique() == 4
    assert set(listed["drop_reason_stored"].dropna()) == {"low_ndvi"} and set(listed["drop_reason_corrected"].dropna()) == {"low_ndvi"}
    expected = run_sql.expected_sample_changes()
    assert expected == dict(zip(listed["point_id"], listed["change"]))
    # The frozen list is the count script's own output (analysis/ndvi_screen_count.py).
    counted = pd.read_csv(ROOT / "calibration" / "ndvi_screen_count" / "points_changed.csv")
    assert counted.equals(listed)
