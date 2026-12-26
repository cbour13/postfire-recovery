"""Write the files the Databricks notebook reads, for one or more fires.

For each fire:
  scenes_<event_id>.parquet     its raw scene files merged into one, seven columns
  reference_<event_id>.parquet  the answer to match: the project's own
                                index_medians_sql(), run in DuckDB
For all fires:
  stg_points.parquet, stg_fires.parquet  copied from the warehouse (read-only)
  expected_rows.csv                      row counts of the local files

The reference is computed from the original raw files, not from the merged
file, so a mistake in the merge would show up as a difference in the notebook.
index_medians_sql() is imported, not copied, so the reference is always the
pipeline's own calculation.

Run from the project folder:
    .venv/bin/python -I databricks_port/prepare_fires.py CA4016112413420030904
Writes databricks_port/data/, which .gitignore keeps out of the repository.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import band_calibration as bc  # noqa: E402

OUT = ROOT / "databricks_port" / "data"
SATELLITES = ("L5", "L7", "L8", "L9")
FIRST_SUMMER, LAST_SUMMER = 1995, 2026
COLUMNS = "point_id, event_id, satellite, summer, red, nir, swir2"


def raw_source(event_id):
    return f"read_parquet('{bc.SCENES_DIR / event_id / '*.parquet'}')"


def count(con, source):
    return con.execute(f"SELECT count(*) FROM {source}").fetchone()[0]


def raw_rows(con, event_id):
    """Rows in a fire's raw files, which must agree with its manifest."""
    rows = count(con, raw_source(event_id))
    manifest = json.loads((bc.SCENES_DIR / event_id / "manifest.json").read_text())
    if rows != manifest["rows"]:
        raise SystemExit(f"{event_id}: {rows} raw rows, but the manifest says {manifest['rows']}")
    return rows


def prepare_fire(con, event_id):
    """Write one fire's merged scenes and its DuckDB reference."""
    raw = raw_source(event_id)
    merged_path = OUT / f"scenes_{event_id}.parquet"
    reference_path = OUT / f"reference_{event_id}.parquet"

    con.execute(f"COPY (SELECT {COLUMNS} FROM {raw}) TO '{merged_path}' (FORMAT parquet)")
    # EXCEPT ALL compares full rows and counts repeats, in both directions.
    merged = f"read_parquet('{merged_path}')"
    for a, b in ((raw, merged), (merged, raw)):
        left_over = count(con, f"(SELECT {COLUMNS} FROM {a} EXCEPT ALL SELECT {COLUMNS} FROM {b})")
        if left_over:
            raise SystemExit(f"{event_id}: the merged file differs from the raw files in {left_over} rows")

    query = bc.index_medians_sql(raw, SATELLITES, FIRST_SUMMER, LAST_SUMMER)
    con.execute(f"COPY ({query}) TO '{reference_path}' (FORMAT parquet)")
    reference = count(con, f"read_parquet('{reference_path}')")

    print(f"{event_id}: {count(con, merged):,} scene rows ({merged_path.stat().st_size / 1e6:.1f} MB), "
          f"{reference:,} reference rows ({reference_path.stat().st_size / 1e6:.1f} MB)")


def export_tables(con):
    """Copy stg_points and stg_fires out of the warehouse; return their row counts."""
    warehouse = duckdb.connect(str(bc.WAREHOUSE), read_only=True)
    rows = {}
    for table in ("stg_points", "stg_fires"):
        path = OUT / f"{table}.parquet"
        warehouse.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (FORMAT parquet)")
        rows[table] = count(warehouse, table)
        if count(con, f"read_parquet('{path}')") != rows[table]:
            raise SystemExit(f"{table}: the exported file has a different row count")
        print(f"{table}: {rows[table]:,} rows")
    warehouse.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description="Prepare fires for the Databricks notebook.")
    parser.add_argument("event_ids", nargs="+", help="event ids, or the word all")
    args = parser.parse_args()

    every_fire = sorted(p.parent.name for p in bc.SCENES_DIR.glob("*/manifest.json"))
    event_ids = every_fire if args.event_ids == ["all"] else args.event_ids
    unknown = sorted(set(event_ids) - set(every_fire))
    if unknown:
        raise SystemExit(f"no manifest.json for {unknown}")

    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for event_id in event_ids:
        prepare_fire(con, event_id)

    # Counts for every fire, so this file is uploaded once and covers all batches.
    expected = {f"scenes_{e}": raw_rows(con, e) for e in every_fire}
    expected.update(export_tables(con))
    with open(OUT / "expected_rows.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "rows"])
        writer.writerows(expected.items())
    print(f"expected_rows.csv: {len(expected)} files listed")


if __name__ == "__main__":
    main()
