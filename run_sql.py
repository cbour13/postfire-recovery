"""Rebuild the staging and intermediate tables in data/warehouse.duckdb.

Runs each SQL file in sql/staging/ in the order listed below. Every file is a
single CREATE OR REPLACE TABLE statement that reads raw_ tables (or staging
tables built earlier in the list), so rerunning replaces the tables rather
than adding to them. All files run inside one transaction: if any file fails,
nothing is changed.

Then runs sql/intermediate_models.py, which reads the staging tables and
builds the int_ tables. If it fails, this script fails too.

Usage: .venv/bin/python run_sql.py
"""
import subprocess
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
STAGING_DIR = ROOT / "sql" / "staging"
INTERMEDIATE_SCRIPT = ROOT / "sql" / "intermediate_models.py"

# Order matters: each file may read tables built by the files above it.
STAGING_FILES = [
    "stg_fires.sql",
    "stg_points.sql",
    "stg_point_summer.sql",       # reads stg_points
    "stg_point_screen.sql",       # reads stg_points, stg_point_summer
    "stg_weather_daily.sql",
    "stg_weather_water_year.sql", # reads stg_weather_daily
]


def check_file_list():
    """Fail if a .sql file in sql/staging/ is missing from STAGING_FILES, or the reverse."""
    on_disk = {p.name for p in STAGING_DIR.glob("*.sql")}
    listed = set(STAGING_FILES)
    if on_disk != listed:
        raise SystemExit(f"sql/staging/ and STAGING_FILES differ. "
                         f"Not listed: {sorted(on_disk - listed)}; missing: {sorted(listed - on_disk)}")


def main():
    check_file_list()
    con = duckdb.connect(str(WAREHOUSE))
    try:
        con.begin()
        for name in STAGING_FILES:
            con.execute((STAGING_DIR / name).read_text())
        con.commit()
    except Exception:
        con.rollback()
        raise
    for name in STAGING_FILES:
        table = name.removesuffix(".sql")
        rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"{table:<24} {rows:>10,} rows")
    con.close()

    # Intermediate models are Python (weights, regressions, bootstrap), so they
    # run as their own script once the staging tables are committed.
    result = subprocess.run([sys.executable, str(INTERMEDIATE_SCRIPT)])
    if result.returncode != 0:
        raise SystemExit(f"{INTERMEDIATE_SCRIPT.name} failed (exit {result.returncode}); see above.")


if __name__ == "__main__":
    main()
