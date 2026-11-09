"""Rebuild data/warehouse.duckdb from the raw tables and test it.

The build goes into data/warehouse.tmp.duckdb, and Part B's report files
(day3b_*.csv) into data/interim/day3b.tmp/. Only after every step and every
SQL test has passed are data/warehouse.duckdb and data/interim/day3b_*.csv
replaced (Day 3 review). On any failure the old warehouse and report files
stay as they were, the run exits non-zero, and the failed build is left in
the temporary file and folder for inspection (the next run starts them
afresh).

Steps, in order:
  0. Raw: a fresh build file gets copies of the Day 2 raw_ tables from the
     current warehouse (extract/load_raw.py loaded them; nothing here changes
     them), plus raw_point_ownership loaded from data/raw/point_ownership.csv
     (extract/point_ownership.py; Day 3 review).
  1. Staging: each SQL file in sql/staging/, in the order listed below. Every
     file is a single CREATE OR REPLACE TABLE statement that reads raw_ tables
     (or staging tables built earlier in the list). All files run inside one
     transaction: if any file fails, nothing is changed.
  2. sql/intermediate_models.py (Part B): weights, control trends, RI,
     one threshold per fire.
  3. sql/recovery_models.py (Part C): thresholds by years-since-fire bin, the
     recovery rule, disturbance flags.
  4. Marts: each SQL file in sql/marts/, in the order listed below, in one
     transaction.
  5. Tests: every sql/tests/*.sql is a query that returns rows only when
     something is wrong. All of them run; each failing test prints its name
     and first rows, and then the run exits non-zero.
  6. The build replaces data/warehouse.duckdb, and its report files replace
     data/interim/day3b_*.csv.
  7. sql/build_data_quality.py writes docs/data_quality.md from the new
     warehouse.

Usage: .venv/bin/python run_sql.py
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
BUILD = ROOT / "data" / "warehouse.tmp.duckdb"
INTERIM = ROOT / "data" / "interim"
INTERIM_BUILD = INTERIM / "day3b.tmp"   # intermediate_models.py's report files
STAGING_DIR = ROOT / "sql" / "staging"
MARTS_DIR = ROOT / "sql" / "marts"
TESTS_DIR = ROOT / "sql" / "tests"
PART_B_SCRIPT = ROOT / "sql" / "intermediate_models.py"
PART_C_SCRIPT = ROOT / "sql" / "recovery_models.py"   # reads Part B
DATA_QUALITY_SCRIPT = ROOT / "sql" / "build_data_quality.py"
OWNERSHIP_CSV = ROOT / "data" / "raw" / "point_ownership.csv"   # extract/point_ownership.py
FAILED_ROWS_SHOWN = 10

# The raw tables extract/load_raw.py loaded on Day 2, copied unchanged.
DAY2_RAW_TABLES = [
    "raw_class_areas", "raw_facts_codes", "raw_fires_list", "raw_fires_table",
    "raw_point_summer", "raw_points", "raw_sampling_area_summary", "raw_weather",
]
# Order matters: each file may read tables built by the files above it.
STAGING_FILES = [
    "stg_fires.sql",
    "stg_points.sql",             # reads raw_point_ownership
    "stg_point_summer.sql",       # reads stg_points
    "stg_point_screen.sql",       # reads stg_points, stg_point_summer
    "stg_weather_daily.sql",
    "stg_weather_water_year.sql", # reads stg_weather_daily
]
MART_FILES = [
    "mart_point_year.sql",
    "mart_point_recovery.sql",
    "mart_fire_summary.sql",      # reads mart_point_recovery
]


def wal(path):
    """DuckDB's write-ahead log next to a database file."""
    return path.with_name(path.name + ".wal")


def check_file_list(folder, listed):
    """Fail if a .sql file in folder is missing from the list, or the reverse."""
    on_disk = {p.name for p in folder.glob("*.sql")}
    if on_disk != set(listed):
        raise SystemExit(f"{folder.relative_to(ROOT)}/ and its file list differ. "
                         f"Not listed: {sorted(on_disk - set(listed))}; "
                         f"missing: {sorted(set(listed) - on_disk)}")


def start_build():
    """A fresh build file holding the raw tables; returns a connection to it."""
    if not WAREHOUSE.exists():
        raise SystemExit(f"{WAREHOUSE.relative_to(ROOT)} not found: run extract/load_raw.py "
                         "first, which loads the Day 2 raw tables")
    for path in (BUILD, wal(BUILD)):
        path.unlink(missing_ok=True)
    shutil.rmtree(INTERIM_BUILD, ignore_errors=True)
    INTERIM_BUILD.mkdir()
    con = duckdb.connect(str(BUILD))
    con.execute(f"ATTACH '{WAREHOUSE}' AS current (READ_ONLY)")
    for table in DAY2_RAW_TABLES:
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM current.{table}")
    con.execute("DETACH current")
    load_raw_ownership(con)
    for table in DAY2_RAW_TABLES + ["raw_point_ownership"]:
        rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"{table:<24} {rows:>10,} rows")
    return con


def load_raw_ownership(con):
    """Load data/raw/point_ownership.csv as raw_point_ownership, unchanged."""
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_point_ownership AS
        SELECT * FROM read_csv('{OWNERSHIP_CSV}', header = true, columns = {{
            'point_id': 'VARCHAR', 'owner_agency': 'VARCHAR', 'owner_level': 'VARCHAR',
            'owner_group_raw': 'VARCHAR', 'owner_group': 'VARCHAR'}})
    """)


def run_sql_files(con, folder, names):
    """Run each file in one transaction, then print each table's row count."""
    try:
        con.begin()
        for name in names:
            con.execute((folder / name).read_text())
        con.commit()
    except Exception:
        con.rollback()
        raise
    for name in names:
        table = name.removesuffix(".sql")
        rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"{table:<24} {rows:>10,} rows")


def run_script(script, *args):
    result = subprocess.run([sys.executable, str(script), *map(str, args)])
    if result.returncode != 0:
        raise SystemExit(f"{script.name} failed (exit {result.returncode}); see above.")


def run_tests(con):
    """Run every SQL test; return the names of those that returned rows."""
    failed = []
    for path in sorted(TESTS_DIR.glob("*.sql")):
        result = con.execute(path.read_text())
        bad = result.df()
        if len(bad):
            failed.append(path.stem)
            print(f"FAIL {path.stem}: {len(bad):,} rows, first {min(len(bad), FAILED_ROWS_SHOWN)}:")
            print(bad.head(FAILED_ROWS_SHOWN).to_string(index=False))
        else:
            print(f"pass {path.stem}")
    return failed


def build():
    """Steps 0 to 5, all in BUILD; raises SystemExit on any failure."""
    con = start_build()
    run_sql_files(con, STAGING_DIR, STAGING_FILES)
    con.close()

    # Intermediate models are Python (weights, regressions, bootstrap), so they
    # run as their own scripts once the staging tables are committed.
    run_script(PART_B_SCRIPT, BUILD, INTERIM_BUILD)
    run_script(PART_C_SCRIPT, BUILD)

    con = duckdb.connect(str(BUILD))
    run_sql_files(con, MARTS_DIR, MART_FILES)
    failed = run_tests(con)
    con.close()
    if failed:
        raise SystemExit(f"{len(failed)} SQL test(s) failed: {', '.join(failed)}")


def main():
    start = time.perf_counter()
    # Print each line as it comes, so this script's output stays in order with
    # the scripts it runs.
    sys.stdout.reconfigure(line_buffering=True)
    # The spatial test reads data/interim/ by a path relative to the project root.
    os.chdir(ROOT)
    check_file_list(STAGING_DIR, STAGING_FILES)
    check_file_list(MARTS_DIR, MART_FILES)

    try:
        build()
    except BaseException:
        print(f"Build failed: {WAREHOUSE.relative_to(ROOT)} and "
              f"{INTERIM.relative_to(ROOT)}/day3b_*.csv were not changed; the failed build is "
              f"in {BUILD.relative_to(ROOT)} and {INTERIM_BUILD.relative_to(ROOT)}/.")
        raise

    # Closing the build checkpointed it, so it has no write-ahead log. A log
    # left by the old warehouse would be replayed onto the new file: remove it.
    assert not wal(BUILD).exists(), f"{wal(BUILD)} should not exist after closing the build"
    wal(WAREHOUSE).unlink(missing_ok=True)
    os.replace(BUILD, WAREHOUSE)
    print(f"replaced {WAREHOUSE.relative_to(ROOT)}")
    reports = sorted(INTERIM_BUILD.glob("day3b_*.csv"))
    for path in reports:
        os.replace(path, INTERIM / path.name)
    INTERIM_BUILD.rmdir()
    print(f"replaced {len(reports)} report files {INTERIM.relative_to(ROOT)}/day3b_*.csv")

    run_script(DATA_QUALITY_SCRIPT)
    print(f"warehouse rebuilt and tested in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
