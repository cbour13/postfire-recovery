"""Rebuild data/warehouse.duckdb from the raw tables and test it.

Steps, in order; any failure stops the run with a non-zero exit:
  1. Staging: each SQL file in sql/staging/, in the order listed below. Every
     file is a single CREATE OR REPLACE TABLE statement that reads raw_ tables
     (or staging tables built earlier in the list), so rerunning replaces the
     tables rather than adding to them. All files run inside one transaction:
     if any file fails, nothing is changed.
  2. sql/intermediate_models.py (Part B): weights, control trends, RI,
     one threshold per fire.
  3. sql/recovery_models.py (Part C): thresholds by years-since-fire bin, the
     recovery rule, disturbance flags.
  4. Marts: each SQL file in sql/marts/, in the order listed below, in one
     transaction.
  5. Tests: every sql/tests/*.sql is a query that returns rows only when
     something is wrong. All of them run; each failing test prints its name
     and first rows, and then the run exits non-zero.
  6. sql/build_data_quality.py writes docs/data_quality.md from the
     warehouse (only when every test passes).

Usage: .venv/bin/python run_sql.py
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
STAGING_DIR = ROOT / "sql" / "staging"
MARTS_DIR = ROOT / "sql" / "marts"
TESTS_DIR = ROOT / "sql" / "tests"
INTERMEDIATE_SCRIPTS = [ROOT / "sql" / "intermediate_models.py",   # Part B
                        ROOT / "sql" / "recovery_models.py"]       # Part C, reads Part B
DATA_QUALITY_SCRIPT = ROOT / "sql" / "build_data_quality.py"
FAILED_ROWS_SHOWN = 10

# Order matters: each file may read tables built by the files above it.
STAGING_FILES = [
    "stg_fires.sql",
    "stg_points.sql",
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


def check_file_list(folder, listed):
    """Fail if a .sql file in folder is missing from the list, or the reverse."""
    on_disk = {p.name for p in folder.glob("*.sql")}
    if on_disk != set(listed):
        raise SystemExit(f"{folder.relative_to(ROOT)}/ and its file list differ. "
                         f"Not listed: {sorted(on_disk - set(listed))}; "
                         f"missing: {sorted(set(listed) - on_disk)}")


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


def run_script(script):
    result = subprocess.run([sys.executable, str(script)])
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


def main():
    start = time.perf_counter()
    # Print each line as it comes, so this script's output stays in order with
    # the scripts it runs.
    sys.stdout.reconfigure(line_buffering=True)
    # The spatial test reads data/interim/ by a path relative to the project root.
    os.chdir(ROOT)
    check_file_list(STAGING_DIR, STAGING_FILES)
    check_file_list(MARTS_DIR, MART_FILES)

    con = duckdb.connect(str(WAREHOUSE))
    run_sql_files(con, STAGING_DIR, STAGING_FILES)
    con.close()

    # Intermediate models are Python (weights, regressions, bootstrap), so they
    # run as their own scripts once the staging tables are committed.
    for script in INTERMEDIATE_SCRIPTS:
        run_script(script)

    con = duckdb.connect(str(WAREHOUSE))
    run_sql_files(con, MARTS_DIR, MART_FILES)
    failed = run_tests(con)
    con.close()
    if failed:
        raise SystemExit(f"{len(failed)} SQL test(s) failed: {', '.join(failed)}")

    run_script(DATA_QUALITY_SCRIPT)
    print(f"warehouse rebuilt and tested in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
