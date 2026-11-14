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
     (extract/point_ownership.py; Day 3 review), and raw_nbr_calibration, the
     Landsat 7 to 8 NBR map from the tracked file calibration/nbr_l7_to_l8.csv
     (written by extract/nbr_calibration.py) with the harmonization switch.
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

Optional NBR screen cutoff (Part 4D, check h): --nbr-screen X replaces the
0.10 in stg_point_screen.sql's low_nbr screen with X for this build only. A
build at any cutoff other than 0.10 never replaces data/warehouse.duckdb:
it is written to data/warehouse_nbrXXX.duckdb (or --out PATH), its Part B
report files go to data/interim/<that file's name>_reports/, and
docs/data_quality.md is not rewritten. --out with the default cutoff builds
the main specification into that file the same way (used to check that the
default build is unchanged).

NBR harmonization switch (decided Nov 10): on by default, stg_point_summer maps
Landsat 5 and 7 summer NBR to Landsat 8 equivalents. --raw-nbr turns it off;
like another screen cutoff, such a build never replaces data/warehouse.duckdb
and goes to data/warehouse[_nbrXXX]_rawnbr.duckdb (or --out PATH).

Fixed block size (plan brief v13, robustness build 5): --block-size M skips
the correlogram rule's answer for the bootstrap block size and uses M metres;
int_block_size keeps the rule's answer as block_size_rule_m. Such a build
goes to data/warehouse[...]_blockM.duckdb and never replaces the main one.

Screen scale (plan brief v13, D8 and 5.4): the NBR inclusion screens read the
original value (nbr_raw) and the main build's kept sample must equal the
archived warehouse's point for point (data/interim/archive_kept_points.csv;
the build stops otherwise). --screen-scale corrected-registered evaluates the
registered cutoffs on the corrected nbr (robustness build 2) and
corrected-translated moves the cutoffs to the corrected scale, c becomes
intercept + slope x c (build 1); both go to data/warehouse[...]_screens-*.duckdb.

Map by vegetation group (robustness build 7, Christian, Nov 12): --nbr-map-groups
forest applies the NBR map only to fires whose veg_group is listed (the fire's
label in stg_fires; APPLE is shrubland) and leaves the others on raw NBR, with
the main build's sample rules. raw_nbr_calibration.map_groups carries the list
(NULL: every group). Such a build goes to data/warehouse[...]_mapforest.duckdb.

Trend-fit cutoff (Christian's Q1 answer, Nov 12): --trend-cutoff X leaves
control summers with raw NBR at or below X out of the log trend fit instead of
at or below 0 (NBR only; the screens and NDVI are unchanged). Builds at 0.03
and 0.05 go to data/warehouse[...]_trend003.duckdb and _trend005.duckdb; only
defined with the screens on the original scale.

Usage: .venv/bin/python run_sql.py [--nbr-screen X] [--raw-nbr] [--block-size M]
                                   [--screen-scale S] [--nbr-map-groups G ...]
                                   [--trend-cutoff X] [--out PATH]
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
NBR_CALIBRATION_CSV = ROOT / "calibration" / "nbr_l7_to_l8.csv"   # tracked; extract/nbr_calibration.py
FAILED_ROWS_SHOWN = 10
DEFAULT_NBR_SCREEN = 0.10
SCREEN_FILE = "stg_point_screen.sql"
SCREEN_RULE = "pre.mean6_nbr  < 0.10"             # the one place the low_nbr cutoff appears
NONPOSITIVE_RULE = "pre.min_baseline_nbr  <= 0"   # the one place the nonpositive cutoff appears
INCLUSION_READS = ("min(nbr_raw)", "avg(nbr_raw)")   # the screens' two reads of the original value
SCREEN_SCALES = ("original", "corrected-registered", "corrected-translated")
VEG_GROUPS = ("forest", "shrubland")   # stg_fires.veg_group values; the --nbr-map-groups choices
ARCHIVE_KEPT_CSV = ROOT / "data" / "interim" / "archive_kept_points.csv"   # point_id, keep (Nov 8 build)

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


def read_calibration(path=NBR_CALIBRATION_CSV):
    """(intercept, slope) of the NBR map from the tracked file."""
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise SystemExit(f"{path} should hold exactly one row, not {len(rows)}")
    return float(rows[0]["intercept"]), float(rows[0]["slope"])


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"{SCREEN_FILE} should hold '{old}' exactly once")
    return text.replace(old, new)


def staging_sql(name, nbr_screen=DEFAULT_NBR_SCREEN, screen_scale="original", calibration=None):
    """A staging file's SQL. For every file but the screen, and for the screen
    at the default cutoff on the original scale, it is the file unchanged.
    Otherwise the low_nbr cutoff is replaced, and for a corrected screen scale
    (plan brief v13, 5.4 robustness builds 1 and 2) the two NBR screens read
    the corrected nbr instead of nbr_raw, with the registered cutoffs as they
    are (corrected-registered) or translated to the corrected scale, c becomes
    intercept + slope x c (corrected-translated). calibration: (intercept,
    slope); read from the tracked map file when not given."""
    if screen_scale not in SCREEN_SCALES:
        raise SystemExit(f"--screen-scale must be one of {SCREEN_SCALES}, not {screen_scale!r}")
    text = (STAGING_DIR / name).read_text()
    if name != SCREEN_FILE:
        return text
    low_rule = SCREEN_RULE.replace("0.10", f"{nbr_screen:.2f}")
    if nbr_screen != DEFAULT_NBR_SCREEN:
        text = replace_once(text, SCREEN_RULE, low_rule)
    if screen_scale == "original":
        return text
    for read in INCLUSION_READS:
        text = replace_once(text, read, read.replace("nbr_raw", "nbr"))
    if screen_scale == "corrected-translated":
        intercept, slope = calibration or read_calibration()
        text = replace_once(text, low_rule, f"pre.mean6_nbr  < {intercept + slope * nbr_screen:.5f}")
        text = replace_once(text, NONPOSITIVE_RULE, f"pre.min_baseline_nbr  <= {intercept:.5f}")
    return text


def main_specification(nbr_screen, harmonize_nbr, block_size, screen_scale, map_groups=None,
                       trend_cutoff=0.0):
    return (nbr_screen == DEFAULT_NBR_SCREEN and harmonize_nbr and block_size is None
            and screen_scale == "original" and map_groups is None and not trend_cutoff)


def map_groups_sql(map_groups):
    """The SQL literal for raw_nbr_calibration.map_groups: NULL for every
    group, else the list of vegetation groups the map applies to."""
    if map_groups is None:
        return "NULL::VARCHAR[]"
    bad = [g for g in map_groups if g not in VEG_GROUPS]
    if bad:
        raise SystemExit(f"--nbr-map-groups must be among {VEG_GROUPS}, not {bad}")
    return "[" + ", ".join(f"'{g}'" for g in map_groups) + "]::VARCHAR[]"


def output_path(nbr_screen, out, harmonize_nbr=True, block_size=None, screen_scale="original",
                map_groups=None, trend_cutoff=0.0):
    """Where the build goes: the main warehouse only for the main specification
    (default cutoff, NBR harmonization on for every group, block size from the
    rule, screens on the original scale, trend cutoff 0) without --out;
    anything else never replaces it."""
    if trend_cutoff and screen_scale != "original":
        raise SystemExit("--trend-cutoff is only defined with the screens on the original scale")
    default = main_specification(nbr_screen, harmonize_nbr, block_size, screen_scale, map_groups,
                                 trend_cutoff)
    if out is None:
        if default:
            return WAREHOUSE
        name = "warehouse"
        if nbr_screen != DEFAULT_NBR_SCREEN:
            name += f"_nbr{round(nbr_screen * 100):03d}"
        if not harmonize_nbr:
            name += "_rawnbr"
        if screen_scale != "original":
            name += "_screens-" + screen_scale.removeprefix("corrected-")
        if map_groups is not None:
            name += "_map" + "".join(map_groups)
        if trend_cutoff:
            name += f"_trend{round(trend_cutoff * 100):03d}"
        if block_size is not None:
            name += f"_block{round(block_size)}"
        return ROOT / "data" / f"{name}.duckdb"
    out = Path(out).resolve()
    if out == WAREHOUSE and not default:
        raise SystemExit("a build with a non-default NBR screen, raw NBR, a corrected screen scale, "
                         "a group-restricted map, a trend cutoff or a fixed block size can't replace "
                         "the main warehouse")
    return out


def kept_sample_mismatches(con, archive_csv=ARCHIVE_KEPT_CSV):
    """Points whose keep differs between this build's stg_point_screen and the
    archived warehouse's (plan brief v13, 5.4: the main build's kept sample must
    equal the archive's, point for point)."""
    if not Path(archive_csv).exists():
        raise SystemExit(f"{archive_csv} missing: export point_id, keep from "
                         "data/archive_v1/warehouse.duckdb's stg_point_screen first")
    return con.execute(f"""
        SELECT coalesce(s.point_id, a.point_id) AS point_id, s.keep, a.keep AS keep_archive
        FROM stg_point_screen AS s
        FULL OUTER JOIN read_csv('{archive_csv}', header = true,
                                 columns = {{'point_id': 'VARCHAR', 'keep': 'BOOLEAN'}}) AS a
          ON s.point_id = a.point_id
        WHERE s.keep IS DISTINCT FROM a.keep
        ORDER BY point_id
    """).df()


def start_build(build=BUILD, interim_build=INTERIM_BUILD, harmonize_nbr=True, map_groups=None):
    """A fresh build file holding the raw tables; returns a connection to it."""
    if not WAREHOUSE.exists():
        raise SystemExit(f"{WAREHOUSE.relative_to(ROOT)} not found: run extract/load_raw.py "
                         "first, which loads the Day 2 raw tables")
    for path in (build, wal(build)):
        path.unlink(missing_ok=True)
    shutil.rmtree(interim_build, ignore_errors=True)
    interim_build.mkdir()
    con = duckdb.connect(str(build))
    con.execute(f"ATTACH '{WAREHOUSE}' AS current (READ_ONLY)")
    for table in DAY2_RAW_TABLES:
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM current.{table}")
    con.execute("DETACH current")
    load_raw_ownership(con)
    load_nbr_calibration(con, harmonize_nbr, map_groups=map_groups)
    for table in DAY2_RAW_TABLES + ["raw_point_ownership", "raw_nbr_calibration"]:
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


def load_nbr_calibration(con, harmonize_nbr, path=NBR_CALIBRATION_CSV, map_groups=None):
    """Load the NBR map (intercept, slope, last_summer) as raw_nbr_calibration,
    with switch_on saying whether stg_point_summer applies it and map_groups
    the vegetation groups it applies to (NULL: every group)."""
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_nbr_calibration AS
        SELECT CAST(intercept AS DOUBLE) AS intercept, CAST(slope AS DOUBLE) AS slope,
               CAST(last_summer AS BIGINT) AS last_summer, {bool(harmonize_nbr)} AS switch_on,
               {map_groups_sql(map_groups)} AS map_groups
        FROM read_csv_auto('{path}', header = true)
    """)


def run_sql_files(con, folder, names, read=None):
    """Run each file in one transaction, then print each table's row count.
    read(name) gives a file's SQL (default: the file as it is)."""
    read = read or (lambda name: (folder / name).read_text())
    try:
        con.begin()
        for name in names:
            con.execute(read(name))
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


def build(build_file=BUILD, interim_build=INTERIM_BUILD, nbr_screen=DEFAULT_NBR_SCREEN,
          harmonize_nbr=True, block_size=None, screen_scale="original", map_groups=None,
          trend_cutoff=0.0):
    """Steps 0 to 5, all in build_file; raises SystemExit on any failure.
    block_size: None for the registered rule, or a fixed number of metres.
    screen_scale: which value the NBR inclusion screens read (staging_sql).
    map_groups: the vegetation groups the NBR map applies to (None: all).
    trend_cutoff: raw NBR at or below which control summers leave the trend fit."""
    con = start_build(build_file, interim_build, harmonize_nbr, map_groups)
    run_sql_files(con, STAGING_DIR, STAGING_FILES,
                  lambda name: staging_sql(name, nbr_screen, screen_scale))
    con.close()

    # Intermediate models are Python (weights, regressions, bootstrap), so they
    # run as their own scripts once the staging tables are committed.
    run_script(PART_B_SCRIPT, build_file, interim_build, "--screen-scale", screen_scale,
               *([] if block_size is None else ["--block-size", block_size]),
               *([] if not trend_cutoff else ["--trend-cutoff", trend_cutoff]))
    run_script(PART_C_SCRIPT, build_file)

    con = duckdb.connect(str(build_file))
    run_sql_files(con, MARTS_DIR, MART_FILES)
    failed = run_tests(con)
    if failed:
        con.close()
        raise SystemExit(f"{len(failed)} SQL test(s) failed: {', '.join(failed)}")
    # The main specification must keep the archived sample, point for point
    # (plan brief v13, 5.4). Robustness builds that change a screen differ by
    # design; the others should not, so every build reports the count.
    bad = kept_sample_mismatches(con)
    con.close()
    if main_specification(nbr_screen, harmonize_nbr, block_size, screen_scale, map_groups, trend_cutoff):
        if len(bad):
            print(bad.head(FAILED_ROWS_SHOWN).to_string(index=False))
            raise SystemExit(f"STOP: the kept sample differs from the archive's at {len(bad):,} "
                             f"point(s) ({int(bad['keep'].fillna(False).sum()):,} kept here but not "
                             "there); see plan brief v13, 5.4")
        print(f"pass kept sample equals the archive's ({ARCHIVE_KEPT_CSV.name})")
    else:
        print(f"kept sample differs from the archive's at {len(bad):,} point(s) "
              f"({int(bad['keep'].fillna(False).sum()):,} kept here but not there)")


def build_elsewhere(out, nbr_screen, harmonize_nbr=True, block_size=None, screen_scale="original",
                    map_groups=None, trend_cutoff=0.0):
    """Steps 0 to 5 into out (another cutoff, raw NBR, a corrected screen
    scale, a group-restricted map, a trend cutoff, a fixed block size, or
    --out); the main warehouse, its report files and docs/data_quality.md are
    not touched."""
    build_file = out.with_name(out.stem + ".tmp.duckdb")
    interim_build = INTERIM / f"{out.stem}_reports.tmp"
    try:
        build(build_file, interim_build, nbr_screen, harmonize_nbr, block_size, screen_scale,
              map_groups, trend_cutoff)
    except BaseException:
        print(f"Build failed: {out} was not changed; the failed build is in {build_file}.")
        raise
    assert not wal(build_file).exists()
    wal(out).unlink(missing_ok=True)
    os.replace(build_file, out)
    reports = INTERIM / f"{out.stem}_reports"
    shutil.rmtree(reports, ignore_errors=True)
    os.replace(interim_build, reports)
    print(f"wrote {out} (NBR screen {nbr_screen:.2f} on the {screen_scale} scale, NBR harmonization "
          f"{'on' if harmonize_nbr else 'off'}"
          f"{'' if map_groups is None else ' for ' + ', '.join(map_groups) + ' fires only'}, "
          f"trend cutoff {trend_cutoff:.2f}, block size "
          f"{'from the rule' if block_size is None else f'fixed at {block_size:,.0f} m'}) "
          f"and its report files in {reports}")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--nbr-screen", type=float, default=DEFAULT_NBR_SCREEN)
    parser.add_argument("--raw-nbr", action="store_true",
                        help="turn the Landsat 5/7 to 8 NBR harmonization off")
    parser.add_argument("--block-size", type=float, default=None,
                        help="fix the bootstrap block size in metres instead of the correlogram rule")
    parser.add_argument("--screen-scale", choices=SCREEN_SCALES, default="original",
                        help="which NBR value the inclusion screens read (plan brief v13, 5.4)")
    parser.add_argument("--nbr-map-groups", nargs="+", choices=VEG_GROUPS, default=None,
                        help="apply the NBR map only to fires in these vegetation groups (build 7)")
    parser.add_argument("--trend-cutoff", type=float, default=0.0,
                        help="leave control summers with raw NBR at or below this out of the trend fit")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    harmonize_nbr = not args.raw_nbr
    map_groups = None if args.nbr_map_groups is None else tuple(args.nbr_map_groups)
    out = output_path(args.nbr_screen, args.out, harmonize_nbr, args.block_size, args.screen_scale,
                      map_groups, args.trend_cutoff)
    start = time.perf_counter()
    # Print each line as it comes, so this script's output stays in order with
    # the scripts it runs.
    sys.stdout.reconfigure(line_buffering=True)
    # The spatial test reads data/interim/ by a path relative to the project root.
    os.chdir(ROOT)
    check_file_list(STAGING_DIR, STAGING_FILES)
    check_file_list(MARTS_DIR, MART_FILES)
    if out != WAREHOUSE:
        build_elsewhere(out, args.nbr_screen, harmonize_nbr, args.block_size, args.screen_scale,
                        map_groups, args.trend_cutoff)
        print(f"built and tested in {time.perf_counter() - start:.1f} s")
        return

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
