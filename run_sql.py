"""Rebuild data/warehouse.duckdb from the raw tables and test it.

The build goes into data/warehouse.tmp.duckdb, and the report files of
sql/intermediate_models.py (day3b_*.csv) into data/interim/day3b.tmp/. Only
after every step and every SQL test has passed are data/warehouse.duckdb and
data/interim/day3b_*.csv replaced (added after the review of the built data).
On any failure the old warehouse and report files
stay as they were, the run exits non-zero, and the failed build is left in
the temporary file and folder for inspection (the next run starts them
afresh).

Steps, in order:
  0. Raw: a fresh build file gets copies of the raw_ tables from the
     current warehouse (extract/load_raw.py loaded them; nothing here changes
     them), plus raw_point_ownership loaded from data/raw/point_ownership.csv
     (extract/point_ownership.py, added after the review of the built data),
     raw_nbr_calibration, the index-level NBR line from the tracked file
     calibration/nbr_l7_to_l8.csv (kept as the nbr_indexmap column),
     raw_point_summer_corrected, the band-level correction's summer medians
     from data/raw/corrected/point_summer_corrected.parquet
     (extract/band_calibration.py; the switch to band-level calibration is the
     amendment to my written plan for the second round of analysis, kept
     outside the repository), and raw_correction_switches, one row saying
     which values nbr and ndvi take.
  1. Staging: each SQL file in sql/staging/, in the order listed below. Every
     file is a single CREATE OR REPLACE TABLE statement that reads raw_ tables
     (or staging tables built earlier in the list). All files run inside one
     transaction: if any file fails, nothing is changed.
  2. sql/intermediate_models.py: weights, control trends, RI,
     one threshold per fire.
  3. sql/recovery_models.py: thresholds by years-since-fire bin, the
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

Options. Any build that is not the main specification never replaces
data/warehouse.duckdb: it is written to data/warehouse_<tag>.duckdb (or --out
PATH), the report files of sql/intermediate_models.py go to
data/interim/<that file's name>_reports/,
and docs/data_quality.md is not rewritten. --out with the main specification
builds it into that file the same way (used to check that the default build
is unchanged).
  --nbr-correction indexmap|bandmap|none   what nbr is: the index-level line
      (default; decided after no band-level candidate qualified: the
      index-level map stays the main NBR correction), the band-level
      correction's median (not adopted for NBR; available for comparison), or
      the stored value (robustness build 4; analysis/robustness.py numbers the
      builds).
  --ndvi corrected|stored   what ndvi is: the band-level correction's median
      (default; candidate 1, pooled band lines, adopted for NDVI as a recorded
      override) or the stored value (builds 6 and 10, which are the
      same build now that the main NBR is the index-level line).
  --correction-groups forest   apply the chosen corrections only to fires in
      the listed vegetation groups, the others keeping stored values for both
      indices (build 7; the fire's label in stg_fires, APPLE is shrubland).
  --nbr-screen X   the low_nbr cutoff instead of 0.10 (build 3).
  --screen-scale original|corrected-registered|corrected-translated   which
      NBR value the inclusion screens read (decision D8, docs/deviations.md;
      section 5.4 of my written plan for the second round of analysis, kept
      outside the repository): the original value, nbr_raw (the main build),
      the corrected value with the registered cutoffs (build 2), or with the
      NBR cutoffs translated by the index-level line, c becomes intercept +
      slope x c (build 1). The NDVI screens read the build's ndvi on every
      scale (a sample rule changed before any result under it existed;
      docs/deviations.md).
      The main build's kept sample must equal the archived warehouse's
      (data/interim/archive_kept_points.csv) except for exactly the points
      listed in calibration/ndvi_screen_changes.csv, or the build stops.
  --trend-cutoff X   control summers with raw NBR at or below X leave the log
      trend fit instead of at or below 0 (builds 8 and 9).
  --block-size M   the bootstrap block size fixed at M metres instead of the
      correlogram rule (build 5); int_block_size keeps the rule's answer.
  --nbr-line PATH   read the index-level NBR line from this file instead of the
      tracked line (exploratory: docs/followup_checks_2_spec.md, check e,
      the line refitted on 2013 to 2018). The file has the tracked file's
      columns. Such a build goes to data/warehouse_nbrline-<tag>.duckdb.

The frozen pipeline for the external test (run_external.py, docs/freeze.md)
builds a warehouse for another fire list with these, all together and only
with --out; a build with any of them is never the main specification:
  --raw-from PATH        the warehouse holding that list's raw tables
                         (extract/load_raw.py run under PIPELINE_OUT)
  --corrected PATH       its band-corrected point-summer medians
  --ownership PATH       its point_ownership.csv
  --interim PATH         where the report files of sql/intermediate_models.py go
  --areas PATH           its sampling_areas.gpkg, for the perimeter test
  --frozen-pooling PATH  tau_pool and sigma2_between from the 36 fires
                         (calibration/frozen/pooling.csv) instead of from the
                         listed fires; each fire's own threshold is still its own
  --skip-test NAME       a SQL test not run (row_counts, whose sizes are the
                         36 fires'; run_external.py checks the list's own sizes)

Usage: .venv/bin/python run_sql.py [--nbr-correction C] [--ndvi V] [--correction-groups G ...]
                                   [--nbr-screen X] [--screen-scale S] [--trend-cutoff X]
                                   [--block-size M] [--nbr-line PATH] [--out PATH]
                                   [--raw-from PATH --corrected PATH --ownership PATH --interim PATH
                                    --areas PATH --frozen-pooling PATH --skip-test NAME]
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
PART_C_SCRIPT = ROOT / "sql" / "recovery_models.py"   # reads intermediate_models.py's tables
DATA_QUALITY_SCRIPT = ROOT / "sql" / "build_data_quality.py"
OWNERSHIP_CSV = ROOT / "data" / "raw" / "point_ownership.csv"   # extract/point_ownership.py
NBR_CALIBRATION_CSV = ROOT / "calibration" / "nbr_l7_to_l8.csv"   # tracked; extract/nbr_calibration.py
CORRECTED_PARQUET = ROOT / "data" / "raw" / "corrected" / "point_summer_corrected.parquet"   # extract/band_calibration.py
FAILED_ROWS_SHOWN = 10
DEFAULT_NBR_SCREEN = 0.10
SCREEN_FILE = "stg_point_screen.sql"
SCREEN_RULE = "pre.mean6_nbr  < 0.10"             # the one place the low_nbr cutoff appears
NONPOSITIVE_RULE = "pre.min_baseline_nbr  <= 0"   # the one place the nonpositive cutoff appears
# The screens' reads of the original NBR; corrected screen scales read the corrected column instead.
# The NDVI screens read the build's ndvi on every scale (a sample rule changed before
# any result under it existed; docs/deviations.md).
INCLUSION_READS = ("min(nbr_raw)", "avg(nbr_raw)")
SCREEN_SCALES = ("original", "corrected-registered", "corrected-translated")
NBR_CORRECTIONS = ("indexmap", "bandmap", "none")
NDVI_OPTIONS = ("corrected", "stored")
# The main build (decided after no band-level candidate qualified): NBR by the
# index-level line, NDVI by the band-level correction (candidate 1, pooled lines, an override).
DEFAULT_NBR_CORRECTION, DEFAULT_NDVI = "indexmap", "corrected"
VEG_GROUPS = ("forest", "shrubland")   # stg_fires.veg_group values; the --correction-groups choices
ARCHIVE_KEPT_CSV = ROOT / "data" / "interim" / "archive_kept_points.csv"   # point_id, keep (the archived build, data/archive_v1/)
# The points whose keep differs from the archive's since the NDVI screens read the corrected
# NDVI (docs/deviations.md): point_id and change (enters or leaves), frozen
# before any rebuild from the read-only count (analysis/ndvi_screen_count.py).
NDVI_SCREEN_CHANGES_CSV = ROOT / "calibration" / "ndvi_screen_changes.csv"

# The raw tables extract/load_raw.py loaded, copied unchanged.
DAY2_RAW_TABLES = [
    "raw_class_areas", "raw_facts_codes", "raw_fires_list", "raw_fires_table",
    "raw_point_summer", "raw_points", "raw_sampling_area_summary", "raw_weather",
]
LOADED_RAW_TABLES = ["raw_point_ownership", "raw_nbr_calibration", "raw_correction_switches",
                     "raw_point_summer_corrected"]
# Order matters: each file may read tables built by the files above it.
STAGING_FILES = [
    "stg_fires.sql",
    "stg_points.sql",             # reads raw_point_ownership
    "stg_point_summer.sql",       # reads stg_points, raw_point_summer_corrected, the switches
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
    """(intercept, slope) of the index-level NBR line from the tracked file."""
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
    (robustness builds 1 and 2; section 5.4 of my written plan for the second
    round of analysis, kept outside the repository) the NBR screens read the
    corrected nbr instead of nbr_raw (the NDVI screens read ndvi already), with
    the registered cutoffs as they are (corrected-registered) or the NBR cutoffs
    translated to the corrected scale by the index-level line, c becomes intercept
    + slope x c (corrected-translated). calibration: (intercept, slope); read
    from the tracked line file when not given."""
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


def main_specification(nbr_screen, nbr_correction, ndvi, block_size, screen_scale, groups=None,
                       trend_cutoff=0.0, nbr_line=None, external=None):
    return (nbr_screen == DEFAULT_NBR_SCREEN and nbr_correction == DEFAULT_NBR_CORRECTION and ndvi == DEFAULT_NDVI
            and block_size is None and screen_scale == "original" and groups is None and not trend_cutoff
            and nbr_line is None and not external)


EXTERNAL_KEYS = ("raw_from", "corrected", "ownership", "interim", "areas", "frozen_pooling")


def external_inputs(args):
    """The external-test inputs as a dict, or None when none is given; all of
    them or none (they describe one other fire list)."""
    given = {k: getattr(args, k) for k in EXTERNAL_KEYS if getattr(args, k) is not None}
    if not given:
        if args.skip_test:
            raise SystemExit("--skip-test is only for the external test's builds")
        return None
    missing = [k for k in EXTERNAL_KEYS if k not in given]
    if missing:
        raise SystemExit(f"the external test's build needs every one of {EXTERNAL_KEYS}; missing {missing}")
    if args.out is None:
        raise SystemExit("the external test's build needs --out")
    out = {k: Path(v).resolve() for k, v in given.items()}
    out["skip_tests"] = tuple(args.skip_test or ())
    return out


def line_tag(nbr_line):
    """A short name for a line file: nbr_l7_to_l8_2013_2018.csv -> 2013-2018."""
    return Path(nbr_line).stem.removeprefix("nbr_l7_to_l8_").replace("_", "-")


def groups_sql(groups):
    """The SQL literal for raw_correction_switches.groups: NULL for every
    group, else the list of vegetation groups the corrections apply to."""
    if groups is None:
        return "NULL::VARCHAR[]"
    bad = [g for g in groups if g not in VEG_GROUPS]
    if bad:
        raise SystemExit(f"--correction-groups must be among {VEG_GROUPS}, not {bad}")
    return "[" + ", ".join(f"'{g}'" for g in groups) + "]::VARCHAR[]"


def output_path(nbr_screen, out, nbr_correction=DEFAULT_NBR_CORRECTION, ndvi=DEFAULT_NDVI, block_size=None,
                screen_scale="original", groups=None, trend_cutoff=0.0, nbr_line=None):
    """Where the build goes: the main warehouse only for the main specification
    (default cutoff, index-level NBR line and band-corrected NDVI on every
    fire, block size from the rule, screens on the original scale, trend
    cutoff 0) without --out; anything else never replaces it."""
    if nbr_correction not in NBR_CORRECTIONS or ndvi not in NDVI_OPTIONS:
        raise SystemExit(f"--nbr-correction must be one of {NBR_CORRECTIONS} and --ndvi one of {NDVI_OPTIONS}")
    if trend_cutoff and screen_scale != "original":
        raise SystemExit("--trend-cutoff is only defined with the screens on the original scale")
    default = main_specification(nbr_screen, nbr_correction, ndvi, block_size, screen_scale, groups, trend_cutoff,
                                 nbr_line)
    if out is None:
        if default:
            return WAREHOUSE
        name = "warehouse"
        if nbr_screen != DEFAULT_NBR_SCREEN:
            name += f"_nbr{round(nbr_screen * 100):03d}"
        if nbr_correction == "bandmap":
            name += "_nbrbandmap"
        elif nbr_correction == "none":
            name += "_rawnbr"
        if ndvi == "stored":
            name += "_ndvistored"
        if screen_scale != "original":
            name += "_screens-" + screen_scale.removeprefix("corrected-")
        if groups is not None:
            name += "_corr" + "".join(groups)
        if trend_cutoff:
            name += f"_trend{round(trend_cutoff * 100):03d}"
        if block_size is not None:
            name += f"_block{round(block_size)}"
        if nbr_line is not None:
            name += f"_nbrline-{line_tag(nbr_line)}"
        return ROOT / "data" / f"{name}.duckdb"
    out = Path(out).resolve()
    if out == WAREHOUSE and not default:
        raise SystemExit("only the main specification can replace the main warehouse")
    return out


def kept_sample_mismatches(con, archive_csv=ARCHIVE_KEPT_CSV):
    """Points whose keep differs between this build's stg_point_screen and the
    archived warehouse's (section 5.4 of my written plan for the second round
    of analysis, kept outside the repository: the main build's kept sample
    must equal the archive's, point for point)."""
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


def expected_sample_changes(path=NDVI_SCREEN_CHANGES_CSV):
    """point_id -> "enters" or "leaves": the points whose keep is allowed to
    differ from the archive's, and in which direction (the frozen list of the
    read-only count, analysis/ndvi_screen_count.py)."""
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {r["point_id"]: r["change"] for r in rows}
    if len(out) != len(rows) or set(out.values()) - {"enters", "leaves"}:
        raise SystemExit(f"{path} should list each point once, as enters or leaves")
    return out


def sample_gate_problems(bad, expected):
    """Every departure from the listed changes: point_id and what is wrong.
    bad: kept_sample_mismatches' rows (the points whose keep differs from the
    archive's). A point that changed without being listed, a listed point
    that changed the other way and a listed point that did not change are all
    problems; an empty table means the kept sample equals the archive's
    except for exactly the listed points."""
    import pandas as pd
    rows, changed = [], set()
    for point_id, keep, keep_archive in bad[["point_id", "keep", "keep_archive"]].itertuples(index=False):
        here = (not pd.isna(keep)) and bool(keep)
        there = (not pd.isna(keep_archive)) and bool(keep_archive)
        actual = "enters" if here and not there else "leaves" if there and not here else "is missing on one side"
        changed.add(point_id)
        if point_id not in expected:
            rows.append({"point_id": point_id, "problem": f"{actual} but is not listed"})
        elif expected[point_id] != actual:
            rows.append({"point_id": point_id, "problem": f"listed as {expected[point_id]} but {actual}"})
    for point_id in sorted(set(expected) - changed):
        rows.append({"point_id": point_id, "problem": f"listed as {expected[point_id]} but did not change"})
    return pd.DataFrame(rows, columns=["point_id", "problem"])


def start_build(build=BUILD, interim_build=INTERIM_BUILD, nbr_correction=DEFAULT_NBR_CORRECTION,
                ndvi=DEFAULT_NDVI, groups=None, nbr_line=None, external=None):
    """A fresh build file holding the raw tables; returns a connection to it.
    external: the external test's inputs (external_inputs), or None."""
    source = external["raw_from"] if external else WAREHOUSE
    if not source.exists():
        raise SystemExit(f"{source} not found: run extract/load_raw.py "
                         "first, which loads the Day 2 raw tables")
    for path in (build, wal(build)):
        path.unlink(missing_ok=True)
    shutil.rmtree(interim_build, ignore_errors=True)
    interim_build.mkdir(parents=True)
    con = duckdb.connect(str(build))
    con.execute(f"ATTACH '{source}' AS current (READ_ONLY)")
    for table in DAY2_RAW_TABLES:
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM current.{table}")
    con.execute("DETACH current")
    load_raw_ownership(con, external["ownership"] if external else OWNERSHIP_CSV)
    load_nbr_calibration(con, path=nbr_line or NBR_CALIBRATION_CSV)
    load_correction_switches(con, nbr_correction, ndvi, groups)
    load_corrected_medians(con, path=external["corrected"] if external else CORRECTED_PARQUET,
                           required=(nbr_correction == "bandmap" or ndvi == "corrected"))
    for table in DAY2_RAW_TABLES + LOADED_RAW_TABLES:
        rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"{table:<28} {rows:>10,} rows")
    return con


def load_raw_ownership(con, path=OWNERSHIP_CSV):
    """Load data/raw/point_ownership.csv (or the external test's) as raw_point_ownership, unchanged."""
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_point_ownership AS
        SELECT * FROM read_csv('{path}', header = true, columns = {{
            'point_id': 'VARCHAR', 'owner_agency': 'VARCHAR', 'owner_level': 'VARCHAR',
            'owner_group_raw': 'VARCHAR', 'owner_group': 'VARCHAR'}})
    """)


def load_nbr_calibration(con, switch_on=True, path=NBR_CALIBRATION_CSV):
    """Load the index-level NBR line (intercept, slope, last_summer) as
    raw_nbr_calibration; stg_point_summer applies it to nbr_indexmap when
    switch_on."""
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_nbr_calibration AS
        SELECT CAST(intercept AS DOUBLE) AS intercept, CAST(slope AS DOUBLE) AS slope,
               CAST(last_summer AS BIGINT) AS last_summer, {bool(switch_on)} AS switch_on
        FROM read_csv_auto('{path}', header = true)
    """)


def load_correction_switches(con, nbr_correction, ndvi, groups):
    """One row: what nbr and ndvi are, and for which vegetation groups' fires."""
    if nbr_correction not in NBR_CORRECTIONS or ndvi not in NDVI_OPTIONS:
        raise SystemExit(f"nbr_correction must be one of {NBR_CORRECTIONS} and ndvi one of {NDVI_OPTIONS}")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_correction_switches AS
        SELECT '{nbr_correction}' AS nbr_correction, '{ndvi}' AS ndvi, {groups_sql(groups)} AS groups
    """)


def load_corrected_medians(con, path=CORRECTED_PARQUET, required=True):
    """The band-level correction's point-summer medians as
    raw_point_summer_corrected; an empty table when the file is absent and no
    switch needs it."""
    if Path(path).exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE raw_point_summer_corrected AS
            SELECT point_id, CAST(summer AS BIGINT) AS summer_year, CAST(nbr_bandmap AS DOUBLE) AS nbr_bandmap,
                   CAST(ndvi_bandmap AS DOUBLE) AS ndvi_bandmap, CAST(clear_scenes AS BIGINT) AS clear_scenes_corrected,
                   candidate
            FROM read_parquet('{path}')
        """)
    elif required:
        raise SystemExit(f"{Path(path).relative_to(ROOT)} missing: run extract/band_calibration.py --adopt first, "
                         "or build with --ndvi stored")
    else:
        con.execute("""
            CREATE OR REPLACE TABLE raw_point_summer_corrected (
                point_id VARCHAR, summer_year BIGINT, nbr_bandmap DOUBLE, ndvi_bandmap DOUBLE,
                clear_scenes_corrected BIGINT, candidate VARCHAR)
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
        print(f"{table:<28} {rows:>10,} rows")


def run_script(script, *args):
    result = subprocess.run([sys.executable, str(script), *map(str, args)])
    if result.returncode != 0:
        raise SystemExit(f"{script.name} failed (exit {result.returncode}); see above.")


AREAS_IN_TESTS = "'data/interim/sampling_areas.gpkg'"   # the perimeter test's path, relative to the project root


def run_tests(con, areas=None, skip=()):
    """Run every SQL test; return the names of those that returned rows.
    areas: another sampling_areas.gpkg for the perimeter test (the external
    test's fire list); skip: names of tests not run, each reported."""
    failed = []
    for path in sorted(TESTS_DIR.glob("*.sql")):
        if path.stem in skip:
            print(f"skip {path.stem} (run_external.py checks the fire list's own sizes)")
            continue
        sql = path.read_text()
        if areas is not None and AREAS_IN_TESTS in sql:
            sql = sql.replace(AREAS_IN_TESTS, f"'{areas}'")
        result = con.execute(sql)
        bad = result.df()
        if len(bad):
            failed.append(path.stem)
            print(f"FAIL {path.stem}: {len(bad):,} rows, first {min(len(bad), FAILED_ROWS_SHOWN)}:")
            print(bad.head(FAILED_ROWS_SHOWN).to_string(index=False))
        else:
            print(f"pass {path.stem}")
    return failed


def build(build_file=BUILD, interim_build=INTERIM_BUILD, nbr_screen=DEFAULT_NBR_SCREEN,
          nbr_correction=DEFAULT_NBR_CORRECTION, ndvi=DEFAULT_NDVI, block_size=None, screen_scale="original",
          groups=None, trend_cutoff=0.0, nbr_line=None, external=None):
    """Steps 0 to 5, all in build_file; raises SystemExit on any failure."""
    con = start_build(build_file, interim_build, nbr_correction, ndvi, groups, nbr_line, external)
    line = None if nbr_line is None else read_calibration(nbr_line)   # the screens' translation uses the build's line
    run_sql_files(con, STAGING_DIR, STAGING_FILES,
                  lambda name: staging_sql(name, nbr_screen, screen_scale, line))
    con.close()

    # Intermediate models are Python (weights, regressions, bootstrap), so they
    # run as their own scripts once the staging tables are committed.
    frozen = [] if not external else ["--frozen-pooling", external["frozen_pooling"]]
    run_script(PART_B_SCRIPT, build_file, interim_build, "--screen-scale", screen_scale,
               *([] if block_size is None else ["--block-size", block_size]),
               *([] if not trend_cutoff else ["--trend-cutoff", trend_cutoff]), *frozen)
    run_script(PART_C_SCRIPT, build_file, *frozen)

    con = duckdb.connect(str(build_file))
    run_sql_files(con, MARTS_DIR, MART_FILES)
    failed = run_tests(con, external["areas"] if external else None, external["skip_tests"] if external else ())
    if failed:
        con.close()
        raise SystemExit(f"{len(failed)} SQL test(s) failed: {', '.join(failed)}")
    # The main specification must keep the archived sample (section 5.4 of my
    # written plan for the second round of analysis, kept outside the
    # repository) except for exactly the points listed when the NDVI screens
    # moved to the corrected NDVI (docs/deviations.md). Robustness builds
    # that change a screen differ by design, so every build reports the count.
    if external:
        con.close()
        print("kept sample: not compared with the archive (another fire list)")
        return
    bad = kept_sample_mismatches(con)
    con.close()
    if main_specification(nbr_screen, nbr_correction, ndvi, block_size, screen_scale, groups, trend_cutoff, nbr_line):
        expected = expected_sample_changes()
        problems = sample_gate_problems(bad, expected)
        if len(problems):
            print(problems.head(FAILED_ROWS_SHOWN).to_string(index=False))
            raise SystemExit(f"STOP: the kept sample departs from the archive's other than at the "
                             f"{len(expected)} listed points ({len(problems):,} problem(s)); see "
                             "docs/deviations.md, Nov 17, and plan brief v13, 5.4")
        enters = sum(v == "enters" for v in expected.values())
        print(f"pass kept sample equals the archive's ({ARCHIVE_KEPT_CSV.name}) except the {len(expected)} "
              f"listed points ({enters} enter, {len(expected) - enters} leave; {NDVI_SCREEN_CHANGES_CSV.name})")
    else:
        print(f"kept sample differs from the archive's at {len(bad):,} point(s) "
              f"({int(bad['keep'].fillna(False).sum()):,} kept here but not there)")


def describe(nbr_screen, nbr_correction, ndvi, block_size, screen_scale, groups, trend_cutoff, nbr_line=None):
    return (f"NBR {nbr_correction}{'' if nbr_line is None else ' with the line of ' + Path(nbr_line).name}, NDVI {ndvi}"
            f"{'' if groups is None else ' for ' + ', '.join(groups) + ' fires only'}; NBR screen {nbr_screen:.2f} "
            f"on the {screen_scale} scale; trend cutoff {trend_cutoff:.2f}; block size "
            f"{'from the rule' if block_size is None else f'fixed at {block_size:,.0f} m'}")


def build_elsewhere(out, nbr_screen, nbr_correction=DEFAULT_NBR_CORRECTION, ndvi=DEFAULT_NDVI, block_size=None,
                    screen_scale="original", groups=None, trend_cutoff=0.0, nbr_line=None, external=None):
    """Steps 0 to 5 into out (any build but the main one, or --out); the main
    warehouse, its report files and docs/data_quality.md are not touched."""
    build_file = out.with_name(out.stem + ".tmp.duckdb")
    interim_root = external["interim"] if external else INTERIM
    interim_build = interim_root / f"{out.stem}_reports.tmp"
    try:
        build(build_file, interim_build, nbr_screen, nbr_correction, ndvi, block_size, screen_scale,
              groups, trend_cutoff, nbr_line, external)
    except BaseException:
        print(f"Build failed: {out} was not changed; the failed build is in {build_file}.")
        raise
    assert not wal(build_file).exists()
    wal(out).unlink(missing_ok=True)
    os.replace(build_file, out)
    reports = interim_root / f"{out.stem}_reports"
    shutil.rmtree(reports, ignore_errors=True)
    os.replace(interim_build, reports)
    print(f"wrote {out} ({describe(nbr_screen, nbr_correction, ndvi, block_size, screen_scale, groups, trend_cutoff, nbr_line)}) "
          f"and its report files in {reports}")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--nbr-correction", choices=NBR_CORRECTIONS, default=DEFAULT_NBR_CORRECTION,
                        help="what nbr is: the Nov 10 index line (main), the band-level correction, or the stored value")
    parser.add_argument("--ndvi", choices=NDVI_OPTIONS, default=DEFAULT_NDVI,
                        help="what ndvi is: the band-level correction or the stored value")
    parser.add_argument("--correction-groups", nargs="+", choices=VEG_GROUPS, default=None,
                        help="apply the corrections only to fires in these vegetation groups (build 7)")
    parser.add_argument("--nbr-screen", type=float, default=DEFAULT_NBR_SCREEN)
    parser.add_argument("--screen-scale", choices=SCREEN_SCALES, default="original",
                        help="which values the inclusion screens read (plan brief v13, 5.4)")
    parser.add_argument("--trend-cutoff", type=float, default=0.0,
                        help="leave control summers with raw NBR at or below this out of the trend fit")
    parser.add_argument("--block-size", type=float, default=None,
                        help="fix the bootstrap block size in metres instead of the correlogram rule")
    parser.add_argument("--nbr-line", default=None,
                        help="read the index-level NBR line from this file instead of the tracked one (exploratory)")
    parser.add_argument("--out", default=None)
    for key in EXTERNAL_KEYS:
        parser.add_argument("--" + key.replace("_", "-"), dest=key, default=None,
                            help="the external test's build only (module docstring)")
    parser.add_argument("--skip-test", action="append", default=None,
                        help="the external test's build only: a SQL test not run")
    args = parser.parse_args(argv)
    external = external_inputs(args)
    groups = None if args.correction_groups is None else tuple(args.correction_groups)
    nbr_line = None if args.nbr_line is None else Path(args.nbr_line).resolve()
    if nbr_line is not None and args.nbr_correction != "indexmap":
        raise SystemExit("--nbr-line only applies with --nbr-correction indexmap")
    out = output_path(args.nbr_screen, args.out, args.nbr_correction, args.ndvi, args.block_size,
                      args.screen_scale, groups, args.trend_cutoff, nbr_line)
    if external and out == WAREHOUSE:
        raise SystemExit("the external test's build can never replace the main warehouse")
    start = time.perf_counter()
    # Print each line as it comes, so this script's output stays in order with
    # the scripts it runs.
    sys.stdout.reconfigure(line_buffering=True)
    # The spatial test reads data/interim/ by a path relative to the project root.
    os.chdir(ROOT)
    check_file_list(STAGING_DIR, STAGING_FILES)
    check_file_list(MARTS_DIR, MART_FILES)
    if out != WAREHOUSE:
        build_elsewhere(out, args.nbr_screen, args.nbr_correction, args.ndvi, args.block_size,
                        args.screen_scale, groups, args.trend_cutoff, nbr_line, external)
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
