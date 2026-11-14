"""Shared helpers for the staging tests.

Each test builds a tiny in-memory DuckDB whose raw_ tables have the same names
and columns as the real warehouse, fills in a few made-up rows whose right
answer is known, runs the real SQL files from sql/staging/, and checks the
result.
"""
from datetime import datetime, timezone
from pathlib import Path

import duckdb

STAGING_DIR = Path(__file__).resolve().parents[1] / "sql" / "staging"

# Column names and types copied from DESCRIBE on data/warehouse.duckdb (Nov 8;
# raw_point_ownership added after the Day 3 review). Only the raw tables that
# the staging SQL reads are listed.
RAW_SCHEMAS = {
    "raw_fires_table": [
        ("event_id", "VARCHAR"), ("fire_name", "VARCHAR"), ("ignition_date", "DATE"),
        ("acres", "BIGINT"), ("centroid_lat", "DOUBLE"), ("centroid_lon", "DOUBLE"),
        ("veg_type", "VARCHAR"), ("veg_group", "VARCHAR"), ("fire_group", "VARCHAR"),
    ],
    "raw_points": [
        ("point_id", "VARCHAR"), ("event_id", "VARCHAR"), ("fire_name", "VARCHAR"),
        ("fire_group", "VARCHAR"), ("veg_group", "VARCHAR"), ("ignition_date", "DATE"),
        ("is_control", "BOOLEAN"), ("severity_class", "BIGINT"), ("area_weight", "DOUBLE"),
        ("longitude", "DOUBLE"), ("latitude", "DOUBLE"), ("elevation_m", "BIGINT"),
        ("slope_deg", "BIGINT"), ("aspect_deg", "BIGINT"), ("nlcd_class", "BIGINT"),
        ("dist_to_edge_m", "DOUBLE"), ("prev_fire_year", "BIGINT"), ("reburn_date", "DATE"),
        ("reburn_year", "BIGINT"), ("reburn_source", "VARCHAR"), ("mgmt_date", "DATE"),
        ("mgmt_year", "BIGINT"), ("mgmt_code", "BIGINT"), ("mgmt_category", "VARCHAR"),
        ("park_or_wilderness", "BOOLEAN"),
    ],
    "raw_point_summer": [
        ("point_id", "VARCHAR"), ("summer_year", "BIGINT"), ("ndvi", "DOUBLE"),
        ("nbr", "DOUBLE"), ("clear_scenes", "BIGINT"), ("n_l5", "BIGINT"),
        ("n_l7", "BIGINT"), ("n_l8", "BIGINT"), ("n_l9", "BIGINT"), ("sensor_era", "VARCHAR"),
    ],
    # Loaded by run_sql.py from data/raw/point_ownership.csv (Day 3 review).
    "raw_point_ownership": [
        ("point_id", "VARCHAR"), ("owner_agency", "VARCHAR"), ("owner_level", "VARCHAR"),
        ("owner_group_raw", "VARCHAR"), ("owner_group", "VARCHAR"),
    ],
    "raw_weather": [
        ("event_id", "VARCHAR"), ("id", "VARCHAR"), ("longitude", "DOUBLE"),
        ("latitude", "DOUBLE"), ("time", "BIGINT"), ("pr", "DOUBLE"),
        ("tmmn", "DOUBLE"), ("tmmx", "DOUBLE"),
    ],
    # Loaded by run_sql.py from calibration/nbr_l7_to_l8.csv (NBR harmonization,
    # Nov 10). Left empty here, so staging keeps raw NBR unless a test adds a row.
    # map_groups: the vegetation groups the map applies to, NULL for all
    # (run_sql.py --nbr-map-groups, robustness build 7).
    "raw_nbr_calibration": [
        ("intercept", "DOUBLE"), ("slope", "DOUBLE"), ("last_summer", "BIGINT"),
        ("switch_on", "BOOLEAN"), ("map_groups", "VARCHAR[]"),
    ],
}


def new_db():
    """An in-memory DuckDB with empty raw_ tables shaped like the real ones."""
    con = duckdb.connect()
    for table, cols in RAW_SCHEMAS.items():
        col_sql = ", ".join(f"{name} {dtype}" for name, dtype in cols)
        con.execute(f"CREATE TABLE {table} ({col_sql})")
    return con


def insert(con, table, rows):
    """Insert dict rows; columns a row leaves out stay NULL."""
    for row in rows:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        con.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(row.values()))


def run_staging(con, *names):
    """Run the real sql/staging/<name>.sql files, in the order given."""
    for name in names:
        con.execute((STAGING_DIR / f"{name}.sql").read_text())


def summer_rows(point_id, years, ndvi=0.5, nbr=0.4, clear_scenes=5, changes=None):
    """One raw_point_summer row per year. `changes` maps a year to the fields that differ."""
    changes = changes or {}
    rows = []
    for year in years:
        row = {"point_id": point_id, "summer_year": year, "ndvi": ndvi, "nbr": nbr,
               "clear_scenes": clear_scenes}
        row.update(changes.get(year, {}))
        rows.append(row)
    return rows


def weather_row(event_id, day, pr=0.0, tmmn=280.0, tmmx=290.0):
    """A raw_weather row shaped like gridMET: id is YYYYMMDD and time is
    milliseconds since 1970, stamped at 06:00 UTC of that day."""
    stamp = datetime(day.year, day.month, day.day, 6, tzinfo=timezone.utc)
    return {"event_id": event_id, "id": day.strftime("%Y%m%d"),
            "time": int(stamp.timestamp() * 1000), "pr": pr, "tmmn": tmmn, "tmmx": tmmx}
