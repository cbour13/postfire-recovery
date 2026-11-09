"""Day 2, Part B: load every raw file into a fresh DuckDB warehouse, unchanged.

Each run deletes data/warehouse.duckdb and builds it again. Files are read with DuckDB's
read_csv_auto and read_json_auto and loaded as they are; the only addition is raw_weather's
event_id, taken from each JSON file's name. Later steps never edit these raw_ tables.

Run from the project folder:  .venv/bin/python -I extract/load_raw.py
"""

import glob
import json
import os

import duckdb
import pandas as pd

WAREHOUSE = "data/warehouse.duckdb"


def csv(pattern):
    """read_csv_auto over every row (sample_size = -1). By default DuckDB guesses the quoting
    and column types from the first 20,480 rows, and points.csv has its first quoted value
    (a category containing a comma) on line 41,007."""
    return f"SELECT * FROM read_csv_auto('{pattern}', sample_size = -1)"


# Table name: (DuckDB query, the source files it reads).
TABLES = {
    "raw_fires_table": (csv("data/raw/fires_table.csv"), ["data/raw/fires_table.csv"]),
    "raw_fires_list": (csv("extract/fires.csv"), ["extract/fires.csv"]),
    "raw_points": (csv("data/raw/points.csv"), ["data/raw/points.csv"]),
    "raw_point_summer": (csv("data/raw/landsat/point_summer_*.csv"),
                         sorted(glob.glob("data/raw/landsat/point_summer_*.csv"))),
    "raw_weather": ("SELECT regexp_extract(filename, '([^/]+)\\.json$', 1) AS event_id, * EXCLUDE (filename) "
                    "FROM read_json_auto('data/raw/weather/*.json', filename = true)",
                    sorted(glob.glob("data/raw/weather/*.json"))),
    "raw_class_areas": (csv("data/interim/class_areas.csv"), ["data/interim/class_areas.csv"]),
    "raw_sampling_area_summary": (csv("data/interim/sampling_area_summary.csv"),
                                  ["data/interim/sampling_area_summary.csv"]),
    "raw_facts_codes": (csv("data/interim/facts_management_codes.csv"), ["data/interim/facts_management_codes.csv"]),
}


def source_rows(path):
    """Rows in a source file: data rows of a CSV, or records in a JSON array."""
    if path.endswith(".json"):
        with open(path) as f:
            return len(json.load(f))
    return len(pd.read_csv(path, dtype=str))


if os.path.exists(WAREHOUSE):
    os.remove(WAREHOUSE)   # a fresh warehouse on every run
con = duckdb.connect(WAREHOUSE)
for name, (query, _) in TABLES.items():
    con.execute(f"CREATE TABLE {name} AS {query}")

# Check 7: every table's row count equals its source files' row count.
print("Check")
counts = []
for name, (_, files) in TABLES.items():
    loaded = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
    counts.append({"table": name, "files": len(files), "source_rows": sum(source_rows(p) for p in files),
                   "table_rows": loaded})
con.close()
counts = pd.DataFrame(counts)
ok = (counts["source_rows"] == counts["table_rows"]).all()
print(f"{'PASS' if ok else 'FAIL'}  7 every raw_ table's row count equals its source files' row count")
print(counts.to_string(index=False))
