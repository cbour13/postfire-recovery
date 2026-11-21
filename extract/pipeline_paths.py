"""Where the Day 1 and Day 2 extraction scripts read their fire list and write
their outputs (docs/freeze.md).

With no PIPELINE_ variable set, every path is the one the scripts have always
used, under the project's data/ folder, docs/figures and extract/fires.csv,
so the 36-fire pipeline is unchanged. The external-test entry point
(run_external.py) sets
  PIPELINE_OUT    a run folder under data/results_external/: raw/, interim/,
                  figures/, checks/ and the raw warehouse go there;
  PIPELINE_FIRES  its fire list, in extract/fires.csv's columns.
The input layers (MTBS perimeters, CAL FIRE, FACTS, land ownership, PAD-US,
the California boundary) are always read from the project's data/external/,
and the approved FACTS code table from data/interim/; both are frozen inputs
and never written by a run.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def paths_for(env):
    out = env.get("PIPELINE_OUT")
    data = Path(out) if out else ROOT / "data"
    return {
        "FIRES_CSV": Path(env["PIPELINE_FIRES"]) if env.get("PIPELINE_FIRES") else ROOT / "extract" / "fires.csv",
        "RAW": data / "raw",
        "INTERIM": data / "interim",
        "RAW_WAREHOUSE": data / ("warehouse_raw.duckdb" if out else "warehouse.duckdb"),
        "BUILT_WAREHOUSE": data / "warehouse.duckdb",
        "FIGURES": data / "figures" if out else ROOT / "docs" / "figures",
        "SCENE_INTEGRITY_OUT": data / "checks" / "scene_integrity" if out else ROOT / "data" / "results_v2" / "scene_integrity",
        "EXTERNAL_LAYERS": ROOT / "data" / "external",
        "FACTS_CODES_CSV": ROOT / "data" / "interim" / "facts_management_codes.csv",
    }


_P = paths_for(os.environ)
FIRES_CSV = _P["FIRES_CSV"]
RAW = _P["RAW"]
INTERIM = _P["INTERIM"]
RAW_WAREHOUSE = _P["RAW_WAREHOUSE"]     # extract/load_raw.py's target
BUILT_WAREHOUSE = _P["BUILT_WAREHOUSE"]   # the built warehouse extract/scene_integrity.py reads
FIGURES = _P["FIGURES"]
SCENE_INTEGRITY_OUT = _P["SCENE_INTEGRITY_OUT"]
EXTERNAL_LAYERS = _P["EXTERNAL_LAYERS"]
FACTS_CODES_CSV = _P["FACTS_CODES_CSV"]

FIRES_TABLE_CSV = RAW / "fires_table.csv"
POINTS_CSV = RAW / "points.csv"
POINTS_GPKG = RAW / "points.gpkg"
LANDSAT_DIR = RAW / "landsat"
SCENES_DIR = RAW / "scenes"
WEATHER_DIR = RAW / "weather"
OWNERSHIP_CSV = RAW / "point_ownership.csv"
CORRECTED_PARQUET = RAW / "corrected" / "point_summer_corrected.parquet"
AREAS_GPKG = INTERIM / "sampling_areas.gpkg"
SUMMARY_CSV = INTERIM / "sampling_area_summary.csv"
CLASS_AREAS_CSV = INTERIM / "class_areas.csv"
