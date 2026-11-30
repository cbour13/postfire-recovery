"""Daily weather at each fire's centroid, from gridMET in Earth Engine.

Decided before any analysis result: gridMET ("IDAHO_EPSCOR/GRIDMET", about 4 km, daily)
instead of Open-Meteo, whose free tier counts each 36-year daily request as roughly 940
calls (limits 5,000 an hour and 10,000 a day), too many for 36 fires. Days run from
1990-10-01 to 2026-09-30, using gridMET's own dates.

The values are saved unchanged, one JSON file per fire: pr (precipitation, mm), tmmn and
tmmx (daily minimum and maximum temperature, kelvin). No daily mean temperature is
computed here; how to get one is decided in the warehouse build
(sql/staging/stg_weather_daily.sql).

Run from the project folder:  .venv/bin/python -I extract/weather.py

References (docs/references_checked.md):
  gridMET, Earth Engine IDAHO_EPSCOR/GRIDMET, daily precipitation and minimum and maximum
    temperature, 1990-10-01 to 2026-09-30: the cell at each fire's centroid read Nov 8, 2026;
    every cell touching each perimeter read Nov 16 to 17, 2026. Reference: Abatzoglou, J. T.
    (2013). Development of gridded surface meteorological data for ecological applications and
    modelling. International Journal of Climatology, 33(1), 121–131.
    https://doi.org/10.1002/joc.3413
"""

import json
import os
import time

import ee
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))   # python -I leaves it off the path
import pipeline_paths as pp  # noqa: E402  (where this run reads and writes; docs/freeze.md)

ee.Initialize(project="postfire-recovery-512320")

FIRES_TABLE = str(pp.FIRES_TABLE_CSV)
OUT_DIR = str(pp.WEATHER_DIR)
START, END = "1990-10-01", "2026-09-30"
BANDS = ["pr", "tmmn", "tmmx"]
BLOCK_YEARS = 4   # days are requested in blocks; all 36 years at once exceed Earth Engine's memory limit

gridmet = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET").select(BANDS)
scale = gridmet.first().projection().nominalScale().getInfo()   # gridMET's own grid, about 4 km
end_exclusive = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
fires = pd.read_csv(FIRES_TABLE)
os.makedirs(OUT_DIR, exist_ok=True)

# Each fire's centroid (centroid_lat and centroid_lon from fires_table.csv), read in
# consecutive date blocks that together cover START to END exactly once.
starts = pd.date_range(START, end_exclusive, freq=f"{BLOCK_YEARS}YS-OCT")
bounds = [(a.strftime("%Y-%m-%d"), min(b, pd.Timestamp(end_exclusive)).strftime("%Y-%m-%d"))
          for a, b in zip(starts, list(starts[1:]) + [pd.Timestamp(end_exclusive)]) if a < pd.Timestamp(end_exclusive)]
started = time.time()
requests = 0
for fire in fires.itertuples():
    point = ee.Geometry.Point([fire.centroid_lon, fire.centroid_lat])
    records = []
    for block_start, block_end in bounds:
        region = gridmet.filterDate(block_start, block_end).getRegion(point, scale).getInfo()
        records += [dict(zip(region[0], row)) for row in region[1:]]
        requests += 1
    with open(f"{OUT_DIR}/{fire.event_id}.json", "w") as f:
        json.dump(records, f)
    print(f"{fire.fire_name}: {len(records)} days")
runtime = time.time() - started

# Check 6: 36 files, each with every day from START to END, none empty.
print("\nCheck")
all_days = set(pd.date_range(START, END).strftime("%Y%m%d"))
problems = {}
for fire in fires.itertuples():
    with open(f"{OUT_DIR}/{fire.event_id}.json") as f:
        records = json.load(f)
    days = [r["id"] for r in records]
    missing = sorted(all_days - set(days))
    empty = [r["id"] for r in records if any(r.get(b) is None for b in BANDS)]
    if missing or empty or len(days) != len(set(days)):
        problems[fire.fire_name] = {"missing": missing[:5], "n_missing": len(missing), "empty": empty[:5],
                                    "n_empty": len(empty)}
files = len([f for f in os.listdir(OUT_DIR) if f.endswith(".json")])
print(f"{'PASS' if files == 36 and not problems else 'FAIL'}  6 weather: {files} JSON files, each covering every day "
      f"from {START} to {END} ({len(all_days)} days)  problems: {problems or 'none'}")
print(f"\ngridMET grid: {scale:.1f} m; Earth Engine: {requests} requests ({len(bounds)} date blocks per fire), "
      f"{runtime:.0f} s")
