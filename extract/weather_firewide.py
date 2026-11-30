"""Fire-wide daily weather for the rain model (section 5.5 of my written plan
for the second round of analysis, kept outside the repository;
docs/rain_model_spec.md, section 1).

For each fire: every gridMET cell whose square shares area with the fire's
perimeter, and that cell's daily precipitation (pr, mm) and minimum and
maximum temperature (tmmn, tmmx, kelvin) from 1990-10-01 to 2026-09-30. The
values are saved unchanged, one row per cell and day; the mean over a fire's
cells is taken later, in analysis/rain_measures.py. The centre-cell series of
extract/weather.py is not touched.

How the cells are found. gridMET's grid is read from Earth Engine (a
longitude and latitude grid of 1/24 degree cells). The perimeter
(data/interim/sampling_areas.gpkg, layer "perimeter") is moved to longitude
and latitude and every cell square in its bounding box is intersected with
it; a cell counts when the shared area is above zero.

How the values are read. One request per fire and date block asks for the
cells' centre points on gridMET's own grid, so each answer row is one cell on
one day. Blocks are at most four years, as in extract/weather.py, and shorter
for a fire with so many cells that a block would pass Earth Engine's limit of
1,048,576 values a request. A block that still fails on memory or size is
halved and retried. Temporary errors are retried with backoff and every
request has a 10-minute deadline. Each block is saved as it arrives, so a
stopped run resumes where it stopped.

Nothing is interpolated. A cell with no value on any day (a cell over the
sea, which gridMET masks) is left out and listed; a cell with a value missing
on some days only stops the run.

Usage: .venv/bin/python -I extract/weather_firewide.py [--fire NAME]

References (docs/references_checked.md):
  gridMET, Earth Engine IDAHO_EPSCOR/GRIDMET, daily precipitation and minimum and maximum
    temperature, 1990-10-01 to 2026-09-30: the cell at each fire's centroid read Nov 8, 2026;
    every cell touching each perimeter read Nov 16 to 17, 2026. Reference: Abatzoglou, J. T.
    (2013). Development of gridded surface meteorological data for ecological applications and
    modelling. International Journal of Climatology, 33(1), 121–131.
    https://doi.org/10.1002/joc.3413
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))

DATASET = "IDAHO_EPSCOR/GRIDMET"
BANDS = ("pr", "tmmn", "tmmx")
START, END = "1990-10-01", "2026-09-30"
BLOCK_DAYS = 1461                 # four years, the block length of extract/weather.py
MAX_VALUES = 1_000_000            # under getRegion's limit of 1,048,576 values a request
RETRIES = 4
REQUEST_DEADLINE_S = 600
EE_PROJECT = "postfire-recovery-512320"
TEMPORARY_ERRORS = ("internal error", "timed out", "too many concurrent", "too many requests",
                    "concurrency limit")
TOO_LARGE_ERRORS = ("memory limit", "too many values", "payload size", "response size")

PERIMETERS = ROOT / "data" / "interim" / "sampling_areas.gpkg"
FIRES_TABLE = ROOT / "data" / "raw" / "fires_table.csv"
OUT_DIR = ROOT / "data" / "raw" / "weather_firewide"
DAY = "%Y-%m-%d"


# ------------------------------------------------------------------ the grid
# A transform is Earth Engine's list [cell width, 0, left edge, 0, -cell height, top edge].

def cell_of(lon, lat, transform):
    """Column and row of the cell that holds a point."""
    width, _, left, _, height, top = transform
    return math.floor((lon - left) / width), math.floor((lat - top) / height)


def cell_square(col, row, transform):
    width, _, left, _, height, top = transform
    x0, x1 = left + col * width, left + (col + 1) * width
    y0, y1 = top + row * height, top + (row + 1) * height
    return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def cell_centre(col, row, transform):
    width, _, left, _, height, top = transform
    return left + (col + 0.5) * width, top + (row + 0.5) * height


def cells_for_polygon(polygon, transform):
    """Every (column, row) whose square shares area with the polygon, sorted."""
    minx, miny, maxx, maxy = polygon.bounds
    c0, r0 = cell_of(minx, maxy, transform)
    c1, r1 = cell_of(maxx, miny, transform)
    return sorted((c, r) for c in range(min(c0, c1), max(c0, c1) + 1)
                  for r in range(min(r0, r1), max(r0, r1) + 1)
                  if polygon.intersection(cell_square(c, r, transform)).area > 0)


# ----------------------------------------------------------------- the dates

def date_blocks(start, end, n_cells, max_values=MAX_VALUES, block_days=BLOCK_DAYS):
    """Consecutive (first day, day after the last) blocks covering start to
    end once, each short enough that cells x bands x days stays under
    max_values and never longer than block_days."""
    days = max(1, min(block_days, max_values // (n_cells * len(BANDS))))
    first, stop = pd.Timestamp(start), pd.Timestamp(end) + datetime.timedelta(days=1)
    blocks = []
    while first < stop:
        nxt = min(first + datetime.timedelta(days=days), stop)
        blocks.append((first.strftime(DAY), nxt.strftime(DAY)))
        first = nxt
    return blocks


def halve(start, end):
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    n = (b - a).days
    if n < 2:
        raise ValueError(f"a one-day block cannot be halved: {start}")
    mid = a + datetime.timedelta(days=n // 2)
    return [(a.strftime(DAY), mid.strftime(DAY)), (mid.strftime(DAY), b.strftime(DAY))]


# ------------------------------------------------------------------ the rows

def rows_from_region(region, transform):
    """A getRegion answer (a header row, then one row per cell and day) as a
    table: date, col, row and the three bands as they came."""
    table = pd.DataFrame(region[1:], columns=region[0])
    cells = [cell_of(lon, lat, transform) for lon, lat in zip(table["longitude"], table["latitude"])]
    out = pd.DataFrame({"date": pd.to_datetime(table["id"], format="%Y%m%d"),
                        "col": [c for c, _ in cells], "row": [r for _, r in cells]})
    for band in BANDS:
        out[band] = pd.to_numeric(table[band], errors="coerce").to_numpy()
    return out


def check_complete(rows, cells, days):
    """The rows of the cells that have data, and the list of cells with no
    value on any day. Raises when a cell was not asked for, a row is repeated
    or missing, or a cell has a value missing on some days only."""
    keys = list(zip(rows["col"], rows["row"]))
    unexpected = sorted(set(keys) - set(cells))
    if unexpected:
        raise ValueError(f"rows for cells that were not asked for: {unexpected[:5]}")
    if rows.duplicated(["col", "row", "date"]).any():
        raise ValueError("a cell and day appear twice")
    per_cell = rows.groupby(["col", "row"])["date"].nunique()
    short = [c for c in cells if per_cell.get(c, 0) != len(days)]
    if short or not set(rows["date"]) <= set(days):
        raise ValueError(f"cells without a row for every day: {short[:5]}")
    missing = rows[list(BANDS)].isna()
    any_missing = missing.any(axis=1).groupby([rows["col"], rows["row"]]).sum()
    all_missing = missing.all(axis=1).groupby([rows["col"], rows["row"]]).sum()
    no_data = sorted(c for c in cells if all_missing[c] == len(days))
    partly = sorted(c for c in cells if any_missing[c] > 0 and c not in no_data)
    if partly:
        raise ValueError(f"cells with a value missing on some days only: {partly[:5]}")
    keep = [k not in set(no_data) for k in keys]
    return rows[keep].reset_index(drop=True), no_data


# ------------------------------------------------------------- Earth Engine

def is_temporary(error):
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    return any(w in str(error).lower() for w in TEMPORARY_ERRORS)


def is_too_large(error):
    return any(w in str(error).lower() for w in TOO_LARGE_ERRORS)


def fetch(ee, collection, projection, centres, start, end, log):
    """One block's rows from Earth Engine; halves the block when the request
    is too large; retries temporary errors with backoff."""
    points = ee.Geometry.MultiPoint([list(c) for c in centres])
    for attempt in range(RETRIES):
        try:
            log["requests"] += 1
            return collection.filterDate(start, end).getRegion(points, crs=projection).getInfo()
        except (ee.EEException, TimeoutError, ConnectionError) as error:
            if is_too_large(error):
                log["halved"].append(f"{start} to {end}: {str(error)[:60]}")
                first, second = halve(start, end)
                a = fetch(ee, collection, projection, centres, *first, log)
                b = fetch(ee, collection, projection, centres, *second, log)
                return a + b[1:]
            if not is_temporary(error) or attempt == RETRIES - 1:
                raise
            log["retries"].append(f"{start} to {end}: {type(error).__name__} {str(error)[:60]}")
            time.sleep(10 * (attempt + 1))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export_fire(ee, collection, projection, transform, fire, polygon):
    """One fire: its cells, every block not yet on disk, then the whole
    record checked and saved as <event_id>.parquet."""
    event_id = fire["event_id"]
    cells = cells_for_polygon(polygon, transform)
    centres = [cell_centre(c, r, transform) for c, r in cells]
    parts = OUT_DIR / "parts" / event_id
    parts.mkdir(parents=True, exist_ok=True)
    log = {"requests": 0, "retries": [], "halved": []}
    blocks = date_blocks(START, END, len(cells))
    for start, end in blocks:
        part = parts / f"{start}_{end}.parquet"
        if part.exists():
            continue
        region = fetch(ee, collection, projection, centres, start, end, log)
        rows = rows_from_region(region, transform)
        tmp = part.with_suffix(".tmp")
        rows.to_parquet(tmp, index=False)
        tmp.rename(part)
    rows = pd.concat([pd.read_parquet(parts / f"{s}_{e}.parquet") for s, e in blocks], ignore_index=True)
    clean, no_data = check_complete(rows, cells, pd.date_range(START, END))
    where = {c: cell_centre(*c, transform) for c in cells}
    clean.insert(0, "event_id", event_id)
    clean["lon"] = [where[k][0] for k in zip(clean["col"], clean["row"])]
    clean["lat"] = [where[k][1] for k in zip(clean["col"], clean["row"])]
    clean = clean.sort_values(["col", "row", "date"], ignore_index=True)
    out = OUT_DIR / f"{event_id}.parquet"
    clean.to_parquet(out, index=False)
    area = polygon.area
    cell_rows = [{"event_id": event_id, "fire_name": fire["fire_name"], "col": c, "row": r,
                  "lon": where[(c, r)][0], "lat": where[(c, r)][1],
                  "share_of_perimeter": polygon.intersection(cell_square(c, r, transform)).area / area,
                  "has_data": (c, r) not in no_data} for c, r in cells]
    return {"event_id": event_id, "fire_name": fire["fire_name"], "cells": len(cells),
            "cells_with_data": len(cells) - len(no_data), "cells_without_data": len(no_data),
            "blocks": len(blocks), "rows": len(clean), "sha256": sha256_of(out), **log}, cell_rows


def main():
    import ee
    import geopandas as gpd

    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", help="one fire by name; default all 36")
    args = parser.parse_args()

    ee.Initialize(project=EE_PROJECT)
    ee.data.setDeadline(REQUEST_DEADLINE_S * 1000)
    collection = ee.ImageCollection(DATASET).select(list(BANDS))
    projection = collection.first().projection()
    info = projection.getInfo()
    transform = info["transform"]
    if "GEOGCS" not in info.get("wkt", "") and info.get("crs") != "EPSG:4326":
        raise ValueError(f"gridMET's grid is not in longitude and latitude: {info}")

    fires = pd.read_csv(FIRES_TABLE)
    perimeters = gpd.read_file(PERIMETERS, layer="perimeter").to_crs("EPSG:4326").set_index("event_id")
    if args.fire:
        fires = fires[fires["fire_name"] == args.fire]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    reports, cell_rows = [], []
    for fire in fires.to_dict("records"):
        t0 = time.time()
        report, cells = export_fire(ee, collection, projection, transform, fire,
                                    perimeters.loc[fire["event_id"], "geometry"])
        report["seconds"] = round(time.time() - t0, 1)
        reports.append(report)
        cell_rows += cells
        print(f"{fire['fire_name']}: {report['cells']} cells ({report['cells_without_data']} without data), "
              f"{report['requests']} requests, {report['seconds']} s, retries {len(report['retries'])}, "
              f"halved {len(report['halved'])}", flush=True)
    if not args.fire:
        pd.DataFrame(cell_rows).to_csv(OUT_DIR / "cells.csv", index=False)
        manifest = {"dataset": DATASET, "bands": list(BANDS), "start": START, "end": END,
                    "grid": info, "fires": reports,
                    "written": pd.Timestamp.now().isoformat(timespec="seconds")}
        (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(reports)} fires, {sum(r['requests'] for r in reports)} requests, "
          f"{time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
