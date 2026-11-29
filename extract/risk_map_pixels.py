"""Risk maps, Earth Engine side (Nov 25, 2026). New work added after the
results: nothing is refitted and no frozen file or existing result is touched;
everything is written under data/exports/risk_maps/work/.

For every 30 m MTBS pixel inside a fire's perimeter, the inputs the frozen
logistic on set A needs, made by the Earth Engine calls the sample points were
made with (extract/sample_points.py, ndvi_annual.py, scene_export.py). A map
pixel is an MTBS pixel: every stored burned point sits on an MTBS pixel centre
(EPSG:5070, 30 m).

  pixels     Two lists per fire, each fetched in bands of rows. The eligible
             pixels: the stored sampling image (severity_classes_image: MTBS
             classes 1 to 4 of the ignition year, never water) sampled over
             the burned sampling area (ee_region) at scale 30, as the points
             were drawn, with each pixel's centre (longitude, latitude) and
             its MTBS column and row (ee.Image.pixelCoordinates). The
             perimeter pixels: every pixel of the perimeter with its raw MTBS
             class (-1 where the mosaic has no value), whether it was never
             water, and its column and row; these are drawn "not assessed"
             when they get no prediction. A count request per list checks
             that the bands add up.
  inputs     Per chunk of 2,000 pixels: elevation, slope and aspect
             (ee.Terrain.products of SRTM) and NLCD land cover (2001 for older
             fires, 2016 for recent ones), each read with reduceRegions(first,
             scale 30), as sample_points.py read them.
  composites Per chunk and pre-fire summer (years -6 to -1): the summer
             median NDVI and NBR and the clear-scene counts, ndvi_annual.py's
             summer_image read with reduceRegions(first, scale 30).
  scenes     Per chunk, satellite and pre-fire summer (the satellites the
             stored medians used, scene_integrity.STORED): every clear scene's
             red, NIR and SWIR2 after scale and offset and QA_PIXEL,
             scene_export.py's per-scene reduceRegions(first, scale 30, crs
             EPSG:4326), without the Level-1 angle join (no adopted step uses
             the angles).
  Scenes are chosen as for the points, filterBounds on the points being
  sampled; here the chunk's pixels plus the fire's 2,000 stored points, so a
  stored point's pixel sees at least the scenes its point saw.

  precheck   The same three requests for one chunk made of the pixels of the
             fire's 1,000 stored burned points, so the check at the stored
             points (analysis/risk_maps.py) can run before the whole map is
             extracted.
  side       The faster route tested after the pilot (Christian, Nov 25,
             decision 5a): each pre-fire summer composite and each pre-fire
             scene downloaded once per fire with computePixels on the same
             30 m EPSG:4326 grid the point route reads, to be sampled locally
             and compared; only the comparison table is kept as a result.

Copied unchanged (tests/test_risk_maps.py compares the text): ee_region and
severity_classes_image from extract/sample_points.py, and sensors_for,
scene_indices, summer_scenes, count_or_zero, summer_image with SENSORS,
RED_ADJUST and NIR_ADJUST from extract/ndvi_annual.py. Both scripts run their
whole extraction when imported, so they cannot be imported here.

Restricted mode: 4 requests at a time, temporary errors retried (8 tries,
waiting 10, 20, ... s); every request's rows are saved as their own parquet
part, so a rerun skips what is on disk; every request is logged in
work/requests.csv with its time.

Usage (from the project folder):
  .venv/bin/python -I extract/risk_map_pixels.py --stage pixels|precheck|map|side [--fires NAME,NAME]

References (docs/references_checked.md): as extract/sample_points.py,
extract/ndvi_annual.py and extract/scene_export.py (MTBS annual burn severity
mosaics, JRC Global Surface Water, SRTM, NLCD 2019 release, Landsat Collection
2 Level-2, Google Earth Engine).
"""
import argparse
import json
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import harmonize as hz  # noqa: E402
import scene_export as se  # noqa: E402
import scene_integrity as si  # noqa: E402

OUT = ROOT / "data" / "exports" / "risk_maps"
WORK = OUT / "work"
EXTERNAL_RUN = ROOT / "data" / "results_external" / "external_test_2026-11-21"
PILOT = ["SHEEP COMPLEX", "HOLY", "CANOE", "HORSE"]
CHUNK = 2000                   # pixels per request, the size of every request of the point export
BAND_PIXELS = 25000            # pixels per band of a pixel list
PARALLEL_REQUESTS = 4          # restricted mode's concurrency limit
ATTEMPTS = 8                   # as extract/ndvi_annual.py (rule q fix, Nov 21)
REQUEST_DEADLINE_S = 600       # as extract/scene_export.py
MTBS_PIXEL_M = 30
MTBS_ORIGIN = (-2362425.0, 3267405.0)   # the mosaics' transform (EPSG:5070), read Nov 25 and checked in stage pixels
STORED_POINTS_PER_FIRE = 2000

# Constants the copied functions read, with the values of the scripts they come from.
CA_ALBERS = "EPSG:3310"
NLCD_YEAR = {"recent": "2016", "older": "2001"}
POINTS_PER_CLASS = 250
SENSORS = {
    "L5": {"collection": "LANDSAT/LT05/C02/T1_L2", "red": "SR_B3", "nir": "SR_B4", "swir2": "SR_B7", "adjust_ndvi": True},
    "L7": {"collection": "LANDSAT/LE07/C02/T1_L2", "red": "SR_B3", "nir": "SR_B4", "swir2": "SR_B7", "adjust_ndvi": True},
    "L8": {"collection": "LANDSAT/LC08/C02/T1_L2", "red": "SR_B4", "nir": "SR_B5", "swir2": "SR_B7", "adjust_ndvi": False},
    "L9": {"collection": "LANDSAT/LC09/C02/T1_L2", "red": "SR_B4", "nir": "SR_B5", "swir2": "SR_B7", "adjust_ndvi": False},
}
RED_ADJUST = (0.9047, 0.0061)
NIR_ADJUST = (0.8462, 0.0412)
simplified = []   # regions Earth Engine rejected as too complex, then simplified by 30 m
geodesic = []     # regions sent with geodesic edges because straight edges made them invalid
# Earth Engine objects, made in init() (the copied functions read them as globals).
severity_mosaics = nlcd = surface_water = not_water = terrain = None

_log_lock = threading.Lock()


# ------------------------------------------------------------------ pure parts
def check_out(path):
    """A path strictly inside data/exports/risk_maps/, resolved; anything else stops."""
    p = Path(path).resolve()
    if p == OUT.resolve() or OUT.resolve() not in p.parents:
        raise SystemExit(f"{p} is not inside {OUT}")
    return p


def prefire_summers(ignition_date):
    """Years -6 to -1 as calendar summers: year -1 is the last summer that
    ended before ignition (sql/staging/stg_point_summer.sql: the ignition
    year when the fire started after August 31, else the year before)."""
    d = pd.Timestamp(ignition_date)
    minus1 = d.year if d > pd.Timestamp(year=d.year, month=8, day=31) else d.year - 1
    return list(range(minus1 - 5, minus1 + 1))


def scene_tasks(summers):
    """(satellite, summer) requests for these summers: the satellites the
    stored summer medians were made from (scene_integrity.STORED)."""
    summers = list(summers)
    return [(sat, y) for sat, (lo, hi) in si.STORED.items() for y in summers if lo <= y <= hi]


def grid_index(x, y):
    """MTBS column and row from ee.Image.pixelCoordinates (pixel centres,
    in pixel units of the mosaic's projection)."""
    return np.floor(np.asarray(x, dtype=float)).astype(int), np.floor(np.asarray(y, dtype=float)).astype(int)


def pixel_id(event_id, row, col):
    return f"{event_id}_p{int(row):06d}_{int(col):06d}"


def chunks(items, size=CHUNK):
    items = list(items)
    return [items[i:i + size] for i in range(0, len(items), size)]


def row_bands(r_min, r_max, n):
    """n bands of rows r_min to r_max; the first is open below and the last
    open above, so every row falls in exactly one band."""
    rows = r_max - r_min + 1
    cuts = [r_min + (rows * k) // n for k in range(1, n)]
    edges = [None] + cuts + [None]
    return list(zip(edges[:-1], edges[1:]))


def side_grid_index(lon, lat, scale):
    """Column and row of the 30 m EPSG:4326 grid Earth Engine reads at scale
    30 (transform [s, 0, 0, 0, s, 0]: lines at multiples of s degrees)."""
    return (np.floor(np.asarray(lon, dtype=float) / scale).astype(int),
            np.floor(np.asarray(lat, dtype=float) / scale).astype(int))


def side_window_index(col, row, col0, row_top):
    """Image column and row of grid cells in a download window whose left
    edge is column col0 and whose top edge is the line row_top x s (rows of
    the image run southward)."""
    return np.asarray(col) - col0, row_top - 1 - np.asarray(row)


DOWNLOAD_BYTES = 30_000_000    # under the 32 MB the Earth Engine client documents for a download
DOWNLOAD_CELLS = 10_000        # the documented largest grid dimension


def strips(width, height, bytes_per_cell, budget=DOWNLOAD_BYTES, max_dim=DOWNLOAD_CELLS):
    """Tiles (col0, col1, row0, row1) of a width x height window, in window
    cells (rows from the top): columns cut every max_dim, then strips of whole
    rows of at most budget bytes and max_dim rows."""
    out = []
    for c0 in range(0, width, max_dim):
        c1 = min(width, c0 + max_dim)
        rows = max(1, min(max_dim, budget // ((c1 - c0) * bytes_per_cell)))
        for r0 in range(0, height, rows):
            out.append((c0, c1, r0, min(height, r0 + rows)))
    return out


def halve(tile):
    """A tile cut in two: by rows if it has more than one, else by columns."""
    c0, c1, r0, r1 = tile
    if r1 - r0 > 1:
        m = (r0 + r1) // 2
        return [(c0, c1, r0, m), (c0, c1, m, r1)]
    m = (c0 + c1) // 2
    return [(c0, m, r0, r1), (m, c1, r0, r1)]


def locate(i, j, tiles):
    """For window cells (column i, row j from the top): the tile holding each,
    and the cell's column and row inside that tile."""
    i, j = np.asarray(i), np.asarray(j)
    k = np.full(len(i), -1)
    for n, (c0, c1, r0, r1) in enumerate(tiles):
        k[(i >= c0) & (i < c1) & (j >= r0) & (j < r1)] = n
    if (k < 0).any():
        raise ValueError("a cell lies in no tile")
    t = np.asarray(tiles)
    return k, i - t[k, 0], j - t[k, 2]


# ------------------------------------------------------------------ fires and their stored files
def fire_sources():
    """Every pilot-eligible fire with where its stored files are: the 36
    training fires in data/, the 20 external fires in the external run."""
    import duckdb
    rows = []
    for sample, base, warehouse in [("training", ROOT / "data", ROOT / "data" / "warehouse.duckdb"),
                                    ("external", EXTERNAL_RUN, EXTERNAL_RUN / "warehouse.duckdb")]:
        con = duckdb.connect(str(warehouse), read_only=True)
        f = con.execute("""SELECT f.event_id, f.fire_name, CAST(f.ignition_date AS VARCHAR) AS ignition_date, a.acres,
                                  f.veg_group, f.fire_group
                           FROM stg_fires f JOIN raw_fires_table a USING (event_id) ORDER BY f.event_id""").df()
        con.close()
        f["sample"] = sample
        f["warehouse"] = str(warehouse)
        f["points_csv"] = str(base / "raw" / "points.csv")
        f["areas_gpkg"] = str(base / "interim" / "sampling_areas.gpkg")
        f["scenes_dir"] = str(base / "raw" / "scenes")
        f["landsat_dir"] = str(base / "raw" / "landsat")
        rows.append(f)
    out = pd.concat(rows, ignore_index=True)
    if not out["fire_name"].is_unique:
        raise SystemExit("a fire name appears in both samples")
    return out.set_index("fire_name", drop=False)


def stored_points(fire):
    pts = pd.read_csv(fire["points_csv"], float_precision="round_trip")
    return pts[pts["event_id"] == fire["event_id"]].reset_index(drop=True)


def areas_of(fire):
    """The fire's stored areas in EPSG:3310; a layer with no shape for the fire is empty."""
    out = {}
    for layer in ["perimeter", "prior_fire_area", "private_area", "burned_sampling_area"]:
        g = gpd.read_file(fire["areas_gpkg"], layer=layer).set_index("event_id").geometry
        shape = g.get(fire["event_id"])
        out[layer] = shapely.Polygon() if shape is None else shape
    if out["perimeter"].is_empty or out["burned_sampling_area"].is_empty:
        raise SystemExit(f"STOP: {fire['fire_name']} has no stored perimeter or burned sampling area")
    return out


def fire_dir(fire):
    return check_out(WORK / fire["event_id"])


# ------------------------------------------------------------------ copied from extract/sample_points.py
def ee_region(shape, label):
    """An Earth Engine region from a shape in EPSG:3310, sent as longitude/latitude.

    Edges stay straight in longitude/latitude (geodesic=False), unless reprojecting
    makes the shape invalid (two nearly touching rings can cross by under a metre);
    then it is sent with geodesic edges, which Earth Engine accepts, and noted. If Earth
    Engine rejects the shape as too complex, it is simplified by 30 m, noted, and sent again.
    """
    for tolerance in (None, 30):
        candidate = shape if tolerance is None else shape.simplify(tolerance, preserve_topology=True)
        lonlat = gpd.GeoSeries([candidate], crs=CA_ALBERS).to_crs("EPSG:4326").iloc[0]
        curved = not lonlat.is_valid
        region = ee.Geometry(json.loads(shapely.to_geojson(lonlat)), "EPSG:4326", curved)
        if curved and label not in geodesic:
            geodesic.append(label)
        try:
            region.area(1).getInfo()   # sends the shape once, so a rejection shows up here
        except ee.EEException as error:
            too_complex = any(w in str(error).lower() for w in ("payload", "too many", "too complex", "too large"))
            if tolerance is None and too_complex:
                continue
            raise
        if tolerance is not None:
            simplified.append(label)
        return region


def severity_classes_image(year):
    """MTBS severity for one year, classes 1 to 4 only, with water masked out.

    The mosaics carry a date but no study_area property, so the CONUS mosaic is picked
    by its image ID (mtbs_CONUS_<year>), as in build_older_candidates.py.
    """
    images = severity_mosaics.filterDate(f"{year}-01-01", f"{year + 1}-01-01").filter(
        ee.Filter.stringStartsWith("system:index", "mtbs_CONUS_"))
    ids = images.aggregate_array("system:index").getInfo()
    if ids != [f"mtbs_CONUS_{year}"]:
        raise ValueError(f"Expected one CONUS severity mosaic for {year}, found {ids}")
    severity = images.first().select("Severity")
    return severity.updateMask(severity.gte(1).And(severity.lte(4))).updateMask(not_water)


# ------------------------------------------------------------------ copied from extract/ndvi_annual.py
def sensors_for(summer):
    """Which sensors a summer's median is built from."""
    if summer <= 2011:
        return ["L5", "L7"]
    if summer == 2012:
        return ["L7"]
    return ["L8", "L9"] if summer >= 2022 else ["L8"]


def scene_indices(image, sensor, adjust=None):
    """NDVI and NBR for one scene, with cloudy pixels masked out.

    Reflectance is scaled (x 0.0000275, then -0.2), and pixels flagged in QA_PIXEL bits 1
    to 4 (dilated cloud, cirrus, cloud, cloud shadow) are masked. A pixel counts as clear
    only if red, NIR and SWIR2 are all present. NBR uses unadjusted reflectance; NDVI uses
    adjusted red and NIR for Landsat 5 and 7. `adjust` overrides that, for check 4 only.
    """
    spec = SENSORS[sensor]
    clear = image.select("QA_PIXEL").bitwiseAnd(0b11110).eq(0)
    refl = (image.select([spec["red"], spec["nir"], spec["swir2"]], ["red", "nir", "swir2"])
            .multiply(0.0000275).add(-0.2).updateMask(clear))
    refl = refl.updateMask(refl.mask().reduce(ee.Reducer.min()))
    red, nir = refl.select("red"), refl.select("nir")
    if spec["adjust_ndvi"] if adjust is None else adjust:
        red = red.multiply(RED_ADJUST[0]).add(RED_ADJUST[1])
        nir = nir.multiply(NIR_ADJUST[0]).add(NIR_ADJUST[1])
    ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
    nbr = refl.normalizedDifference(["nir", "swir2"]).rename("nbr")
    return ee.Image.cat([ndvi, nbr])


def summer_scenes(sensor, summer, region, adjust=None):
    """One sensor's scenes from June 1 to August 31 that touch the region, as NDVI and NBR."""
    return (ee.ImageCollection(SENSORS[sensor]["collection"]).filterBounds(region)
            .filterDate(f"{summer}-06-01", f"{summer}-09-01")
            .map(lambda image: scene_indices(image, sensor, adjust)))


def count_or_zero(collection, name):
    """Clear scenes per pixel; 0 when the sensor isn't used that summer or has no scenes."""
    if collection is None:
        return ee.Image.constant(0).rename(name)
    return ee.Image(ee.Algorithms.If(collection.size().gt(0), collection.select("nbr").count(),
                                     ee.Image.constant(0))).rename(name)


def summer_image(summer, region):
    """The summer's median NDVI and NBR over all clear scenes, the total clear-scene count and
    the count per sensor."""
    collections = {s: summer_scenes(s, summer, region) for s in sensors_for(summer)}
    merged = None
    for collection in collections.values():
        merged = collection if merged is None else merged.merge(collection)
    no_scenes = ee.Image.constant([0, 0]).rename(["ndvi", "nbr"]).updateMask(0)
    medians = ee.Image(ee.Algorithms.If(merged.size().gt(0), merged.median(), no_scenes)).select(["ndvi", "nbr"])
    counts = [count_or_zero(collections.get(s), f"n_{s.lower()}") for s in SENSORS]
    return medians.addBands(counts).addBands(count_or_zero(merged, "clear_scenes"))


# ------------------------------------------------------------------ Earth Engine
def init():
    """Initialize Earth Engine and make the objects the stored scripts made at
    their top level (sample_points.py lines 203 to 207)."""
    global severity_mosaics, nlcd, surface_water, not_water, terrain
    warnings.filterwarnings("ignore", message="Your project has exceeded its noncommercial compute quota")
    ee.Initialize(project=hz.EE_PROJECT)
    ee.data.setDeadline(REQUEST_DEADLINE_S * 1000)
    severity_mosaics = ee.ImageCollection("USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1")
    nlcd = ee.ImageCollection("USGS/NLCD_RELEASES/2019_REL/NLCD")
    surface_water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("max_extent")
    not_water = surface_water.unmask(0).neq(1)   # 1 where the pixel was never surface water
    terrain = ee.Terrain.products(ee.Image("USGS/SRTMGL1_003")).select(["elevation", "slope", "aspect"])


def request(fn, label):
    """fn() with the stored scripts' retry rule; returns (result, attempts)."""
    for attempt in range(ATTEMPTS):
        try:
            return fn(), attempt + 1
        except (ee.EEException, TimeoutError, ConnectionError) as error:
            if not se.is_temporary(error) or attempt == ATTEMPTS - 1:
                raise
            print(f"  retry {label}: {type(error).__name__} {str(error)[:80]}", flush=True)
            time.sleep(10 * (attempt + 1))


def log_request(fire, run, kind, part, started, seconds, attempts, rows):
    path = check_out(WORK / "requests.csv")
    row = pd.DataFrame([{"event_id": fire["event_id"], "fire_name": fire["fire_name"], "run": run, "kind": kind,
                         "part": part, "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
                         "seconds": round(seconds, 2), "attempts": attempts, "rows": rows}])
    with _log_lock:
        row.to_csv(path, mode="a", header=not path.exists(), index=False)


def run_parts(fire, run, tasks, workers=PARALLEL_REQUESTS):
    """tasks: (kind, part path, fn returning a DataFrame). Parts on disk are
    skipped; each finished part is saved at once and logged."""
    todo = [t for t in tasks if not Path(t[1]).exists()]
    print(f"{fire['fire_name']} {run}: {len(todo)} of {len(tasks)} request(s) to make", flush=True)
    started_all = time.time()

    def one(task):
        kind, part, fn = task
        started = time.time()
        table, attempts = request(fn, f"{fire['fire_name']} {Path(part).name}")
        Path(part).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(part).with_suffix(".tmp")
        table.to_parquet(tmp, index=False)
        tmp.rename(part)
        log_request(fire, run, kind, Path(part).name, started, time.time() - started, attempts, len(table))
        return part

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, t) for t in todo]
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} done, {(time.time() - started_all) / 60:.1f} min", flush=True)


def regions(fire, areas):
    """The perimeter and the burned sampling area as Earth Engine regions,
    made by ee_region as the points' were."""
    return {"perimeter": ee_region(areas["perimeter"], f"{fire['fire_name']} perimeter"),
            "burned_sampling_area": ee_region(areas["burned_sampling_area"], f"{fire['fire_name']} burned_sampling_area")}


def mtbs_year(fire):
    return int(fire["ignition_date"][:4])


def raw_severity(year):
    """The ignition year's CONUS mosaic band Severity as it is (the same image
    severity_classes_image masks)."""
    images = severity_mosaics.filterDate(f"{year}-01-01", f"{year + 1}-01-01").filter(
        ee.Filter.stringStartsWith("system:index", "mtbs_CONUS_"))
    return images.first().select("Severity")


def local_rows(shape_3310):
    """MTBS rows a shape spans (for splitting a list into bands only)."""
    minx, miny, maxx, maxy = gpd.GeoSeries([shape_3310], crs=CA_ALBERS).to_crs("EPSG:5070").total_bounds
    return int(np.floor((MTBS_ORIGIN[1] - maxy) / MTBS_PIXEL_M)), int(np.floor((MTBS_ORIGIN[1] - miny) / MTBS_PIXEL_M))


def pixel_lists(fire):
    """Stage pixels for one fire: the eligible and the perimeter pixel lists."""
    folder = fire_dir(fire) / "pixels"
    folder.mkdir(parents=True, exist_ok=True)
    areas = areas_of(fire)
    reg = regions(fire, areas)
    year = mtbs_year(fire)
    proj = raw_severity(year).projection()
    info = proj.getInfo()
    if info["crs"] != "EPSG:5070" or info["transform"] != [30, 0, MTBS_ORIGIN[0], 0, -30, MTBS_ORIGIN[1]]:
        raise SystemExit(f"STOP: the {year} mosaic's grid is {info}, not the one this code assumes")
    coords = ee.Image.pixelCoordinates(proj)
    eligible = severity_classes_image(year).addBands(coords)
    perimeter = raw_severity(year).unmask(-1).addBands(not_water.rename("not_water")).addBands(coords)
    tasks, sizes = [], {}
    for kind, image, region, shape, selectors, geometries in [
            ("eligible", eligible, reg["burned_sampling_area"], areas["burned_sampling_area"],
             ["Severity", "x", "y", "lon", "lat"], True),
            ("perimeter", perimeter, reg["perimeter"], areas["perimeter"], ["Severity", "not_water", "x", "y"], False)]:
        fc = image.sample(region=region, scale=30, geometries=geometries)
        if geometries:
            fc = fc.map(lambda f: f.set({"lon": f.geometry().coordinates().get(0),
                                         "lat": f.geometry().coordinates().get(1)}))
        r0, r1 = local_rows(shape)
        n = max(1, int(np.ceil(shape.area / 900 / BAND_PIXELS)))
        for b, (lo, hi) in enumerate(row_bands(r0, r1, n)):
            part = folder / f"{kind}_band{b:02d}.parquet"
            sub = fc
            if lo is not None:
                sub = sub.filter(ee.Filter.gte("y", lo))
            if hi is not None:
                sub = sub.filter(ee.Filter.lt("y", hi))

            def fetch(sub=sub, selectors=selectors):
                cols = sub.reduceColumns(ee.Reducer.toList().repeat(len(selectors)), selectors).getInfo()["list"]
                return pd.DataFrame(dict(zip(selectors, cols)))
            tasks.append((f"pixels_{kind}", part, fetch))
        size_part = folder / f"{kind}_count.parquet"
        tasks.append((f"pixels_{kind}_count", size_part, lambda fc=fc: pd.DataFrame({"count": [fc.size().getInfo()]})))
        sizes[kind] = size_part
    run_parts(fire, "pixels", tasks)
    meta = {"regions_simplified": list(simplified), "regions_geodesic": list(geodesic), "projection": info}
    (folder / "regions.json").write_text(json.dumps(meta, indent=1) + "\n")
    out = {}
    for kind in ("eligible", "perimeter"):
        table = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob(f"{kind}_band*.parquet"))], ignore_index=True)
        count = int(pd.read_parquet(sizes[kind])["count"].iloc[0])
        if len(table) != count:
            raise SystemExit(f"STOP: {fire['fire_name']} {kind}: the bands hold {len(table)} pixels, the list {count}")
        col, row = grid_index(table["x"], table["y"])
        table["col"], table["row"] = col, row
        table["point_id"] = [pixel_id(fire["event_id"], r, c) for r, c in zip(row, col)]
        if not table["point_id"].is_unique:
            raise SystemExit(f"STOP: {fire['fire_name']} {kind}: a pixel appears twice")
        out[kind] = table.sort_values("point_id").reset_index(drop=True)
        out[kind].to_parquet(folder / f"{kind}.parquet", index=False)
    print(f"{fire['fire_name']}: {len(out['eligible']):,} eligible pixels, {len(out['perimeter']):,} perimeter pixels",
          flush=True)
    return out


def features_of(pixels):
    return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lon, lat]), {"point_id": pid})
                                 for pid, lon, lat in zip(pixels["point_id"], pixels["lon"], pixels["lat"])])


def stored_features(fire):
    """The fire's 2,000 stored points as the point export uploaded them."""
    here = stored_points(fire)
    if len(here) != STORED_POINTS_PER_FIRE:
        raise SystemExit(f"STOP: {fire['fire_name']} has {len(here)} stored points, not {STORED_POINTS_PER_FIRE}")
    return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lon, lat]), {"point_id": pid})
                                 for pid, lon, lat in zip(here["point_id"], here["longitude"], here["latitude"])])


def inputs_rows(features, fire):
    """Terrain and land cover as sample_points.py read them (step 2-4)."""
    land_cover = nlcd.filter(ee.Filter.eq("system:index", NLCD_YEAR[fire["fire_group"]])).first().select("landcover")
    sampled = terrain.reduceRegions(features, ee.Reducer.first(), scale=30)
    sampled = land_cover.reduceRegions(sampled, ee.Reducer.first().setOutputs(["nlcd_class"]), scale=30)
    out = []
    for f in sampled.getInfo()["features"]:
        p = f["properties"]
        out.append({"point_id": p["point_id"], "elevation": p.get("elevation"), "slope": p.get("slope"),
                    "aspect": p.get("aspect"), "nlcd_class": p.get("nlcd_class")})
    return pd.DataFrame(out, columns=["point_id", "elevation", "slope", "aspect", "nlcd_class"])


def composite_rows(features, union, summer):
    """One summer's medians and counts as ndvi_annual.py's sample_summer reads them."""
    image = summer_image(summer, union)
    rows = []
    for feature in image.reduceRegions(features, ee.Reducer.first(), scale=30).getInfo()["features"]:
        p = feature["properties"]
        rows.append({"point_id": p["point_id"], "summer_year": summer, "ndvi": p.get("ndvi"), "nbr": p.get("nbr"),
                     **{c: p.get(c) or 0 for c in ["clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"]}})
    return pd.DataFrame(rows, columns=["point_id", "summer_year", "ndvi", "nbr", "clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"])


SCENE_SELECTORS = ["point_id", "red", "nir", "swir2", "QA_PIXEL", "scene", "index", "time"]


def scene_rows(features, union, satellite, summer, event_id):
    """Every clear scene at the pixels as scene_export.py's sample reads it,
    without the Level-1 angle join."""
    start, end = f"{summer}-06-01", f"{summer}-09-01"
    level2 = ee.ImageCollection(hz.SENSORS[satellite]["collection"]).filterBounds(union).filterDate(start, end)

    def prepare(image):
        image = ee.Image(image)
        refl = hz.scaled_reflectance(image, satellite)
        return (refl.addBands(image.select("QA_PIXEL"))
                .set({"scene": image.get("LANDSAT_PRODUCT_ID"), "index": image.get("system:index"),
                      "time": image.get("system:time_start")}))

    def per_scene(image):
        image = ee.Image(image)
        values = image.toDictionary(["scene", "index", "time"])
        return image.reduceRegions(features, ee.Reducer.first(), scale=se.SAMPLING_SCALE_M,
                                   crs=se.SAMPLING_CRS).map(lambda f: f.set(values))
    table = level2.map(prepare).map(per_scene).flatten().filter(ee.Filter.notNull(["red"]))
    cols = table.reduceColumns(ee.Reducer.toList().repeat(len(SCENE_SELECTORS)), SCENE_SELECTORS).getInfo()["list"]
    out = pd.DataFrame(dict(zip(SCENE_SELECTORS, cols)), columns=SCENE_SELECTORS)
    out = out.rename(columns={"QA_PIXEL": "qa_pixel", "time": "time_ms"})
    out.insert(1, "event_id", event_id)
    out.insert(2, "satellite", satellite)
    out.insert(3, "summer", int(summer))
    for c in ("red", "nir", "swir2"):
        out[c] = pd.to_numeric(out[c]).astype(float)
    out["qa_pixel"] = pd.to_numeric(out["qa_pixel"]).astype("Int64")
    out["time_ms"] = pd.to_numeric(out["time_ms"]).astype("Int64")
    for c in ("point_id", "event_id", "satellite", "scene", "index"):
        out[c] = out[c].astype("string")   # typed even when a request finds no clear scene
    return out


def extraction_tasks(fire, pixels, run):
    """inputs, composites and scenes for every chunk of these pixels."""
    folder = fire_dir(fire) / run
    union_stored = stored_features(fire)
    summers = prefire_summers(fire["ignition_date"])
    tasks = []
    for k, ids in enumerate(chunks(pixels["point_id"])):
        chunk = pixels.set_index("point_id").loc[ids].reset_index()
        tag = f"c{k:03d}"

        def feats(chunk=chunk):
            return features_of(chunk)
        tasks.append(("inputs", folder / f"inputs_{tag}.parquet", lambda f=feats: inputs_rows(f(), fire)))
        for y in summers:
            tasks.append(("composite", folder / f"composite_{tag}_{y}.parquet",
                          lambda f=feats, y=y: composite_rows(f(), f().merge(union_stored), y)))
        for sat, y in scene_tasks(summers):
            tasks.append(("scenes", folder / f"scenes_{tag}_{sat}_{y}.parquet",
                          lambda f=feats, sat=sat, y=y: scene_rows(f(), f().merge(union_stored), sat, y, fire["event_id"])))
    return tasks


def stored_pixels(fire, eligible):
    """The eligible pixels of the fire's 1,000 stored burned points, matched
    by MTBS column and row (the stored point's centre in EPSG:5070)."""
    pts = stored_points(fire)
    burned = pts[~pts["is_control"]].copy()
    if len(burned) != 4 * POINTS_PER_CLASS:
        raise SystemExit(f"STOP: {fire['fire_name']} has {len(burned)} stored burned points")
    xy = gpd.GeoSeries(gpd.points_from_xy(burned["longitude"], burned["latitude"]), crs="EPSG:4326").to_crs("EPSG:5070")
    burned["col"] = np.floor((xy.x.to_numpy() - MTBS_ORIGIN[0]) / MTBS_PIXEL_M).astype(int)
    burned["row"] = np.floor((MTBS_ORIGIN[1] - xy.y.to_numpy()) / MTBS_PIXEL_M).astype(int)
    m = burned.merge(eligible, on=["col", "row"], how="left", suffixes=("_stored", ""), validate="one_to_one")
    missing = m["point_id"].isna()
    if missing.any():
        raise SystemExit(f"STOP: {fire['fire_name']}: {int(missing.sum())} stored burned points have no eligible pixel, "
                         f"e.g. {m.loc[missing, 'point_id_stored'].iloc[0]}")
    return m


def precheck(fire):
    eligible = pd.read_parquet(fire_dir(fire) / "pixels" / "eligible.parquet")
    m = stored_pixels(fire, eligible)
    m[["point_id_stored", "point_id", "col", "row"]].to_parquet(fire_dir(fire) / "stored_pixels.parquet", index=False)
    run_parts(fire, "precheck", extraction_tasks(fire, m[["point_id", "lon", "lat"]].sort_values("point_id"), "precheck"))


def map_run(fire):
    eligible = pd.read_parquet(fire_dir(fire) / "pixels" / "eligible.parquet")
    run_parts(fire, "map", extraction_tasks(fire, eligible[["point_id", "lon", "lat"]], "map"))


# ------------------------------------------------------------------ side test: the faster route
SIDE_SCALE = 0.00026949458523585647    # EPSG:4326 at 30 m, ee.Projection("EPSG:4326").atScale(30), read Nov 25


def side_window(pixels):
    """The download window over a fire's eligible pixels on the side grid."""
    col, row = side_grid_index(pixels["lon"], pixels["lat"], SIDE_SCALE)
    return {"col0": int(col.min()), "row_top": int(row.max()) + 1,
            "width": int(col.max() - col.min() + 1), "height": int(row.max() - row.min() + 1)}


def side_grid(window):
    return {"dimensions": {"width": window["width"], "height": window["height"]},
            "affineTransform": {"scaleX": SIDE_SCALE, "shearX": 0, "translateX": window["col0"] * SIDE_SCALE,
                                "shearY": 0, "scaleY": -SIDE_SCALE, "translateY": window["row_top"] * SIDE_SCALE},
            "crsCode": "EPSG:4326"}


def side_download(image, window):
    arr = ee.data.computePixels({"expression": image, "fileFormat": "NUMPY_NDARRAY", "grid": side_grid(window)})
    return arr


def side_run(fire):
    """Composites and scenes of the pre-fire summers, downloaded once per fire."""
    folder = fire_dir(fire) / "side"
    folder.mkdir(parents=True, exist_ok=True)
    eligible = pd.read_parquet(fire_dir(fire) / "pixels" / "eligible.parquet")
    window = side_window(eligible)
    (folder / "window.json").write_text(json.dumps(window) + "\n")
    region = regions(fire, areas_of(fire))["burned_sampling_area"]
    # filterBounds of the composites: the burned region. (Merging it with the
    # stored points failed on Nov 25: "Collection.geometry: ... specify a
    # non-zero error margin"; scenes touching only the control points, 1 to
    # 5 km outside, cannot cover a pixel inside, and the scene comparison
    # would show it.)
    union = ee.FeatureCollection([ee.Feature(region)])
    summers = prefire_summers(fire["ignition_date"])

    def to_frame(arr, names):
        return pd.DataFrame({n: arr[n].ravel() for n in names})

    tasks = []
    for y in summers:
        def composite(y=y):
            img = summer_image(y, union)
            bands = ["ndvi", "nbr", "n_l5", "n_l7", "n_l8", "n_l9", "clear_scenes"]
            out = ee.Image.cat([img.select(["ndvi", "nbr"]).unmask(-9999, False),
                                img.select(bands[2:]).unmask(0, False),
                                img.select("nbr").mask().gt(0).rename("nbr_valid").unmask(0, False),
                                img.select("ndvi").mask().gt(0).rename("ndvi_valid").unmask(0, False)]).toDouble()
            return to_frame(side_download(out, window), bands + ["nbr_valid", "ndvi_valid"])
        tasks.append(("side_composite", folder / f"composite_{y}.parquet", composite))
    for sat, y in scene_tasks(summers):
        def listing(sat=sat, y=y):
            coll = ee.ImageCollection(hz.SENSORS[sat]["collection"]).filterBounds(region).filterDate(f"{y}-06-01", f"{y}-09-01")
            ids = coll.aggregate_array("system:index").getInfo()
            return pd.DataFrame({"satellite": sat, "summer": y, "index": ids})
        tasks.append(("side_listing", folder / f"list_{sat}_{y}.parquet", listing))
    run_parts(fire, "side", tasks)
    scene_tasks_ = []
    for p in sorted(folder.glob("list_*.parquet")):
        lst = pd.read_parquet(p)
        for r in lst.itertuples():
            spec = hz.SENSORS[r.satellite]

            def scene(r=r, spec=spec):
                im = ee.Image(f"{spec['collection']}/{r.index}")
                refl = hz.scaled_reflectance(im, r.satellite)
                out = ee.Image.cat([im.select([spec["red"], spec["nir"], spec["swir2"]], ["red", "nir", "swir2"]).unmask(0, False),
                                    im.select("QA_PIXEL").unmask(0, False),
                                    refl.select("red").mask().gt(0).rename("valid").unmask(0, False)]).toInt32()
                return to_frame(side_download(out, window), ["red", "nir", "swir2", "QA_PIXEL", "valid"])
            scene_tasks_.append(("side_scene", folder / f"scene_{r.satellite}_{r.summer}_{r.index}.parquet", scene))
    run_parts(fire, "side", scene_tasks_)


# ------------------------------------------------------------------ all 56 fires: the faster route (Nov 26)
COMPOSITE_BANDS = ["ndvi", "nbr", "n_l5", "n_l7", "n_l8", "n_l9", "clear_scenes", "nbr_valid", "ndvi_valid"]
SCENE_BANDS = ["red", "nir", "swir2", "QA_PIXEL", "valid"]
BYTES = {"composite": 8 * len(COMPOSITE_BANDS), "scene": 4 * len(SCENE_BANDS)}   # toDouble and toInt32, as side-tested
_downloads = {"count": 0, "halved": 0}
_count_lock = threading.Lock()


def too_large(error):
    text = str(error).lower()
    return any(w in text for w in ("request size", "must be less than or equal to", "too large", "exceeds"))


def tiled_download(image, window, bytes_per_cell, names, label):
    """The window downloaded in strips (strips(); a strip Earth Engine refuses
    as too large is halved and asked again), each strip with the retry rule.
    Returns {tile: structured array}; nothing is written to disk."""
    queue, arrays = list(strips(window["width"], window["height"], bytes_per_cell)), {}
    while queue:
        tile = queue.pop(0)
        c0, c1, r0, r1 = tile
        sub = {"col0": window["col0"] + c0, "row_top": window["row_top"] - r0, "width": c1 - c0, "height": r1 - r0}
        try:
            arr, _ = request(lambda sub=sub: side_download(image, sub), f"{label} tile {tile}")
        except ee.EEException as error:
            if too_large(error) and (c1 - c0 > 1 or r1 - r0 > 1):
                queue = halve(tile) + queue
                with _count_lock:
                    _downloads["halved"] += 1
                continue
            raise
        with _count_lock:
            _downloads["count"] += 1
        if arr.shape != (r1 - r0, c1 - c0):
            raise SystemExit(f"STOP: {label}: a strip came back {arr.shape}, not {(r1 - r0, c1 - c0)}")
        arrays[tile] = {n: np.asarray(arr[n]) for n in names}
    return arrays


def sample_tiles(arrays, i, j):
    """Values at window cells (column i, row j from the top) from strips."""
    tiles = list(arrays)
    k, li, lj = locate(i, j, tiles)
    names = list(arrays[tiles[0]])
    out = {n: np.empty(len(i), dtype=arrays[tiles[0]][n].dtype) for n in names}
    for n_t, t in enumerate(tiles):
        sel = k == n_t
        for n in names:
            out[n][sel] = arrays[t][n][lj[sel], li[sel]]
    return out


def composite_table(values, point_id, summer):
    """A composite's sampled values in the point route's composite layout."""
    return pd.DataFrame({
        "point_id": point_id, "summer_year": int(summer),
        "ndvi": np.where(values["ndvi_valid"] > 0, values["ndvi"], np.nan),
        "nbr": np.where(values["nbr_valid"] > 0, values["nbr"], np.nan),
        **{k: values[k].astype(np.int64) for k in ["clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"]}})


def scene_table(values, point_id, satellite, summer, index):
    """A scene's clear rows at the pixels; bands scaled as Earth Engine scales
    them (x 0.0000275, then -0.2, in double precision)."""
    ok = values["valid"] > 0
    out = pd.DataFrame({"point_id": pd.array(np.asarray(point_id)[ok], dtype="string"),
                        "satellite": pd.array([satellite] * int(ok.sum()), dtype="string"),
                        "summer": np.full(int(ok.sum()), int(summer), dtype=np.int64),
                        "index": pd.array([index] * int(ok.sum()), dtype="string"),
                        **{b: values[b][ok].astype(float) * 0.0000275 + (-0.2) for b in ("red", "nir", "swir2")},
                        "qa_pixel": values["QA_PIXEL"][ok].astype(np.int64)})
    return out


def _copy_once(src, dst):
    import shutil
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def full_run(fire):
    """All 56 fires (Nov 26): pixel lists and inputs on the pilot's route,
    composites and scenes on the faster route, sampled at the eligible
    pixels. The four pilot fires reuse what is on disk."""
    folder = fire_dir(fire)
    run = folder / "full"
    run.mkdir(parents=True, exist_ok=True)
    pilot = fire["fire_name"] in PILOT
    if not ((folder / "pixels" / "eligible.parquet").exists() and (folder / "pixels" / "perimeter.parquet").exists()):
        pixel_lists(fire)
    eligible = pd.read_parquet(folder / "pixels" / "eligible.parquet")
    if not (folder / "stored_pixels.parquet").exists():
        m = stored_pixels(fire, eligible)
        m[["point_id_stored", "point_id", "col", "row"]].to_parquet(folder / "stored_pixels.parquet", index=False)
    # terrain and land cover, per chunk of 2,000 pixels (the pilot's own parts reused)
    tasks = []
    for k, ids in enumerate(chunks(eligible["point_id"])):
        part = run / f"inputs_c{k:03d}.parquet"
        _copy_once(folder / "map" / part.name, part)
        chunk = eligible.set_index("point_id").loc[ids].reset_index()
        tasks.append(("inputs", part, lambda chunk=chunk: inputs_rows(features_of(chunk), fire)))
    run_parts(fire, "full", tasks)
    # the faster route
    window = side_window(eligible)
    if pilot:
        saved = json.loads((folder / "side" / "window.json").read_text())
        if saved != window:
            raise SystemExit(f"STOP: {fire['fire_name']}: the side test's window differs from today's")
    (run / "window.json").write_text(json.dumps(window) + "\n")
    col, row = side_grid_index(eligible["lon"], eligible["lat"], SIDE_SCALE)
    i, j = side_window_index(col, row, window["col0"], window["row_top"])
    if (i < 0).any() or (j < 0).any() or (i >= window["width"]).any() or (j >= window["height"]).any():
        raise SystemExit("STOP: a pixel lies outside the download window")
    ids = eligible["point_id"].to_numpy()
    summers = prefire_summers(fire["ignition_date"])
    region = None if pilot else regions(fire, areas_of(fire))["burned_sampling_area"]
    union = None if pilot else ee.FeatureCollection([ee.Feature(region)])   # as the side test (Nov 25 note)

    def from_disk(path, names):
        flat = j * window["width"] + i
        frame = pd.read_parquet(path).iloc[flat]
        return {n: frame[n].to_numpy() for n in names}

    tasks = []
    for y in summers:
        def composite(y=y):
            if pilot:
                values = from_disk(folder / "side" / f"composite_{y}.parquet", COMPOSITE_BANDS)
            else:
                img = summer_image(y, union)
                out = ee.Image.cat([img.select(["ndvi", "nbr"]).unmask(-9999, False),
                                    img.select(COMPOSITE_BANDS[2:7]).unmask(0, False),
                                    img.select("nbr").mask().gt(0).rename("nbr_valid").unmask(0, False),
                                    img.select("ndvi").mask().gt(0).rename("ndvi_valid").unmask(0, False)]).toDouble()
                values = sample_tiles(tiled_download(out, window, BYTES["composite"], COMPOSITE_BANDS,
                                                     f"{fire['fire_name']} composite {y}"), i, j)
            return composite_table(values, ids, y)
        tasks.append(("full_composite", run / f"composite_{y}.parquet", composite))
    for sat, y in scene_tasks(summers):
        part = run / f"list_{sat}_{y}.parquet"
        if pilot:
            _copy_once(folder / "side" / part.name, part)

        def listing(sat=sat, y=y):
            coll = ee.ImageCollection(hz.SENSORS[sat]["collection"]).filterBounds(region).filterDate(f"{y}-06-01", f"{y}-09-01")
            return pd.DataFrame({"satellite": sat, "summer": y, "index": coll.aggregate_array("system:index").getInfo()})
        tasks.append(("full_listing", part, listing))
    run_parts(fire, "full", tasks)
    scene_list = pd.concat([pd.read_parquet(p) for p in sorted(run.glob("list_*.parquet"))], ignore_index=True)
    tasks = []
    for r in scene_list.itertuples():
        spec = hz.SENSORS[r.satellite]

        def scene(r=r, spec=spec):
            if pilot:
                values = from_disk(folder / "side" / f"scene_{r.satellite}_{r.summer}_{r.index}.parquet", SCENE_BANDS)
            else:
                im = ee.Image(f"{spec['collection']}/{r.index}")
                refl = hz.scaled_reflectance(im, r.satellite)
                out = ee.Image.cat([im.select([spec["red"], spec["nir"], spec["swir2"]], ["red", "nir", "swir2"]).unmask(0, False),
                                    im.select("QA_PIXEL").unmask(0, False),
                                    refl.select("red").mask().gt(0).rename("valid").unmask(0, False)]).toInt32()
                values = sample_tiles(tiled_download(out, window, BYTES["scene"], SCENE_BANDS,
                                                     f"{fire['fire_name']} {r.index}"), i, j)
            return scene_table(values, ids, r.satellite, r.summer, r.index)
        tasks.append(("full_scene", run / f"scenes_{r.satellite}_{r.summer}_{r.index}.parquet", scene))
    run_parts(fire, "full", tasks)
    done = {"eligible_pixels": int(len(eligible)), "window": window, "scenes": int(len(scene_list)),
            "strips": {"composite": len(strips(window["width"], window["height"], BYTES["composite"])),
                       "scene": len(strips(window["width"], window["height"], BYTES["scene"]))},
            "downloads_this_process": dict(_downloads), "pilot_reused_from_disk": pilot,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (run / "extraction_done.json").write_text(json.dumps(done, indent=1) + "\n")
    print(f"{fire['fire_name']}: extraction done ({len(scene_list)} scenes, strips {done['strips']})", flush=True)


def fires_in_order(sources):
    """The 56 fires: the pilot's four first, then the rest by perimeter area, smallest first."""
    area = {}
    for f in sources.itertuples():
        g = gpd.read_file(f.areas_gpkg, layer="perimeter").set_index("event_id").geometry
        area[f.fire_name] = float(g[f.event_id].area)
    rest = sorted((n for n in sources.index if n not in PILOT), key=lambda n: area[n])
    return PILOT + rest


# ------------------------------------------------------------------ main
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["pixels", "precheck", "map", "side", "full"])
    parser.add_argument("--fires", default=None, help="names, comma-separated; default: the pilot (all 56 for full)")
    parser.add_argument("--workers", type=int, default=PARALLEL_REQUESTS)
    args = parser.parse_args(argv)
    sources = fire_sources()
    if args.fires:
        names = [n.strip() for n in args.fires.split(",")]
    else:
        names = fires_in_order(sources) if args.stage == "full" else list(PILOT)
    unknown = [n for n in names if n not in sources.index]
    if unknown:
        raise SystemExit(f"unknown fire(s): {unknown}")
    init()
    WORK.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for name in names:
        fire = sources.loc[name].to_dict()
        t0 = time.time()
        if args.stage == "pixels":
            pixel_lists(fire)
        elif args.stage == "precheck":
            precheck(fire)
        elif args.stage == "map":
            map_run(fire)
        elif args.stage == "full":
            if (fire_dir(fire) / "full" / "extraction_done.json").exists():
                print(f"{name}: extraction already done, skipped", flush=True)
                continue
            full_run(fire)
        else:
            side_run(fire)
        stages = check_out(WORK / "stages.csv")
        pd.DataFrame([{"stage": args.stage, "fire_name": name, "event_id": fire["event_id"],
                       "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
                       "seconds": round(time.time() - t0, 1)}]).to_csv(stages, mode="a", header=not stages.exists(), index=False)
    print(f"stage {args.stage} done in {(time.time() - started) / 60:.1f} min; regions simplified: {simplified or 'none'}; "
          f"geodesic: {geodesic or 'none'}", flush=True)


if __name__ == "__main__":
    main()
