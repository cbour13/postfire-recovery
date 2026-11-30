"""Every clear scene of Landsat 5, 7, 8 and 9 at every sample point (section 4 of
the amendment to my written plan for the second round of analysis, kept outside
the repository): the scene-level export that replaces the one in section 5.3 of
that plan.

For each fire, each summer 1995 to 2026 (June 1 to August 31) and each
satellite that flew (Landsat 5 1995 to 2011, 7 1999 to 2023, 8 2013 to 2026,
9 2022 to 2026), every Collection 2 Level-2 scene is sampled at the fire's
2,000 points with reduceRegions(first, scale 30), the call the original
export used for its composites, so the same pixel is read. A row is kept
where the pixel is clear by the original rule (QA_PIXEL bits 1 to 4 zero and
red, NIR and SWIR2 all present; extract/harmonize.scaled_reflectance) and
holds: the point, the scene (LANDSAT_PRODUCT_ID and system:index), its date
and time, the satellite, red, NIR and SWIR2 after the Collection 2 scale and
offset (x 0.0000275 - 0.2) with no other adjustment, QA_PIXEL, and the
geometry Roy et al. (2016) need: the per-pixel solar zenith and azimuth and
view zenith and azimuth from the Level-1 Tier 1 product of the same
acquisition (bands SZA, SAA, VZA, VAA, hundredths of a degree; joined on
system:index inside the request) plus the scene-centre SUN_ELEVATION and
SUN_AZIMUTH properties. On every scene the mean per-pixel solar zenith at the
points is compared with 90 minus the scene-centre sun elevation; a gap over
1.5 degrees flags the scene (angle_report).

Restricted mode: one request per (fire, satellite, summer), 4 at a time,
retried with backoff on temporary errors; each request's rows are saved as
their own parquet part under data/raw/scenes/<event_id>/, so a rerun skips
what is on disk; a per-fire manifest.json records SHA-256 and row counts.
Nothing is interpolated.

Run from the project folder:
    .venv/bin/python -I extract/scene_export.py --fire WITCH        (one fire)
    .venv/bin/python -I extract/scene_export.py --all

References (docs/references_checked.md):
  U.S. Geological Survey. Landsat Collection 2 Level-2 Science Products, Tier 1, Landsat 5, 7,
    8 and 9 (Earth Engine LANDSAT/LT05/C02/T1_L2, LANDSAT/LE07/C02/T1_L2,
    LANDSAT/LC08/C02/T1_L2, LANDSAT/LC09/C02/T1_L2), and Collection 2 Level-1 Tier 1 angle bands
    (LANDSAT/LT05/C02/T1, LANDSAT/LE07/C02/T1, LANDSAT/LC08/C02/T1, LANDSAT/LC09/C02/T1). Read
    Nov 8 to 16, 2026: summer composites Nov 8, per-satellite pairs for the calibration and
    checks Nov 10 to 12, every clear scene with its angles Nov 13 to 16. Scale and offset from
    https://usgs.gov/faqs/how-do-i-use-scale-factor-landsat-level-2-science-products. Product
    guides: Landsat 4-7 Collection 2 Level 2 Science Product Guide; Landsat 8-9 Collection 2
    Level 2 Science Product Guide.
  Google Earth Engine. Reference: Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S.,
    Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for
    everyone. Remote Sensing of Environment, 202, 18–27.
    https://doi.org/10.1016/j.rse.2017.06.031
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harmonization_check as hc  # noqa: E402
import pipeline_paths as pp  # noqa: E402  (where this run reads and writes; docs/freeze.md)
import harmonize as hz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POINTS_CSV = pp.POINTS_CSV
OUT_DIR = pp.SCENES_DIR
FIRST_SUMMER, LAST_SUMMER = 1995, 2026
SUMMERS = {"L5": (1995, 2011), "L7": (1999, 2023), "L8": (2013, 2026), "L9": (2022, 2026)}
LEVEL1 = {"L5": "LANDSAT/LT05/C02/T1", "L7": "LANDSAT/LE07/C02/T1",
          "L8": "LANDSAT/LC08/C02/T1", "L9": "LANDSAT/LC09/C02/T1"}
ANGLES = ("SZA", "SAA", "VZA", "VAA")
# The original export reduced a summer composite with reduceRegions(scale=30)
# and no crs; a composite carries Earth Engine's default geographic
# projection, so every scene was resampled (nearest neighbour) onto a 30 m
# EPSG:4326 grid before the median. Reading each scene on that same grid is
# what reproduces the stored medians (the first WITCH run, on native pixels,
# failed the integrity check, extract/scene_integrity.py, on 20% of point-summers
# with equal clear counts).
SAMPLING_CRS, SAMPLING_SCALE_M = "EPSG:4326", 30
ANGLE_SCALE = 0.01            # the Level-1 angle bands are hundredths of a degree (checked per scene)
ANGLE_LIMIT_DEG = 1.5
QA_CLEAR_MASK = 0b11110       # dilated cloud, cirrus, cloud, cloud shadow
SCALE, OFFSET = 0.0000275, -0.2
PARALLEL_REQUESTS = 4
RETRIES = 4
# A request that has not answered in 10 minutes is abandoned and retried (a
# normal one takes seconds). Without a deadline a connection that dies while
# the machine sleeps never returns: an earlier run hung that way for two days.
REQUEST_DEADLINE_S = 600
COLUMNS = ["point_id", "event_id", "satellite", "summer", "scene", "index", "date", "time_ms",
           "red", "nir", "swir2", "qa_pixel", "sza", "saa", "vza", "vaa",
           "sun_elevation", "sun_azimuth", "l1_joined"]
retries = []


# ------------------------------------------------------------------ pure parts
def fire_tasks(first_summer=FIRST_SUMMER, last_summer=LAST_SUMMER):
    """(satellite, summer) requests for one fire: every summer in the fire's
    window that the satellite flew."""
    tasks = []
    for satellite, (lo, hi) in SUMMERS.items():
        for summer in range(max(lo, first_summer), min(hi, last_summer) + 1):
            tasks.append((satellite, summer))
    return tasks


def clear_from_qa(qa):
    return (int(qa) & QA_CLEAR_MASK) == 0


def nbr_valid(nir, swir2):
    """Earth Engine's normalizedDifference masks a pixel where either input
    band is negative (API reference, read Nov 14), so the original export's
    NBR medians and its clear-scene counts (taken from the NBR band) left such
    scenes out, while its NDVI, computed with plain arithmetic, kept them.
    Every NBR median and clear count here follows the same rule."""
    return (np.asarray(nir, dtype=float) >= 0) & (np.asarray(swir2, dtype=float) >= 0)


def scaled(dn):
    return dn * SCALE + OFFSET


def angle_degrees(raw):
    return raw * ANGLE_SCALE


def angle_check(sza_mean_raw, sun_elevation, limit=ANGLE_LIMIT_DEG):
    """Gap between the points' mean solar zenith and 90 minus the scene-centre
    sun elevation, and whether it is within the limit."""
    diff = float(abs(angle_degrees(sza_mean_raw) - (90.0 - sun_elevation)))
    return diff, diff <= limit


def is_temporary(error):
    """Whether a failed request is worth retrying: a timeout or dropped
    connection, or one of Earth Engine's temporary errors by its wording."""
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    return any(w in str(error).lower() for w in hc.TEMPORARY_ERRORS)


def part_name(satellite, summer):
    return f"{satellite}_{summer}.parquet"


def pending(tasks, folder):
    folder = Path(folder)
    return [t for t in tasks if not (folder / part_name(*t)).exists()]


def rows_from_features(features, satellite, summer, event_id):
    """The table of one request from Earth Engine's feature list."""
    rows = []
    for f in features:
        p = f["properties"]
        rows.append({"point_id": p["point_id"], "event_id": event_id, "satellite": satellite, "summer": int(summer),
                     "scene": p.get("scene"), "index": p.get("index"), "time_ms": p.get("time"),
                     "red": p.get("red"), "nir": p.get("nir"), "swir2": p.get("swir2"), "qa_pixel": p.get("QA_PIXEL"),
                     "sza": p.get("SZA"), "saa": p.get("SAA"), "vza": p.get("VZA"), "vaa": p.get("VAA"),
                     "sun_elevation": p.get("sun_elevation"), "sun_azimuth": p.get("sun_azimuth"),
                     "l1_joined": int(p.get("l1_joined") or 0)})
    table = pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "date"])
    table["date"] = pd.to_datetime(table["time_ms"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    for c in ("red", "nir", "swir2", "sza", "saa", "vza", "vaa", "sun_elevation", "sun_azimuth"):
        table[c] = pd.to_numeric(table[c], errors="coerce").astype(float)
    table["qa_pixel"] = pd.to_numeric(table["qa_pixel"], errors="coerce").astype("Int64")
    table["time_ms"] = pd.to_numeric(table["time_ms"], errors="coerce").astype("Int64")
    return table[COLUMNS]


def angle_report(table):
    """Per scene: the points' mean solar zenith against the scene centre's, the
    angle join rate and the flag."""
    if not len(table):
        return pd.DataFrame(columns=["satellite", "summer", "scene", "rows", "joined", "sza_mean_deg",
                                     "centre_sza_deg", "diff_deg", "flagged"])
    rows = []
    for (satellite, summer, scene), g in table.groupby(["satellite", "summer", "scene"], sort=True):
        joined = g["sza"].notna()
        sun_elevation = g["sun_elevation"].iloc[0]
        if joined.any() and pd.notna(sun_elevation):
            diff, ok = angle_check(g.loc[joined, "sza"].mean(), sun_elevation)
        else:
            diff, ok = np.nan, False
        rows.append({"satellite": satellite, "summer": summer, "scene": scene, "rows": len(g),
                     "joined": int(joined.sum()), "sza_mean_deg": angle_degrees(g.loc[joined, "sza"].mean()) if joined.any() else np.nan,
                     "centre_sza_deg": 90.0 - sun_elevation if pd.notna(sun_elevation) else np.nan,
                     "diff_deg": diff, "flagged": not ok})
    return pd.DataFrame(rows)


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ Earth Engine
def scene_collection(ee, satellite, summer, features):
    """The satellite's Level-2 scenes touching the points that summer, each with
    scaled clear reflectance, QA_PIXEL and the Level-1 angle bands of the same
    acquisition (joined on system:index; absent angles stay masked)."""
    start, end = f"{summer}-06-01", f"{summer}-09-01"
    level2 = ee.ImageCollection(hz.SENSORS[satellite]["collection"]).filterBounds(features).filterDate(start, end)
    level1 = ee.ImageCollection(LEVEL1[satellite]).filterBounds(features).filterDate(start, end)
    joined = ee.Join.saveFirst("l1", outer=True).apply(
        level2, level1, ee.Filter.equals(leftField="system:index", rightField="system:index"))

    def prepare(image):
        image = ee.Image(image)
        refl = hz.scaled_reflectance(image, satellite)
        has_l1 = image.get("l1")
        missing = ee.Image.constant([0, 0, 0, 0]).rename(list(ANGLES)).updateMask(0)
        angles = ee.Image(ee.Algorithms.If(has_l1, ee.Image(has_l1).select(list(ANGLES)), missing))
        return (refl.addBands(image.select("QA_PIXEL")).addBands(angles)
                .set({"scene": image.get("LANDSAT_PRODUCT_ID"), "index": image.get("system:index"),
                      "time": image.get("system:time_start"), "sun_elevation": image.get("SUN_ELEVATION"),
                      "sun_azimuth": image.get("SUN_AZIMUTH"),
                      "l1_joined": ee.Algorithms.If(has_l1, 1, 0)}))
    return ee.ImageCollection(joined).map(prepare)


SELECTORS = ["point_id", "red", "nir", "swir2", "QA_PIXEL", "SZA", "SAA", "VZA", "VAA",
             "scene", "index", "time", "sun_elevation", "sun_azimuth", "l1_joined"]
MISSING = -9999   # stands in for an absent angle inside Earth Engine; back to null here


def features_from_columns(columns):
    """Earth Engine's column lists (reduceColumns with a toList reducer per
    selector) back into feature-like rows; the MISSING sentinel becomes None."""
    rows = []
    for values in zip(*columns):
        p = dict(zip(SELECTORS, values))
        for a in ANGLES:
            if p.get(a) == MISSING:
                p[a] = None
        rows.append({"properties": p})
    return rows


def sample(task):
    """One (fire, satellite, summer): every scene reduced at the points, flattened,
    clear rows only, fetched as column lists (a flattened collection of 20,000
    rows would exceed getInfo's 5,000-element limit). Temporary Earth Engine
    errors are retried."""
    ee, event_id, satellite, summer, features = task
    collection = scene_collection(ee, satellite, summer, features)
    props = ["scene", "index", "time", "sun_elevation", "sun_azimuth", "l1_joined"]

    def per_scene(image):
        image = ee.Image(image)
        values = image.toDictionary(props)

        def finish(f):
            f = f.set(values)
            fill = {a: ee.Algorithms.If(f.get(a), f.get(a), MISSING) for a in ANGLES}
            return f.set(fill)
        return image.reduceRegions(features, ee.Reducer.first(), scale=SAMPLING_SCALE_M,
                                   crs=SAMPLING_CRS).map(finish)
    table = collection.map(per_scene).flatten().filter(ee.Filter.notNull(["red"]))
    columns = table.reduceColumns(ee.Reducer.toList().repeat(len(SELECTORS)), SELECTORS)
    for attempt in range(RETRIES):
        try:
            result = features_from_columns(columns.getInfo()["list"])
            return rows_from_features(result, satellite, summer, event_id)
        except (ee.EEException, TimeoutError, ConnectionError) as error:
            if not is_temporary(error) or attempt == RETRIES - 1:
                raise
            retries.append(f"{event_id} {satellite} {summer}: {type(error).__name__} {str(error)[:60]}")
            time.sleep(10 * (attempt + 1))


def export_fire(ee, fire, points, workers=PARALLEL_REQUESTS, first_summer=FIRST_SUMMER):
    """All pending requests of one fire; parts saved as they arrive; the fire's
    manifest rewritten at the end. Returns the angle report."""
    folder = OUT_DIR / fire["event_id"]
    folder.mkdir(parents=True, exist_ok=True)
    here = points[points["event_id"] == fire["event_id"]]
    features = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lon, lat]), {"point_id": pid})
                                     for pid, lon, lat in zip(here["point_id"], here["longitude"], here["latitude"])])
    tasks = pending(fire_tasks(first_summer), folder)
    started = time.time()
    print(f"{fire['fire_name']}: {len(tasks)} request(s) pending of {len(fire_tasks(first_summer))}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(sample, (ee, fire["event_id"], s, y, features)): (s, y) for s, y in tasks}
        done = 0
        for future in as_completed(futures):
            satellite, summer = futures[future]
            table = future.result()
            table.to_parquet(folder / part_name(satellite, summer), index=False)
            done += 1
            if done % 10 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} parts, {(time.time() - started) / 60:.1f} min", flush=True)
    parts = sorted(folder.glob("*.parquet"))
    table = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    report = angle_report(table)
    report.to_csv(folder / "angle_report.csv", index=False)
    manifest = {"event_id": fire["event_id"], "fire_name": fire["fire_name"], "requests": len(fire_tasks(first_summer)),
                "rows": int(len(table)), "scenes": int(table["scene"].nunique()) if len(table) else 0,
                "scenes_without_angles": int((report["joined"] == 0).sum()) if len(report) else 0,
                "scenes_flagged": int(report["flagged"].sum()) if len(report) else 0,
                "parts": {p.name: {"sha256": sha256_of(p), "rows": int(pd.read_parquet(p, columns=["point_id"]).shape[0])}
                          for p in parts},
                "seconds_this_run": round(time.time() - started, 1), "retried": list(retries),
                "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return table, report, manifest


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", default=None, help="fire_name or event_id of one fire")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=PARALLEL_REQUESTS)
    args = parser.parse_args(argv)
    if not args.fire and not args.all:
        raise SystemExit("say --fire NAME or --all")
    import ee
    ee.Initialize(project=hz.EE_PROJECT)
    ee.data.setDeadline(REQUEST_DEADLINE_S * 1000)
    points = pd.read_csv(POINTS_CSV)
    fires = points.drop_duplicates("event_id")[["event_id", "fire_name", "fire_group", "ignition_date"]]
    if args.fire:
        fires = fires[(fires["fire_name"] == args.fire) | (fires["event_id"] == args.fire)]
        if len(fires) != 1:
            raise SystemExit(f"--fire {args.fire!r} matches {len(fires)} fire(s)")
    started = time.time()
    for fire in fires.to_dict("records"):
        table, report, manifest = export_fire(ee, fire, points, args.workers)
        by_sat = table.groupby("satellite").agg(rows=("point_id", "size"), scenes=("scene", "nunique"),
                                                 joined=("sza", lambda s: s.notna().mean())) if len(table) else None
        print(f"{fire['fire_name']}: {manifest['rows']:,} clear scene-points, {manifest['scenes']} scenes, "
              f"{manifest['scenes_without_angles']} without angles, {manifest['scenes_flagged']} flagged "
              f"(angle gap over {ANGLE_LIMIT_DEG} degrees); {manifest['seconds_this_run'] / 60:.1f} min")
        if by_sat is not None:
            print(by_sat.round(3).to_string())
            print(report["diff_deg"].describe().round(3).to_string())
    print(f"done in {(time.time() - started) / 60:.1f} min; retried: {retries or 'none'}")


if __name__ == "__main__":
    main()
