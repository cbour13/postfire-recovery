"""Predictors for the model's feature sets B and C that the warehouse does
not hold (docs/model_spec.md, sections 3 and 11; section 5.6 of my written plan
for the second round of analysis, kept outside the repository).

  mtbs/<event_id>.npz   the MTBS severity classes around each fire: a window
      of Earth Engine's copy of the annual severity mosaic of the fire's
      ignition year (USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1, image
      mtbs_CONUS_<year>, band Severity), on the mosaic's own 30 m grid
      (EPSG:5070), the perimeter's bounding box plus 3 km. Pixels outside
      every mapped burn come back as 0. The distance and patch features are
      computed locally from these windows (model/build_features.py), with no
      cap on patch size.
  prism/<event_id>.csv  the PRISM 1991 to 2020 normals at each burned sample
      point (OREGONSTATE/PRISM/Norm91m, the current release, images 202001
      to 202012): annual precipitation (the twelve monthly ppt summed) and
      mean temperature (the twelve monthly tmean averaged), read at the
      product's own grid cell.
  soil/<event_id>.npz   the window of the California Soil Resource Lab's 800 m
      water storage layer in the community catalog (projects/sat-io/
      open-datasets/CSRL_soil_properties/physical/water_storage, band b1)
      that covers the fire's burned sample points plus one cell on every
      side, on the layer's own grid (no resampling), NaN where the layer has
      no value, with the grid's transform and projection. The value at a
      point is looked up locally (model/features.grid_value_at), because 1 in
      40 sample points lies exactly on a line between two cells
      (docs/model_spec.md, section 11).
  manifest.json         each source with its asset ID, version or update
      time, and the date of access.

One request per fire and product, saved as it arrives, so a rerun skips what
is on disk. A temporary error is retried a few times with a pause; after
that the script stops and says what is missing. Nothing is filled in.

Run from the project folder:  .venv/bin/python extract/model_predictors.py [--fire NAME] [--only mtbs|prism|soil]

References (docs/references_checked.md):
  Monitoring Trends in Burn Severity (MTBS), USDA Forest Service, Earth Engine copy: burned
    area boundaries USFS/GTAC/MTBS/burned_area_boundaries/v1, read Nov 6 to 7, 2026; annual burn
    severity mosaics USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1, band Severity, 30 m,
    collection updated 2026-07-07, sampled Nov 7 and read again Nov 17, 2026. Class names from
    the mosaics' metadata (Severity_class_names): 1 Unburned to Low, 2 Low, 3 Moderate, 4 High.
    Reference: Eidenshink, J., Schwind, B., Brewer, K., Zhu, Z.-L., Quayle, B., & Howard, S.
    (2007). A project for monitoring trends in burn severity. Fire Ecology, 3(1), 3–21.
    https://doi.org/10.4996/fireecology.0301003
  PRISM Climate Group, Oregon State University, https://prism.oregonstate.edu. 1991-2020
    monthly normals, Earth Engine OREGONSTATE/PRISM/Norm91m, images 202001 to 202012, bands ppt
    and tmean; collection updated 2025-09-26; read Nov 17, 2026.
  CSRL soil properties, 800 m, water storage: Earth Engine community catalog
    projects/sat-io/open-datasets/CSRL_soil_properties/physical/water_storage, band b1; catalog
    date Oct 1, 2020, asset updated 2021-07-21; read Nov 18, 2026. Units not stated by the asset
    or the catalog. Reference: Walkinshaw, M., O'Geen, A. T., & Beaudette, D. E. (2020). Soil
    Properties. California Soil Resource Lab.
    https://casoilresource.lawr.ucdavis.edu/soil-properties/ (aggregated from USDA-NCSS soil
    survey data, SSURGO backfilled with STATSGO)
  Google Earth Engine. Reference: Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S.,
    Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for
    everyone. Remote Sensing of Environment, 202, 18–27.
    https://doi.org/10.1016/j.rse.2017.06.031
"""
import argparse
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
PERIMETERS = ROOT / "data" / "interim" / "sampling_areas.gpkg"
OUT = ROOT / "data" / "raw" / "model_predictors"
EE_PROJECT = "postfire-recovery-512320"
MTBS = "USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1"
PRISM = "OREGONSTATE/PRISM/Norm91m"
PRISM_IMAGES = [f"2020{m:02d}" for m in range(1, 13)]
SOIL = "projects/sat-io/open-datasets/CSRL_soil_properties/physical/water_storage"
SOIL_NO_VALUE = -9999.0     # written where the layer is masked, then turned into NaN; the layer's values are 0 or above
MARGIN_M = 3000.0
MAX_PIXELS = 16_000_000
RETRIES = 4
REQUEST_DEADLINE_S = 600
TEMPORARY_ERRORS = ("internal error", "timed out", "too many concurrent", "too many requests",
                    "unavailable", "deadline", "connection", "quota")


def window_for(bounds, grid, margin=MARGIN_M):
    """The grid window covering bounds (xmin, ymin, xmax, ymax) plus a margin,
    snapped outward to whole pixels of grid (pixel, 0, x0, 0, -pixel, y0)."""
    a, _, x0, _, e, y0 = grid
    xmin, ymin, xmax, ymax = bounds
    col0 = math.floor((xmin - margin - x0) / a)
    col1 = math.ceil((xmax + margin - x0) / a)
    row0 = math.floor((y0 - (ymax + margin)) / -e)
    row1 = math.ceil((y0 - (ymin - margin)) / -e)
    return {"col0": col0, "row0": row0, "width": col1 - col0, "height": row1 - row0,
            "transform": (a, 0.0, x0 + col0 * a, 0.0, e, y0 + row0 * e)}


def row_bands(height, width, max_pixels=MAX_PIXELS):
    """(first row, end row) bands of at most max_pixels pixels each."""
    step = max(1, max_pixels // width)
    return [(r, min(r + step, height)) for r in range(0, height, step)]


def with_retries(fn, what):
    for attempt in range(RETRIES + 1):
        try:
            return fn()
        except Exception as error:      # Earth Engine raises its own exception types
            text = str(error).lower()
            if attempt == RETRIES or not any(t in text for t in TEMPORARY_ERRORS):
                raise SystemExit(f"STOPPED: {what} could not be read after {attempt + 1} attempt(s): {str(error)[:300]}")
            time.sleep(15 * 2 ** attempt)


def read_mtbs(ee, fire, bounds):
    images = ee.ImageCollection(MTBS).filterDate(f"{fire.year}-01-01", f"{fire.year + 1}-01-01").filter(
        ee.Filter.stringStartsWith("system:index", "mtbs_CONUS_"))
    ids = images.aggregate_array("system:index").getInfo()
    if ids != [f"mtbs_CONUS_{fire.year}"]:
        raise SystemExit(f"expected one CONUS severity mosaic for {fire.year}, found {ids}")
    image = images.first().select("Severity")
    info = image.getInfo()
    band = info["bands"][0]
    if band["crs"] != "EPSG:5070":
        raise SystemExit(f"unexpected mosaic projection {band['crs']}")
    w = window_for(bounds, tuple(float(v) for v in band["crs_transform"]))
    parts = []
    for r0, r1 in row_bands(w["height"], w["width"]):
        a, _, x_left, _, e, y_top = w["transform"]
        grid = {"dimensions": {"width": w["width"], "height": r1 - r0},
                "affineTransform": {"scaleX": a, "shearX": 0, "translateX": x_left, "shearY": 0, "scaleY": e,
                                    "translateY": y_top + r0 * e},
                "crsCode": "EPSG:5070"}
        part = with_retries(lambda grid=grid: ee.data.computePixels(
            {"expression": image.unmask(0), "fileFormat": "NUMPY_NDARRAY", "grid": grid}), f"MTBS window of {fire.fire_name}")
        parts.append(np.asarray(part["Severity"], dtype=np.uint8))
    arr = np.vstack(parts)
    if arr.shape != (w["height"], w["width"]):
        raise SystemExit(f"window of {fire.fire_name} came back as {arr.shape}, expected {(w['height'], w['width'])}")
    props = info.get("properties", {})
    return arr, w, {"image": info["id"], "image_version": info.get("version"),
                    "class_values": props.get("Severity_class_values"), "class_names": props.get("Severity_class_names")}


def read_prism(ee, points):
    c = ee.ImageCollection(PRISM).filter(ee.Filter.inList("system:index", PRISM_IMAGES))
    if c.size().getInfo() != 12:
        raise SystemExit("expected the 12 monthly normals of the current PRISM release")
    proj = c.first().select("ppt").projection()
    image = c.select("ppt").sum().rename("prism_ppt_mm").addBands(c.select("tmean").mean().rename("prism_tmean_c"))
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(lon), float(lat)]), {"point_id": pid})
                               for pid, lon, lat in points[["point_id", "longitude", "latitude"]].itertuples(index=False)])
    got = with_retries(lambda: image.reduceRegions(collection=fc, reducer=ee.Reducer.first(), crs=proj).getInfo(),
                       "PRISM normals")
    rows = [{"point_id": f["properties"]["point_id"], "prism_ppt_mm": f["properties"].get("prism_ppt_mm"),
             "prism_tmean_c": f["properties"].get("prism_tmean_c")} for f in got["features"]]
    out = pd.DataFrame(rows)
    if len(out) != len(points) or out[["prism_ppt_mm", "prism_tmean_c"]].isna().any().any():
        raise SystemExit("PRISM normals missing at some points")
    return out


def read_soil(ee, points):
    """The soil layer's window around one fire's points: (array with NaN
    where there is no value, window, projection as WKT)."""
    from pyproj import CRS, Transformer
    image = ee.Image(SOIL).select("b1")
    band = image.getInfo()["bands"][0]
    wkt, grid = band["crs"], tuple(float(v) for v in band["crs_transform"])
    x, y = Transformer.from_crs("EPSG:4326", CRS.from_wkt(wkt), always_xy=True).transform(
        points["longitude"].to_numpy(), points["latitude"].to_numpy())
    w = window_for((x.min(), y.min(), x.max(), y.max()), grid, margin=abs(grid[0]))
    a, _, x_left, _, e, y_top = w["transform"]
    request = {"dimensions": {"width": w["width"], "height": w["height"]},
               "affineTransform": {"scaleX": a, "shearX": 0, "translateX": x_left, "shearY": 0, "scaleY": e, "translateY": y_top},
               "crsWkt": wkt}
    part = with_retries(lambda: ee.data.computePixels(
        {"expression": image.unmask(SOIL_NO_VALUE), "fileFormat": "NUMPY_NDARRAY", "grid": request}), "soil water storage")
    arr = np.asarray(part["b1"], dtype=float)
    if arr.shape != (w["height"], w["width"]):
        raise SystemExit(f"soil window came back as {arr.shape}, expected {(w['height'], w['width'])}")
    arr[arr == SOIL_NO_VALUE] = np.nan
    return arr, w, wkt


def main(argv=None):
    import duckdb
    import ee
    import geopandas as gpd
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", default=None)
    parser.add_argument("--only", choices=("mtbs", "prism", "soil"), default=None)
    args = parser.parse_args(argv)
    ee.Initialize(project=EE_PROJECT)
    ee.data.setDeadline(REQUEST_DEADLINE_S * 1000)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires = con.execute("SELECT event_id, fire_name, ignition_year AS year FROM stg_fires ORDER BY event_id").df()
    points = con.execute("SELECT point_id, event_id, longitude, latitude FROM stg_points WHERE NOT is_control ORDER BY point_id").df()
    con.close()
    perimeters = gpd.read_file(PERIMETERS, layer="perimeter").to_crs("EPSG:5070").set_index("event_id")
    if args.fire:
        fires = fires[fires["fire_name"] == args.fire]
    (OUT / "mtbs").mkdir(parents=True, exist_ok=True)
    (OUT / "prism").mkdir(parents=True, exist_ok=True)
    (OUT / "soil").mkdir(parents=True, exist_ok=True)
    sources = {}
    for fire in fires.itertuples():
        start = time.perf_counter()
        f_mtbs, f_prism = OUT / "mtbs" / f"{fire.event_id}.npz", OUT / "prism" / f"{fire.event_id}.csv"
        f_soil = OUT / "soil" / f"{fire.event_id}.npz"
        if args.only in (None, "soil") and not f_soil.exists():
            arr, w, wkt = read_soil(ee, points[points["event_id"] == fire.event_id])
            np.savez_compressed(f_soil, soil=arr, transform=np.array(w["transform"]), wkt=wkt)
        if args.only in (None, "mtbs") and not f_mtbs.exists():
            arr, w, meta = read_mtbs(ee, fire, tuple(perimeters.loc[fire.event_id].geometry.bounds))
            np.savez_compressed(f_mtbs, severity=arr, transform=np.array(w["transform"]), year=fire.year,
                                meta=json.dumps(meta))
        if args.only in (None, "prism") and not f_prism.exists():
            read_prism(ee, points[points["event_id"] == fire.event_id]).to_csv(f_prism, index=False)
        print(f"{fire.fire_name}: {time.perf_counter() - start:.0f} s", flush=True)
    if args.fire is None:
        # A source's entry is written by the call that read it and left alone
        # afterwards, so each keeps the date it was read on.
        f_manifest = OUT / "manifest.json"
        manifest = json.loads(f_manifest.read_text()) if f_manifest.exists() else {"sources": {}}
        today = date.today().isoformat()
        if args.only in (None, "mtbs") and "mtbs" not in manifest["sources"]:
            sources["mtbs"] = {"asset": MTBS, "update_time": ee.data.getAsset(MTBS).get("updateTime"), "band": "Severity",
                               "grid": "EPSG:5070, 30 m", "margin_m": MARGIN_M, "date_of_access": today}
        if args.only in (None, "prism") and "prism" not in manifest["sources"]:
            sources["prism"] = {"asset": PRISM, "update_time": ee.data.getAsset(PRISM).get("updateTime"),
                                "images": PRISM_IMAGES, "bands": ["ppt", "tmean"], "date_of_access": today}
        if args.only in (None, "soil") and "soil" not in manifest["sources"]:
            sources["soil"] = {"asset": SOIL, "update_time": ee.data.getAsset(SOIL).get("updateTime"), "band": "b1",
                               "grid": "800 m, Albers equal-area", "read_as": "windows on the layer's own grid",
                               "date_of_access": today}
        manifest["sources"].update(sources)
        manifest.setdefault("date_of_access", today)
        manifest["fires"] = int(len(fires))
        f_manifest.write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
