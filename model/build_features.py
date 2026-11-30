"""Build the predictors of feature sets B and C for every kept burned point
(docs/model_spec.md, sections 3 and 11) and check the severity windows
against the classes the points were sampled with.

Check first (set before any model result): at every burned sample point, kept
or not, the class of the MTBS pixel that holds the point must equal the
severity class recorded when the point was sampled. Any difference stops the
build before a feature is written.

Writes into model/paths.MODEL_OUT:
  features.parquet        point_id and the added predictors
  predictor_sources.csv   every predictor with its source, version and date
  mtbs_class_check.csv    the check, per fire
Run from the project folder (after extract/model_predictors.py and the rain
measures):  .venv/bin/python model/build_features.py
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import features as ft  # noqa: E402
import manifest  # noqa: E402
import paths  # noqa: E402

PREDICTORS = ROOT / "data" / "raw" / "model_predictors"
WEATHER = paths.RESULTS / "rain" / "weather_water_year.csv"


def load_window(event_id):
    z = np.load(PREDICTORS / "mtbs" / f"{event_id}.npz")
    return z["severity"], tuple(float(v) for v in z["transform"]), json.loads(str(z["meta"]))


def pixels(points, transform):
    """Row and column of each point (longitude, latitude) in a window."""
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform(
        points["longitude"].to_numpy(), points["latitude"].to_numpy())
    col, row = ft.pixel_of(x, y, transform)
    return row, col


def class_check(burned):
    """Per fire: burned sample points, and how many sit on a pixel whose class
    differs from the class they were sampled with."""
    rows = []
    for event_id, g in burned.groupby("event_id", sort=True):
        arr, transform, _ = load_window(event_id)
        row, col = pixels(g, transform)
        inside = (row >= 0) & (row < arr.shape[0]) & (col >= 0) & (col < arr.shape[1])
        cls = np.full(len(g), -1)
        cls[inside] = arr[row[inside], col[inside]]
        rows.append({"event_id": event_id, "fire_name": g["fire_name"].iloc[0], "points": len(g),
                     "outside_window": int((~inside).sum()), "class_differs": int((cls != g["severity_class"].to_numpy()).sum())})
    return pd.DataFrame(rows)


def raster_features(kept):
    out = []
    for event_id, g in kept.groupby("event_id", sort=True):
        arr, transform, _ = load_window(event_id)
        row, col = pixels(g, transform)
        out.append(pd.DataFrame({"point_id": g["point_id"].to_numpy(),
                                 "dist_unburned_low_m": ft.distance_to_unburned_low_m(arr, row, col),
                                 "high_sev_patch_ha": ft.high_severity_patch_ha(arr, row, col)}))
    return pd.concat(out, ignore_index=True)


def sources(meta, weather_manifest):
    today = meta["date_of_access"]
    m, p = meta["sources"]["mtbs"], meta["sources"]["prism"]
    rows = [
        ("nlcd_* (land-cover class)", "NLCD, 2019 release, layers 2001 (older fires) and 2016 (recent fires)", "USGS/NLCD_RELEASES/2019_REL/NLCD in Earth Engine", "sampled with the points; in the warehouse"),
        ("baseline_nbr, prefire_nbr_slope", "Landsat Collection 2 Level-2 surface reflectance, Landsat 5, 7, 8 and 9", "this project's summer medians and NBR correction", "the main warehouse as rebuilt under the new NDVI screen rule"),
        ("eastness", "SRTM elevation, slope and aspect", "USGS/SRTMGL1_003 in Earth Engine", "sampled with the points; in the warehouse"),
        ("dist_unburned_low_m, high_sev_patch_ha", "MTBS annual burn severity mosaics", f"{m['asset']} in Earth Engine, band {m['band']}, {m['grid']}, updated {m['update_time']}", f"read {today}; computed locally, no cap"),
        ("fire_precip_mm, fire_tmean_c", "gridMET daily precipitation and temperature, fire-wide", "IDAHO_EPSCOR/GRIDMET in Earth Engine", f"downloaded Nov 16 to 17, 2026 (manifest {weather_manifest})"),
        ("prism_ppt_mm, prism_tmean_c", "PRISM 1991 to 2020 monthly normals, current release", f"{p['asset']} in Earth Engine, images {p['images'][0]} to {p['images'][-1]}, bands ppt and tmean, updated {p['update_time']}", f"read {today}"),
        ("soil available water capacity", "not built", "no gNATSGO asset found in the community catalog; POLARIS there has no available-water layer", "left out (spec, section 11)"),
    ]
    return pd.DataFrame(rows, columns=["predictor", "product", "source_and_version", "access"])


def build_soil():
    """features_soil.parquet: point_id, soil_awc, soil_awc_missing for the kept
    burned points, and the soil row of predictor_sources.csv."""
    from pyproj import CRS
    con = duckdb.connect(str(paths.WAREHOUSE), read_only=True)
    f = con.execute("""SELECT r.point_id, p.event_id, p.fire_name, p.longitude, p.latitude
                       FROM mart_point_recovery r JOIN stg_points p USING (point_id) ORDER BY r.point_id""").df()
    con.close()
    f["soil_water_storage"], f["soil_cells"] = np.nan, 0
    for event_id, g in f.groupby("event_id"):
        z = np.load(PREDICTORS / "soil" / f"{event_id}.npz")
        x, y = Transformer.from_crs("EPSG:4326", CRS.from_wkt(str(z["wkt"])), always_xy=True).transform(
            g["longitude"].to_numpy(), g["latitude"].to_numpy())
        transform = tuple(float(v) for v in z["transform"])
        f.loc[g.index, "soil_water_storage"] = ft.grid_value_at(x, y, z["soil"], transform)
        f.loc[g.index, "soil_cells"] = ft.cells_sharing(x, y, transform)
    out = pd.concat([f[["point_id"]], ft.soil_columns(f["soil_water_storage"]), f[["soil_cells"]]], axis=1)
    out.to_parquet(paths.MODEL_OUT / "features_soil.parquet", index=False)
    meta = json.loads((PREDICTORS / "manifest.json").read_text())
    s = meta["sources"]["soil"]
    src = pd.read_csv(paths.MODEL_OUT / "predictor_sources.csv")
    src = src[~src["predictor"].str.startswith("soil")]
    src.loc[len(src)] = ["soil_awc, soil_awc_missing", "California Soil Resource Lab (UC Davis and UC-ANR, with USDA-NRCS), "
                         "Soil Properties 800m, 'Avail. Water Holding Capacity': SSURGO back-filled with STATSGO, aggregated "
                         "within 800 m cells; catalog date Oct 1, 2020; no version number; units not stated",
                         f"{s['asset']} in the Earth Engine community catalog, band {s['band']}, {s['grid']}, updated {s['update_time']}",
                         f"read {s.get('date_of_access', meta['date_of_access'])} as windows on the layer's grid; "
                         f"{int((out['soil_cells'] > 1).sum())} kept burned points lie on a line between cells and take the mean "
                         f"of the cells meeting there; no value at {int(out['soil_awc_missing'].sum())} (value 0 and an indicator)"]
    src.to_csv(paths.MODEL_OUT / "predictor_sources.csv", index=False)
    missing = f.loc[out["soil_awc_missing"] == 1, "fire_name"].value_counts().to_dict()
    print(f"soil: {len(out):,} points; cells sharing a point: {out['soil_cells'].value_counts().sort_index().to_dict()}; "
          f"{int(out['soil_awc_missing'].sum())} without a value {missing}; "
          f"values {out['soil_awc'].min():.2f} to {out['soil_awc'].max():.2f}")


def main():
    if "--soil" in sys.argv:
        return build_soil()
    con = duckdb.connect(str(paths.WAREHOUSE), read_only=True)
    burned = con.execute("""SELECT p.point_id, p.event_id, p.fire_name, p.longitude, p.latitude, p.severity_class,
                                   p.aspect_deg, p.slope_deg, p.nlcd_class, k.keep, k.baseline_nbr
                            FROM stg_points p JOIN stg_point_screen k USING (point_id)
                            WHERE NOT p.is_control ORDER BY p.point_id""").df()
    summers = con.execute("""SELECT s.point_id, s.rel_year, s.valid, s.nbr FROM stg_point_summer s
                             JOIN stg_points p USING (point_id) JOIN stg_point_screen k USING (point_id)
                             WHERE NOT p.is_control AND k.keep AND s.rel_year BETWEEN -6 AND -1""").df()
    ignition = con.execute("SELECT event_id, ignition_year FROM stg_fires").df().set_index("event_id")["ignition_year"]
    order = con.execute("SELECT point_id FROM mart_point_recovery ORDER BY point_id").df()["point_id"]
    con.close()

    check = class_check(burned)
    paths.MODEL_OUT.mkdir(parents=True, exist_ok=True)
    check.to_csv(paths.MODEL_OUT / "mtbs_class_check.csv", index=False)
    bad = int(check["class_differs"].sum() + check["outside_window"].sum())
    print(f"MTBS class check: {int(check['points'].sum()):,} burned sample points, {bad:,} differ")
    if bad:
        print(check[check["class_differs"] + check["outside_window"] > 0].to_string(index=False))
        raise SystemExit("STOP: the severity windows do not match the classes the points were sampled with")

    kept = burned[burned["keep"]].reset_index(drop=True)
    if not np.array_equal(kept["point_id"].to_numpy(), order.to_numpy()):
        raise SystemExit("kept burned points differ from mart_point_recovery")
    f = kept[["point_id", "event_id", "baseline_nbr"]].copy()
    f["eastness"] = ft.eastness(kept["aspect_deg"], kept["slope_deg"])
    f = f.join(ft.nlcd_columns(kept["nlcd_class"]))
    f = f.merge(ft.prefire_slopes(summers).reset_index(), on="point_id", how="left", validate="one_to_one")
    f = f.merge(raster_features(kept), on="point_id", how="left", validate="one_to_one")
    weather = pd.read_csv(WEATHER)
    climate = ft.fire_climate(weather[weather["source"] == "firewide"], ignition)
    f = f.merge(climate[ft.FIRE_B].reset_index(), on="event_id", how="left", validate="many_to_one")
    prism = pd.concat([pd.read_csv(p) for p in sorted((PREDICTORS / "prism").glob("*.csv"))], ignore_index=True)
    f = f.merge(prism, on="point_id", how="left", validate="one_to_one")
    cols = [c for c in f.columns if c not in ("point_id", "event_id")]
    if f[cols].isna().any().any():
        raise SystemExit(f"missing predictor values: {f[cols].isna().sum()[lambda s: s > 0].to_dict()}")
    f.drop(columns="event_id").to_parquet(paths.MODEL_OUT / "features.parquet", index=False)
    meta = json.loads((PREDICTORS / "manifest.json").read_text())
    weather_manifest = manifest.sha256_of(ROOT / "data" / "raw" / "weather_firewide" / "manifest.json")[:12]
    sources(meta, weather_manifest).to_csv(paths.MODEL_OUT / "predictor_sources.csv", index=False)
    pd.set_option("display.width", 220)
    print(f[cols].describe().T[["min", "50%", "max"]].round(4).to_string())
    print("climate years per fire:", climate["climate_years"].min(), "to", climate["climate_years"].max())
    print(f"wrote {len(f):,} points x {len(cols)} predictors")


if __name__ == "__main__":
    main()
