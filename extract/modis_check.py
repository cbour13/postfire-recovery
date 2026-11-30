"""MODIS end-to-end check of the NBR correction (check (c) of section 5.2 of my
written plan for the second round of analysis, kept outside the repository).

MODIS (MODIS/061/MCD43A4, nadir-adjusted reflectance at about 463 m, one
sensor from 2000 on) is a second witness that did not change satellites in
2013. Its bands and pixels differ from Landsat's, so levels are not compared:
only the change over time of the difference Landsat minus MODIS.

  Area    for each fire, the MODIS pixels whose centres fall in its control
          ring (1 to 5 km outside the perimeter) and outside every perimeter
          that burned from 1995 on (CAL FIRE FRAP through 2025 and MTBS).
  Series  for each fire and summer, 2001 to 2019: the MODIS summer (June 1 to
          August 31) median of NBR and NDVI per pixel, full BRDF inversions
          only (the product's mandatory quality bands = 0), averaged over the
          ring's pixels with equal weight. For Landsat, the mean over that
          fire's kept control points that are natural and valid that summer,
          of the raw and of the corrected (mapped) NBR, and the share of
          their clear scenes that came from Landsat 5.
  Test 1  the step at the switch: the difference regressed on fire effects,
          a linear year trend, an indicator for 2013 onward and one for 2012;
          wild cluster bootstrap by inference cluster (Webb weights, 9,999
          draws, seed 42, test-inversion intervals). For raw and corrected
          values, all fires and by vegetation group, with and without the
          trend. Pass: the 90% interval for the corrected step lies inside
          plus or minus 0.01. Fail: the 95% interval excludes 0 and the
          estimate is beyond plus or minus 0.01. Otherwise inconclusive.
  Test 2  Landsat 5's share: within 2001 to 2011, the difference on fire and
          year effects and the Landsat 5 share of clear scenes; the
          coefficient times 0.3 is flagged if its 95% interval excludes 0 and
          the scaled estimate is beyond plus or minus 0.005.

Earth Engine (restricted mode): per fire, one request for the pixel centres
of the ring's bounding box on MODIS's own sinusoidal grid, then one request
per summer sampling the summer composite at the kept centres; each fire's
pixels and series are saved as they arrive, so a rerun skips what is on disk.

Run from the project folder:
    .venv/bin/python -I extract/modis_check.py [--reuse-values] [--index nbr|ndvi]
Writes data/interim/modis_check/<event_id>_{pixels,series}.csv and
data/results_v2/nbr_checks/modis_{series,tests,pixels}.csv and modis_report.txt.

References (docs/references_checked.md):
  NASA LP DAAC, MCD43A4 Version 6.1 (nadir BRDF-adjusted reflectance),
    https://doi.org/10.5067/MODIS/MCD43A4.061, Earth Engine MODIS/061/MCD43A4, bands
    Nadir_Reflectance_Band1, Nadir_Reflectance_Band2 and Nadir_Reflectance_Band7 with their
    BRDF_Albedo_Band_Mandatory_Quality bands; read Nov 12, 2026.
  Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for
    inference with clustered errors. The Review of Economics and Statistics, 90(3), 414–427.
    https://doi.org/10.1162/rest.90.3.414
  Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian
    Journal of Economics, 56(3), 839–858. (First circulated as Queen's Economics Department
    Working Paper 1315, 2014.)
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import harmonize as hz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
AREAS = ROOT / "data" / "interim" / "sampling_areas.gpkg"
FRAP = ROOT / "data" / "external" / "frap" / "fire25_1.gdb"
MTBS = ROOT / "data" / "external" / "mtbs_ca" / "mtbs_ca.gpkg"
VALUES_DIR = ROOT / "data" / "interim" / "modis_check"
OUT = ROOT / "data" / "results_v2" / "nbr_checks"

MODIS = "MODIS/061/MCD43A4"
BANDS = {"red": "Nadir_Reflectance_Band1", "nir": "Nadir_Reflectance_Band2",
         "swir": "Nadir_Reflectance_Band7"}
QUALITY = ["BRDF_Albedo_Band_Mandatory_Quality_Band1", "BRDF_Albedo_Band_Mandatory_Quality_Band2",
           "BRDF_Albedo_Band_Mandatory_Quality_Band7"]
MAX_COUNT = 10000              # reflectance 1.0 at the product's 0.0001 scale; larger is fill
SUMMERS = range(2001, 2020)
FIRST_YEAR = 2001
SWITCH_YEAR = 2013
L5_YEARS = range(2001, 2012)
INNER_M, OUTER_M = 1000.0, 5000.0
FIRE_YEARS_FROM = 1995
STEP_LIMIT = 0.01
L5_SCALE = 0.3
L5_LIMIT = 0.005
N_DRAWS = 9999
SEED = 42
PARALLEL_REQUESTS = 8
retries = []


# ------------------------------------------------------------------ pure parts
def nbr_from_counts(nir, swir):
    nir, swir = np.asarray(nir, dtype=float), np.asarray(swir, dtype=float)
    return (nir - swir) / (nir + swir)


def ndvi_from_counts(red, nir):
    red, nir = np.asarray(red, dtype=float), np.asarray(nir, dtype=float)
    return (nir - red) / (nir + red)


def ring_pixels(centres, ring, burned):
    """Which pixel centres (x, y in the ring's CRS) fall in the ring and in no
    burned polygon."""
    from shapely import points
    from shapely.ops import unary_union
    pts = points(centres["x"].to_numpy(dtype=float), centres["y"].to_numpy(dtype=float))
    inside = ring.contains(pts)
    if len(burned):
        inside &= ~unary_union(list(burned)).contains(pts)
    return np.asarray(inside, dtype=bool)


def ring_mean(pixels):
    """Equal-weight mean over the ring's pixels, and how many had a value."""
    out = {}
    for idx in ("nbr", "ndvi"):
        v = pixels[idx].to_numpy(dtype=float)
        out[f"modis_{idx}"] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        out[f"n_{idx}"] = int(np.isfinite(v).sum())
    return out


def fire_dummies(frame):
    fires = sorted(frame["event_id"].unique())
    return pd.DataFrame({f"fire|{f}": (frame["event_id"] == f).astype(float).to_numpy() for f in fires})


def step_design(frame, trend=True):
    X = fire_dummies(frame)
    if trend:
        X["trend"] = (frame["summer"] - FIRST_YEAR).astype(float).to_numpy()
    X["post2013"] = (frame["summer"] >= SWITCH_YEAR).astype(float).to_numpy()
    X["y2012"] = (frame["summer"] == SWITCH_YEAR - 1).astype(float).to_numpy()
    return X


def l5_share_design(frame):
    X = fire_dummies(frame)
    for y in sorted(frame["summer"].unique())[1:]:
        X[f"year|{y}"] = (frame["summer"] == y).astype(float).to_numpy()
    X["l5_share"] = frame["l5_share"].astype(float).to_numpy()
    return X


def step_verdict(est, ci90, ci95):
    if -STEP_LIMIT <= ci90[0] and ci90[1] <= STEP_LIMIT:
        return "pass"
    if (ci95[0] > 0 or ci95[1] < 0) and abs(est) > STEP_LIMIT:
        return "fail"
    return "inconclusive"


def l5_share_flag(coef, ci95):
    scaled = round(L5_SCALE * coef, 12)
    return scaled, bool((ci95[0] > 0 or ci95[1] < 0) and abs(scaled) > L5_LIMIT)


# ------------------------------------------------------------------ geometry
def fire_rings(fires):
    """Each fire's ring (1 to 5 km outside its perimeter) minus every FRAP
    (1995 on) and MTBS perimeter, in EPSG:3310; and the burned area removed."""
    import geopandas as gpd
    from shapely import make_valid
    from shapely.geometry import box
    perims = gpd.read_file(AREAS, layer="perimeter").set_index("event_id")
    out = {}
    for event_id in fires["event_id"]:
        p = perims.loc[event_id, "geometry"]
        ring = p.buffer(OUTER_M).difference(p.buffer(INNER_M))
        bbox = tuple(ring.bounds)
        # Each layer is read with a bounding box in its own CRS (FRAP is in
        # EPSG:3310, MTBS in EPSG:4326).
        frap = gpd.read_file(FRAP, layer="firep25_1", bbox=bbox)
        frap = frap[frap["YEAR_"] >= FIRE_YEARS_FROM]
        bbox_ll = tuple(gpd.GeoSeries([box(*bbox)], crs="EPSG:3310").to_crs("EPSG:4326").total_bounds)
        mtbs = gpd.read_file(MTBS, layer="mtbs_ca", bbox=bbox_ll).to_crs("EPSG:3310")
        mtbs = mtbs[pd.to_datetime(mtbs["Ig_Date"], unit="ms").dt.year >= FIRE_YEARS_FROM]
        burned = [make_valid(g) for g in list(frap.geometry) + list(mtbs.geometry) if g is not None]
        out[event_id] = {"ring": ring, "burned": burned, "n_frap": len(frap), "n_mtbs": len(mtbs)}
    return out


# ------------------------------------------------------------------ Earth Engine
def modis_projection(ee):
    return ee.ImageCollection(MODIS).first().select(BANDS["red"]).projection()


def pixel_centres(ee, ring):
    """Longitude and latitude of every MODIS pixel centre in the ring's
    bounding box, on the product's own grid."""
    from pyproj import Transformer
    to_ll = Transformer.from_crs("EPSG:3310", "EPSG:4326", always_xy=True)
    x0, y0, x1, y1 = ring.bounds
    corners = [to_ll.transform(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    region = ee.Geometry.Polygon([corners], proj="EPSG:4326", geodesic=False)
    proj = modis_projection(ee)
    lonlat = ee.Image.pixelLonLat().reproject(proj)
    info = proj.getInfo()
    lists = lonlat.reduceRegion(ee.Reducer.toList(), region, crs=info["crs"],
                                crsTransform=info["transform"], maxPixels=1e7).getInfo()
    return pd.DataFrame({"lon": lists["longitude"], "lat": lists["latitude"]})


def summer_composite(ee, summer):
    """Per-pixel summer median of NBR and NDVI over full-inversion days."""
    def indices(image):
        good = ee.Image.cat([image.select(q).eq(0) for q in QUALITY]).reduce(ee.Reducer.min())
        refl = image.select(list(BANDS.values()), ["red", "nir", "swir"]).toFloat()
        valid = refl.lte(MAX_COUNT).reduce(ee.Reducer.min())
        refl = refl.updateMask(good).updateMask(valid)
        nbr = refl.normalizedDifference(["nir", "swir"]).rename("nbr")
        ndvi = refl.normalizedDifference(["nir", "red"]).rename("ndvi")
        return ee.Image.cat([nbr, ndvi])
    days = ee.ImageCollection(MODIS).filterDate(f"{summer}-06-01", f"{summer}-09-01").map(indices)
    return days.median()


def sample_summer(task):
    """One fire-summer composite at the kept pixel centres; temporary errors retried.
    info: the MODIS projection (crs and transform), fetched once per run."""
    ee, event_id, summer, centres, info = task
    features = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lon, lat]), {"k": int(k)})
                                     for k, lon, lat in zip(centres.index, centres["lon"], centres["lat"])])
    image = summer_composite(ee, summer)
    for attempt in range(4):
        try:
            result = image.reduceRegions(features, ee.Reducer.first(), crs=info["crs"],
                                         crsTransform=info["transform"]).getInfo()["features"]
            rows = [{"event_id": event_id, "summer": summer, **f["properties"]} for f in result]
            return pd.DataFrame(rows).reindex(columns=["event_id", "summer", "k", "nbr", "ndvi"])
        except ee.EEException as error:
            temporary = any(w in str(error).lower() for w in ("internal error", "timed out", "too many concurrent"))
            if not temporary or attempt == 3:
                raise
            retries.append(f"{event_id} {summer}: {str(error)[:60]}")
            time.sleep(10 * (attempt + 1))


def modis_series(fires, rings, reuse_values):
    """Per fire and summer: the ring's MODIS means and pixel counts."""
    from pyproj import Transformer
    VALUES_DIR.mkdir(parents=True, exist_ok=True)
    todo = [f for f in fires["event_id"] if not (VALUES_DIR / f"{f}_series.csv").exists()]
    if todo and reuse_values:
        raise SystemExit(f"MODIS: {len(todo)} fire(s) not sampled yet; run without --reuse-values")
    if todo:
        import ee
        ee.Initialize(project=hz.EE_PROJECT)
        to_m = Transformer.from_crs("EPSG:4326", "EPSG:3310", always_xy=True)
        info = modis_projection(ee).getInfo()
        started = time.time()
        print(f"MODIS: {len(todo)} fire(s), {len(todo) * (1 + len(SUMMERS))} requests; grid {info['crs']} "
              f"{info['transform'][0]:.1f} m")
        for i, event_id in enumerate(todo, start=1):
            r = rings[event_id]
            pixel_file = VALUES_DIR / f"{event_id}_pixels.csv"
            if pixel_file.exists():
                centres = pd.read_csv(pixel_file)
            else:
                centres = pixel_centres(ee, r["ring"])
                x, y = to_m.transform(centres["lon"].to_numpy(), centres["lat"].to_numpy())
                centres["x"], centres["y"] = x, y
                centres["keep"] = ring_pixels(centres, r["ring"], r["burned"])
                centres.to_csv(pixel_file, index=False)
            kept = centres[centres["keep"]]
            tasks = [(ee, event_id, summer, kept, info) for summer in SUMMERS]
            with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
                parts = list(pool.map(sample_summer, tasks))
            rows = []
            for part in parts:
                rows.append({"event_id": event_id, "summer": int(part["summer"].iloc[0]),
                             "n_pixels_ring": len(kept), **ring_mean(part)})
            pd.DataFrame(rows).to_csv(VALUES_DIR / f"{event_id}_series.csv", index=False)
            print(f"  {i}/{len(todo)} {event_id}: {len(kept)} of {len(centres)} pixels in the ring, "
                  f"{(time.time() - started) / 60:.1f} min so far", flush=True)
        print(f"MODIS: done in {(time.time() - started) / 60:.1f} min; retried: {retries or 'none'}")
    series = pd.concat([pd.read_csv(VALUES_DIR / f"{f}_series.csv") for f in fires["event_id"]],
                       ignore_index=True)
    pixels = pd.concat([pd.read_csv(VALUES_DIR / f"{f}_pixels.csv").assign(event_id=f)
                        for f in fires["event_id"]], ignore_index=True)
    return series, pixels


# ------------------------------------------------------------------ Landsat side
def landsat_means(con):
    """Per fire and summer: the mean over kept controls that are natural and
    valid that summer, of the raw and corrected NBR and stored NDVI, and
    Landsat 5's share of their clear scenes."""
    return con.execute(f"""
        SELECT p.event_id, s.summer_year AS summer,
               avg(s.nbr_raw) AS landsat_nbr_raw, avg(s.nbr) AS landsat_nbr_corrected,
               avg(s.ndvi) AS landsat_ndvi_stored,
               sum(s.n_l5) * 1.0 / sum(s.clear_scenes) AS l5_share,
               count(*) AS n_controls
        FROM stg_point_summer AS s
        JOIN stg_points AS p USING (point_id)
        JOIN stg_point_screen AS k USING (point_id)
        WHERE p.is_control AND k.keep AND s.valid AND s.is_natural
          AND s.summer_year BETWEEN {SUMMERS.start} AND {SUMMERS.stop - 1}
        GROUP BY p.event_id, s.summer_year
        ORDER BY p.event_id, s.summer_year
    """).df()


# ------------------------------------------------------------------ the tests
def step_tests(frame, column, cluster_col="cluster_id"):
    """Test 1 for one difference column: all fires and by vegetation group,
    with and without the trend."""
    import stage1
    import wild_bootstrap as wb
    rows = []
    for sample, part in [("all", frame)] + [(g, s) for g, s in frame.groupby("veg_group")]:
        part = part.reset_index(drop=True)
        y, cl = part[column].to_numpy(dtype=float), part[cluster_col].to_numpy()
        for trend in (True, False):
            X = step_design(part, trend)
            j = list(X.columns).index("post2013")
            out = wb.wcr_test(y, X.to_numpy(), cl, j, n_draws=N_DRAWS, seed=SEED)
            ci90 = stage1.wcr_interval(y, X.to_numpy(), cl, j, n_draws=N_DRAWS, seed=SEED, level=0.90)
            ci95 = stage1.wcr_interval(y, X.to_numpy(), cl, j, n_draws=N_DRAWS, seed=SEED, level=0.95)
            rows.append({"difference": column, "sample": sample, "trend": trend, "step": out["beta"],
                         "se_cr1": out["se"], "p_wcr": out["p"], "ci90_lo": ci90[0], "ci90_hi": ci90[1],
                         "ci95_lo": ci95[0], "ci95_hi": ci95[1],
                         "verdict": step_verdict(out["beta"], ci90, ci95), "n": len(part),
                         "clusters": len(np.unique(cl)), "n_draws": N_DRAWS})
    return pd.DataFrame(rows)


def l5_share_test(frame, column, cluster_col="cluster_id"):
    import stage1
    import wild_bootstrap as wb
    part = frame[frame["summer"].isin(L5_YEARS)].reset_index(drop=True)
    y, cl = part[column].to_numpy(dtype=float), part[cluster_col].to_numpy()
    X = l5_share_design(part)
    j = list(X.columns).index("l5_share")
    out = wb.wcr_test(y, X.to_numpy(), cl, j, n_draws=N_DRAWS, seed=SEED)
    ci95 = stage1.wcr_interval(y, X.to_numpy(), cl, j, n_draws=N_DRAWS, seed=SEED, level=0.95)
    scaled, flagged = l5_share_flag(out["beta"], ci95)
    return {"difference": column, "coef": out["beta"], "se_cr1": out["se"], "p_wcr": out["p"],
            "ci95_lo": ci95[0], "ci95_hi": ci95[1], "scaled_0_3": scaled,
            "scaled_lo": round(L5_SCALE * ci95[0], 12), "scaled_hi": round(L5_SCALE * ci95[1], 12),
            "flagged": flagged, "n": len(part), "clusters": len(np.unique(cl)), "n_draws": N_DRAWS}


def main(reuse_values=False, index="nbr"):
    import duckdb
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, fire_name, fire_group, veg_group, cluster_id FROM stg_fires "
                    "ORDER BY event_id").df()
    landsat = landsat_means(con)
    con.close()

    rings = fire_rings(fires)
    series, pixels = modis_series(fires, rings, reuse_values)
    frame = (series.merge(landsat, on=["event_id", "summer"], how="inner", validate="one_to_one")
             .merge(fires, on="event_id", validate="many_to_one"))
    # Landsat minus MODIS, before and after the correction. For NDVI the
    # "raw" series is the stored one and the corrected column arrives with
    # the band-level calibration (landsat_means adds it then).
    before = "landsat_nbr_raw" if index == "nbr" else "landsat_ndvi_stored"
    after = "landsat_nbr_corrected" if index == "nbr" else "landsat_ndvi_corrected"
    frame["d_raw"] = frame[before] - frame[f"modis_{index}"]
    frame["d_corrected"] = (frame[after] - frame[f"modis_{index}"]) if after in frame else np.nan
    frame = frame.dropna(subset=["d_raw", "d_corrected"]).sort_values(["event_id", "summer"]).reset_index(drop=True)
    print(f"{index}: {len(frame)} fire-summers with both witnesses, {frame['event_id'].nunique()} fires; "
          f"ring pixels per fire {pixels.groupby('event_id')['keep'].sum().describe()[['min', '50%', 'max']].to_dict()}")

    tests = pd.concat([step_tests(frame, "d_raw"), step_tests(frame, "d_corrected")], ignore_index=True)
    print(tests.round(4).to_string(index=False))
    l5 = pd.DataFrame([l5_share_test(frame, "d_raw"), l5_share_test(frame, "d_corrected")])
    print(l5.round(4).to_string(index=False))

    main_row = tests[(tests["difference"] == "d_corrected") & (tests["sample"] == "all") & tests["trend"]].iloc[0]
    lines = [f"MODIS Test 1 ({index}, corrected, all fires, with trend): {main_row['verdict'].upper()} "
             f"(step {main_row['step']:+.4f}, 90% [{main_row['ci90_lo']:+.4f}, {main_row['ci90_hi']:+.4f}], "
             f"95% [{main_row['ci95_lo']:+.4f}, {main_row['ci95_hi']:+.4f}])"]
    for _, r in tests.iterrows():
        lines.append(f"  {r['difference']:<12} {r['sample']:<10} trend={str(r['trend']):<5} step {r['step']:+.4f} "
                     f"90% [{r['ci90_lo']:+.4f}, {r['ci90_hi']:+.4f}] 95% [{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
                     f"{r['verdict']}")
    for _, r in l5.iterrows():
        lines.append(f"MODIS Test 2 ({index}, {r['difference']}): coefficient x 0.3 = {r['scaled_0_3']:+.4f} "
                     f"[{r['scaled_lo']:+.4f}, {r['scaled_hi']:+.4f}] {'FLAGGED' if r['flagged'] else 'not flagged'}")
    print("\n".join(lines))
    frame.to_csv(OUT / f"modis_series_{index}.csv", index=False)
    tests.to_csv(OUT / f"modis_tests_{index}.csv", index=False)
    l5.to_csv(OUT / f"modis_l5_share_{index}.csv", index=False)
    (pixels.groupby("event_id").agg(pixels_in_box=("keep", "size"), pixels_in_ring=("keep", "sum"))
     .reset_index().to_csv(OUT / "modis_pixels.csv", index=False))
    (OUT / f"modis_report_{index}.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}/modis_*_{index}.csv")


if __name__ == "__main__":
    args = sys.argv[1:]
    idx = args[args.index("--index") + 1] if "--index" in args else "nbr"
    main(reuse_values="--reuse-values" in args, index=idx)
