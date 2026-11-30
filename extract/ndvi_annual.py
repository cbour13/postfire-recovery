"""One NDVI and NBR value per point per summer, from Landsat 5, 7, 8 and 9.

For each fire, every summer (June 1 to August 31) from 7 years before its ignition year
through 2026, at all 2,000 of its points. Nothing is dropped here: a point-summer with no
clear scene keeps its row with empty NDVI and NBR. The warehouse build
(sql/staging/stg_point_summer.sql) decides which summers count.

Sensors by summer: Landsat 5 and 7 up to 2011, Landsat 7 alone in 2012, Landsat 8 from
2013 and Landsat 9 from 2022 (no Landsat 7 from 2013 on).
Sensor decision, made before any analysis result: NBR uses unadjusted reflectance from
every sensor. NDVI uses
Landsat 5 and 7 red and NIR adjusted with the Earth Engine tutorial's ETM+ to OLI
coefficients; Landsat 8 and 9 are never adjusted.

Run from the project folder:  .venv/bin/python -I extract/ndvi_annual.py
Writes data/raw/landsat/point_summer_<event_id>.csv (one file per fire, rather than the
one per year of my original project plan, kept outside the repository) and
docs/figures/day2_spotcheck.png, then runs the checks.

References (docs/references_checked.md):
  Key, C. H., & Benson, N. C. (2006). Landscape assessment (LA): Sampling and analysis
    methods. In D. C. Lutes et al. (Eds.), FIREMON: Fire Effects Monitoring and Inventory System
    (Gen. Tech. Rep. RMRS-GTR-164-CD, pp. LA-1–LA-55). USDA Forest Service, Rocky Mountain
    Research Station.
  Rouse, J. W., Haas, R. H., Schell, J. A., & Deering, D. W. (1974). Monitoring vegetation
    systems in the Great Plains with ERTS. In Third Earth Resources Technology Satellite-1
    Symposium (NASA SP-351, Vol. 1, pp. 309–317). NASA.
  Roy, D. P., Kovalskyy, V., Zhang, H., Vermote, E. F., Yan, L., Kumar, S. S., & Egorov, A. V.
    (2016). Characterization of Landsat-7 to Landsat-8 reflective wavelength and normalized
    difference vegetation index continuity. Remote Sensing of Environment, 185, 57–70.
    https://doi.org/10.1016/j.rse.2015.12.024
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

import glob
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import ee
import matplotlib
matplotlib.use("Agg")   # draw straight to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))   # python -I leaves it off the path
import pipeline_paths as pp  # noqa: E402  (where this run reads and writes; docs/freeze.md)

ee.Initialize(project="postfire-recovery-512320")

POINTS_CSV = str(pp.POINTS_CSV)
OUT_DIR = str(pp.LANDSAT_DIR)
SPOTCHECK_PNG = str(pp.FIGURES / "day2_spotcheck.png")
YEARS_BEFORE = 7                # first summer: ignition year minus 7
LAST_SUMMER = 2026
PARALLEL_REQUESTS = 4          # restricted mode's concurrency limit (a code fix under rule q of
                               # docs/external_test_spec.md; was 8)
ATTEMPTS = 8                   # tries per request, waiting 10, 20, ... s between them (was 4)
TEMPORARY_ERRORS = ("internal error", "timed out", "too many concurrent", "too many requests",
                    "concurrency limit")   # as extract/harmonization_check.TEMPORARY_ERRORS
MIN_CLEAR = 3                   # used only for the check 5 report; nothing is dropped
SEED = 42
COLUMNS = ["point_id", "summer_year", "ndvi", "nbr", "clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9", "sensor_era"]
SPOTCHECK_FIRES = ["CUB COMPLEX (CUB)", "THOMAS"]

SENSORS = {
    "L5": {"collection": "LANDSAT/LT05/C02/T1_L2", "red": "SR_B3", "nir": "SR_B4", "swir2": "SR_B7", "adjust_ndvi": True},
    "L7": {"collection": "LANDSAT/LE07/C02/T1_L2", "red": "SR_B3", "nir": "SR_B4", "swir2": "SR_B7", "adjust_ndvi": True},
    "L8": {"collection": "LANDSAT/LC08/C02/T1_L2", "red": "SR_B4", "nir": "SR_B5", "swir2": "SR_B7", "adjust_ndvi": False},
    "L9": {"collection": "LANDSAT/LC09/C02/T1_L2", "red": "SR_B4", "nir": "SR_B5", "swir2": "SR_B7", "adjust_ndvi": False},
}
# ETM+ to OLI coefficients for NDVI only (decided before any analysis result), from the Earth Engine tutorial
# "Landsat ETM+ to OLI harmonization", on reflectance scaled 0 to 1: (slope, intercept).
RED_ADJUST = (0.9047, 0.0061)
NIR_ADJUST = (0.8462, 0.0412)

# Spot-check colors: NBR and NDVI take the first two categorical slots.
NBR_COLOR, NDVI_COLOR, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#898781", "#fcfcfb"


def sensors_for(summer):
    """Which sensors a summer's median is built from."""
    if summer <= 2011:
        return ["L5", "L7"]
    if summer == 2012:
        return ["L7"]
    return ["L8", "L9"] if summer >= 2022 else ["L8"]


def sensor_era(summer):
    return "L5/L7" if summer <= 2012 else "L8/L9"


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


def sample_summer(task):
    """Sample one summer at one fire's points; temporary Earth Engine errors are retried."""
    summer, features = task
    image = summer_image(summer, features)
    for attempt in range(ATTEMPTS):
        try:
            result = image.reduceRegions(features, ee.Reducer.first(), scale=30).getInfo()["features"]
            break
        except ee.EEException as error:
            temporary = any(w in str(error).lower() for w in TEMPORARY_ERRORS)
            if not temporary or attempt == ATTEMPTS - 1:
                raise
            retries.append(f"summer {summer}: {str(error)[:60]}")
            time.sleep(10 * (attempt + 1))
    rows = []
    for feature in result:
        p = feature["properties"]
        rows.append({"point_id": p["point_id"], "summer_year": summer, "ndvi": p.get("ndvi"), "nbr": p.get("nbr"),
                     **{c: p.get(c) or 0 for c in ["clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"]}})
    return rows


points = pd.read_csv(POINTS_CSV)
fires = points.drop_duplicates("event_id")[["event_id", "fire_name", "fire_group", "ignition_date"]]
os.makedirs(OUT_DIR, exist_ok=True)
retries = []
requests = 0
started = time.time()

# One request per fire and summer, PARALLEL_REQUESTS at a time; one file per fire.
for fire in fires.itertuples():
    here = points[points["event_id"] == fire.event_id]
    features = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]), {"point_id": pid})
        for pid, lon, lat in zip(here["point_id"], here["longitude"], here["latitude"])
    ])
    summers = range(int(fire.ignition_date[:4]) - YEARS_BEFORE, LAST_SUMMER + 1)
    # Resume (a code fix under rule q of docs/external_test_spec.md): a fire whose file
    # is already complete is not requested again.
    saved = f"{OUT_DIR}/point_summer_{fire.event_id}.csv"
    if os.path.exists(saved) and len(pd.read_csv(saved, usecols=["point_id"])) == len(here) * len(summers):
        print(f"{fire.fire_name}: already saved, skipped")
        continue
    with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
        rows = [row for result in pool.map(sample_summer, [(s, features) for s in summers]) for row in result]
    requests += len(summers)
    table = pd.DataFrame(rows).sort_values(["point_id", "summer_year"])
    table["sensor_era"] = table["summer_year"].map(sensor_era)
    for column in ["clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"]:
        table[column] = table[column].astype(int)
    table[COLUMNS].to_csv(f"{OUT_DIR}/point_summer_{fire.event_id}.csv", index=False)
    print(f"{fire.fire_name}: {len(table)} rows, summers {summers.start} to {summers.stop - 1} "
          f"({time.time() - started:.0f} s so far)")
runtime = time.time() - started

# Read everything back for the checks and the spot check.
data = pd.concat([pd.read_csv(path).assign(event_id=os.path.basename(path)[13:-4])
                  for path in sorted(glob.glob(f"{OUT_DIR}/point_summer_*.csv"))], ignore_index=True)
data = data.merge(fires[["event_id", "fire_name", "fire_group", "ignition_date"]], on="event_id")


def report(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")


print("\nChecks")
first = data.groupby("point_id")["summer_year"].agg(["min", "max", "count", "nunique"])
point_first = points.set_index("point_id")["ignition_date"].str[:4].astype(int) - YEARS_BEFORE
expected_rows = (LAST_SUMMER - point_first + 1)
complete = (first["min"].eq(point_first.loc[first.index]) & first["max"].eq(LAST_SUMMER)
            & first["count"].eq(expected_rows.loc[first.index]) & first["nunique"].eq(first["count"]))
report("1 every point has one row for every summer from ignition year - 7 through 2026",
       len(first) == len(points) and complete.all() and len(data) == expected_rows.sum(),
       f"total rows {len(data):,} (expected {expected_rows.sum():,})")

present = data[["ndvi", "nbr"]].notna()
in_range = ((data[["ndvi", "nbr"]].abs() <= 1) | ~present).all().all()
empty_when_none = (~present[data["clear_scenes"] == 0]).all().all()
sums = data["clear_scenes"].eq(data[["n_l5", "n_l7", "n_l8", "n_l9"]].sum(axis=1)).all()
present_when_clear = present[data["clear_scenes"] > 0].all().all()
report("2 indices in -1 to 1; empty where clear_scenes is 0; clear_scenes = sum of sensor counts",
       in_range and empty_when_none and sums,
       f"in range {in_range}, empty when 0 {empty_when_none}, sums match {sums}, "
       f"present whenever clear_scenes > 0 {present_when_clear}")

y = data["summer_year"]
rules = {
    "n_l7 = 0 from 2013": (data.loc[y >= 2013, "n_l7"] == 0).all(),
    "n_l8 = n_l9 = 0 before 2013": (data.loc[y < 2013, ["n_l8", "n_l9"]] == 0).all().all(),
    "n_l5 = 0 after 2011": (data.loc[y > 2011, "n_l5"] == 0).all(),
    "n_l9 = 0 before 2022": (data.loc[y < 2022, "n_l9"] == 0).all(),
}
report("3 sensor rules", all(rules.values()), rules)

# 4. Recompute 20 random 2012 point-summers from the individual Landsat 7 scenes, sampled on
#    the same 30 m grid as the composites, with and without the adjustment.
random.seed(SEED)
candidates = data[(y == 2012) & (data["clear_scenes"] > 0)]
picked = candidates.loc[random.sample(list(candidates.index), 20)]
location = points.set_index("point_id")[["longitude", "latitude"]]
def scene_column(region, name):
    """One band's values from a getRegion result, one per clear scene."""
    position = region[0].index(name)
    return [r[position] for r in region[1:] if r[position] is not None]


worst = {"ndvi_adjusted": 0.0, "nbr_unadjusted": 0.0}
ndvi_unadjusted_gap = []
for row in picked.itertuples():
    point = ee.Geometry.Point(location.loc[row.point_id].tolist())
    adjusted = summer_scenes("L7", 2012, point, adjust=True).getRegion(point, 30, "EPSG:4326").getInfo()
    unadjusted = summer_scenes("L7", 2012, point, adjust=False).getRegion(point, 30, "EPSG:4326").getInfo()
    worst["ndvi_adjusted"] = max(worst["ndvi_adjusted"],
                                 abs(row.ndvi - statistics.median(scene_column(adjusted, "ndvi"))))
    worst["nbr_unadjusted"] = max(worst["nbr_unadjusted"],
                                  abs(row.nbr - statistics.median(scene_column(unadjusted, "nbr"))))
    ndvi_unadjusted_gap.append(abs(row.ndvi - statistics.median(scene_column(unadjusted, "ndvi"))))
report("4 2012 NDVI matches the adjusted value and NBR the unadjusted value, within 0.0005",
       max(worst.values()) <= 0.0005,
       f"largest gaps {({k: round(v, 7) for k, v in worst.items()})}; stored NDVI vs unadjusted NDVI: "
       f"median gap {statistics.median(ndvi_unadjusted_gap):.4f}")

share = (data.assign(enough=data["clear_scenes"] >= MIN_CLEAR)
         .pivot_table(index="sensor_era", columns="fire_group", values="enough", aggfunc="mean").round(3))
print("5 share of point-summers with at least 3 clear scenes (report only):")
print(share.to_string())

# 4 (the step). Spot check: NBR and NDVI by summer for the lowest severity-4 burned point_id
#    in CUB COMPLEX (CUB) and THOMAS.
spot_fires = [n for n in SPOTCHECK_FIRES if n in set(points["fire_name"])]   # the spot check's fires, when listed
spot_notes = []
if spot_fires:
    fig, axes = plt.subplots(len(spot_fires), 1, figsize=(10, 7.5), facecolor=SURFACE, squeeze=False)
    axes = axes[:, 0]
    for ax, name in zip(axes, spot_fires):
        severe = points[(points["fire_name"] == name) & ~points["is_control"] & (points["severity_class"] == 4)]
        point_id = severe["point_id"].min()
        series = data[data["point_id"] == point_id].sort_values("summer_year")
        ignition = pd.Timestamp(severe["ignition_date"].iloc[0])
        for index, color in [("nbr", NBR_COLOR), ("ndvi", NDVI_COLOR)]:
            ax.plot(series["summer_year"], series[index], color=color, linewidth=2, label=index.upper())
            few = series["clear_scenes"] < MIN_CLEAR
            ax.scatter(series.loc[~few, "summer_year"], series.loc[~few, index], color=color, s=24, zorder=3)
            ax.scatter(series.loc[few, "summer_year"], series.loc[few, index], facecolor=SURFACE, edgecolor=color,
                       s=24, zorder=3)
            ax.annotate(index.upper(), (series["summer_year"].iloc[-1], series[index].iloc[-1]), color=color,
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        fire_year = ignition.year + (ignition.dayofyear - 1) / 365
        ax.axvline(fire_year, color=INK, linestyle="--", linewidth=1)
        ax.text(fire_year, ax.get_ylim()[1], f" ignition {ignition.date()}", color=INK, fontsize=8, va="top")
        ax.axvline(2012.5, color=MUTED, linestyle=":", linewidth=1.5)
        ax.text(2012.5, ax.get_ylim()[0], " Landsat 7 to 8 switch", color=MUTED, fontsize=8, va="bottom")
        ax.set_title(f"{name}: {point_id} (burned, severity 4)", loc="left", fontsize=10, color=INK)
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c3c2b7")
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.5)
        first_post = ignition.year if ignition < pd.Timestamp(year=ignition.year, month=6, day=1) else ignition.year + 1
        last_pre = ignition.year if ignition > pd.Timestamp(year=ignition.year, month=8, day=31) else ignition.year - 1
        before = series.loc[series["summer_year"] <= last_pre, "nbr"].dropna()   # summers that ended before ignition
        after = series.loc[series["summer_year"] == first_post, "nbr"]
        spot_notes.append(f"{name} {point_id}: NBR last summer before the fire {before.iloc[-1]:.3f}, "
                          f"first summer after ({first_post}) {after.iloc[0]:.3f}")
    axes[-1].set_xlabel("Summer (June 1 to August 31)", color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Spot check: NBR and NDVI by summer. Hollow markers: fewer than 3 clear scenes.",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(SPOTCHECK_PNG, dpi=200, facecolor=SURFACE)
    plt.close(fig)

pd.set_option("display.width", 250)
print("\nRows per fire:")
print(data.groupby("fire_name", sort=False).size().to_string())
print(f"\nEarth Engine: {requests} sampling requests (one per fire and summer) plus 40 for check 4, "
      f"{runtime / 60:.1f} minutes")
print("Retried temporary Earth Engine errors:", retries or "none")
print("Spot check:", *spot_notes, sep="\n  ")
print(f"Saved {SPOTCHECK_PNG}")
