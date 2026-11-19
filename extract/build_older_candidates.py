"""Build extract/candidates_older.csv and add severity and reburn columns to extract/fires.csv.

Paths come from this file's location; the command-line arguments below change them.
Run from the project folder:  .venv/bin/python extract/build_older_candidates.py

What it does:
- Queries MTBS for the 150 largest wildfires that started in California, ignited 2000-2010.
- Measures their land-cover shares on the 2001 NLCD map, as check_veg_types.py does.
- Measures hectares of MTBS burn severity classes 1-4, for them and for the fires in fires.csv.
- Measures how much of each fire burned again later, from MTBS and CAL FIRE FRAP perimeters.

References (docs/references_checked.md):
  Monitoring Trends in Burn Severity (MTBS), USDA Forest Service, Earth Engine copy: burned
    area boundaries USFS/GTAC/MTBS/burned_area_boundaries/v1, read Nov 6 to 7, 2026; annual burn
    severity mosaics USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1, band Severity, 30 m,
    collection updated 2026-07-07, sampled Nov 7 and read again Nov 17, 2026. Class names from
    the mosaics' metadata (Severity_class_names): 1 Unburned to Low, 2 Low, 3 Moderate, 4 High.
    Reference: Eidenshink, J., Schwind, B., Brewer, K., Zhu, Z.-L., Quayle, B., & Howard, S.
    (2007). A project for monitoring trends in burn severity. Fire Ecology, 3(1), 3–21.
    https://doi.org/10.4996/fireecology.0301003
  USGS / MRLC NLCD 2019 data release, Earth Engine USGS/NLCD_RELEASES/2019_REL/NLCD, layers
    2001 (older fires) and 2016 (recent fires); read Nov 6 to 7, 2026.
"""

import argparse
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ee.Initialize(project="postfire-recovery-512320")

# The project folder is one level above extract/, where this file lives.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Optional command-line arguments; by default the project's own files are used.
parser = argparse.ArgumentParser(description="Build candidates_older.csv and add severity and reburn columns to fires.csv.")
parser.add_argument("--fires-path", type=Path, default=PROJECT_ROOT / "extract" / "fires.csv",
                    help="fires.csv to read, then save with the severity and reburn columns added")
parser.add_argument("--candidates-out", type=Path, default=PROJECT_ROOT / "extract" / "candidates_older.csv",
                    help="where to save the candidate table")
parser.add_argument("--frap-path", type=Path, default=PROJECT_ROOT / "data" / "external" / "frap" / "fire25_1.gdb",
                    help="CAL FIRE FRAP fire perimeter geodatabase")
parser.add_argument("--mtbs-path", type=Path, default=PROJECT_ROOT / "data" / "external" / "mtbs_needed.gpkg",
                    help="saved MTBS perimeters for the reburn step; downloaded if the file doesn't exist")
args = parser.parse_args()

FIRES_CSV = args.fires_path
OUTPUT_CSV = args.candidates_out
FRAP_GDB = args.frap_path
MTBS_GPKG = args.mtbs_path

FRAP_LAYER = "firep25_1"      # the fire perimeter layer in the FRAP geodatabase
FRAP_RX_LAYER = "rxburn25_1"  # the prescribed burn layer in the same geodatabase
CA_ALBERS = "EPSG:3310"       # California Albers: an equal-area projection in metres
ID_CHUNK = 25                 # fires per Earth Engine request when finding later fires
GEOMETRY_CHUNK = 20           # outlines per Earth Engine request when downloading them

CANDIDATE_COLUMNS = [
    "event_id", "fire_name", "ignition_date", "acres",
    "pct_evergreen_forest", "pct_other_forest", "pct_shrub", "pct_grass", "pct_developed", "veg_group",
    "ha_sev1", "ha_sev2", "ha_sev3", "ha_sev4", "reburn_share_full", "reburn_share_6yr",
    "flag_developed_over_10", "flag_high_sev_under_100ha", "flag_reburn_full_over_50", "flag_landcover_after_fire",
]
FIRE_COLUMNS = ["ha_sev1", "ha_sev2", "ha_sev3", "ha_sev4", "reburn_share_full", "reburn_share_6yr"]

# Candidates dropped after review. Only their rows are removed: their MTBS outlines
# still count as later fires when measuring reburn for the other fires.
EXCLUDED_CANDIDATES = [
    "CA3262111684920031026",  # MINE/OTAY: part of its outline is in Mexico
    "CA3722312142820070903",  # LICK: no severity data
    "CA3708212221420090812",  # LOCKHEED: no severity data
]

mtbs = ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1")
landcover_2001 = (
    ee.ImageCollection("USGS/NLCD_RELEASES/2019_REL/NLCD")
    .filter(ee.Filter.eq("system:index", "2001"))
    .first()
    .select("landcover")
)
severity_mosaics = ee.ImageCollection("USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1")

# NLCD class groups and landcover_shares(), copied unchanged from check_veg_types.py
EVERGREEN_FOREST = [42]        # conifers, but also California live oaks
OTHER_FOREST = [41, 43]        # deciduous and mixed forest
SHRUB = [52]                   # shrub/scrub, which includes chaparral
GRASS = [71]                   # grassland/herbaceous
DEVELOPED = [21, 22, 23, 24]   # roads, houses, towns

PCT_COLS = ["pct_evergreen_forest", "pct_other_forest", "pct_shrub", "pct_grass", "pct_developed"]


def landcover_shares(event_id, landcover):
    """Return the share of each land-cover group inside one fire's perimeter."""
    perimeter = mtbs.filter(ee.Filter.eq("Event_ID", event_id)).first().geometry()
    counts = (
        landcover.reduceRegion(
            reducer=ee.Reducer.frequencyHistogram(),
            geometry=perimeter,
            scale=30,
            maxPixels=1e10,
        )
        .get("landcover")
        .getInfo()
    )
    total = sum(counts.values())

    def share(codes):
        return sum(counts.get(str(code), 0) for code in codes) / total

    return {
        "pct_evergreen_forest": share(EVERGREEN_FOREST),
        "pct_other_forest": share(OTHER_FOREST),
        "pct_shrub": share(SHRUB),
        "pct_grass": share(GRASS),
        "pct_developed": share(DEVELOPED),
    }


def severity_hectares(event_id, year):
    """Hectares of MTBS severity classes 1-4 inside one fire's perimeter.

    Uses the CONUS severity mosaic for the fire's ignition year. The mosaics have no
    year or area property, so the image is picked by its ID, mtbs_CONUS_<year>.
    Each 30 m pixel is 0.09 ha.
    """
    perimeter = mtbs.filter(ee.Filter.eq("Event_ID", event_id)).first().geometry()
    mosaic = severity_mosaics.filter(ee.Filter.eq("system:index", f"mtbs_CONUS_{year}")).first().select("Severity")
    counts = (
        mosaic.reduceRegion(
            reducer=ee.Reducer.frequencyHistogram(),
            geometry=perimeter,
            scale=30,
            maxPixels=1e10,
        )
        .get("Severity")
        .getInfo()
    ) or {}   # no severity pixels at all means 0 ha in every class
    return {f"ha_sev{c}": round(counts.get(str(c), 0) * 0.09, 1) for c in range(1, 5)}


def chunks(items, size):
    """Split a list into pieces of at most `size` items."""
    return [items[i:i + size] for i in range(0, len(items), size)]


def download_mtbs_needed(event_ids, path):
    """Download and save the MTBS perimeters the reburn step needs.

    That is the given fires, plus every MTBS fire of any type that touches one of
    them and ignited after it. Outlines are simplified to within 30 m, and only
    Event_ID and Ig_Date are kept.
    """
    def add_later_ids(fire):
        later = mtbs.filterBounds(fire.geometry()).filter(ee.Filter.gt("Ig_Date", fire.get("Ig_Date")))
        return fire.set("later_ids", later.aggregate_array("Event_ID"))

    # Find the later fires, a chunk of fires at a time.
    needed = set(event_ids)
    id_chunks = chunks(event_ids, ID_CHUNK)
    for chunk in id_chunks:
        found = mtbs.filter(ee.Filter.inList("Event_ID", chunk)).map(add_later_ids).aggregate_array("later_ids").getInfo()
        for ids in found:
            needed.update(ids)

    # Download the simplified outlines a chunk at a time, so no request is too large.
    geometry_chunks = chunks(sorted(needed), GEOMETRY_CHUNK)
    frames = []
    for chunk in geometry_chunks:
        fc = (
            mtbs.filter(ee.Filter.inList("Event_ID", chunk))
            .map(lambda f: f.simplify(maxError=30))
            .select(["Event_ID", "Ig_Date"])
        )
        frames.append(gpd.GeoDataFrame.from_features(fc.getInfo()["features"], crs="EPSG:4326"))
    perimeters = pd.concat(frames, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    perimeters.to_file(path, driver="GPKG")
    print(f"Downloaded {len(perimeters)} MTBS perimeters to {path}: {len(id_chunks)} requests of up to "
          f"{ID_CHUNK} fires to find later fires, {len(geometry_chunks)} of up to {GEOMETRY_CHUNK} outlines")
    return perimeters


def repair(layer, name):
    """Fix invalid shapes with make_valid; valid shapes are left as they are.

    The "structure" method keeps the ground covered by overlapping parts, where the
    default method can turn an overlap into a hole.
    """
    invalid = ~layer.geometry.is_valid
    layer.loc[invalid, "geometry"] = layer.loc[invalid, "geometry"].make_valid(method="structure", keep_collapsed=False)
    print(f"{name}: repaired {invalid.sum()} invalid shapes with make_valid")
    return layer


def reburn_shares(event_id, ignition, outline, mtbs_local, frap):
    """Return (reburn_share_full, reburn_share_6yr) for one fire.

    Later fires are MTBS and FRAP perimeters that started more than 30 days after this
    fire's ignition (so its own FRAP record isn't counted), apart from its own MTBS
    record. A FRAP record with no date counts only if its year is after the ignition year.
    """
    after_30_days = ignition + pd.Timedelta(days=30)
    six_years_on = ignition + pd.DateOffset(years=6)

    # Only perimeters that touch this fire can overlap it.
    m = mtbs_local.iloc[mtbs_local.sindex.query(outline, predicate="intersects")]
    f = frap.iloc[frap.sindex.query(outline, predicate="intersects")]

    m_later = m[(m["Event_ID"] != event_id) & (m["start"] > after_30_days)]
    dated = f["start"].notna()
    f_later = f[(dated & (f["start"] > after_30_days)) | (~dated & (f["YEAR_"] > ignition.year))]

    # Within 6 years: started before ignition + 6 calendar years. An undated FRAP record
    # counts only if its year is 1-5 years after; year +6 could fall either side.
    m_6yr = m_later[m_later["start"] < six_years_on]
    f_6yr = f_later[(f_later["start"] < six_years_on) | (f_later["start"].isna() & (f_later["YEAR_"] < ignition.year + 6))]

    def share(later):
        # Clip each later fire to this outline and merge the pieces, so ground that
        # burned more than once later is only counted once.
        if later.empty:
            return 0.0
        reburned = shapely.union_all(shapely.intersection(later.to_numpy(), outline))
        return round(reburned.area / outline.area, 3)

    return (share(pd.concat([m_later.geometry, f_later.geometry])),
            share(pd.concat([m_6yr.geometry, f_6yr.geometry])))


# 1. The 150 largest wildfires that started in California (Event_ID begins "CA"),
#    ignited 2000-01-01 to 2010-12-31. Ig_Date is midnight California time stored
#    as UTC, so whole-day UTC boundaries select the right local dates.
candidates_fc = (
    mtbs.filter(ee.Filter.stringStartsWith("Event_ID", "CA"))
    .filter(ee.Filter.eq("Incid_Type", "Wildfire"))
    .filter(ee.Filter.gte("Ig_Date", ee.Date("2000-01-01").millis()))
    .filter(ee.Filter.lt("Ig_Date", ee.Date("2011-01-01").millis()))
    .sort("BurnBndAc", False)
    .limit(150)
)

# Download only the properties, not the outlines.
props = ["Event_ID", "Incid_Name", "Ig_Date", "BurnBndAc"]
features = candidates_fc.select(props, retainGeometry=False).getInfo()["features"]
candidates = pd.DataFrame([f["properties"] for f in features], columns=props)
candidates.columns = ["event_id", "fire_name", "ignition_date", "acres"]
candidates["ignition_date"] = pd.to_datetime(candidates["ignition_date"], unit="ms").dt.strftime("%Y-%m-%d")

# Drop the excluded candidates. They are not replaced by other fires.
candidates = candidates[~candidates["event_id"].isin(EXCLUDED_CANDIDATES)].reset_index(drop=True)

fires = pd.read_csv(FIRES_CSV)
all_ids = list(candidates["event_id"]) + list(fires["event_id"])
ignition_dates = dict(zip(candidates["event_id"], candidates["ignition_date"]))
ignition_dates.update(zip(fires["event_id"], fires["ignition_date"]))

# 2. Land-cover shares on the 2001 map, rounded and grouped the same way as
#    check_veg_types.py: percentages to 1 decimal, forest if forest >= 50%.
shares = []
for event_id in candidates["event_id"]:
    shares.append(landcover_shares(event_id, landcover_2001))
    print("land cover done:", event_id)
shares = (pd.DataFrame(shares) * 100).round(1)
candidates = pd.concat([candidates, shares], axis=1)
forest_share = candidates["pct_evergreen_forest"] + candidates["pct_other_forest"]
candidates["veg_group"] = forest_share.ge(50).map({True: "forest", False: "shrubland"})

# 3. Severity area (hectares of classes 1-4) for every candidate and every fire in fires.csv.
severity = {}
for event_id in all_ids:
    severity[event_id] = severity_hectares(event_id, int(ignition_dates[event_id][:4]))
    print("severity done:", event_id)

# 4. Reburn shares, measured locally in California Albers from the saved MTBS
#    perimeters (downloaded on the first run) and the FRAP perimeters.
if MTBS_GPKG.exists():
    mtbs_local = gpd.read_file(MTBS_GPKG)
    print("Using saved MTBS perimeters:", MTBS_GPKG)
else:
    mtbs_local = download_mtbs_needed(all_ids, MTBS_GPKG)
missing = sorted(set(all_ids) - set(mtbs_local["Event_ID"]))
if missing:
    raise ValueError(f"{MTBS_GPKG} lacks {len(missing)} of the {len(all_ids)} fires, e.g. {missing[:3]}. "
                     "Delete the file and rerun to download it again.")
mtbs_local = repair(mtbs_local.to_crs(CA_ALBERS), "MTBS")
mtbs_local["start"] = pd.to_datetime(mtbs_local["Ig_Date"], unit="ms").dt.normalize()

# FRAP later fires: wildfire perimeters, whose start date is ALARM_DATE, plus prescribed
# burns, whose start date is START_DATE. Both layers use YEAR_ when the date is missing.
frap_fires = gpd.read_file(FRAP_GDB, layer=FRAP_LAYER, columns=["ALARM_DATE", "YEAR_"], engine="pyogrio")
frap_rx = gpd.read_file(FRAP_GDB, layer=FRAP_RX_LAYER, columns=["START_DATE", "YEAR_"], engine="pyogrio")
frap = pd.concat([frap_fires.rename(columns={"ALARM_DATE": "start_date"}),
                  frap_rx.rename(columns={"START_DATE": "start_date"})], ignore_index=True)
frap = repair(frap.to_crs(CA_ALBERS), "FRAP")
# Start dates are stored in UTC at midnight (one burn at 07:00, which is midnight in
# California), so the UTC date is the calendar date.
frap["start"] = pd.to_datetime(frap["start_date"], utc=True).dt.tz_localize(None).dt.normalize()

outlines = mtbs_local.set_index("Event_ID").geometry
per_fire = {}
for event_id in all_ids:
    full, six = reburn_shares(event_id, pd.Timestamp(ignition_dates[event_id]), outlines[event_id], mtbs_local, frap)
    per_fire[event_id] = {**severity[event_id], "reburn_share_full": full, "reburn_share_6yr": six}
per_fire = pd.DataFrame.from_dict(per_fire, orient="index")

# 5. Flags, then the candidate table in the agreed column order, largest first.
candidates = candidates.join(per_fire, on="event_id")
candidates["flag_developed_over_10"] = candidates["pct_developed"] > 10
candidates["flag_high_sev_under_100ha"] = candidates["ha_sev4"] < 100
candidates["flag_reburn_full_over_50"] = candidates["reburn_share_full"] > 0.5
candidates["flag_landcover_after_fire"] = candidates["ignition_date"].str[:4].isin(["2000", "2001"])
candidates = candidates[CANDIDATE_COLUMNS].sort_values("acres", ascending=False, kind="stable")

# 6. fires.csv: drop the old reburn_share column and add the six new columns at the end.
#    Assigning by name replaces a column's values if it already exists.
fires = fires.drop(columns=["reburn_share"], errors="ignore")
for col in FIRE_COLUMNS:
    fires[col] = fires["event_id"].map(per_fire[col])

# 7. Save both files, only after everything above has worked.
candidates.to_csv(OUTPUT_CSV, index=False)
fires.to_csv(FIRES_CSV, index=False)

# 8. Print the table, the counts and the checks for picking fires.
pd.set_option("display.width", 320)
pd.set_option("display.max_columns", None)
print()
print(candidates.to_string(index=False))

low_reburn = ~candidates["flag_reburn_full_over_50"]
enough_high = ~candidates["flag_high_sev_under_100ha"]
counts = pd.DataFrame({
    "all": candidates["veg_group"].value_counts(),
    "reburn_full <= 0.5": candidates.loc[low_reburn, "veg_group"].value_counts(),
    "ha_sev4 >= 100": candidates.loc[enough_high, "veg_group"].value_counts(),
    "both": candidates.loc[low_reburn & enough_high, "veg_group"].value_counts(),
}).fillna(0).astype(int)
print("\nCandidates by veg_group:")
print(counts.to_string())

both = candidates[low_reburn & enough_high & (candidates["veg_group"] == "forest")]
print(f"\nForest candidates with neither flag ({len(both)}), largest first:")
print(both[["event_id", "fire_name", "ignition_date", "acres", "ha_sev4",
            "reburn_share_full", "reburn_share_6yr"]].to_string(index=False))

print("\nRecent fires in fires.csv:")
print(fires[["fire_name", "ignition_date", "veg_group", "ha_sev4",
             "reburn_share_full", "reburn_share_6yr"]].to_string(index=False))

undated = frap[frap["start"].isna()]
touching = np.unique(undated.sindex.query(outlines.loc[all_ids].to_numpy(), predicate="intersects")[1])
print(f"\nFRAP records (fire perimeters and prescribed burns) with no start date: {len(undated)}; "
      f"of those, overlapping any of the {len(all_ids)} fires: {len(touching)}")
print(f"\nSaved {len(candidates)} candidates to {OUTPUT_CSV} "
      f"and {len(FIRE_COLUMNS)} new columns for {len(fires)} fires to {FIRES_CSV}")
