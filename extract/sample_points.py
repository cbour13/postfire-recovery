"""Build the fire table from the MTBS burned-area outlines, then sample the points.

First (steps 1 to 5 below): read the event IDs from extract/fires.csv, load each
fire's MTBS outline from Earth Engine, check that every fire was found, and save
one row per fire to data/raw/fires_table.csv. Then (the second numbered list
below): sample burned and control points in each fire's sampling areas, describe
every point, and save data/raw/points.csv, data/raw/points.gpkg and
data/interim/class_areas.csv.

Run from your project folder:  python extract/sample_points.py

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
  SRTM elevation, Earth Engine USGS/SRTMGL1_003, with slope and aspect from
    ee.Terrain.products; read Nov 7, 2026. Reference: Farr, T. G., et al. (2007). The Shuttle
    Radar Topography Mission. Reviews of Geophysics, 45(2), RG2004.
    https://doi.org/10.1029/2005RG000183
  JRC Global Surface Water, Earth Engine JRC/GSW1_4/GlobalSurfaceWater, band max_extent (every
    pixel that was ever water, 1984 to 2021); read Nov 7, 2026. Reference: Pekel, J.-F., Cottam,
    A., Gorelick, N., & Belward, A. S. (2016). High-resolution mapping of global surface water
    and its long-term changes. Nature, 540, 418–422. https://doi.org/10.1038/nature20584
  USDA Forest Service, Activity FACTS Common Attributes, Region 05,
    https://data.fs.usda.gov/geodata/edw/edw_resources/fc/Actv_CommonAttribute_PL_Region05.zip;
    downloaded Nov 7, 2026 (file date of the zip); the geodatabase files inside are dated Nov 1,
    2026, and no other extract date is recorded; used Nov 7, 2026.
  Google Earth Engine. Reference: Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S.,
    Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for
    everyone. Remote Sensing of Environment, 202, 18–27.
    https://doi.org/10.1016/j.rse.2017.06.031
"""

import os

import ee
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))   # python -I leaves it off the path
import pipeline_paths as pp  # noqa: E402  (where this run reads and writes; docs/freeze.md)

ee.Initialize(project="postfire-recovery-512320")  # <- your Cloud project ID

FIRES_CSV = str(pp.FIRES_CSV)
OUTPUT_CSV = str(pp.FIRES_TABLE_CSV)

# MTBS property names we need, and what we call them in our table.
MTBS_COLUMNS = {
    "Event_ID": "event_id",
    "Incid_Name": "fire_name",
    "Ig_Date": "ignition_date",
    "BurnBndAc": "acres",
    "BurnBndLat": "centroid_lat",
    "BurnBndLon": "centroid_lon",
}


def load_fire_outlines(event_ids):
    """Return the MTBS burned-area outlines for the given event IDs."""
    mtbs = ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1")
    return mtbs.filter(ee.Filter.inList("Event_ID", event_ids))


def get_properties(outlines):
    """Download the outlines' properties, without their shapes, as a DataFrame."""
    # retainGeometry=False drops the outline shapes on the Earth Engine side, so
    # only names and numbers are downloaded, not thousands of boundary points.
    no_shapes = outlines.select(list(MTBS_COLUMNS), retainGeometry=False)
    features = no_shapes.getInfo()["features"]
    return pd.DataFrame([f["properties"] for f in features], columns=list(MTBS_COLUMNS))


def build_fire_table(outlines, fires):
    """One row per fire: MTBS name, date, size and centroid, plus our labels."""
    table = get_properties(outlines).rename(columns=MTBS_COLUMNS)

    # Ig_Date is milliseconds since 1970. MTBS stores midnight California time
    # (07:00 or 08:00 UTC), so the UTC calendar date is the local ignition date.
    table["ignition_date"] = pd.to_datetime(table["ignition_date"], unit="ms").dt.strftime("%Y-%m-%d")

    # MTBS stores the centroid as text (e.g. "37.635"), so convert it to numbers.
    table["centroid_lat"] = table["centroid_lat"].astype(float)
    table["centroid_lon"] = table["centroid_lon"].astype(float)

    # Carry over veg_type, veg_group and fire_group from fires.csv, keeping its row order.
    table = fires[["event_id", "veg_type", "veg_group", "fire_group"]].merge(table, on="event_id")
    return table[["event_id", "fire_name", "ignition_date", "acres",
                  "centroid_lat", "centroid_lon", "veg_type", "veg_group", "fire_group"]]


def check_all_found(event_ids, found_ids):
    """Stop with a clear error if any fire from fires.csv is missing from MTBS."""
    missing = sorted(set(event_ids) - set(found_ids))
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(event_ids)} fires not found in MTBS: {', '.join(missing)}"
        )


# 1. Read the event IDs from our shortlist.
fires = pd.read_csv(FIRES_CSV)
event_ids = fires["event_id"].tolist()

# 2. Load the matching fire outlines from MTBS (later steps sample points inside them).
outlines = load_fire_outlines(event_ids)

# 3. Build the fire table from the outlines' properties.
fire_table = build_fire_table(outlines, fires)

# 4. Stop if any fire from fires.csv was not found in MTBS.
check_all_found(event_ids, fire_table["event_id"])

# 5. Save the table and print it.
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
fire_table.to_csv(OUTPUT_CSV, index=False)
print(fire_table.to_string(index=False))
print(f"\nSaved {len(fire_table)} fires to {OUTPUT_CSV}")


# ---------------------------------------------------------------------------
# Sample burned and control points, then describe every point.
#
# 2. Burned points: 250 per MTBS severity class 1 to 4 inside each fire's
#    burned_sampling_area, on pixels that were never surface water.
# 3. Control points: 1,000 per fire inside its control_ring, same water mask.
# 4. Elevation, slope, aspect and NLCD land cover from Earth Engine, pulled with
#    getInfo one fire at a time, so there is no Drive export to download by hand.
# 5. Distance to edge, reburn, previous fire, management and park or wilderness,
#    measured locally in California Albers (EPSG:3310).
# 6. Save data/raw/points.csv, data/raw/points.gpkg and data/interim/class_areas.csv.
# 7. Draw two check maps, then run the checks and print the report.
# ---------------------------------------------------------------------------

# These imports sit here, not at the top, so that step 1 above stays exactly as it was.
import json
import sys

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")   # draw straight to files
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pyogrio
import shapely

AREAS_GPKG = str(pp.AREAS_GPKG)
FACTS_CODES_CSV = str(pp.FACTS_CODES_CSV)
MTBS_CA_GPKG = str(pp.EXTERNAL_LAYERS / "mtbs_ca" / "mtbs_ca.gpkg")
FRAP_GDB = str(pp.EXTERNAL_LAYERS / "frap" / "fire25_1.gdb")
FACTS_GDB = str(pp.EXTERNAL_LAYERS / "facts" / "Actv_CommonAttribute_PL_Region05.gdb")
FACTS_LAYER = "Actv_CommonAttribute_PL"
OWNERSHIP_SHP = str(pp.EXTERNAL_LAYERS / "ownership" / "Land_Ownership.shp")
PADUS_GDB = str(pp.EXTERNAL_LAYERS / "padus" / "PADUS4_1_StateCA.gdb")
PADUS_LAYER = "PADUS4_1Comb_DOD_Trib_NGP_Fee_Desig_Ease_State_CA"
POINTS_CSV = str(pp.POINTS_CSV)
POINTS_GPKG = str(pp.POINTS_GPKG)
CLASS_AREAS_CSV = str(pp.CLASS_AREAS_CSV)
FIGURES_DIR = str(pp.FIGURES)
MAP_FIRES = ["THOMAS", "HONEYDEW"]

CA_ALBERS = "EPSG:3310"         # California Albers, in metres
SEED = 42
SEVERITY_CLASSES = [1, 2, 3, 4]
POINTS_PER_CLASS = 250
CONTROL_POINTS = 1000
PIXEL_HA = 0.09                 # one 30 m pixel
NLCD_YEAR = {"recent": "2016", "older": "2001"}
GAP_DAYS = 30
FACTS_BURN_CODES = ["1111", "1112", "1113"]
# PAD-US (FeatClass, Des_Tp), decided before any analysis result
PARK_WILDERNESS = [("Fee", "NP"), ("Designation", "WA")]
INSIDE_TOLERANCE_M = 22         # half a 30 m pixel's diagonal
POINT_COLUMNS = [
    "point_id", "event_id", "fire_name", "fire_group", "veg_group", "ignition_date", "is_control",
    "severity_class", "area_weight", "longitude", "latitude", "elevation_m", "slope_deg", "aspect_deg",
    "nlcd_class", "dist_to_edge_m", "prev_fire_year", "reburn_date", "reburn_year", "reburn_source",
    "mgmt_date", "mgmt_year", "mgmt_code", "mgmt_category", "park_or_wilderness",
]

# The per-record rule for generic FACTS codes, the same as in prepare_sampling_areas.py
# (copied rather than imported, because importing that script would run it).
GENERIC_WORK_METHODS = {"Cut trees and brush", "Hand cut, cut surface treatment", "Fire", "Prescribed Burn",
                        "Mechanical", "Mobile Ground", "Tractor Logging", "Helicopter", "Single Span Skyline",
                        "Multispan Skyline", "Highlead", "Utilizer - Chip"}
GENERIC_WORK_EQUIPMENT = {"Chain Saw", "Hoedad"}   # a saw means cutting; a hoedad is a planting tool
GENERIC_OTHER_METHODS = {"Not Applicable", "Installation", "Maintenance", "Removal", "Local Method", "Biomass",
                         "Wildfire", "Manual", "Hand piling", "Power Hand"}

# Map colors: severity is ordered, so one blue ramp from light to dark; controls get a
# separate hue. Areas are quiet neutral fills so the points stand out.
SEVERITY_COLORS = {1: "#86b6ef", 2: "#3987e5", 3: "#1c5cab", 4: "#0d366b"}
CONTROL_COLOR = "#eb6834"
RING_FILL, BURNED_FILL, PERIMETER_LINE = "#f0efec", "#e1e0d9", "#52514e"
INK, SURFACE = "#0b0b0b", "#fcfcfb"

severity_mosaics = ee.ImageCollection("USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1")
nlcd = ee.ImageCollection("USGS/NLCD_RELEASES/2019_REL/NLCD")
surface_water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("max_extent")
not_water = surface_water.unmask(0).neq(1)   # 1 where the pixel was never surface water
terrain = ee.Terrain.products(ee.Image("USGS/SRTMGL1_003")).select(["elevation", "slope", "aspect"])
control_image = ee.Image.constant(1).rename("constant").updateMask(not_water)
simplified = []   # regions Earth Engine rejected as too complex, then simplified by 30 m
geodesic = []     # regions sent with geodesic edges because straight edges made them invalid


def is_generic_management(method, equipment):
    """Whether a generic-code FACTS record shows physical work, from METHOD and EQUIPMENT."""
    if method in GENERIC_WORK_METHODS or equipment in GENERIC_WORK_EQUIPMENT:
        return True
    if method in GENERIC_OTHER_METHODS:
        return False
    raise ValueError(f"No rule for a generic FACTS record with METHOD {method!r} and EQUIPMENT {equipment!r}")


def repair(layer, name):
    """Fix invalid shapes with make_valid ("structure" keeps overlapping ground), as in
    extract/prepare_sampling_areas.py."""
    invalid = layer.geometry.notna() & ~layer.geometry.is_valid
    layer.loc[invalid, "geometry"] = layer.loc[invalid, "geometry"].make_valid(method="structure", keep_collapsed=False)
    print(f"{name}: repaired {invalid.sum()} invalid shapes with make_valid")
    return layer


def polygonal(geom):
    """Only the polygon parts of a shape; zero-area lines and points are dropped."""
    parts = [p for p in shapely.get_parts(geom) if isinstance(p, (shapely.Polygon, shapely.MultiPolygon))]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def keep_polygons(layer, name):
    """After make_valid, keep only polygon parts; drop records with none left, as in
    extract/prepare_sampling_areas.py."""
    mixed = ~layer.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    geometry = layer.geometry.copy()
    geometry[mixed] = [shapely.Polygon() if g is None else polygonal(g) for g in geometry[mixed]]
    layer = layer.set_geometry(geometry)
    empty = layer.geometry.is_empty
    print(f"{name}: {int((mixed & ~empty).sum())} records had line or point parts removed, {int(empty.sum())} dropped")
    return layer[~empty].copy()


def read_frap(layer, date_field, source):
    """One CAL FIRE layer as combined-layer records, exactly as in extract/prepare_sampling_areas.py."""
    frap = gpd.read_file(FRAP_GDB, layer=layer, columns=[date_field, "YEAR_"], engine="pyogrio", fid_as_index=True)
    frap = keep_polygons(repair(frap.to_crs(CA_ALBERS), f"CAL FIRE {layer}"), f"CAL FIRE {layer}")
    return gpd.GeoDataFrame({
        "source": source,
        "id": frap.index.astype(str),
        "start": utc_dates(frap[date_field]),
        "year": frap["YEAR_"].astype(float),
    }, geometry=frap.geometry, crs=CA_ALBERS).reset_index(drop=True)


def utc_dates(values):
    """Dates stored in UTC at midnight, as calendar dates (the rule for CAL FIRE and FACTS)."""
    return pd.to_datetime(values, utc=True).dt.tz_localize(None).dt.normalize()


def read_mask(path, layer, shapes):
    """A filter that only speeds up reading: one box per fire, 1 km larger than its
    perimeter and ring, in the layer's own coordinate system. Which records cover a
    point is decided afterwards, exactly, in California Albers."""
    boxes = [shapely.box(*(shapely.bounds(g) + [-1000, -1000, 1000, 1000])) for g in shapes]
    return gpd.GeoSeries(boxes, crs=CA_ALBERS).to_crs(pyogrio.read_info(path, layer=layer)["crs"]).union_all()


def covered(points, layer):
    """For each point, whether any shape in layer covers it."""
    inside = np.zeros(len(points), dtype=bool)
    inside[np.unique(layer.sindex.query(points.geometry.to_numpy(), predicate="intersects")[0])] = True
    return inside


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


# 2-3. Regions and eligible pixels for every fire, before anything is sampled.
areas = {layer: gpd.read_file(AREAS_GPKG, layer=layer).set_index("event_id").geometry
         for layer in ["perimeter", "burned_sampling_area", "control_ring"]}
setup, class_rows, ring_pixels = {}, [], {}
for fire in fires.itertuples():
    burned_region = ee_region(areas["burned_sampling_area"][fire.event_id], f"{fire.fire_name} burned_sampling_area")
    ring_region = ee_region(areas["control_ring"][fire.event_id], f"{fire.fire_name} control_ring")
    severity = severity_classes_image(int(fire.ignition_date[:4]))
    counts = (
        severity.reduceRegion(reducer=ee.Reducer.frequencyHistogram(), geometry=burned_region, scale=30, maxPixels=1e10)
        .get("Severity").getInfo()
    ) or {}
    for severity_class in SEVERITY_CLASSES:
        pixels = counts.get(str(severity_class), 0)
        class_rows.append({"event_id": fire.event_id, "fire_name": fire.fire_name, "severity_class": severity_class,
                           "eligible_pixels": pixels, "hectares": pixels * PIXEL_HA})
    ring_pixels[fire.event_id] = (
        control_image.reduceRegion(reducer=ee.Reducer.count(), geometry=ring_region, scale=30, maxPixels=1e10)
        .get("constant").getInfo()
    )
    setup[fire.event_id] = (burned_region, ring_region, severity)
    print(f"2-3. eligible pixels counted: {fire.fire_name}")
class_areas = pd.DataFrame(class_rows)

too_few = class_areas[class_areas["eligible_pixels"] < POINTS_PER_CLASS]
short_rings = {name: ring_pixels[e] for e, name in zip(fires["event_id"], fires["fire_name"])
               if ring_pixels[e] < CONTROL_POINTS}
if len(too_few) or short_rings:
    print("\nSTOP: not enough eligible pixels, so nothing was sampled.")
    print(too_few.to_string(index=False) if len(too_few) else "Every severity class has at least 250 pixels.")
    print(f"Rings under {CONTROL_POINTS} pixels: {short_rings or 'none'}")
    sys.exit(1)

# 2-4. Sample each fire, add terrain, land cover and the water value, and pull the results.
point_rows = []
for fire in fires.itertuples():
    burned_region, ring_region, severity = setup[fire.event_id]
    burned = severity.stratifiedSample(
        numPoints=0, classBand="Severity", region=burned_region, scale=30, seed=SEED,
        classValues=SEVERITY_CLASSES, classPoints=[POINTS_PER_CLASS] * len(SEVERITY_CLASSES),
        dropNulls=True, geometries=True,
    )
    controls = control_image.stratifiedSample(
        numPoints=0, classBand="constant", region=ring_region, scale=30, seed=SEED,
        classValues=[1], classPoints=[CONTROL_POINTS], geometries=True,
    )
    sampled = burned.map(lambda f: f.set("is_control", 0)).merge(controls.map(lambda f: f.set("is_control", 1)))
    land_cover = nlcd.filter(ee.Filter.eq("system:index", NLCD_YEAR[fire.fire_group])).first().select("landcover")
    sampled = terrain.reduceRegions(sampled, ee.Reducer.first(), scale=30)
    sampled = land_cover.reduceRegions(sampled, ee.Reducer.first().setOutputs(["nlcd_class"]), scale=30)
    sampled = surface_water.reduceRegions(sampled, ee.Reducer.first().setOutputs(["water_max_extent"]), scale=30)
    features = sampled.getInfo()["features"]

    for order, feature in enumerate(features):
        p = feature["properties"]
        longitude, latitude = feature["geometry"]["coordinates"]
        point_rows.append({
            "event_id": fire.event_id, "order": order, "is_control": p["is_control"] == 1,
            "severity_class": p.get("Severity"), "longitude": longitude, "latitude": latitude,
            "elevation_m": p.get("elevation"), "slope_deg": p.get("slope"), "aspect_deg": p.get("aspect"),
            "nlcd_class": p.get("nlcd_class"), "water_max_extent": p.get("water_max_extent"),
        })
    burned_counts = pd.Series([f["properties"].get("Severity") for f in features
                               if f["properties"]["is_control"] == 0]).value_counts().to_dict()
    n_controls = sum(f["properties"]["is_control"] == 1 for f in features)
    if burned_counts != {c: POINTS_PER_CLASS for c in SEVERITY_CLASSES} or n_controls != CONTROL_POINTS:
        print(f"\nSTOP: {fire.fire_name} returned burned {burned_counts} and {n_controls} controls; nothing was saved.")
        sys.exit(1)
    print(f"2-4. sampled: {fire.fire_name}")

# Points in California Albers, with each fire's details and a point_id.
fire_info = fires.set_index("event_id")[["fire_name", "fire_group", "veg_group", "ignition_date"]]
points = pd.DataFrame(point_rows).join(fire_info, on="event_id")
points["severity_class"] = points["severity_class"].astype("Int64")   # empty for controls
points["fire_index"] = points["event_id"].map({e: i for i, e in enumerate(fires["event_id"])})
points = points.sort_values(["fire_index", "is_control", "severity_class", "order"], na_position="last")
number = points.groupby(["event_id", "is_control"]).cumcount() + 1
points["point_id"] = points["event_id"] + np.where(points["is_control"], "_c_", "_b_") + number.map("{:04d}".format)
points = gpd.GeoDataFrame(points.reset_index(drop=True),
                          geometry=gpd.points_from_xy(points["longitude"], points["latitude"]), crs="EPSG:4326")
points = points.to_crs(CA_ALBERS)
points["ignition"] = pd.to_datetime(points["ignition_date"])
burned_rows = ~points["is_control"]

# Area weight: the class's hectares divided by the points sampled in that class.
sampled_per_class = points[burned_rows].groupby(["event_id", "severity_class"]).size().rename("points_sampled")
class_areas = class_areas.join(sampled_per_class, on=["event_id", "severity_class"])
class_areas["area_weight"] = class_areas["hectares"] / class_areas["points_sampled"]
points = points.join(class_areas.set_index(["event_id", "severity_class"])["area_weight"],
                     on=["event_id", "severity_class"])

# 5. Empty columns first, so a field stays empty where nothing is found.
for column in ["reburn_date", "reburn_source", "mgmt_date", "mgmt_code", "mgmt_category"]:
    points[column] = pd.Series([None] * len(points), dtype=object)
for column in ["reburn_year", "prev_fire_year", "mgmt_year"]:
    points[column] = np.nan

# Distance to the edge of the fire's own MTBS perimeter, for burned points.
edges = areas["perimeter"].boundary
points["dist_to_edge_m"] = np.nan
points.loc[burned_rows, "dist_to_edge_m"] = shapely.distance(
    points.geometry[burned_rows].to_numpy(), edges.loc[points.loc[burned_rows, "event_id"]].to_numpy())

# The combined perimeter layer, rebuilt exactly as in extract/prepare_sampling_areas.py (its step 3).
print("\n5. Combined perimeter layer, rebuilt as in prepare_sampling_areas.py")
mtbs_layer = keep_polygons(repair(gpd.read_file(MTBS_CA_GPKG).to_crs(CA_ALBERS), "MTBS"), "MTBS")
mtbs_start = pd.to_datetime(mtbs_layer["Ig_Date"], unit="ms").dt.normalize()
facts_burns = gpd.read_file(FACTS_GDB, layer=FACTS_LAYER, columns=["ACTIVITY_CODE", "DATE_COMPLETED"],
                            engine="pyogrio", fid_as_index=True,
                            where=f"ACTIVITY_CODE IN ({', '.join(map(repr, FACTS_BURN_CODES))}) "
                                  "AND DATE_COMPLETED IS NOT NULL")
facts_burns = keep_polygons(repair(facts_burns.to_crs(CA_ALBERS), "FACTS burns, dated"), "FACTS burns, dated")
facts_start = utc_dates(facts_burns["DATE_COMPLETED"])
combined = pd.concat([
    gpd.GeoDataFrame({"source": "MTBS", "id": mtbs_layer["Event_ID"], "start": mtbs_start,
                      "year": mtbs_start.dt.year.astype(float)}, geometry=mtbs_layer.geometry, crs=CA_ALBERS),
    read_frap("firep25_1", "ALARM_DATE", "CAL FIRE fire"),
    read_frap("rxburn25_1", "START_DATE", "CAL FIRE prescribed burn"),
    gpd.GeoDataFrame({"source": "FACTS", "id": facts_burns.index.astype(str), "start": facts_start,
                      "year": facts_start.dt.year.astype(float)}, geometry=facts_burns.geometry, crs=CA_ALBERS
                     ).reset_index(drop=True),
], ignore_index=True)
print(f"Combined layer: {len(combined)} records")

# Every (point, combined-layer record) pair where the record covers the point, apart
# from the fire's own MTBS record. Undated CAL FIRE records have only a year.
point_index, record_index = combined.sindex.query(points.geometry.to_numpy(), predicate="intersects")
pairs = (pd.DataFrame({"point": point_index, "record": record_index})
         .join(points[["event_id", "ignition"]], on="point")
         .join(combined[["source", "id", "start", "year"]], on="record"))
pairs = pairs[~((pairs["source"] == "MTBS") & (pairs["id"] == pairs["event_id"]))]
dated = pairs["start"].notna()
pairs["record_year"] = np.where(dated, pairs["start"].dt.year, pairs["year"])
pairs["undated"] = ~dated

# Reburn: the earliest fire that started more than 30 days after ignition. An undated
# CAL FIRE record counts if its year is after the ignition year; it gives a year but no
# date. Earliest means earliest year; within one year a dated record comes first.
later = pairs[(dated & (pairs["start"] > pairs["ignition"] + pd.Timedelta(days=GAP_DAYS)))
              | (~dated & (pairs["year"] > pairs["ignition"].dt.year))]
first_later = later.sort_values(["point", "record_year", "undated", "start"]).drop_duplicates("point")
points.loc[first_later["point"], "reburn_date"] = first_later["start"].dt.strftime("%Y-%m-%d").to_numpy()
points.loc[first_later["point"], "reburn_year"] = first_later["record_year"].to_numpy()
points.loc[first_later["point"], "reburn_source"] = first_later["source"].to_numpy()
earliest = later.groupby("point")["record_year"].transform("min")
same_year_mix = later[later["record_year"] == earliest].groupby("point")["undated"].nunique().gt(1).sum()

# Previous fire: the most recent fire that started before ignition - 30 days, at any
# time in the past. An undated record counts if its year is before the ignition year
# (mirroring the reburn rule); one from the ignition year itself counts as neither.
earlier = pairs[(dated & (pairs["start"] < pairs["ignition"] - pd.Timedelta(days=GAP_DAYS)))
                | (~dated & (pairs["year"] < pairs["ignition"].dt.year))]
latest_earlier = earlier.groupby("point")["record_year"].max()
points.loc[latest_earlier.index, "prev_fire_year"] = latest_earlier.to_numpy()
undated_same_year = pairs.loc[~dated & (pairs["year"] == pairs["ignition"].dt.year), "point"].nunique()

# Management: the earliest FACTS record counted as management in the FACTS code table
# that covers the point and was completed on or after ignition. Generic codes count only
# when their METHOD or EQUIPMENT shows physical work.
codes = pd.read_csv(FACTS_CODES_CSV, dtype=str)
category_of = codes.set_index("activity_code")["category"]
management_codes = codes.loc[codes["counts_as"] == "management", "activity_code"].tolist()
generic_codes = codes.loc[codes["category"] == "generic", "activity_code"].tolist()
fire_shapes = [shapely.union(areas["perimeter"][e], areas["control_ring"][e]) for e in fires["event_id"]]
facts = gpd.read_file(FACTS_GDB, layer=FACTS_LAYER, columns=["ACTIVITY_CODE", "METHOD", "EQUIPMENT", "DATE_COMPLETED"],
                      where=f"ACTIVITY_CODE IN ({', '.join(map(repr, management_codes + generic_codes))}) "
                            "AND DATE_COMPLETED IS NOT NULL",
                      mask=read_mask(FACTS_GDB, FACTS_LAYER, fire_shapes), engine="pyogrio")
facts = keep_polygons(repair(facts.to_crs(CA_ALBERS), "FACTS management"), "FACTS management")
facts["completed"] = utc_dates(facts["DATE_COMPLETED"])
generic = facts["ACTIVITY_CODE"].isin(generic_codes)
facts["counts"] = True
facts.loc[generic, "counts"] = [is_generic_management(m, e) for m, e in zip(
    facts.loc[generic, "METHOD"].fillna("").str.strip(), facts.loc[generic, "EQUIPMENT"].fillna("").str.strip())]
facts = facts[facts["counts"]].reset_index(drop=True)
point_index, record_index = facts.sindex.query(points.geometry.to_numpy(), predicate="intersects")
managed = (pd.DataFrame({"point": point_index, "record": record_index})
           .join(points[["ignition"]], on="point")
           .join(facts[["ACTIVITY_CODE", "completed"]], on="record"))
managed = managed[managed["completed"] >= managed["ignition"]]
first_managed = managed.sort_values(["point", "completed", "ACTIVITY_CODE"]).drop_duplicates("point")
points.loc[first_managed["point"], "mgmt_date"] = first_managed["completed"].dt.strftime("%Y-%m-%d").to_numpy()
points.loc[first_managed["point"], "mgmt_year"] = first_managed["completed"].dt.year.to_numpy()
points.loc[first_managed["point"], "mgmt_code"] = first_managed["ACTIVITY_CODE"].to_numpy()
points.loc[first_managed["point"], "mgmt_category"] = first_managed["ACTIVITY_CODE"].map(category_of).to_numpy()

# Park or wilderness: PAD-US Fee NP or Designation WA (decided before any analysis result).
padus = gpd.read_file(PADUS_GDB, layer=PADUS_LAYER, columns=["FeatClass", "Des_Tp"], where="Des_Tp IN ('NP', 'WA')",
                      mask=read_mask(PADUS_GDB, PADUS_LAYER, fire_shapes), engine="pyogrio")
padus = padus[[(c, d) in PARK_WILDERNESS for c, d in zip(padus["FeatClass"], padus["Des_Tp"])]]
padus = keep_polygons(repair(padus.to_crs(CA_ALBERS), "PAD-US park or wilderness"), "PAD-US park or wilderness")
points["park_or_wilderness"] = covered(points, padus)

# 6. Save the points and the class areas.
for column in ["nlcd_class", "prev_fire_year", "reburn_year", "mgmt_year"]:
    points[column] = points[column].astype("Int64")
table = points[POINT_COLUMNS]
table.to_csv(POINTS_CSV, index=False)
if os.path.exists(POINTS_GPKG):
    os.remove(POINTS_GPKG)   # rebuilt in full on every run
gpd.GeoDataFrame(table, geometry=points.geometry, crs=CA_ALBERS).to_file(POINTS_GPKG, driver="GPKG", engine="pyogrio")
class_areas[["event_id", "fire_name", "severity_class", "eligible_pixels", "hectares", "points_sampled",
             "area_weight"]].to_csv(CLASS_AREAS_CSV, index=False)
print(f"\nSaved {len(table)} points to {POINTS_CSV} and {POINTS_GPKG}, and class areas to {CLASS_AREAS_CSV}")

# 7. Check maps: perimeter, burned sampling area, control ring and the points.
os.makedirs(FIGURES_DIR, exist_ok=True)
map_paths = []
for name in [n for n in MAP_FIRES if n in set(fires["fire_name"])]:   # the check maps' fires, when listed
    event_id = fires.loc[fires["fire_name"] == name, "event_id"].iloc[0]
    here = points[points["event_id"] == event_id]
    fig, ax = plt.subplots(figsize=(9, 9), facecolor=SURFACE)
    gpd.GeoSeries([areas["control_ring"][event_id]], crs=CA_ALBERS).plot(ax=ax, color=RING_FILL, linewidth=0)
    gpd.GeoSeries([areas["burned_sampling_area"][event_id]], crs=CA_ALBERS).plot(ax=ax, color=BURNED_FILL, linewidth=0)
    gpd.GeoSeries([edges[event_id]], crs=CA_ALBERS).plot(ax=ax, color=PERIMETER_LINE, linewidth=0.8)
    ctrl = here[here["is_control"]]
    ax.scatter(ctrl.geometry.x, ctrl.geometry.y, s=5, color=CONTROL_COLOR, linewidths=0)
    for severity_class, color in SEVERITY_COLORS.items():
        cls = here[here["severity_class"] == severity_class]
        ax.scatter(cls.geometry.x, cls.geometry.y, s=5, color=color, linewidths=0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.plot([x0 + 0.04 * (x1 - x0), x0 + 0.04 * (x1 - x0) + 5000], [y0 + 0.03 * (y1 - y0)] * 2, color=INK, linewidth=2)
    ax.text(x0 + 0.04 * (x1 - x0), y0 + 0.045 * (y1 - y0), "5 km", color=INK, fontsize=9)
    handles = [Patch(color=RING_FILL, label="Control ring (1 to 5 km)"),
               Patch(color=BURNED_FILL, label="Burned sampling area"),
               Line2D([], [], color=PERIMETER_LINE, linewidth=0.8, label="MTBS perimeter")]
    handles += [Line2D([], [], marker="o", linestyle="", markersize=5, color=color,
                       label=f"Burned point, severity {c}") for c, color in SEVERITY_COLORS.items()]
    handles.append(Line2D([], [], marker="o", linestyle="", markersize=5, color=CONTROL_COLOR, label="Control point"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9,
              labelcolor=INK)   # outside the map, so it never covers points
    year = fires.loc[fires["event_id"] == event_id, "ignition_date"].iloc[0][:4]
    ax.set_title(f"{name} ({year}): 1,000 burned points by severity class and 1,000 control points",
                 loc="left", color=INK, fontsize=11)
    ax.set_aspect("equal")
    ax.set_axis_off()
    path = f"{FIGURES_DIR}/day1_points_{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    map_paths.append(path)

# Checks, on the saved files.
def report(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")


saved = pd.read_csv(POINTS_CSV, dtype={"event_id": str, "point_id": str})
saved_classes = pd.read_csv(CLASS_AREAS_CSV)
is_control = saved["is_control"]
print("\nChecks")
per_fire = saved[~is_control].groupby(["event_id", "severity_class"]).size().unstack()
controls_per_fire = saved[is_control].groupby("event_id").size()
report("2 72,000 points: 250 per severity class and 1,000 controls in every fire",
       len(saved) == 72000 and len(per_fire) == 36 and (per_fire == POINTS_PER_CLASS).all().all()
       and (controls_per_fire == CONTROL_POINTS).all() and len(controls_per_fire) == 36, f"rows={len(saved)}")

outside_m = np.zeros(len(points))
for (event_id, control), group in points.groupby(["event_id", "is_control"]):
    region = areas["control_ring" if control else "burned_sampling_area"][event_id]
    shapely.prepare(region)
    located = group.geometry.to_numpy()
    inside = shapely.covers(region, located)
    outside_m[group.index[~inside]] = shapely.distance(region, located[~inside])
report("3 every point inside its burned_sampling_area or control_ring, within 22 m",
       outside_m.max() <= INSIDE_TOLERANCE_M,
       f"points outside: {(outside_m > 0).sum()}; largest distance outside: {outside_m.max():.2f} m")

water_values = points["water_max_extent"]
report("4 no point where JRC max_extent = 1", not (water_values == 1).any(),
       f"points with max_extent = 1: {int((water_values == 1).sum())}; with no water data: {int(water_values.isna().sum())}")

report("5 no duplicate point_id, and no two points of one fire at the same location",
       saved["point_id"].is_unique and not saved.duplicated(["event_id", "longitude", "latitude"]).any(),
       f"duplicate ids: {saved['point_id'].duplicated().sum()}; "
       f"repeated locations: {saved.duplicated(['event_id', 'longitude', 'latitude']).sum()}")

burned_ok = saved.loc[~is_control, "severity_class"].isin(SEVERITY_CLASSES).all() and (
    saved.loc[~is_control, "area_weight"] > 0).all()
controls_ok = saved.loc[is_control, ["severity_class", "area_weight"]].isna().all().all()
report("6 burned: severity 1-4 and area_weight > 0; controls: both empty", burned_ok and controls_ok)

weight_sums = saved[~is_control].groupby("event_id")["area_weight"].sum()
hectare_sums = saved_classes.groupby("event_id")["hectares"].sum()
gap = ((weight_sums - hectare_sums).abs() / hectare_sums).max()
report("7 sum of area_weight equals class hectares in every fire (within 0.1%)", gap <= 0.001,
       f"largest relative gap: {gap:.2e}")

ownership = gpd.read_file(OWNERSHIP_SHP, columns=["Own_Level"], engine="pyogrio",
                          mask=read_mask(OWNERSHIP_SHP, "Land_Ownership", fire_shapes))
ownership = keep_polygons(repair(ownership.to_crs(CA_ALBERS), "Land ownership"), "Land ownership")
forest = points["veg_group"] == "forest"
public = covered(points[forest], ownership)
off_public = points[forest][~public]
off_m = (ownership.sindex.nearest(off_public.geometry.to_numpy(), return_distance=True)[1].max()
         if len(off_public) else 0.0)
report("8 no point of a forest fire on private land", len(off_public) == 0,
       f"forest-fire points outside the ownership layer: {len(off_public)}; largest distance: {off_m:.2f} m")

ignition_year = pd.to_datetime(saved["ignition_date"]).dt.year
years_ok = ((saved["reburn_year"].isna() | (saved["reburn_year"] >= ignition_year)).all()
            and (saved["mgmt_year"].isna() | (saved["mgmt_year"] >= ignition_year)).all()
            and (saved["prev_fire_year"].isna() | (saved["prev_fire_year"] <= ignition_year - 10)).all())
report("9 reburn and management years in or after ignition; previous fire at least 10 years before", years_ok,
       f"previous fire 10-15 years before: {((ignition_year - saved['prev_fire_year']).between(10, 15)).sum()} points")

# Report.
pd.set_option("display.width", 320)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
saved["prev_10_15"] = (ignition_year - saved["prev_fire_year"]).between(10, 15)
rows = []
for fire in fires.itertuples():
    here = saved[saved["event_id"] == fire.event_id]
    row = {"fire_name": fire.fire_name, "burned": int((~here["is_control"]).sum()), "controls": int(here["is_control"].sum())}
    for c in SEVERITY_CLASSES:
        row[f"ha_class_{c}"] = round(saved_classes.loc[(saved_classes["event_id"] == fire.event_id)
                                                       & (saved_classes["severity_class"] == c), "hectares"].iloc[0], 1)
    for kind, part in [("b", here[~here["is_control"]]), ("c", here[here["is_control"]])]:
        row[f"reburn_{kind}"] = round(part["reburn_year"].notna().mean(), 3)
        row[f"mgmt_{kind}"] = round(part["mgmt_year"].notna().mean(), 3)
        row[f"prev10_15_{kind}"] = round(part["prev_10_15"].mean(), 3)
        row[f"park_{kind}"] = round(part["park_or_wilderness"].mean(), 3)
    rows.append(row)
print("\nPer fire (shares: _b burned points, _c controls):")
print(pd.DataFrame(rows).to_string(index=False))
print("\nPoints by mgmt_category:")
print(saved.assign(kind=np.where(saved["is_control"], "control", "burned"))
      .pivot_table(index=saved["mgmt_category"].fillna("(none)"), columns="kind", values="point_id",
                   aggfunc="count", fill_value=0).to_string())
print(f"\nRegions simplified by 30 m: {simplified or 'none'}")
print(f"Regions sent with geodesic edges (invalid with straight edges in longitude/latitude): {geodesic or 'none'}")
print(f"Points whose earliest reburn year had both a dated and an undated record: {same_year_mix}")
print(f"Points covered by an undated CAL FIRE record from the ignition year (neither prior fire nor reburn): "
      f"{undated_same_year}")
print("Points with a missing Earth Engine value:",
      {c: int(saved[c].isna().sum()) for c in ["elevation_m", "slope_deg", "aspect_deg", "nlcd_class"]})
print(f"Maps: {map_paths}")
