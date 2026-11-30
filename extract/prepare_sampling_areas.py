"""Prepare the layers and sampling areas for the 36 fires. No points are sampled.

Paths come from this file's location. Run from the project folder:
    .venv/bin/python -I extract/prepare_sampling_areas.py

What it does (numbered as the script's section comments below):
2. Downloads every MTBS perimeter touching California (saved once, reused after),
   and describes the FACTS, land ownership and PAD-US files, downloaded by hand.
3. Combines MTBS perimeters with CAL FIRE fire perimeters and prescribed burns,
   and dated FACTS prescribed burns. Every layer used in overlays is repaired with
   make_valid and keeps only its polygon parts.
4. Builds each fire's perimeter, prior_fire_area, private_area,
   burned_sampling_area and control_ring in California Albers (EPSG:3310).
5. Reports where fires' perimeters and control rings overlap.
6. Lists FACTS activities completed after each fire, and prints which activity codes
   count as management. The code table, data/interim/facts_management_codes.csv,
   is no longer rewritten here (decided before any analysis result).
7. Lists PAD-US designation types, and the park and wilderness land per fire.
8. Saves the geometries and a per-fire summary, then checks them.

References (docs/references_checked.md):
  Monitoring Trends in Burn Severity (MTBS), USDA Forest Service, Earth Engine copy: burned
    area boundaries USFS/GTAC/MTBS/burned_area_boundaries/v1, read Nov 6 to 7, 2026; annual burn
    severity mosaics USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1, band Severity, 30 m,
    collection updated 2026-07-07, sampled Nov 7 and read again Nov 17, 2026. Class names from
    the mosaics' metadata (Severity_class_names): 1 Unburned to Low, 2 Low, 3 Moderate, 4 High.
    Reference: Eidenshink, J., Schwind, B., Brewer, K., Zhu, Z.-L., Quayle, B., & Howard, S.
    (2007). A project for monitoring trends in burn severity. Fire Ecology, 3(1), 3–21.
    https://doi.org/10.4996/fireecology.0301003
  U.S. Census Bureau, TIGER 2018 state boundaries, Earth Engine TIGER/2018/States (NAME =
    California); read Nov 7, 2026.
  JRC Global Surface Water, Earth Engine JRC/GSW1_4/GlobalSurfaceWater, band max_extent (every
    pixel that was ever water, 1984 to 2021); read Nov 7, 2026. Reference: Pekel, J.-F., Cottam,
    A., Gorelick, N., & Belward, A. S. (2016). High-resolution mapping of global surface water
    and its long-term changes. Nature, 540, 418–422. https://doi.org/10.1038/nature20584
  CAL FIRE Fire and Resource Assessment Program (FRAP), fire perimeters firep25_1 and
    prescribed burns rxburn25_1, April 2026 release (File Geodatabase fire251gdb.zip),
    https://www.fire.ca.gov/what-we-do/fire-resource-assessment-program/fire-perimeters;
    downloaded Oct 29, 2026 (file date of fire251gdb.zip; the geodatabase files inside are dated
    up to April 30, 2026); used Nov 7, 2026.
  USDA Forest Service, Activity FACTS Common Attributes, Region 05,
    https://data.fs.usda.gov/geodata/edw/edw_resources/fc/Actv_CommonAttribute_PL_Region05.zip;
    downloaded Nov 7, 2026 (file date of the zip); the geodatabase files inside are dated Nov 1,
    2026, and no other extract date is recorded; used Nov 7, 2026.
  CAL FIRE FRAP, California Land Ownership Public, California Natural Resources Agency open
    data,
    https://gis.data.cnra.ca.gov/api/download/v1/items/bd68c63f1905437a879115380b1f0201/shapefile?layers=0;
    downloaded Nov 7, 2026 (file date of Land_Ownership.zip); the shapefile files inside are
    dated June 23, 2026; no version number recorded; used Nov 7, 2026.
  U.S. Geological Survey (USGS) Gap Analysis Project (GAP), 2024, Protected Areas Database of
    the United States (PAD-US) 4.1: U.S. Geological Survey (USGS),
    https://doi.org/10.5066/P96WBCHS (citation as given in VersHist-PAD-US.txt in the download;
    the same file dates version 4.1 "Revised - March 2025", and the FGDC metadata in the
    download gives edition 4.1, publication date March 31, 2025). California state files
    (PADUS4_1_State_CA_GDB_KMZ.zip),
    https://www.sciencebase.gov/catalog/item/6759abcfd34edfeb8710a004; downloaded Nov 7, 2026
    (file date of the zip); used Nov 7, 2026.
  Google Earth Engine. Reference: Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S.,
    Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for
    everyone. Remote Sensing of Environment, 202, 18–27.
    https://doi.org/10.1016/j.rse.2017.06.031
"""

import json
from itertools import combinations
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd
import pyogrio
import shapely

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))   # python -I leaves it off the path
import pipeline_paths as pp  # noqa: E402  (where this run reads and writes; docs/freeze.md)

ee.Initialize(project="postfire-recovery-512320")

# The project folder is one level above extract/, where this file lives.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIRES_CSV = pp.FIRES_CSV
EXTERNAL = pp.EXTERNAL_LAYERS
MTBS_CA_GPKG = EXTERNAL / "mtbs_ca" / "mtbs_ca.gpkg"
CA_BOUNDARY_GPKG = EXTERNAL / "ca_boundary" / "ca_boundary.gpkg"
FRAP_GDB = EXTERNAL / "frap" / "fire25_1.gdb"
FACTS_GDB = EXTERNAL / "facts" / "Actv_CommonAttribute_PL_Region05.gdb"
OWNERSHIP_SHP = EXTERNAL / "ownership" / "Land_Ownership.shp"
PADUS_GDB = EXTERNAL / "padus" / "PADUS4_1_StateCA.gdb"
AREAS_GPKG = pp.AREAS_GPKG
SUMMARY_CSV = pp.SUMMARY_CSV
FACTS_CODES_CSV = pp.FACTS_CODES_CSV

# Where the files downloaded outside this script came from.
SOURCE_URLS = {
    "FACTS, Region 05": "https://data.fs.usda.gov/geodata/edw/edw_resources/fc/Actv_CommonAttribute_PL_Region05.zip",
    "CAL FIRE land ownership": "https://gis.data.cnra.ca.gov/api/download/v1/items/bd68c63f1905437a879115380b1f0201/shapefile?layers=0",
    "PAD-US 4.1, California": "https://www.sciencebase.gov/catalog/item/6759abcfd34edfeb8710a004 "
                              "(PADUS4_1_State_CA_GDB_KMZ.zip, downloaded in a browser)",
}

MTBS_FIELDS = ["Event_ID", "Incid_Name", "Incid_Type", "Ig_Date"]
MTBS_CHUNK = 50               # perimeters per Earth Engine request
CA_ALBERS = "EPSG:3310"       # California Albers: an equal-area projection in metres
OUTER_M = 5000                # control ring and search distance, metres from the perimeter
INNER_M = 1000                # control ring inner edge
PRIOR_YEARS = 10              # prior fires: started in the 10 years before ignition...
GAP_DAYS = 30                 # ...and more than 30 days before it
FACTS_LAYER = "Actv_CommonAttribute_PL"
PADUS_LAYERS = ["PADUS4_1Comb_DOD_Trib_NGP_Fee_Desig_Ease_State_CA",
                "PADUS4_1Proclamation_State_CA", "PADUS4_1Marine"]
# PAD-US (FeatClass, Des_Tp), decided before any analysis result
PARK_WILDERNESS = [("Fee", "NP"), ("Designation", "WA")]

# FACTS activity codes (decided before any analysis result). FACTS_FIRE_CODES are the fire codes in the code
# table; only the prescribed burns, FACTS_BURN_CODES, join the combined perimeter layer,
# because wildfire codes are dated when the paperwork was finished. A record is
# management if it physically cut, removed, crushed, burned, sprayed, grazed, planted or
# seeded vegetation; the categories are for reporting only.
FACTS_FIRE_CODES = ["1111", "1112", "1113", "1115", "1117", "1118", "1119"]
FACTS_BURN_CODES = ["1111", "1112", "1113"]
MANAGEMENT_CODES = {
    "planting": ["4431", "4432"],
    "seeding": ["7030"],
    "site preparation": ["4455", "4471", "4472", "4473", "4474", "4475", "4485", "4494", "4495"],
    "vegetation control": ["7067", "4511", "4540", "2510", "2530"],
    "tree removal": ["4231", "4232", "3132", "4113", "4220", "4101", "4151", "4152", "4210", "4270",
                     "4521", "1160", "2400", "6103", "6130"],
    "fuels and stand treatment": ["1102", "1120", "1130", "1136", "1139", "1150", "1152", "1153", "1154",
                                  "1180", "2341", "2370", "4530", "4570", "6107", "6133", "9008"],
    "disease and insect control": ["8100", "8200"],
    "erosion, riparian and soil work": ["5217", "5510", "5520", "5540", "5550"],
}
# Generic codes are management only when METHOD or EQUIPMENT shows cutting, burning,
# herbicide, planting, seeding or mechanical work. Any other METHOD stops the run.
GENERIC_CODES = ["3170", "5100", "6050", "6100"]
GENERIC_WORK_METHODS = {"Cut trees and brush", "Hand cut, cut surface treatment", "Fire", "Prescribed Burn",
                        "Mechanical", "Mobile Ground", "Tractor Logging", "Helicopter", "Single Span Skyline",
                        "Multispan Skyline", "Highlead", "Utilizer - Chip"}
GENERIC_WORK_EQUIPMENT = {"Chain Saw", "Hoedad"}   # a saw means cutting; a hoedad is a planting tool
GENERIC_OTHER_METHODS = {"Not Applicable", "Installation", "Maintenance", "Removal", "Local Method", "Biomass",
                         "Wildfire", "Manual", "Hand piling", "Power Hand"}
# Every other code that occurs in the study area: inventories, surveys, certifications,
# monitoring, plans, markings and "needs". A code in none of these lists stops the run.
NOT_MANAGEMENT_CODES = ["1001", "1100", "1131", "1182", "2012", "2111", "2520", "3125", "4250", "4302",
                        "4310", "4314", "4315", "4320", "4331", "4341", "4342", "4346", "4382", "4383",
                        "4392", "4402", "4403", "4409", "4452", "4453", "4460", "4501", "4502", "4503",
                        "4632", "4633", "5631", "6610", "6620", "7005", "7075", "8120", "8220"]
GEOMETRY_LAYERS = ["perimeter", "prior_fire_area", "private_area", "burned_sampling_area", "control_ring"]
FIRE_INFO = ["event_id", "fire_name", "fire_group", "veg_group"]
EMPTY = shapely.Polygon()

mtbs = ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1")
california = ee.FeatureCollection("TIGER/2018/States").filter(ee.Filter.eq("NAME", "California"))
surface_water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("max_extent")


def chunks(items, size):
    """Split a list into pieces of at most `size` items."""
    return [items[i:i + size] for i in range(0, len(items), size)]


def download_ca_boundary(path):
    """Save the TIGER 2018 California polygon, unsimplified."""
    features = california.select(["NAME", "ALAND", "AWATER"]).getInfo()["features"]
    boundary = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
    path.parent.mkdir(parents=True, exist_ok=True)
    boundary.to_file(path, driver="GPKG")
    print(f"Downloaded the California boundary to {path}")
    return boundary


def download_mtbs_ca(path):
    """Save every MTBS perimeter that touches California: all fire types and years.

    Outlines are simplified to within 30 m and downloaded MTBS_CHUNK at a time,
    so no request is too large.
    """
    event_ids = sorted(mtbs.filterBounds(california.geometry()).aggregate_array("Event_ID").getInfo())
    frames = []
    id_chunks = chunks(event_ids, MTBS_CHUNK)
    for i, chunk in enumerate(id_chunks, start=1):
        fc = (
            mtbs.filter(ee.Filter.inList("Event_ID", chunk))
            .map(lambda f: f.simplify(maxError=30))
            .select(MTBS_FIELDS)
        )
        frames.append(gpd.GeoDataFrame.from_features(fc.getInfo()["features"], crs="EPSG:4326"))
        print(f"MTBS chunk {i} of {len(id_chunks)} done")
    perimeters = pd.concat(frames, ignore_index=True)[MTBS_FIELDS + ["geometry"]]
    if sorted(perimeters["Event_ID"]) != event_ids:
        raise ValueError(f"Expected {len(event_ids)} MTBS perimeters, downloaded {len(perimeters)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    perimeters.to_file(path, driver="GPKG")
    print(f"Downloaded {len(perimeters)} MTBS perimeters to {path} in {len(id_chunks)} requests "
          f"of up to {MTBS_CHUNK}")
    return perimeters


def describe(path, title):
    """Print each layer's name, geometry type, row count and field names."""
    print(f"\n{title}: {path}")
    for name, geometry_type in pyogrio.list_layers(path):
        info = pyogrio.read_info(path, layer=name)
        print(f"  layer {name} ({geometry_type}, {info['features']} rows)")
        print(f"    fields: {', '.join(info['fields'])}")


def repair(layer, name):
    """Fix invalid shapes with make_valid; valid shapes are left as they are.

    The "structure" method keeps the ground covered by overlapping parts, where the
    default method can turn an overlap into a hole. Same as build_older_candidates.py.
    """
    invalid = layer.geometry.notna() & ~layer.geometry.is_valid   # records with no shape aren't counted
    layer.loc[invalid, "geometry"] = layer.loc[invalid, "geometry"].make_valid(method="structure", keep_collapsed=False)
    print(f"{name}: repaired {invalid.sum()} invalid shapes with make_valid")
    return layer


def polygonal(geom):
    """Only the polygon parts of a shape. Overlays can leave zero-area lines or
    points where two shapes just touch; they have no area, so they are dropped."""
    parts = [p for p in shapely.get_parts(geom) if isinstance(p, (shapely.Polygon, shapely.MultiPolygon))]
    return shapely.union_all(parts) if parts else EMPTY


cleaning = []   # per layer: records that had parts removed, and records dropped


def keep_polygons(layer, name):
    """After make_valid, keep only the polygon parts of every shape (decided before any analysis result).

    Some shapes are polygons mixed with zero-area lines or points; in MTBS these are
    narrow strips that collapsed when outlines were simplified to 30 m. Overlays
    can't handle the mix, and the lines and points have no area. A record with no
    polygon parts left is dropped.
    """
    mixed = ~layer.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    geometry = layer.geometry.copy()
    geometry[mixed] = [EMPTY if g is None else polygonal(g) for g in geometry[mixed]]
    layer = layer.set_geometry(geometry)
    no_polygons = layer.geometry.is_empty
    cleaning.append({"layer": name, "records": len(layer), "parts_removed": int((mixed & ~no_polygons).sum()),
                     "dropped": int(no_polygons.sum())})
    print(f"{name}: {cleaning[-1]['parts_removed']} records had line or point parts removed, "
          f"{cleaning[-1]['dropped']} dropped with no polygon parts left")
    return layer[~no_polygons].copy()


def union(geoms):
    """Merge shapes into one, so ground covered more than once counts once."""
    return polygonal(shapely.union_all(geoms)) if len(geoms) else EMPTY


def hectares(geom):
    return geom.area / 1e4


def read_frap(layer, date_field, source):
    """One CAL FIRE layer as combined-layer records: source, id, start date and year.

    The start date is date_field, empty when the record has no date. Dates are
    stored in UTC at midnight (one burn at 07:00, which is midnight in California),
    so the UTC date is the calendar date. The id is the layer's OBJECTID.
    """
    frap = gpd.read_file(FRAP_GDB, layer=layer, columns=[date_field, "YEAR_"], engine="pyogrio", fid_as_index=True)
    frap = keep_polygons(repair(frap.to_crs(CA_ALBERS), f"CAL FIRE {layer}"), f"CAL FIRE {layer}")
    return gpd.GeoDataFrame({
        "source": source,
        "id": frap.index.astype(str),
        "start": pd.to_datetime(frap[date_field], utc=True).dt.tz_localize(None).dt.normalize(),
        "year": frap["YEAR_"].astype(float),
    }, geometry=frap.geometry, crs=CA_ALBERS).reset_index(drop=True)


def read_facts_burns():
    """FACTS prescribed burns (codes 1111 to 1113): dated records and undated ones.

    Dated records join the combined layer (decided before any analysis result). Their start date is
    DATE_COMPLETED, read as UTC; nearly all are stored at midnight UTC, so the UTC date
    is the calendar date, the same rule as CAL FIRE. The id is the FACTS OBJECTID.
    Undated records that show the burn was carried out (an award date, or accomplished
    units above 0) are returned separately: their land leaves both burned sampling areas
    and rings, since its natural record can't be checked. Undated records with neither
    are plans and are ignored (both decided before any analysis result).
    """
    where = f"ACTIVITY_CODE IN ({', '.join(repr(code) for code in FACTS_BURN_CODES)})"
    facts = gpd.read_file(FACTS_GDB, layer=FACTS_LAYER,
                          columns=["ACTIVITY_CODE", "DATE_COMPLETED", "DATE_AWARDED", "NBR_UNITS_ACCOMPLISHED"],
                          where=where, engine="pyogrio", fid_as_index=True)
    no_date = facts["DATE_COMPLETED"].isna()
    carried_out = facts["DATE_AWARDED"].notna() | facts["NBR_UNITS_ACCOMPLISHED"].fillna(0).gt(0)
    print(f"FACTS burn records: {len(facts)}; {no_date.sum()} have no DATE_COMPLETED, of which "
          f"{(no_date & carried_out).sum()} show the burn was carried out and {(no_date & ~carried_out).sum()} are plans")
    dated = keep_polygons(repair(facts[~no_date].to_crs(CA_ALBERS), "FACTS burns, dated"), "FACTS burns, dated")
    undated = keep_polygons(repair(facts[no_date & carried_out].to_crs(CA_ALBERS), "FACTS burns, undated, carried out"),
                            "FACTS burns, undated, carried out")
    start = pd.to_datetime(dated["DATE_COMPLETED"], utc=True).dt.tz_localize(None).dt.normalize()
    records = gpd.GeoDataFrame({"source": "FACTS", "id": dated.index.astype(str), "start": start,
                                "year": start.dt.year.astype(float)}, geometry=dated.geometry, crs=CA_ALBERS
                               ).reset_index(drop=True)
    return records, undated.reset_index(drop=True)


def is_generic_management(method, equipment):
    """Whether a generic-code FACTS record shows physical work, from METHOD and EQUIPMENT."""
    if method in GENERIC_WORK_METHODS or equipment in GENERIC_WORK_EQUIPMENT:
        return True
    if method in GENERIC_OTHER_METHODS:
        return False
    raise ValueError(f"No rule for a generic FACTS record with METHOD {method!r} and EQUIPMENT {equipment!r}")


def water_hectares(ring):
    """Hectares of a ring where JRC surface water was ever seen (max_extent = 1), at 30 m."""
    if ring.is_empty:
        return 0.0
    region = ee.Geometry(json.loads(shapely.to_geojson(ring)), CA_ALBERS, False)
    area = (
        ee.Image.pixelArea().updateMask(surface_water.eq(1))
        .reduceRegion(reducer=ee.Reducer.sum(), geometry=region, scale=30, maxPixels=1e10)
        .get("area").getInfo()
    )
    return (area or 0) / 1e4


# 2a. MTBS perimeters in California, and the California boundary.
ca_boundary = gpd.read_file(CA_BOUNDARY_GPKG) if CA_BOUNDARY_GPKG.exists() else download_ca_boundary(CA_BOUNDARY_GPKG)
mtbs_ca = gpd.read_file(MTBS_CA_GPKG) if MTBS_CA_GPKG.exists() else download_mtbs_ca(MTBS_CA_GPKG)
print(f"MTBS perimeters: {len(mtbs_ca)}, by type: {mtbs_ca['Incid_Type'].value_counts().to_dict()}")
print("MTBS source: Earth Engine USFS/GTAC/MTBS/burned_area_boundaries/v1, "
      "selected with TIGER/2018/States (NAME = California)")

# 2b-2d. The files downloaded by hand.
for title, url in SOURCE_URLS.items():
    print(f"{title} downloaded from: {url}")
describe(FACTS_GDB, "2b. FACTS activities")
describe(OWNERSHIP_SHP, "2c. CAL FIRE land ownership")
describe(PADUS_GDB, "2d. PAD-US")

# 3. Combined perimeter layer: MTBS perimeters (start = ignition date), CAL FIRE fire
#    perimeters (start = ALARM_DATE) and prescribed burns (start = START_DATE), and dated
#    FACTS prescribed burns (start = DATE_COMPLETED). The CAL FIRE year is YEAR_, used
#    only when a record has no start date.
print("\n3. Combined perimeter layer")
mtbs_albers = keep_polygons(repair(mtbs_ca.to_crs(CA_ALBERS), "MTBS"), "MTBS")
mtbs_start = pd.to_datetime(mtbs_albers["Ig_Date"], unit="ms").dt.normalize()
facts_burns, facts_undated_burns = read_facts_burns()
combined = pd.concat([
    gpd.GeoDataFrame({"source": "MTBS", "id": mtbs_albers["Event_ID"], "start": mtbs_start,
                      "year": mtbs_start.dt.year.astype(float)}, geometry=mtbs_albers.geometry, crs=CA_ALBERS),
    read_frap("firep25_1", "ALARM_DATE", "CAL FIRE fire"),
    read_frap("rxburn25_1", "START_DATE", "CAL FIRE prescribed burn"),
    facts_burns,
], ignore_index=True)
print(f"Combined layer: {len(combined)} records, {combined['start'].isna().sum()} with no start date")

ca_shape = ca_boundary.to_crs(CA_ALBERS).geometry.union_all()
ownership = gpd.read_file(OWNERSHIP_SHP, columns=["Own_Level"], engine="pyogrio").to_crs(CA_ALBERS)
ownership = keep_polygons(repair(ownership, "Land ownership"), "Land ownership")

# 4. Sampling areas, one fire at a time.
fires = pd.read_csv(FIRES_CSV)
mtbs_rows = combined[combined["source"] == "MTBS"].set_index("id")
missing = sorted(set(fires["event_id"]) - set(mtbs_rows.index))
if missing:
    raise ValueError(f"{len(missing)} fires have no MTBS perimeter in {MTBS_CA_GPKG}: {missing}")

def build_areas(perimeter, ignition, records, private_area, ring_in_ca):
    """prior_fire_area, burned_sampling_area and control_ring from one set of nearby records.

    ring_in_ca is the 1 to 5 km ring already clipped to California. Also returns the
    prior records, and the ring hectares removed only by records that started in the
    30 days before ignition (decision 1).
    """
    dated = records["start"].notna()

    # b. Prior fires: started on or after ignition - 10 years and before ignition - 30 days.
    #    An undated CAL FIRE record counts if its year is 1 to 9 years before ignition;
    #    years -10 and 0 could fall either side of the window, so they are only counted.
    prior_start = ignition - pd.DateOffset(years=PRIOR_YEARS)
    prior_end = ignition - pd.Timedelta(days=GAP_DAYS)
    prior = records[(dated & (records["start"] >= prior_start) & (records["start"] < prior_end))
                    | (~dated & records["year"].between(ignition.year - 9, ignition.year - 1))]
    prior_fire_area = union(prior.geometry.to_numpy())

    # d. Burned sampling area.
    burned_sampling_area = polygonal(perimeter.difference(prior_fire_area).difference(private_area))

    # e. Control ring: minus prior fires and private land, and minus anything that burned
    #    from ignition through May 31 of the next year. Undated CAL FIRE records from the
    #    ignition year are removed too. For rings only, so is anything that started from
    #    30 days before ignition up to ignition (both decided before any analysis result).
    window_end = pd.Timestamp(year=ignition.year + 1, month=5, day=31)
    after = records[(dated & (records["start"] >= ignition) & (records["start"] <= window_end))
                    | (~dated & (records["year"] == ignition.year))]
    just_before = records[dated & (records["start"] >= prior_end) & (records["start"] < ignition)]
    ring_without_just_before = polygonal(ring_in_ca.difference(prior_fire_area).difference(private_area)
                                         .difference(union(after.geometry.to_numpy())))
    control_ring = polygonal(ring_without_just_before.difference(union(just_before.geometry.to_numpy())))
    return {"prior": prior, "prior_fire_area": prior_fire_area, "burned_sampling_area": burned_sampling_area,
            "control_ring": control_ring,
            "just_before_ha": hectares(ring_without_just_before) - hectares(control_ring)}


areas, summary, removals, undated_counts, prior_ids = [], [], [], [], {}
for fire in fires.itertuples():
    ignition = pd.Timestamp(fire.ignition_date)
    if mtbs_rows.loc[fire.event_id, "start"] != ignition:
        raise ValueError(f"{fire.fire_name}: MTBS ignition date differs from fires.csv")

    # a. The fire's own MTBS perimeter.
    perimeter = mtbs_rows.loc[fire.event_id, "geometry"]
    outer = perimeter.buffer(OUTER_M)
    inner = perimeter.buffer(INNER_M)

    # Every combined-layer record touching the 5 km buffer, except the fire's own MTBS record.
    nearby = combined.iloc[combined.sindex.query(outer, predicate="intersects")]
    nearby = nearby[~((nearby["source"] == "MTBS") & (nearby["id"] == fire.event_id))]
    dated = nearby["start"].notna()
    undated_counts.append({"fire_name": fire.fire_name,
                           "undated_year_minus_10": int((~dated & (nearby["year"] == ignition.year - 10)).sum()),
                           "undated_ignition_year": int((~dated & (nearby["year"] == ignition.year)).sum())})

    # c. Private land (forest fires only): the 5 km buffer minus the public ownership layer.
    if fire.veg_group == "forest":
        public = ownership.iloc[ownership.sindex.query(outer, predicate="intersects")]
        private_area = polygonal(outer.difference(union(shapely.intersection(public.geometry.to_numpy(), outer))))
    else:
        private_area = EMPTY

    # The 1 to 5 km ring, clipped to California.
    annulus = polygonal(outer.difference(inner))
    next_year_undated = nearby[~dated & (nearby["year"] == ignition.year + 1)]
    if next_year_undated.intersects(annulus).any():
        raise ValueError(f"{fire.fire_name}: undated CAL FIRE records from the year after ignition touch "
                         "the ring, and no rule is set for them")
    ring_in_ca = polygonal(annulus.intersection(ca_shape))

    # b, d, e. Prior fires, burned sampling area and control ring; and the same without the
    # FACTS fire records, to measure what those remove.
    built = build_areas(perimeter, ignition, nearby, private_area, ring_in_ca)
    without_facts = build_areas(perimeter, ignition, nearby[nearby["source"] != "FACTS"], private_area, ring_in_ca)
    prior_fire_area = built["prior_fire_area"]
    prior_ids[fire.event_id] = list(zip(built["prior"]["source"], built["prior"]["id"]))

    # Undated FACTS burns leave both the burned sampling area and the ring (decided
    # before any analysis result).
    undated_burns = union(facts_undated_burns.geometry.iloc[
        facts_undated_burns.sindex.query(outer, predicate="intersects")].to_numpy())
    burned_sampling_area = polygonal(built["burned_sampling_area"].difference(undated_burns))
    control_ring = polygonal(built["control_ring"].difference(undated_burns))
    removals.append({
        "fire_name": fire.fire_name,
        "ring_ha_removed_30_days_before": built["just_before_ha"],
        "facts_burns_burned_ha_removed": hectares(without_facts["burned_sampling_area"])
                                        - hectares(built["burned_sampling_area"]),
        "facts_burns_ring_ha_removed": hectares(without_facts["control_ring"]) - hectares(built["control_ring"]),
        "undated_facts_burned_ha_removed": hectares(built["burned_sampling_area"]) - hectares(burned_sampling_area),
        "undated_facts_ring_ha_removed": hectares(built["control_ring"]) - hectares(control_ring),
    })

    areas.append({"perimeter": perimeter, "prior_fire_area": prior_fire_area, "private_area": private_area,
                  "burned_sampling_area": burned_sampling_area, "control_ring": control_ring})
    perimeter_ha = hectares(perimeter)
    summary.append({
        "event_id": fire.event_id, "fire_name": fire.fire_name,
        "fire_group": fire.fire_group, "veg_group": fire.veg_group,
        "perimeter_ha": perimeter_ha,
        "prior_fire_ha": hectares(perimeter.intersection(prior_fire_area)),
        "private_ha_in_perimeter": hectares(perimeter.intersection(private_area)),
        "burned_sampling_ha": hectares(burned_sampling_area),
        "ring_ha_before_removals": hectares(annulus),
        "ring_ha_after_removals": hectares(control_ring),
        "ring_water_ha": water_hectares(control_ring),
    })
    print(f"4. done: {fire.fire_name}")

summary = pd.DataFrame(summary)
summary["prior_fire_share"] = summary["prior_fire_ha"] / summary["perimeter_ha"]
summary["private_share_in_perimeter"] = summary["private_ha_in_perimeter"] / summary["perimeter_ha"]
summary = summary[[
    "event_id", "fire_name", "fire_group", "veg_group", "perimeter_ha", "prior_fire_ha", "prior_fire_share",
    "private_ha_in_perimeter", "private_share_in_perimeter", "burned_sampling_ha",
    "ring_ha_before_removals", "ring_ha_after_removals", "ring_water_ha",
]]
ha_columns = ["perimeter_ha", "prior_fire_ha", "private_ha_in_perimeter", "burned_sampling_ha",
              "ring_ha_before_removals", "ring_ha_after_removals", "ring_water_ha"]
summary[ha_columns] = summary[ha_columns].round(1)
summary[["prior_fire_share", "private_share_in_perimeter"]] = summary[
    ["prior_fire_share", "private_share_in_perimeter"]].round(3)

# 5. Overlaps between fires, in hectares. Nothing is changed because of them.
overlaps = []
for (i, a), (j, b) in combinations(enumerate(areas), 2):
    if not a["perimeter"].buffer(OUTER_M).envelope.intersects(b["perimeter"].buffer(OUTER_M).envelope):
        continue
    row = {
        "fire_a": fires["fire_name"][i], "fire_b": fires["fire_name"][j],
        "perimeter_x_perimeter_ha": hectares(a["perimeter"].intersection(b["perimeter"])),
        "a_perimeter_x_b_ring_ha": hectares(a["perimeter"].intersection(b["control_ring"])),
        "a_ring_x_b_perimeter_ha": hectares(a["control_ring"].intersection(b["perimeter"])),
        "ring_x_ring_ha": hectares(a["control_ring"].intersection(b["control_ring"])),
    }
    if any(v > 0 for k, v in row.items() if k.endswith("_ha")):
        overlaps.append(row)

# Per fire, the other study fires whose perimeter or ring overlaps its own (decided
# before any analysis result).
overlapping = {name: set() for name in fires["fire_name"]}
for row in overlaps:
    overlapping[row["fire_a"]].add(row["fire_b"])
    overlapping[row["fire_b"]].add(row["fire_a"])
summary["overlapping_fires"] = [
    "; ".join(other for other in fires["fire_name"] if other in overlapping[name]) for name in summary["fire_name"]
]

# The study area for steps 6 and 7: all 36 perimeters and control rings together.
fire_areas = [shapely.union(a["perimeter"], a["control_ring"]) for a in areas]
study_area = union(fire_areas)


def read_mask(path, layer):
    """A filter that only speeds up reading: one box per fire, 1 km larger than its
    perimeter and ring, in the layer's own coordinate system. Which records overlap a
    fire is decided afterwards, exactly, in California Albers."""
    boxes = [shapely.box(*(shapely.bounds(g) + [-1000, -1000, 1000, 1000])) for g in fire_areas]
    layer_crs = pyogrio.read_info(path, layer=layer)["crs"]
    return gpd.GeoSeries(boxes, crs=CA_ALBERS).to_crs(layer_crs).union_all()

# 6. FACTS activities completed after a fire's ignition date, in that fire's perimeter or
#    control ring. Each record counts once, even if it touches two fires.
facts = gpd.read_file(FACTS_GDB, layer=FACTS_LAYER,
                      columns=["ACTIVITY_CODE", "ACTIVITY", "METHOD", "EQUIPMENT", "DATE_COMPLETED"],
                      where="DATE_COMPLETED IS NOT NULL", mask=read_mask(FACTS_GDB, FACTS_LAYER), engine="pyogrio")
facts = keep_polygons(repair(facts.to_crs(CA_ALBERS), "FACTS"), "FACTS (records touching the study area)")
# Completion dates are read as UTC; nearly all are stored at midnight UTC, so the UTC
# date is the calendar date, the same rule as CAL FIRE (decided before any analysis result).
facts["completed"] = pd.to_datetime(facts["DATE_COMPLETED"], utc=True).dt.tz_localize(None).dt.normalize()
qualifying = set()
for fire, fire_area in zip(fires.itertuples(), fire_areas):
    touching = facts.iloc[facts.sindex.query(fire_area, predicate="intersects")]
    qualifying.update(touching.index[touching["completed"] > pd.Timestamp(fire.ignition_date)])
activities = (
    facts.loc[sorted(qualifying)]
    .assign(ACTIVITY_CODE=lambda d: d["ACTIVITY_CODE"].fillna(""), year=lambda d: d["completed"].dt.year)
    .groupby(["ACTIVITY", "ACTIVITY_CODE"], dropna=False)
    .agg(records=("year", "size"), earliest_year=("year", "min"), latest_year=("year", "max"))
    .reset_index()
    .sort_values("ACTIVITY")
)

# The code-to-category table (decided before any analysis result), saved for
# extract/sample_points.py. Nothing is applied here.
FIRE_CATEGORY, GENERIC_CATEGORY, NOT_MANAGEMENT = "fire (in the combined perimeter layer)", "generic", "not management"
category_of = {}
for category, codes in [*MANAGEMENT_CODES.items(), (FIRE_CATEGORY, FACTS_FIRE_CODES),
                        (GENERIC_CATEGORY, GENERIC_CODES), (NOT_MANAGEMENT, NOT_MANAGEMENT_CODES)]:
    for code in codes:
        if code in category_of:
            raise ValueError(f"FACTS code {code} is in two categories")
        category_of[code] = category
unlisted = sorted(set(activities["ACTIVITY_CODE"]) - set(category_of))
if unlisted:
    raise ValueError(f"FACTS codes in the study area with no rule: {unlisted}")

# Generic-code records, classified one at a time from METHOD and EQUIPMENT.
generic = facts.loc[sorted(qualifying)]
generic = generic[generic["ACTIVITY_CODE"].isin(GENERIC_CODES)].copy()
generic["METHOD"] = generic["METHOD"].fillna("").str.strip()
generic["EQUIPMENT"] = generic["EQUIPMENT"].fillna("").str.strip()
generic["management"] = [is_generic_management(m, e) for m, e in zip(generic["METHOD"], generic["EQUIPMENT"])]
generic_management = generic.groupby("ACTIVITY_CODE")["management"].sum()

counts = activities.set_index("ACTIVITY_CODE")
code_table = pd.DataFrame({"activity_code": sorted(category_of)})
code_table["activity"] = code_table["activity_code"].map(counts["ACTIVITY"]).fillna("")
code_table["category"] = code_table["activity_code"].map(category_of)
code_table["counts_as"] = code_table["category"].map(
    lambda c: "fire" if c == FIRE_CATEGORY else "not management" if c == NOT_MANAGEMENT
    else "management if METHOD or EQUIPMENT shows physical work" if c == GENERIC_CATEGORY else "management")
code_table["records"] = code_table["activity_code"].map(counts["records"]).fillna(0).astype(int)
code_table["records_counted_as_management"] = [
    records if counts_as == "management" else int(generic_management.get(code, 0)) if category == GENERIC_CATEGORY else 0
    for code, category, counts_as, records in zip(code_table["activity_code"], code_table["category"],
                                                  code_table["counts_as"], code_table["records"])
]
category_order = [*MANAGEMENT_CODES, GENERIC_CATEGORY, FIRE_CATEGORY, NOT_MANAGEMENT]
code_table = code_table.sort_values(["category", "activity_code"], key=lambda s: s.map(
    {c: i for i, c in enumerate(category_order)}) if s.name == "category" else s)

# 7. PAD-US designation types in the study area, with the hectares each covers there,
#    and the land counted as park or wilderness (Fee NP plus Designation WA).
designations, park_wilderness = [], []
for layer in PADUS_LAYERS:
    columns = ["Des_Tp", "d_Des_Tp"] + (["FeatClass"] if layer != "PADUS4_1Proclamation_State_CA" else [])
    padus = gpd.read_file(PADUS_GDB, layer=layer, columns=columns, mask=read_mask(PADUS_GDB, layer), engine="pyogrio")
    padus = keep_polygons(repair(padus.to_crs(CA_ALBERS), f"PAD-US {layer}"),
                          f"PAD-US {layer} (features touching the study area)")
    padus["FeatClass"] = padus.get("FeatClass", "Proclamation")
    padus["geometry"] = shapely.intersection(padus.geometry.to_numpy(), study_area)
    approved = [(c, d) in PARK_WILDERNESS for c, d in zip(padus["FeatClass"], padus["Des_Tp"])]
    park_wilderness.extend(padus.geometry[approved].to_numpy())
    for (feat_class, code, description), group in padus.groupby(["FeatClass", "Des_Tp", "d_Des_Tp"], dropna=False):
        ha = hectares(union(group.geometry.to_numpy()))
        if ha > 0:
            designations.append({"layer": layer, "FeatClass": feat_class, "Des_Tp": code,
                                 "d_Des_Tp": description, "features": len(group), "ha": round(ha, 1)})
designations = pd.DataFrame(designations).sort_values(["FeatClass", "Des_Tp"])
park_wilderness = union(park_wilderness)
park_wilderness_by_fire = pd.DataFrame([{
    "fire_name": name,
    "burned_sampling_ha_in_park_or_wilderness": round(hectares(a["burned_sampling_area"].intersection(park_wilderness)), 1),
    "control_ring_ha_in_park_or_wilderness": round(hectares(a["control_ring"].intersection(park_wilderness)), 1),
} for name, a in zip(fires["fire_name"], areas)])

# 8. Save: one GeoPackage layer per geometry type, and the summary table.
AREAS_GPKG.parent.mkdir(parents=True, exist_ok=True)
AREAS_GPKG.unlink(missing_ok=True)   # rebuilt in full on every run
for layer in GEOMETRY_LAYERS:
    gdf = gpd.GeoDataFrame(fires[FIRE_INFO].copy(), geometry=[a[layer] for a in areas], crs=CA_ALBERS)
    # Always MultiPolygon, as every layer of the 36-fire file is: the writer promotes a layer only
    # when its shapes mix types, so a short fire list would otherwise get Polygons (docs/freeze.md).
    gdf.to_file(AREAS_GPKG, layer=layer, driver="GPKG", engine="pyogrio", promote_to_multi=True)
summary.to_csv(SUMMARY_CSV, index=False)
# The code table (FACTS_CODES_CSV) is a fixed input now and is not rewritten.
print(f"\nSaved {len(GEOMETRY_LAYERS)} layers to {AREAS_GPKG} and {len(summary)} fires to {SUMMARY_CSV}")

# Checks, on the saved files.
saved = {layer: gpd.read_file(AREAS_GPKG, layer=layer) for layer in GEOMETRY_LAYERS}
table = pd.read_csv(SUMMARY_CSV)
by_id = {layer: gdf.set_index("event_id").geometry for layer, gdf in saved.items()}
SLIVER_M2 = 1.0   # floating-point slivers below 1 m2 are treated as zero


def report(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")


print("\nChecks")
main_layers = ["perimeter", "burned_sampling_area", "control_ring"]
report("2 perimeter, burned_sampling_area, control_ring: 36 features each, all valid, EPSG:3310",
       all(len(saved[l]) == 36 and saved[l].geometry.notna().all() and saved[l].geometry.is_valid.all()
           and not saved[l].geometry.is_empty.any() and saved[l].crs.to_epsg() == 3310 for l in main_layers),
       {l: (len(saved[l]), int(saved[l].geometry.is_valid.sum()), int(saved[l].geometry.is_empty.sum()),
            saved[l].crs.to_epsg()) for l in main_layers})

outside = [by_id["burned_sampling_area"][e].difference(by_id["perimeter"][e]).area for e in fires["event_id"]]
report("3 burned_sampling_area inside perimeter; burned_sampling_ha <= perimeter_ha",
       max(outside) < SLIVER_M2 and (table["burned_sampling_ha"] <= table["perimeter_ha"]).all(),
       f"largest area outside: {max(outside):.6f} m2")

near = [by_id["control_ring"][e].distance(by_id["perimeter"][e]) for e in fires["event_id"]]
far = [by_id["control_ring"][e].difference(by_id["perimeter"][e].buffer(5010, quad_segs=64)).area
       for e in fires["event_id"]]
report("4 control_ring at least 990 m and at most 5,010 m from its perimeter",
       min(near) >= 990 and max(far) < SLIVER_M2,
       f"closest: {min(near):.1f} m; largest area beyond 5,010 m: {max(far):.6f} m2")

beyond_ca = [ring.difference(ca_shape).area for ring in saved["control_ring"].geometry]
report("5 control_ring inside California", max(beyond_ca) < SLIVER_M2,
       f"largest area outside: {max(beyond_ca):.6f} m2")

own_in_prior = [e for e, ids in prior_ids.items() if ("MTBS", e) in ids]
report("6 no fire's own MTBS Event_ID in its prior_fire_area", not own_in_prior, f"found in: {own_in_prior}")

shares = table[["prior_fire_share", "private_share_in_perimeter"]]
report("7 all shares between 0 and 1", bool(((shares >= 0) & (shares <= 1)).all().all()),
       f"min {shares.min().min()}, max {shares.max().max()}")

# Report.
pd.set_option("display.width", 320)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
print("\nSummary")
print(table.to_string(index=False))
flagged = table[(table["prior_fire_share"] > 0.5) | (table["burned_sampling_ha"] < 300)
                | (table["ring_ha_after_removals"] < 1000)]
print("\nprior_fire_share > 0.5, burned_sampling_ha < 300 or ring_ha_after_removals < 1,000:")
print(flagged[["fire_name", "prior_fire_share", "burned_sampling_ha", "ring_ha_after_removals"]].to_string(index=False)
      if len(flagged) else "none")
print("\nOverlaps above 0 ha:")
print(pd.DataFrame(overlaps).round(3).to_string(index=False) if overlaps else "none")
print(f"\nFACTS activities completed after ignition ({len(qualifying)} records):")
print(activities.to_string(index=False))
print("\nPAD-US designation types in the perimeters and control rings:")
print(designations.to_string(index=False))
print("\nUndated CAL FIRE records touching the 5 km buffer, counted but not used in prior_fire_area:")
print(pd.DataFrame(undated_counts).to_string(index=False))
print("\nPolygon parts only, by layer and source:")
print(pd.DataFrame(cleaning).to_string(index=False))
print("\nHectares removed by the 30 days before ignition (rings only), by dated FACTS burns, "
      "and by undated FACTS burns:")
print(pd.DataFrame(removals).round(1).to_string(index=False))
print("\nFACTS code-to-category table:")
print(code_table.to_string(index=False))
print("\nFACTS records per category:")
print(code_table.groupby("category", sort=False)[["records", "records_counted_as_management"]].sum().to_string())
print(f"\nGeneric-code records ({len(generic)}), one row each:")
print(generic[["ACTIVITY_CODE", "ACTIVITY", "METHOD", "EQUIPMENT", "completed", "management"]]
      .sort_values(["ACTIVITY_CODE", "METHOD", "EQUIPMENT", "completed"]).to_string(index=False))
print("\nPark or wilderness land (PAD-US Fee NP plus Designation WA), per fire:")
print(park_wilderness_by_fire.to_string(index=False))
