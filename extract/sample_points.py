"""Build a table of the shortlisted fires from their MTBS burned-area outlines.

Step 1 (this file so far): read the event IDs from extract/fires.csv, load each
fire's MTBS outline from Earth Engine, check that every fire was found, and save
one row per fire to data/raw/fires_table.csv.

Run from your project folder:  python extract/sample_points.py
"""

import os

import ee
import pandas as pd

ee.Initialize(project="postfire-recovery-512320")  # <- your Cloud project ID

FIRES_CSV = "extract/fires.csv"
OUTPUT_CSV = "data/raw/fires_table.csv"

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
