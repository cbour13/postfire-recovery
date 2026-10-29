"""Label each fire's vegetation type from the National Land Cover Database (NLCD).

Reads extract/fires.csv, measures what share of each fire's MTBS perimeter was
forest, shrubland, grassland or developed land, sets veg_type from the largest
share, and saves the shares back into the same file. Recent fires use the 2016
map; older fires use the 2001 map (the earliest NLCD year).

Rows that already have land-cover shares are skipped, so a rerun only fills in
newly added fires and never changes existing values.

Run from your project folder:  python extract/check_veg_types.py
"""

import ee
import pandas as pd

ee.Initialize(project="postfire-recovery-512320")  # <- your Cloud project ID

FIRES_CSV = "extract/fires.csv"

mtbs = ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1")
nlcd = ee.ImageCollection("USGS/NLCD_RELEASES/2019_REL/NLCD")

# Which NLCD map year to use for each fire_group in fires.csv.
NLCD_YEAR = {"recent": "2016", "older": "2001"}

# NLCD class codes
EVERGREEN_FOREST = [42]        # conifers, but also California live oaks
OTHER_FOREST = [41, 43]        # deciduous and mixed forest
SHRUB = [52]                   # shrub/scrub, which includes chaparral
GRASS = [71]                   # grassland/herbaceous
DEVELOPED = [21, 22, 23, 24]   # roads, houses, towns

PCT_COLS = ["pct_evergreen_forest", "pct_other_forest", "pct_shrub", "pct_grass", "pct_developed"]


def landcover_map(year):
    """Return the NLCD land-cover image for one year, e.g. "2016"."""
    return nlcd.filter(ee.Filter.eq("system:index", year)).first().select("landcover")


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


def label(s):
    """Pick a veg_type from the shares. Under 50% for the top group means 'mixed'."""
    groups = {
        "forest": s["pct_evergreen_forest"] + s["pct_other_forest"],
        "shrub": s["pct_shrub"],
        "grass": s["pct_grass"],
    }
    top = max(groups, key=groups.get)
    if groups[top] < 0.5:
        return "mixed"
    if top == "forest":
        return "conifer" if s["pct_evergreen_forest"] >= s["pct_other_forest"] else "woodland"
    return {"shrub": "chaparral", "grass": "grassland"}[top]


def measure_fires(todo):
    """Measure shares, veg_type and veg_group for each fire in todo."""
    rows = {}
    for i, fire in todo.iterrows():
        year = NLCD_YEAR[fire["fire_group"]]
        shares = landcover_shares(fire["event_id"], landcover_map(year))
        shares["veg_type"] = label(shares)
        rows[i] = shares
        print(f"done: {fire['event_id']} (NLCD {year})")

    result = pd.DataFrame.from_dict(rows, orient="index")
    result[PCT_COLS] = (result[PCT_COLS] * 100).round(1)

    # Simple two-group label for analysis: forest if forest is at least half the fire.
    forest_share = result["pct_evergreen_forest"] + result["pct_other_forest"]
    result["veg_group"] = forest_share.ge(50).map({True: "forest", False: "shrubland"})
    return result


fires = pd.read_csv(FIRES_CSV)

# Add any result columns that don't exist yet. Results are written into these
# columns, never added as new ones, so rerunning never duplicates columns.
for col in PCT_COLS + ["veg_type", "veg_group"]:
    if col not in fires.columns:
        fires[col] = None

# Only measure fires that are missing land-cover shares.
todo = fires[fires[PCT_COLS].isna().any(axis=1)]

unknown = todo.loc[~todo["fire_group"].isin(NLCD_YEAR), "fire_group"].unique()
if len(unknown):
    raise ValueError(f"No NLCD year set for fire_group {list(unknown)}; expected one of {list(NLCD_YEAR)}")

if todo.empty:
    print("Every fire already has land-cover shares, so nothing was measured or saved.")
else:
    result = measure_fires(todo)
    fires.loc[result.index, result.columns] = result
    fires.to_csv(FIRES_CSV, index=False)

print()
print(fires[["fire_name", "fire_group", "veg_group", "veg_type", *PCT_COLS]].to_string(index=False))

flagged = fires[fires["pct_developed"] > 10]
if not flagged.empty:
    print("\nOver 10% developed land, consider dropping:", ", ".join(flagged["fire_name"]))
