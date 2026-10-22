"""Label each fire's vegetation type from the 2016 National Land Cover Database (NLCD).

Reads extract/fires.csv, measures what share of each fire's MTBS perimeter was
forest, shrubland, grassland or developed land in 2016 (before every fire in the
list), sets veg_type from the largest share, and saves the file back with the
shares added as columns.

Run from your project folder:  python extract/check_veg_types.py
"""

import ee
import pandas as pd

ee.Initialize(project="postfire-recovery-512320")  # <- your Cloud project ID

FIRES_CSV = "extract/fires.csv"

mtbs = ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1")
landcover_2016 = (
    ee.ImageCollection("USGS/NLCD_RELEASES/2019_REL/NLCD")
    .filter(ee.Filter.eq("system:index", "2016"))
    .first()
    .select("landcover")
)

# NLCD class codes
EVERGREEN_FOREST = [42]        # conifers, but also California live oaks
OTHER_FOREST = [41, 43]        # deciduous and mixed forest
SHRUB = [52]                   # shrub/scrub, which includes chaparral
GRASS = [71]                   # grassland/herbaceous
DEVELOPED = [21, 22, 23, 24]   # roads, houses, towns


def landcover_shares(event_id):
    """Return the share of each land-cover group inside one fire's perimeter."""
    perimeter = mtbs.filter(ee.Filter.eq("Event_ID", event_id)).first().geometry()
    counts = (
        landcover_2016.reduceRegion(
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


fires = pd.read_csv(FIRES_CSV)
rows = []
for event_id in fires["event_id"]:
    shares = landcover_shares(event_id)
    shares["veg_type"] = label(shares)
    rows.append(shares)
    print("done:", event_id)

result = pd.DataFrame(rows)

# Clear results from any earlier run, so rerunning never duplicates columns.
old_cols = [c for c in fires.columns if c.startswith("pct_") or c in ("veg_type", "veg_group")]
fires = fires.drop(columns=old_cols)
fires = pd.concat([fires, result], axis=1)

pct_cols = [c for c in fires.columns if c.startswith("pct_")]
fires[pct_cols] = (fires[pct_cols] * 100).round(1)

# Simple two-group label for analysis: forest if forest is at least half the fire.
forest_share = fires["pct_evergreen_forest"] + fires["pct_other_forest"]
fires["veg_group"] = forest_share.ge(50).map({True: "forest", False: "shrubland"})

fires.to_csv(FIRES_CSV, index=False)
print()
print(fires[["fire_name", "veg_group", "veg_type", *pct_cols]].to_string(index=False))

flagged = fires[fires["pct_developed"] > 10]
if not flagged.empty:
    print("\nOver 10% developed land, consider dropping:", ", ".join(flagged["fire_name"]))