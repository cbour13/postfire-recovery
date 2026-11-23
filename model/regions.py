"""Regions for the leave-one-region-out check (decided after the second model
questions).

Each fire is placed by the centroid of its MTBS burn perimeter (equal-area
California Albers, EPSG:3310) in an EPA Level III ecoregion (US Level III
shapefile, us_eco_l3.zip from epa.gov, kept in data/external/epa_eco_l3/),
and the ecoregion maps to a region:
  north    78 Klamath Mountains/California High North Coast Range,
           4 Cascades, 9 Eastern Cascades Slopes and Foothills, 1 Coast Range
  sierra   5 Sierra Nevada
  central  6 Central California Foothills and Coastal Mountains (also holds
           foothill fires north of the Bay Area and on the Kern River, so it
           is "central foothills and coast ranges" rather than the coast)
  socal    8 Southern California Mountains, 85 Southern California/Northern
           Baja Coast
A region with fewer than 4 fires joins its neighbour (merge_small). Every
inference cluster must sit in one region (check_clusters_whole). Also saved:
the ecoregion of the burned points' mean location and of the largest share
of the perimeter, as checks.

Usage: .venv/bin/python -I model/regions.py  (writes model_regions.csv into model/paths.MODEL_OUT)

References (docs/references_checked.md):
  U.S. EPA Level III ecoregions of the conterminous United States, without state boundaries,
    https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/us/us_eco_l3.zip (linked
    from
    https://www.epa.gov/eco-research/level-iii-and-iv-ecoregions-continental-united-states);
    downloaded 2026-11-09. Reference: Omernik, J. M., & Griffith, G. E. (2014). Ecoregions of
    the conterminous United States: Evolution of a hierarchical spatial framework. Environmental
    Management, 54(6), 1249–1266. https://doi.org/10.1007/s00267-014-0364-1
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "data" / "external" / "epa_eco_l3" / "us_eco_l3.shp"
MTBS = ROOT / "data" / "external" / "mtbs_ca" / "mtbs_ca.gpkg"
import paths  # noqa: E402

OUT = paths.MODEL_OUT / "model_regions.csv"
CRS = 3310
MIN_FIRES = 4
REGION_OF_L3 = {"78": "north", "4": "north", "9": "north", "1": "north", "5": "sierra",
                "6": "central", "8": "socal", "85": "socal"}
NEIGHBOUR = {"north": "sierra", "sierra": "north", "central": "socal", "socal": "central"}
REGION_NAMES = {"north": "North (Klamath, Cascades, North Coast Range)",
                "sierra": "Sierra Nevada",
                "central": "Central foothills and coast ranges",
                "socal": "Southern California"}


def region_of_l3(code):
    return REGION_OF_L3[str(code)]


def merge_small(regions, min_fires=MIN_FIRES, neighbour=NEIGHBOUR):
    """regions: fire -> region. Regions under min_fires fires join their
    neighbour, smallest first. Returns the new series and [(from, to, n)]."""
    regions = regions.copy()
    log = []
    while True:
        counts = regions.value_counts()
        small = counts[counts < min_fires]
        if small.empty or len(counts) == 1:
            return regions, log
        r = small.sort_values(kind="stable").index[0]
        target = neighbour[r]
        while target not in counts.index:
            target = neighbour[target]
        log.append((r, target, int(counts[r])))
        regions[regions == r] = target


def check_clusters_whole(regions, cluster):
    per = pd.DataFrame({"region": regions, "cluster": cluster}).groupby("cluster")["region"]
    split = per.nunique()
    if (split > 1).any():
        raise ValueError(f"clusters span regions: {list(split[split > 1].index)}")


def fire_regions(con, shapefile=SHAPEFILE, mtbs=MTBS):
    import geopandas as gpd
    eco = gpd.read_file(shapefile).to_crs(CRS)[["US_L3CODE", "US_L3NAME", "geometry"]]
    fires = con.execute("""
        SELECT event_id, fire_name, cluster_id, fire_group, veg_group FROM mart_fire_summary
        ORDER BY event_id""").df()
    perim = gpd.read_file(mtbs)
    perim = perim[perim["Event_ID"].isin(fires["event_id"])].to_crs(CRS)
    perim = perim.dissolve(by="Event_ID").reset_index().rename(columns={"Event_ID": "event_id"})
    cent = perim.set_geometry(perim.geometry.centroid)[["event_id", "geometry"]]
    by_centroid = gpd.sjoin(cent, eco, predicate="within", how="left")
    pts = pd.read_csv(ROOT / "data" / "raw" / "points.csv",
                      usecols=["event_id", "is_control", "longitude", "latitude"])
    pts = (pts[~pts["is_control"]].groupby("event_id")[["longitude", "latitude"]].mean()
           .reset_index().rename(columns={"longitude": "lon", "latitude": "lat"}))
    pc = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts["lon"], pts["lat"]),
                          crs=4326).to_crs(CRS)
    by_points = gpd.sjoin(pc[["event_id", "geometry"]], eco, predicate="within", how="left")
    ov = gpd.overlay(perim[["event_id", "geometry"]], eco, how="intersection",
                     keep_geom_type=True)
    ov["area"] = ov.area
    share = ov.groupby(["event_id", "US_L3CODE"])["area"].sum()
    share = (share / share.groupby(level="event_id").transform("sum")).reset_index()
    top = share.sort_values("area").groupby("event_id").last()
    lonlat = cent.to_crs(4326)
    out = fires.merge(by_centroid[["event_id", "US_L3CODE", "US_L3NAME"]], on="event_id")
    out = out.rename(columns={"US_L3CODE": "l3_code", "US_L3NAME": "l3_name"})
    out["l3_code_points"] = out["event_id"].map(by_points.set_index("event_id")["US_L3CODE"])
    out["l3_code_majority"] = out["event_id"].map(top["US_L3CODE"])
    out["majority_share"] = out["event_id"].map(top["area"])
    out["centroid_lon"] = out["event_id"].map(lonlat.set_index("event_id").geometry.x)
    out["centroid_lat"] = out["event_id"].map(lonlat.set_index("event_id").geometry.y)
    if out["l3_code"].isna().any():
        raise ValueError("a fire centroid falls outside every ecoregion")
    out["region_l3"] = [region_of_l3(c) for c in out["l3_code"]]
    merged, log = merge_small(out.set_index("event_id")["region_l3"])
    out["region"] = out["event_id"].map(merged)
    check_clusters_whole(out.set_index("event_id")["region"],
                         out.set_index("event_id")["cluster_id"])
    return out, log


def main():
    import duckdb
    con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
    out, log = fire_regions(con)
    OUT.parent.mkdir(parents=True, exist_ok=True)   # first model step of a fresh rerun (Phase 9)
    out.to_csv(OUT, index=False)
    print(out.groupby(["region", "fire_group", "veg_group"]).size().unstack([1, 2], fill_value=0))
    print("merges:", log or "none")
    differ = out[(out["l3_code"] != out["l3_code_points"]) | (out["l3_code"] != out["l3_code_majority"])]
    print("fires whose points-centroid or majority ecoregion differs from the perimeter centroid's:")
    print(differ[["fire_name", "l3_code", "l3_code_points", "l3_code_majority",
                  "majority_share"]].to_string(index=False) if len(differ) else "none")
    con.close()


if __name__ == "__main__":
    sys.exit(main())
