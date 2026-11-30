"""The external test's eligible list and draw (docs/external_test_spec.md,
rules a to e and their readings; committed before this file was written).

Pools, as the 36 came from:
  older   extract/candidates_older.csv as saved: the 150 largest California
          wildfires of 2000 to 2010 by acres, less the three named
          exclusions, with their 2001 land-cover shares, severity hectares
          and reburn shares (extract/build_older_candidates.py, saved when the
          36 fires were chosen)
  recent  the 60 largest wildfires of 2017 to 2020 touching California by
          acres (extract/list_recent_candidates.py's query), measured now
          with the same rules: 2016 land-cover shares, severity hectares
          from the ignition year's mosaic, and reburn shares from the MTBS
          and CAL FIRE perimeters
Screens (screens()), exclusions (the 36, and any fire whose 5 km area
touches one of the 36 fires'), groups, the seeded order with
numpy.random.default_rng(20261121) in rule c's group order, the first 5 of
each group drawn, and the clusters of rule h among the drawn fires.

Nothing here reads NBR, NDVI, a recovery index or any result.

Writes extract/external_candidates.csv (every pool fire, every screen
verdict, eligibility and why not), extract/external_order.csv (each
group's seeded order, the replacement order), extract/external_fires.csv
(the drawn fires in extract/fires.csv's columns, the fire list for
run_external.py), extract/external_clusters.csv and
extract/external_draw.json (counts, shortfalls, checks, file checksums).

Amendment 1 (docs/external_test_spec.md; after this file's draw was
seen and before any extraction) draws each era by the rules its training
fires were chosen by: the written screens for older fires, the documented
recipe for recent ones (screens_by_era). The redraw is
extract/external_redraw.py, on the measurements this file saved; this
file's own draw is kept in extract/external_draw_1_superseded/. main() is
stopped so that it cannot write the superseded draw over the canonical files
again; its run is commit 07e017b.

Usage (first draw only, superseded): .venv/bin/python -I extract/external_candidates.py --first-draw
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
OLDER_POOL = ROOT / "extract" / "candidates_older.csv"
FIRES_36 = ROOT / "extract" / "fires.csv"
MTBS_CA = ROOT / "data" / "external" / "mtbs_ca" / "mtbs_ca.gpkg"
CA_BOUNDARY = ROOT / "data" / "external" / "ca_boundary" / "ca_boundary.gpkg"
FRAP_GDB = ROOT / "data" / "external" / "frap" / "fire25_1.gdb"
OUT_CANDIDATES = ROOT / "extract" / "external_candidates.csv"
OUT_ORDER = ROOT / "extract" / "external_order.csv"
OUT_FIRES = ROOT / "extract" / "external_fires.csv"
OUT_CLUSTERS = ROOT / "extract" / "external_clusters.csv"
OUT_DRAW = ROOT / "extract" / "external_draw.json"
EE_PROJECT = "postfire-recovery-512320"

SEED = 20261121
PER_GROUP = 5
GROUP_ORDER = ("forest-older", "forest-recent", "shrubland-older", "shrubland-recent")
CA_ALBERS = "EPSG:3310"
RING_M = 5000                 # the 5 km area around a perimeter (the control ring's outer edge)
SLIVER_M2 = 1.0               # prepare_sampling_areas.py's sliver tolerance
RECENT_POOL = 60
NLCD_YEAR = {"recent": "2016", "older": "2001"}
EVERGREEN_FOREST, OTHER_FOREST, SHRUB, GRASS, DEVELOPED = [42], [41, 43], [52], [71], [21, 22, 23, 24]
FIRE_COLUMNS = ["event_id", "fire_name", "ignition_date", "acres", "pct_evergreen_forest", "pct_other_forest", "pct_shrub",
                "pct_grass", "pct_developed", "veg_type", "veg_group", "fire_group", "ha_sev1", "ha_sev2", "ha_sev3",
                "ha_sev4", "reburn_share_full", "reburn_share_6yr"]


# ------------------------------------------------------------------ the rules

def label(pct):
    """extract/check_veg_types.label on percentages: the largest of forest,
    shrub and grass; under 50% for it means mixed; forest is conifer when
    evergreen is at least other forest, else woodland."""
    groups = {"forest": pct["pct_evergreen_forest"] + pct["pct_other_forest"], "shrub": pct["pct_shrub"],
              "grass": pct["pct_grass"]}
    top = max(groups, key=groups.get)
    if groups[top] < 50:
        return "mixed"
    if top == "forest":
        return "conifer" if pct["pct_evergreen_forest"] >= pct["pct_other_forest"] else "woodland"
    return {"shrub": "chaparral", "grass": "grassland"}[top]


def veg_group(forest_pct):
    """The 36 fires' rule: forest if the forest share is at least 50%."""
    return "forest" if forest_pct >= 50 else "shrubland"


def screens(row):
    """Each written screen's verdict for one pool fire (docs/external_test_spec.md, readings for the draw)."""
    forest = row["pct_evergreen_forest"] + row["pct_other_forest"]
    group = veg_group(forest)
    kind = label(row)
    year = int(str(row["ignition_date"])[:4])
    return {
        "wildfire_wholly_in_california": str(row["event_id"]).startswith("CA") and row["outside_california_m2"] <= SLIVER_M2,
        "severity_pixels": (row["ha_sev1"] + row["ha_sev2"] + row["ha_sev3"] + row["ha_sev4"]) > 0,
        "developed_at_most_10": row["pct_developed"] <= 10,
        "not_2000_or_2001": year not in (2000, 2001),
        "high_severity_at_least_100_ha": row["ha_sev4"] >= 100,
        "full_reburn_at_most_0.5": row["reburn_share_full"] <= 0.5,
        "reburn_6yr_at_most_0.1": row["reburn_share_6yr"] <= 0.10,
        "dominant_cover_at_least_60": (forest if group == "forest" else row["pct_shrub"]) >= 60,
        "conifer_or_chaparral": kind == ("conifer" if group == "forest" else "chaparral"),
    }


RECENT_SCREENS = ("wildfire_wholly_in_california", "developed_at_most_10")


def screens_by_era(row):
    """The screens that apply to a pool fire under amendment 1: every written
    screen for an older fire; for a recent fire the documented recipe, wholly
    in California (screen 1, an MTBS ID beginning "CA" and at most 1 m2
    outside) and developed land at most 10% (screen 3)."""
    verdicts = screens(row)
    if row["fire_group"] == "older":
        return verdicts
    if row["fire_group"] == "recent":
        return {k: verdicts[k] for k in RECENT_SCREENS}
    raise ValueError(f"unknown fire group {row['fire_group']!r}")


def rings_touch(a, b, ring_m=RING_M):
    """The 5 km areas around two perimeters (EPSG:3310) intersect, edges included."""
    return bool(shapely.buffer(a, ring_m).intersects(shapely.buffer(b, ring_m)))


def seeded_orders(groups, seed=SEED):
    """Each group's fires sorted by MTBS ID, then permuted by one generator
    taken in rule c's group order."""
    rng = np.random.default_rng(seed)
    out = {}
    for g in GROUP_ORDER:
        ids = sorted(groups.get(g, []))
        out[g] = [ids[i] for i in rng.permutation(len(ids))]
    return out


def draw(orders, k=PER_GROUP):
    """The first k of each group's order, and the shortfall below k."""
    return {g: list(o[:k]) for g, o in orders.items()}, {g: max(0, k - len(o)) for g, o in orders.items()}


def clusters(shapes, ring_m=RING_M):
    """Rule h: fires whose 5 km areas touch, directly or through others, form
    one cluster, named by its first fire in MTBS ID order."""
    ids = sorted(shapes)
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            if rings_touch(shapes[ids[x]], shapes[ids[y]], ring_m):
                rx, ry = find(ids[x]), find(ids[y])
                parent[max(rx, ry)] = min(rx, ry)
    return {i: find(i) for i in ids}


# ------------------------------------------------------------ measurements

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recent_pool(ee):
    """extract/list_recent_candidates.py's query: the 60 largest wildfires of
    2017 to 2020 touching California."""
    fires = ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1")
    california = ee.FeatureCollection("TIGER/2018/States").filter(ee.Filter.eq("NAME", "California"))
    fc = (fires.filterBounds(california).filter(ee.Filter.eq("Incid_Type", "Wildfire"))
          .filter(ee.Filter.gte("Ig_Date", ee.Date("2017-01-01").millis()))
          .filter(ee.Filter.lt("Ig_Date", ee.Date("2021-01-01").millis()))
          .sort("BurnBndAc", False).limit(RECENT_POOL))
    props = ["Event_ID", "Incid_Name", "Ig_Date", "BurnBndAc"]
    rows = [f["properties"] for f in fc.select(props, retainGeometry=False).getInfo()["features"]]
    t = pd.DataFrame(rows, columns=props)
    t.columns = ["event_id", "fire_name", "ignition_date", "acres"]
    t["ignition_date"] = pd.to_datetime(t["ignition_date"], unit="ms").dt.strftime("%Y-%m-%d")
    return t


def landcover_and_severity(ee, event_id, year, fire_group):
    """build_older_candidates.py's landcover_shares and severity_hectares:
    percentages of each land-cover group inside the perimeter on the era's
    map, rounded to 1 decimal, and hectares of severity classes 1 to 4 from
    the ignition year's CONUS mosaic."""
    mtbs = ee.FeatureCollection("USFS/GTAC/MTBS/burned_area_boundaries/v1")
    perimeter = mtbs.filter(ee.Filter.eq("Event_ID", event_id)).first().geometry()
    nlcd = (ee.ImageCollection("USGS/NLCD_RELEASES/2019_REL/NLCD").filter(ee.Filter.eq("system:index", NLCD_YEAR[fire_group]))
            .first().select("landcover"))
    counts = nlcd.reduceRegion(reducer=ee.Reducer.frequencyHistogram(), geometry=perimeter, scale=30, maxPixels=1e10) \
        .get("landcover").getInfo()
    total = sum(counts.values())

    def share(codes):
        return sum(counts.get(str(c), 0) for c in codes) / total
    pct = {"pct_evergreen_forest": share(EVERGREEN_FOREST), "pct_other_forest": share(OTHER_FOREST),
           "pct_shrub": share(SHRUB), "pct_grass": share(GRASS), "pct_developed": share(DEVELOPED)}
    pct = {k: round(v * 100, 1) for k, v in pct.items()}
    mosaic = (ee.ImageCollection("USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1")
              .filter(ee.Filter.eq("system:index", f"mtbs_CONUS_{year}")).first().select("Severity"))
    sev = mosaic.reduceRegion(reducer=ee.Reducer.frequencyHistogram(), geometry=perimeter, scale=30, maxPixels=1e10) \
        .get("Severity").getInfo() or {}
    return {**pct, **{f"ha_sev{c}": round(sev.get(str(c), 0) * 0.09, 1) for c in range(1, 5)}}


def reburn_shares(event_id, ignition, outline, mtbs_local, frap):
    """build_older_candidates.py's rule, unchanged: later fires are MTBS and
    FRAP perimeters that started more than 30 days after ignition (undated
    FRAP records by year), apart from the fire's own MTBS record; the share
    of the outline they cover, in full and within 6 years."""
    after_30_days = ignition + pd.Timedelta(days=30)
    six_years_on = ignition + pd.DateOffset(years=6)
    m = mtbs_local.iloc[mtbs_local.sindex.query(outline, predicate="intersects")]
    f = frap.iloc[frap.sindex.query(outline, predicate="intersects")]
    m_later = m[(m["Event_ID"] != event_id) & (m["start"] > after_30_days)]
    dated = f["start"].notna()
    f_later = f[(dated & (f["start"] > after_30_days)) | (~dated & (f["YEAR_"] > ignition.year))]
    m_6yr = m_later[m_later["start"] < six_years_on]
    f_6yr = f_later[(f_later["start"] < six_years_on) | (f_later["start"].isna() & (f_later["YEAR_"] < ignition.year + 6))]

    def share(later):
        if later.empty:
            return 0.0
        reburned = shapely.union_all(shapely.intersection(later.to_numpy(), outline))
        return round(reburned.area / outline.area, 3)
    return (share(pd.concat([m_later.geometry, f_later.geometry])), share(pd.concat([m_6yr.geometry, f_6yr.geometry])))


def repair(layer):
    invalid = ~layer.geometry.is_valid
    layer.loc[invalid, "geometry"] = layer.loc[invalid, "geometry"].make_valid(method="structure", keep_collapsed=False)
    return layer


def main():
    if "--first-draw" not in sys.argv[1:]:
        raise SystemExit("superseded by amendment 1: the draw is extract/external_redraw.py. This file's draw (commit "
                         "07e017b) is kept in extract/external_draw_1_superseded/; pass --first-draw to rerun it, which "
                         "queries Earth Engine and writes over the canonical files")
    import ee
    import geopandas as gpd
    ee.Initialize(project=EE_PROJECT)
    fires36 = pd.read_csv(FIRES_36)
    older = pd.read_csv(OLDER_POOL).assign(fire_group="older", pool="older: extract/candidates_older.csv, as saved")
    recent = recent_pool(ee).assign(fire_group="recent", pool="recent: the 60 largest of 2017 to 2020 touching California")

    mtbs = repair(gpd.read_file(MTBS_CA).to_crs(CA_ALBERS))
    mtbs["start"] = pd.to_datetime(mtbs["Ig_Date"], unit="ms").dt.normalize()
    outline = mtbs.set_index("Event_ID").geometry
    missing = sorted((set(recent["event_id"]) | set(older["event_id"]) | set(fires36["event_id"])) - set(outline.index))
    if missing:
        raise SystemExit(f"{len(missing)} fire(s) have no perimeter in {MTBS_CA.relative_to(ROOT)}: {missing}")
    frap_f = gpd.read_file(FRAP_GDB, layer="firep25_1", columns=["ALARM_DATE", "YEAR_"], engine="pyogrio")
    frap_r = gpd.read_file(FRAP_GDB, layer="rxburn25_1", columns=["START_DATE", "YEAR_"], engine="pyogrio")
    frap = pd.concat([frap_f.rename(columns={"ALARM_DATE": "start_date"}), frap_r.rename(columns={"START_DATE": "start_date"})],
                     ignore_index=True)
    frap = repair(frap.to_crs(CA_ALBERS))
    frap["start"] = pd.to_datetime(frap["start_date"], utc=True).dt.tz_localize(None).dt.normalize()

    # Measure the recent pool, and the 36 recent fires as a check against their stored values.
    recent36 = fires36[fires36["fire_group"] == "recent"][["event_id", "fire_name", "ignition_date", "acres"]]
    to_measure = pd.concat([recent, recent36.assign(fire_group="recent")], ignore_index=True).drop_duplicates("event_id")
    measured = {}
    for r in to_measure.itertuples():
        m = landcover_and_severity(ee, r.event_id, int(r.ignition_date[:4]), "recent")
        full, six = reburn_shares(r.event_id, pd.Timestamp(r.ignition_date), outline[r.event_id], mtbs, frap)
        measured[r.event_id] = {**m, "reburn_share_full": full, "reburn_share_6yr": six}
        print("measured:", r.fire_name, flush=True)
    measured = pd.DataFrame.from_dict(measured, orient="index")
    check_cols = ["pct_evergreen_forest", "pct_other_forest", "pct_shrub", "pct_grass", "pct_developed", "ha_sev1",
                  "ha_sev2", "ha_sev3", "ha_sev4", "reburn_share_full", "reburn_share_6yr"]
    stored = fires36.set_index("event_id").loc[recent36["event_id"], check_cols]
    again = measured.loc[recent36["event_id"], check_cols]
    stored_pct = stored.copy()
    stored_pct[check_cols[:5]] = stored_pct[check_cols[:5]].round(1)
    gaps = (again - stored_pct).abs().max().to_dict()
    recent = recent.join(measured, on="event_id")

    pool = pd.concat([older, recent], ignore_index=True)
    ca = gpd.read_file(CA_BOUNDARY).to_crs(CA_ALBERS).geometry.union_all()
    pool["outside_california_m2"] = [float(shapely.area(shapely.difference(outline[e], ca))) for e in pool["event_id"]]
    pool["forest_pct"] = pool["pct_evergreen_forest"] + pool["pct_other_forest"]
    pool["veg_group"] = pool["forest_pct"].map(veg_group)
    pool["veg_type"] = [label(r) for r in pool.to_dict("records")]
    verdicts = pd.DataFrame([screens(r) for r in pool.to_dict("records")])
    pool = pd.concat([pool, verdicts], axis=1)
    pool["passes_screens"] = verdicts.all(axis=1)
    pool["failed_screens"] = ["; ".join(c for c in verdicts.columns if not v[c]) for v in verdicts.to_dict("records")]
    pool["is_one_of_the_36"] = pool["event_id"].isin(fires36["event_id"])
    touch = []
    for e in pool["event_id"]:
        hits = [f.fire_name for f in fires36.itertuples() if f.event_id != e and rings_touch(outline[e], outline[f.event_id])]
        touch.append("; ".join(hits))
    pool["ring_touches_the_36"] = touch
    pool["eligible"] = pool["passes_screens"] & ~pool["is_one_of_the_36"] & (pool["ring_touches_the_36"] == "")
    pool["group"] = pool["veg_group"] + "-" + pool["fire_group"]
    pool["why_not"] = [("one of the 36" if r.is_one_of_the_36 else
                        "; ".join(x for x in [r.failed_screens, f"5 km ring touches {r.ring_touches_the_36}" if r.ring_touches_the_36 else ""] if x))
                       for r in pool.itertuples()]
    pool = pool.sort_values(["fire_group", "event_id"]).reset_index(drop=True)

    eligible = pool[pool["eligible"]]
    orders = seeded_orders({g: eligible.loc[eligible["group"] == g, "event_id"].tolist() for g in GROUP_ORDER})
    drawn, short = draw(orders)
    name = pool.set_index("event_id")["fire_name"]
    order_rows = [{"group": g, "seeded_rank": i + 1, "event_id": e, "fire_name": name[e], "drawn": i < PER_GROUP,
                   "role": "drawn" if i < PER_GROUP else f"replacement {i - PER_GROUP + 1}"}
                  for g in GROUP_ORDER for i, e in enumerate(orders[g])]
    order = pd.DataFrame(order_rows)
    picked = [e for g in GROUP_ORDER for e in drawn[g]]
    fires = pool.set_index("event_id").loc[picked].reset_index()
    fires = fires.assign(acres=fires["acres"].round().astype(int))[FIRE_COLUMNS]
    cl = clusters({e: outline[e] for e in picked})
    cluster_table = pd.DataFrame([{"event_id": e, "fire_name": name[e], "cluster": cl[e],
                                   "cluster_fires": "; ".join(name[x] for x in picked if cl[x] == cl[e])} for e in picked])

    pool.drop(columns=["forest_pct"]).to_csv(OUT_CANDIDATES, index=False)
    order.to_csv(OUT_ORDER, index=False)
    fires.to_csv(OUT_FIRES, index=False)
    cluster_table.to_csv(OUT_CLUSTERS, index=False)
    summary = {
        "seed": SEED, "group_order": list(GROUP_ORDER), "per_group": PER_GROUP,
        "pool": {"older": int((pool["fire_group"] == "older").sum()), "recent": int((pool["fire_group"] == "recent").sum())},
        "eligible": {g: len(orders[g]) for g in GROUP_ORDER}, "drawn": {g: drawn[g] for g in GROUP_ORDER},
        "shortfall": short, "clusters_among_drawn": int(cluster_table["cluster"].nunique()),
        "check_recent36_remeasured_largest_gap": gaps,
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (OLDER_POOL, FIRES_36, MTBS_CA, CA_BOUNDARY)},
        "written": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    OUT_DRAW.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
