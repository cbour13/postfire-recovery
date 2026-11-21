"""The external test's redraw under amendment 1 (docs/external_test_spec.md,
amendment 1, decided by Christian on Nov 21 after the first draw was seen and
before any extraction; committed before this file was written).

The same pools and measurements as the first draw, nothing re-measured and
no Earth Engine call:
  - screens by era (external_candidates.screens_by_era): the written screens
    for older fires; for recent fires the documented recipe, wholly in
    California (1 m2) and developed land at most 10%;
  - the 5 km ring exclusion (rule b) for both eras;
  - groups by the 50% forest rule;
  - the seeded order with numpy.random.default_rng(20261121), groups in rule
    c's order, each sorted by MTBS ID, the first 5 drawn;
  - rule h's clusters among the drawn fires;
  - each pool fire's EPA Level III ecoregion, placed by a point inside its
    MTBS perimeter, for the reported-only breakdown: the test fires inside the
    three ecoregions that hold all of the 36's shrubland fires (6, 8, 85).

Reads the first draw's pool and measurements
(extract/external_draw_1_superseded/external_candidates.csv), extract/fires.csv,
the MTBS perimeters and the ecoregion shapefile. Stops unless:
  - the pool is the first draw's 207 fires;
  - each fire's vegetation group and type, recomputed from its saved shares,
    are the saved ones;
  - the ring touches recomputed from the perimeters are the first draw's;
  - the 36's shrubland fires lie in exactly the three ecoregions.

Writes the canonical files: extract/external_candidates.csv, external_order.csv,
external_fires.csv, external_clusters.csv and external_draw.json (draw 2).

Usage: .venv/bin/python -I extract/external_redraw.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import external_candidates as xc  # noqa: E402

FIRST = ROOT / "extract" / "external_draw_1_superseded"
FIRST_CANDIDATES = FIRST / "external_candidates.csv"
FIRST_DRAW = FIRST / "external_draw.json"
ECO_SHP = ROOT / "data" / "external" / "epa_eco_l3" / "us_eco_l3.shp"
SHRUB_ECOREGIONS = ("6", "8", "85")
AMENDMENT_COMMIT = "cf2c412"
MEASURED = ["event_id", "fire_name", "ignition_date", "acres", "pct_evergreen_forest", "pct_other_forest", "pct_shrub",
            "pct_grass", "pct_developed", "ha_sev1", "ha_sev2", "ha_sev3", "ha_sev4", "reburn_share_full",
            "reburn_share_6yr", "flag_developed_over_10", "flag_high_sev_under_100ha", "flag_reburn_full_over_50",
            "flag_landcover_after_fire", "fire_group", "pool", "outside_california_m2"]
APPLIED = {"older": "written screens", "recent": "recent recipe (amendment 1)"}


def apply_screens(pool):
    """Every written screen's verdict (for the record), the screens that apply
    by era, eligibility (passes them, not one of the 36, 5 km area touching
    none of the 36's) and why not. pool needs the measured columns,
    is_one_of_the_36 and ring_touches_the_36 ("" or empty when none)."""
    pool = pool.copy()
    pool["veg_group"] = (pool["pct_evergreen_forest"] + pool["pct_other_forest"]).map(xc.veg_group)
    pool["veg_type"] = [xc.label(r) for r in pool.to_dict("records")]
    records = pool.to_dict("records")
    written = pd.DataFrame([xc.screens(r) for r in records], index=pool.index)
    applied = [xc.screens_by_era(r) for r in records]
    pool = pd.concat([pool.drop(columns=[c for c in written.columns if c in pool.columns]), written], axis=1)
    pool["screens_applied"] = pool["fire_group"].map(APPLIED)
    pool["passes_screens"] = [all(v.values()) for v in applied]
    pool["failed_screens"] = ["; ".join(k for k, ok in v.items() if not ok) for v in applied]
    pool["written_screens_failed"] = ["; ".join(c for c in written.columns if not w[c]) for w in written.to_dict("records")]
    touch = pool["ring_touches_the_36"].fillna("").astype(str)
    pool["ring_touches_the_36"] = touch
    pool["eligible"] = pool["passes_screens"] & ~pool["is_one_of_the_36"].astype(bool) & (touch == "")
    pool["group"] = pool["veg_group"] + "-" + pool["fire_group"]
    pool["why_not"] = ["one of the 36" if r.is_one_of_the_36 else
                       "; ".join(x for x in [r.failed_screens, f"5 km ring touches {r.ring_touches_the_36}"
                                             if r.ring_touches_the_36 else ""] if x)
                       for r in pool.itertuples()]
    return pool


def place(outlines, eco):
    """Each fire's EPA Level III ecoregion, placed by a point inside its
    perimeter (shapely's representative point): event_id -> l3_code, l3_name.
    Stops if a point falls in no ecoregion or in more than one."""
    import geopandas as gpd
    ids = list(outlines)
    pts = gpd.GeoDataFrame({"event_id": ids}, geometry=[outlines[e].representative_point() for e in ids], crs=eco.crs)
    j = gpd.sjoin(pts, eco[["US_L3CODE", "US_L3NAME", "geometry"]], how="left", predicate="within")
    counts = j.groupby("event_id")["US_L3CODE"].count()
    bad = sorted(counts[counts != 1].index)
    if bad:
        raise SystemExit(f"STOP: these fires' points fall in no ecoregion or in several: {bad}")
    out = j.set_index("event_id")[["US_L3CODE", "US_L3NAME"]].rename(columns={"US_L3CODE": "l3_code", "US_L3NAME": "l3_name"})
    out["l3_code"] = out["l3_code"].astype(str)
    return out.loc[ids]


def stop_unless(ok, what):
    if not ok:
        raise SystemExit(f"STOP: {what}")


def main():
    import geopandas as gpd
    saved = pd.read_csv(FIRST_CANDIDATES)
    first = json.loads(FIRST_DRAW.read_text())
    stop_unless(len(saved) == 207 and (saved["fire_group"] == "older").sum() == 147
                and (saved["fire_group"] == "recent").sum() == 60 and saved["event_id"].is_unique,
                "the first draw's pool is not 147 older and 60 recent fires")
    fires36 = pd.read_csv(xc.FIRES_36)
    pool = saved[MEASURED].copy()
    pool["is_one_of_the_36"] = pool["event_id"].isin(fires36["event_id"])
    stop_unless((pool["is_one_of_the_36"] == saved["is_one_of_the_36"]).all() and pool["is_one_of_the_36"].sum() == 36,
                "the 36 fires in the pool differ from the first draw's")

    mtbs = xc.repair(gpd.read_file(xc.MTBS_CA).to_crs(xc.CA_ALBERS))
    outline = mtbs.set_index("Event_ID").geometry
    ids = sorted(set(pool["event_id"]) | set(fires36["event_id"]))
    stop_unless(set(ids) <= set(outline.index), "a fire has no saved perimeter")
    ring = {e: shapely.buffer(outline[e], xc.RING_M) for e in ids}
    touch = ["; ".join(f.fire_name for f in fires36.itertuples() if f.event_id != e and ring[e].intersects(ring[f.event_id]))
             for e in pool["event_id"]]
    stop_unless(touch == saved["ring_touches_the_36"].fillna("").tolist(), "the ring touches differ from the first draw's")
    pool["ring_touches_the_36"] = touch

    pool = apply_screens(pool)
    stop_unless((pool["veg_group"] == saved["veg_group"]).all() and (pool["veg_type"] == saved["veg_type"]).all(),
                "a vegetation group or type differs from the first draw's")

    eco = gpd.read_file(ECO_SHP).to_crs(xc.CA_ALBERS)
    placed = place({e: outline[e] for e in ids}, eco)
    pool["eco_l3_code"] = pool["event_id"].map(placed["l3_code"])
    pool["eco_l3_name"] = pool["event_id"].map(placed["l3_name"])
    pool["in_shrubland_ecoregions"] = pool["eco_l3_code"].isin(SHRUB_ECOREGIONS)
    f36 = fires36.assign(l3=fires36["event_id"].map(placed["l3_code"]))
    shrub36 = f36.loc[f36["veg_group"] == "shrubland", "l3"]
    stop_unless(set(shrub36) == set(SHRUB_ECOREGIONS), f"the 36's shrubland fires lie in {sorted(set(shrub36))}")
    pool = pool.sort_values(["fire_group", "event_id"]).reset_index(drop=True)

    eligible = pool[pool["eligible"]]
    orders = xc.seeded_orders({g: eligible.loc[eligible["group"] == g, "event_id"].tolist() for g in xc.GROUP_ORDER})
    drawn, short = xc.draw(orders)
    info = pool.set_index("event_id")
    order = pd.DataFrame([{"group": g, "seeded_rank": i + 1, "event_id": e, "fire_name": info.loc[e, "fire_name"],
                           "drawn": i < xc.PER_GROUP,
                           "role": "drawn" if i < xc.PER_GROUP else f"replacement {i - xc.PER_GROUP + 1}",
                           "eco_l3_code": info.loc[e, "eco_l3_code"], "eco_l3_name": info.loc[e, "eco_l3_name"],
                           "in_shrubland_ecoregions": bool(info.loc[e, "in_shrubland_ecoregions"])}
                          for g in xc.GROUP_ORDER for i, e in enumerate(orders[g])])
    picked = [e for g in xc.GROUP_ORDER for e in drawn[g]]
    fires = info.loc[picked].reset_index()
    fires = fires.assign(acres=fires["acres"].round().astype(int))[xc.FIRE_COLUMNS]
    cl = xc.clusters({e: outline[e] for e in picked})
    name = info["fire_name"]
    cluster_table = pd.DataFrame([{"event_id": e, "fire_name": name[e], "cluster": cl[e],
                                   "cluster_fires": "; ".join(name[x] for x in picked if cl[x] == cl[e]),
                                   "eco_l3_code": info.loc[e, "eco_l3_code"],
                                   "in_shrubland_ecoregions": bool(info.loc[e, "in_shrubland_ecoregions"])} for e in picked])
    inside = [e for e in picked if info.loc[e, "in_shrubland_ecoregions"]]

    pool.to_csv(xc.OUT_CANDIDATES, index=False)
    order.to_csv(xc.OUT_ORDER, index=False)
    fires.to_csv(xc.OUT_FIRES, index=False)
    cluster_table.to_csv(xc.OUT_CLUSTERS, index=False)
    summary = {
        "draw": 2, "amendment": f"docs/external_test_spec.md, amendment 1 (commit {AMENDMENT_COMMIT})",
        "supersedes": str(FIRST.relative_to(ROOT)), "seed": xc.SEED, "group_order": list(xc.GROUP_ORDER),
        "per_group": xc.PER_GROUP, "screens": APPLIED,
        "pool": {"older": int((pool["fire_group"] == "older").sum()), "recent": int((pool["fire_group"] == "recent").sum())},
        "eligible": {g: len(orders[g]) for g in xc.GROUP_ORDER}, "drawn": {g: drawn[g] for g in xc.GROUP_ORDER},
        "shortfall": short, "clusters_among_drawn": int(cluster_table["cluster"].nunique()),
        "shrubland_ecoregions": list(SHRUB_ECOREGIONS),
        "drawn_inside_shrubland_ecoregions": len(inside),
        "drawn_outside_shrubland_ecoregions": {e: f"{name[e]} ({info.loc[e, 'eco_l3_name']})" for e in picked if e not in inside},
        "first_draw": {"eligible": first["eligible"], "drawn": first["drawn"],
                       "kept": {g: [e for e in drawn[g] if e in first["drawn"][g]] for g in xc.GROUP_ORDER}},
        "checks": {"pool_is_the_first_draws": True, "ring_touches_equal_the_first_draws": True,
                   "vegetation_groups_and_types_equal_the_first_draws": True,
                   "the_36_shrubland_ecoregions": sorted(set(shrub36))},
        "inputs_sha256": {str(p.relative_to(ROOT)): xc.sha256(p) for p in (FIRST_CANDIDATES, xc.FIRES_36, xc.MTBS_CA, ECO_SHP)},
        "written": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    xc.OUT_DRAW.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
