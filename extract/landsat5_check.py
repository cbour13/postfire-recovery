"""Landsat 5 minus Landsat 7 on all 36 fires (decided Nov 10), before the NDVI map.

The pooled NDVI map (extract/ndvi_calibration.py) treats Landsat 5 like Landsat
7. The harmonization check measured Landsat 5 minus 7 on 6 fires' controls only;
this measures it on all 36 fires, control and burned points, summers 1999 to
2011 (both sensors flying).

Values: per point, sensor (L5, L7) and summer, the summer median of per-scene
NBR and NDVI and the clear-scene count, sampled as for the calibration
(harmonization_check.sample: the export's scaling and cloud mask). NBR is raw,
as exported; NDVI carries the existing adjustment (ndvi_ols), as stored. Pairs
and drop rules are the calibration's (nbr_calibration.sensor_pairs): at least 3
clear scenes from each sensor, nothing in or after a reburn or management year,
no summer in a year the point burned.

Report, for stored NDVI and for NBR (raw, and with the NBR map applied to both,
which scales the gap by the map's slope): the mean Landsat 5 minus 7 gap by
vegetation group, by fifth of level (pooled fifths of the mean of the two) and
by year, CR2 by inference cluster, t on clusters - 1 df; and, for the stored
summers through 2011, the share of clear scenes from Landsat 5, by year.

Rule (fixed Nov 10, on the point estimates): the NDVI map may be applied only if
|mean gap| is 0.005 or less in both vegetation groups, for stored NDVI and for
NBR. Otherwise stop and report.

Run from the project folder:  .venv/bin/python -I extract/landsat5_check.py [--reuse-values]
Writes data/interim/landsat5_check_values.csv (sampled values) and
data/interim/landsat5_check_tables.csv.

References (docs/references_checked.md):
  U.S. Geological Survey. Landsat Collection 2 Level-2 Science Products, Tier 1, Landsat 5, 7,
    8 and 9 (Earth Engine LANDSAT/LT05/C02/T1_L2, LANDSAT/LE07/C02/T1_L2,
    LANDSAT/LC08/C02/T1_L2, LANDSAT/LC09/C02/T1_L2), and Collection 2 Level-1 Tier 1 angle bands
    (LANDSAT/LT05/C02/T1, LANDSAT/LE07/C02/T1, LANDSAT/LC08/C02/T1, LANDSAT/LC09/C02/T1). Read
    Nov 8 to 16, 2026: summer composites Nov 8, per-satellite pairs for the calibration and
    checks Nov 10 to 12, every clear scene with its angles Nov 13 to 16. Scale and offset from
    https://usgs.gov/faqs/how-do-i-use-scale-factor-landsat-level-2-science-products. Product
    guides: Landsat 4-7 Collection 2 Level 2 Science Product Guide; Landsat 8-9 Collection 2
    Level 2 Science Product Guide.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I leaves it off the path
import harmonization_check as hc  # noqa: E402
import harmonize as hz  # noqa: E402
import nbr_calibration as nc  # noqa: E402

ROOT = nc.ROOT
VALUES_CSV = ROOT / "data" / "interim" / "landsat5_check_values.csv"
TABLES_CSV = ROOT / "data" / "interim" / "landsat5_check_tables.csv"
NBR_MAP_CSV = nc.MAP_CSV

SUMMERS = range(1999, 2012)
SENSORS = ("L5", "L7")
LAST_SUMMER = 2011
LIMIT = nc.GROUP_LIMIT
KEEP_COLS = ["point_id", "sensor", "summer", "clear", "nbr_raw", "ndvi_raw", "ndvi_ols"]


def gaps(pairs, nbr_slope):
    """Landsat 5 minus 7 per pair: stored NDVI, raw NBR, and NBR with the map
    c + d x NBR applied to both sensors (the intercept cancels, leaving d x the
    raw gap); each index's level is the mean of the two values."""
    p = pairs.copy()
    p["ndvi_gap"] = p["ndvi_ols_l5"] - p["ndvi_ols_l7"]
    p["ndvi_level"] = (p["ndvi_ols_l5"] + p["ndvi_ols_l7"]) / 2
    p["nbr_gap"] = p["nbr_raw_l5"] - p["nbr_raw_l7"]
    p["nbr_level"] = (p["nbr_raw_l5"] + p["nbr_raw_l7"]) / 2
    p["nbr_gap_mapped"] = nbr_slope * p["nbr_gap"]
    return p


def landsat5_share(stored, last=LAST_SUMMER):
    """stored: summer_year, n_l5, n_l7, one row per stored point-summer. Per year
    through `last`: point-summers, clear scenes (Landsat 5 plus 7) and the share
    of them from Landsat 5."""
    s = stored[stored["summer_year"] <= last]
    t = s.groupby("summer_year").agg(point_summers=("n_l5", "size"), n_l5=("n_l5", "sum"),
                                     n_l7=("n_l7", "sum")).reset_index()
    t["clear_scenes"] = t["n_l5"] + t["n_l7"]
    t["share_l5"] = t["n_l5"] / t["clear_scenes"]
    return t


def rule(ndvi_gaps, nbr_gaps, limit=LIMIT):
    """ndvi_gaps, nbr_gaps: vegetation group -> mean Landsat 5 minus 7 gap. Passes
    only if every |gap| is at most the limit, for both indices."""
    failures = []
    for name, g in (("NDVI", ndvi_gaps), ("NBR", nbr_gaps)):
        failures += [f"{name} {why}" for why in nc.landsat5_gate(g, limit)[1]]
    return not failures, failures


def single_sensor_check(values, stored, last=LAST_SUMMER):
    """Do the sampled values reproduce the stored summers? Each sensor's sampled
    clear count against the stored n_l5 or n_l7; and where only one sensor had
    clear scenes, the stored NDVI and NBR against that sensor's sampled stored-NDVI
    (ndvi_ols) and raw NBR."""
    s = stored[stored["summer_year"] <= last].rename(columns={"summer_year": "summer"})
    counts = s.melt(id_vars=["point_id", "summer"], value_vars=["n_l5", "n_l7"], var_name="sensor",
                    value_name="stored_clear")
    counts["sensor"] = counts["sensor"].str[2:].str.upper()        # n_l5 -> L5
    m = counts.merge(values[["point_id", "sensor", "summer", "clear"]], on=["point_id", "sensor", "summer"])
    one = s[(s["n_l5"] > 0) != (s["n_l7"] > 0)]
    one = one.assign(sensor=np.where(one["n_l5"] > 0, "L5", "L7"))
    o = one.merge(values[["point_id", "sensor", "summer", "nbr_raw", "ndvi_ols"]],
                  on=["point_id", "sensor", "summer"])
    return {"sensor_summers": len(m), "counts_match": int((m["clear"] == m["stored_clear"]).sum()),
            "single_sensor_summers": len(o),
            "max_ndvi_diff": float((o["ndvi"] - o["ndvi_ols"]).abs().max()),
            "max_nbr_diff": float((o["nbr"] - o["nbr_raw"]).abs().max())}


def main(reuse_values=False):
    import duckdb
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    started = time.time()

    con = duckdb.connect(str(nc.WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, veg_group, cluster_id, ignition_year FROM stg_fires").df()
    stored = con.sql(f"""
        SELECT r.point_id, r.summer_year, r.ndvi, r.nbr, r.n_l5, r.n_l7, s.valid, p.veg_group
        FROM raw_point_summer r
        JOIN stg_point_summer s USING (point_id, summer_year)
        JOIN stg_points p USING (point_id)
        WHERE r.summer_year <= {LAST_SUMMER}""").df()
    n_raw = con.execute(f"SELECT count(*) FROM raw_point_summer WHERE summer_year <= {LAST_SUMMER}").fetchone()[0]
    con.close()
    assert len(stored) == n_raw, "every stored summer through 2011 has a staged row"
    nbr_slope = float(pd.read_csv(NBR_MAP_CSV)["slope"].iloc[0])
    points = pd.read_csv(nc.POINTS_CSV)

    if reuse_values:
        values = pd.read_csv(VALUES_CSV)
        print(f"read {len(values):,} sampled point-sensor-summers from {VALUES_CSV.relative_to(ROOT)}")
    else:
        hc.ee.Initialize(project=hz.EE_PROJECT)
        tasks = [(sensor, summer, points[points["event_id"] == f])
                 for f in fires["event_id"] for sensor in SENSORS for summer in SUMMERS]
        print(f"{len(tasks)} Earth Engine requests")
        with ThreadPoolExecutor(max_workers=hc.PARALLEL_REQUESTS) as pool:
            values = pd.DataFrame([row for rows in pool.map(hc.sample, tasks) for row in rows])
        values["clear"] = values["clear"].fillna(0).astype(int)
        values = values.reindex(columns=KEEP_COLS)
        values.to_csv(VALUES_CSV, index=False)
        print(f"sampled {len(values):,} point-sensor-summers in {(time.time() - started) / 60:.1f} min; "
              f"retried: {hc.retries or 'none'}")

    check = single_sensor_check(values, stored)
    print(f"Check against the stored summers (through {LAST_SUMMER}): clear counts match in "
          f"{check['counts_match']:,} of {check['sensor_summers']:,} point-sensor-summers; where one sensor "
          f"alone had clear scenes ({check['single_sensor_summers']:,}), largest gap to the stored value: "
          f"NDVI {check['max_ndvi_diff']:.2e}, NBR {check['max_nbr_diff']:.2e}")

    pairs, counts = nc.sensor_pairs(values, points, fires, "L5", "L7")
    p = gaps(pairs, nbr_slope)
    print(f"point-sensor-summers: {counts['sampled']:,}; with >= {nc.MIN_CLEAR} clear scenes and values: "
          f"{counts['usable']:,}; of those dropped by the reburn, management and burn-year rule: "
          f"{counts['dropped_by_rule']:,}")
    print(f"pairs: {len(p):,} ({p['is_control'].sum():,} control, {(~p['is_control']).sum():,} burned), "
          f"{p['event_id'].nunique()} fires, {p['cluster_id'].nunique()} clusters")
    print(p.groupby(["veg_group", "summer"]).size().unstack().to_string())

    cols = ["ndvi_gap", "nbr_gap", "nbr_gap_mapped"]
    labels = ["stored NDVI", "NBR, raw", f"NBR, mapped (x {nbr_slope:.5f})"]
    zeros = np.zeros(len(p))
    p["ndvi_fifth"] = hc.level_bins(p["ndvi_level"], zeros, 5) + 1
    p["nbr_fifth"] = hc.level_bins(p["nbr_level"], zeros, 5) + 1
    by_group = nc.gap_table(p, "veg_group", cols)
    ndvi_fifth = nc.gap_table(p, "ndvi_fifth", ["ndvi_gap"])
    nbr_fifth = nc.gap_table(p, "nbr_fifth", ["nbr_gap", "nbr_gap_mapped"])
    by_year = nc.gap_table(p, "summer", cols)
    by_group_year = pd.concat([nc.gap_table(s, "summer", cols).assign(veg_group=g)
                               for g, s in p.groupby("veg_group")], ignore_index=True)

    print("\n" + "=" * 78 + "\nLANDSAT 5 MINUS 7, summers 1999 to 2011: mean gap [95%, CR2 by inference cluster]")
    nc.show(by_group, "veg_group", cols, labels)
    print("\nStored NDVI by fifth of NDVI level (pooled fifths of the mean of the two):")
    nc.show(ndvi_fifth, "ndvi_fifth", ["ndvi_gap"], labels[:1])
    print(p.groupby("ndvi_fifth")["ndvi_level"].agg(["min", "max", "mean"]).round(4).to_string())
    print("\nNBR by fifth of NBR level (pooled fifths of the raw mean of the two):")
    nc.show(nbr_fifth, "nbr_fifth", ["nbr_gap", "nbr_gap_mapped"], labels[1:])
    print(p.groupby("nbr_fifth")["nbr_level"].agg(["min", "max", "mean"]).round(4).to_string())
    print("\nBy year, both groups:")
    nc.show(by_year, "summer", cols, labels)
    for g, t in by_group_year.groupby("veg_group"):
        print(f"\nBy year, {g}:")
        nc.show(t, "summer", cols, labels)

    share = landsat5_share(stored)[["summer_year", "point_summers", "clear_scenes", "share_l5"]]
    valid = stored[stored["valid"]]
    share = share.merge(landsat5_share(valid)[["summer_year", "point_summers", "share_l5"]],
                        on="summer_year", suffixes=("", "_valid"), how="left")
    for g, s in valid.groupby("veg_group"):
        share = share.merge(landsat5_share(s)[["summer_year", "share_l5"]].rename(
            columns={"share_l5": f"share_l5_valid_{g}"}), on="summer_year", how="left")
    print(f"\nShare of clear scenes from Landsat 5, stored summers through {LAST_SUMMER} (all stored, "
          "and valid ones by vegetation group); Landsat 7 joins in 1999:")
    print(share.round(4).to_string(index=False))

    tables = [by_group.assign(table="by_group"), ndvi_fifth.assign(table="ndvi_by_fifth"),
              nbr_fifth.assign(table="nbr_by_fifth"), by_year.assign(table="by_year"),
              by_group_year.assign(table="by_group_year"), share.assign(table="landsat5_share"),
              pd.DataFrame([{**check, **counts, "pairs": len(p), "nbr_slope": nbr_slope}]).assign(table="checks")]
    pd.concat(tables, ignore_index=True).to_csv(TABLES_CSV, index=False)

    gm = by_group.set_index("veg_group")
    verdicts = {}
    for name, nbr_col in (("raw NBR", "nbr_gap"), ("mapped NBR", "nbr_gap_mapped")):
        ok, why = rule(gm["ndvi_gap_mean"].to_dict(), gm[f"{nbr_col}_mean"].to_dict())
        verdicts[name] = ok
        print(f"\nRule with {name} (|mean gap| <= {LIMIT} in both groups, stored NDVI and NBR): "
              f"{'PASS' if ok else 'FAIL'}" + ("" if ok else f" ({'; '.join(why)})"))
    if len(set(verdicts.values())) > 1:
        print("RAW AND MAPPED NBR DISAGREE: stop and ask")
    elif all(verdicts.values()):
        print("RULE PASSES: the pooled NDVI map may be applied")
    else:
        print("RULE FAILS: stop and report (no map, no export, no Part 2)")
    print(f"Wrote {TABLES_CSV.relative_to(ROOT)}; {(time.time() - started) / 60:.1f} min in all")


if __name__ == "__main__":
    main(reuse_values="--reuse-values" in sys.argv[1:])
