"""Landsat 7 to Landsat 8 NDVI calibration (decided Nov 10), the same way as
the NBR map (extract/nbr_calibration.py), on the same calibration pairs.

Landsat 7 NDVI is taken as stored: with the existing adjustment (Roy et al.
OLS on red and NIR, extract/ndvi_annual.py). Fit D = a + b M, D = stored L7
NDVI minus L8 NDVI, M = their mean, equal weight; one pooled line (applied
if it passes) and one per vegetation group (reported only); CR2 intervals by
inference cluster, t on clusters - 1 df. Map: L8 = c + d x stored L7, with
c = -a / (1 + b/2), d = (1 - b/2) / (1 + b/2).

Validation, leaving one inference cluster out. Pass rule (fixed before
results): |mean held-out gap| < 0.005 in both vegetation groups, < 0.01 in
every fifth of NDVI level (pooled fifths of M), and no larger than the
|mean stored gap| in either group.

Landsat 5: the stored-NDVI Landsat 5 minus 7 gap comes from the
harmonization check (controls of its 6 fires, 1999 to 2011). Stored NDVI for
both sensors carries the same adjustment, which is the check's "ols" version.
If |gap| exceeds 0.005 in either group the map is not applied (stop and ask).

Run from the project folder:  .venv/bin/python -I extract/ndvi_calibration.py
Reads data/interim/nbr_calibration_values.csv (no Earth Engine run). Writes
data/interim/ndvi_calibration_tables.csv, and data/raw/ndvi_calibration.csv
only if the pooled line passes and the Landsat 5 gate holds.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I leaves it off the path
import harmonization_check as hc  # noqa: E402
import nbr_calibration as nc  # noqa: E402

ROOT = nc.ROOT
TABLES_CSV = ROOT / "data" / "interim" / "ndvi_calibration_tables.csv"
MAP_CSV = ROOT / "data" / "raw" / "ndvi_calibration.csv"
CHECK_TABLES = ROOT / "data" / "interim" / "harmonization_check_tables.csv"


def main():
    import duckdb
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    con = duckdb.connect(str(nc.WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, veg_group, cluster_id, ignition_year FROM stg_fires").df()
    con.close()
    values = pd.read_csv(nc.VALUES_CSV)
    pairs, counts = nc.calibration_pairs(values, pd.read_csv(nc.POINTS_CSV), fires)
    print(f"calibration pairs: {len(pairs):,} (the NBR map's pairs); counts {counts}")
    p = pairs.assign(l7=pairs["ndvi_l7_adj"], l8=pairs["ndvi_l8"])
    p["d"], p["m"] = p["l7"] - p["l8"], (p["l7"] + p["l8"]) / 2
    tables = []

    print("\n" + "=" * 78 + "\nFIT: D = a + b M (D = stored L7 NDVI - L8 NDVI, M = mean of the two), "
          "equal weight; CR2 by inference cluster, t on clusters - 1 df")
    lines = []
    for name, sub in [("pooled", p)] + [(g, s) for g, s in p.groupby("veg_group")]:
        r = nc.cr2_ols(sub["d"].to_numpy(), np.column_stack([np.ones(len(sub)), sub["m"]]),
                       sub["cluster_id"].to_numpy())
        a, b = r["beta"]
        c, d = nc.line_to_map(a, b)
        lines.append({"line": name, "n": len(sub), "clusters": sub["cluster_id"].nunique(), "df": r["df"],
                      "a": a, "a_low": r["low"][0], "a_high": r["high"][0],
                      "b": b, "b_low": r["low"][1], "b_high": r["high"][1], "c": c, "d": d})
    lines = pd.DataFrame(lines)
    tables.append(lines.assign(table="fitted_lines"))
    print(lines.round(5).to_string(index=False))
    pooled = lines.iloc[0]
    print(f"Map (pooled): L8 = c + d x stored L7 with c = {pooled['c']:.5f}, d = {pooled['d']:.5f}")

    p["held_pooled"] = nc.loco_gaps(p)
    p["held_group"] = nc.loco_gaps(p, by_group=True)
    p["fifth"] = hc.level_bins(p["m"], np.zeros(len(p)), 5) + 1
    cols = ["d", "held_pooled", "held_group"]
    labels = ["stored gap", "held-out, pooled line", "held-out, per-group lines"]
    by_group, by_fifth = nc.gap_table(p, "veg_group", cols), nc.gap_table(p, "fifth", cols)
    tables += [by_group.assign(table="validation_by_group"), by_fifth.assign(table="validation_by_fifth")]
    print("\n" + "=" * 78 + "\nVALIDATION, leaving one inference cluster out: mean gap, L7 (mapped) minus "
          "L8 [95%, CR2 by cluster]")
    nc.show(by_group, "veg_group", cols, labels)
    print("By fifth of NDVI level (pooled fifths of M):")
    nc.show(by_fifth, "fifth", cols, labels)
    print("Fifth NDVI ranges:\n" + p.groupby("fifth")["m"].agg(["min", "max", "mean"]).round(4).to_string())
    verdicts = {}
    for name, col in (("pooled line", "held_pooled"), ("per-group lines", "held_group")):
        ok, why = nc.validation_pass(
            {r["veg_group"]: (r[f"{col}_mean"], r["d_mean"]) for _, r in by_group.iterrows()},
            by_fifth[f"{col}_mean"].tolist())
        verdicts[name] = ok
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" ({'; '.join(why)})"))

    check = pd.read_csv(CHECK_TABLES)
    l57 = check[(check["table"] == "controls_l5_l7") & (check["index"] == "ndvi")].set_index("veg_group")
    gaps = l57["mean_ols"].to_dict()
    gate_ok, gate_why = nc.landsat5_gate(gaps)
    print("\nLandsat 5 minus 7, stored NDVI (the check's controls, 1999 to 2011): "
          + "; ".join(f"{g} {l57.loc[g, 'mean_ols']:+.4f} [{l57.loc[g, 'low_ols']:+.4f}, "
                      f"{l57.loc[g, 'high_ols']:+.4f}], n {int(l57.loc[g, 'n'])}, fires {int(l57.loc[g, 'fires'])}"
                      for g in l57.index)
          + f" -> {'within 0.005' if gate_ok else 'EXCEEDS 0.005: ' + '; '.join(gate_why)}")
    tables.append(l57.reset_index()[["veg_group", "n", "fires", "mean_ols", "low_ols", "high_ols"]]
                  .assign(table="landsat5_minus_7_stored_ndvi"))

    pd.concat(tables, ignore_index=True).to_csv(TABLES_CSV, index=False)
    if not verdicts["pooled line"]:
        print("\nPOOLED LINE FAILS: stop and report (no map written)")
    elif not gate_ok:
        print("\nPOOLED LINE PASSES, BUT THE LANDSAT 5 GAP EXCEEDS 0.005: stop and ask (no map written)")
    else:
        pd.DataFrame([{"intercept": pooled["c"], "slope": pooled["d"], "last_summer": nc.LAST_MAPPED_SUMMER,
                       "line_a": pooled["a"], "line_b": pooled["b"], "n_pairs": int(pooled["n"]),
                       "summers": "2013-2016"}]).to_csv(MAP_CSV, index=False)
        print(f"\nPOOLED LINE PASSES and the Landsat 5 gate holds: wrote {MAP_CSV.relative_to(ROOT)}")
    print(f"Wrote {TABLES_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
