"""Current against new correction (plan brief amendment 1, section 8): mean
NBR and NDVI by sensor era and vegetation group under the stored values, the
Nov 10 index-level line and the band-level correction, over the kept points'
valid natural summers; and the pooled thresholds by vegetation group and
years-since-fire bin from the main warehouse (band correction) and build 10
(index line, stored NDVI).

Run from the project folder:
    .venv/bin/python -I analysis/correction_comparison.py
Writes data/results_v2/band_calibration/comparison_means.csv and
comparison_thresholds.csv.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "data" / "warehouse.duckdb"
BUILD_10 = ROOT / "data" / "warehouse_indexmap_ndvistored.duckdb"
OUT = ROOT / "data" / "results_v2" / "band_calibration"
VALUE_COLUMNS = ["nbr_raw", "nbr_indexmap", "nbr", "ndvi_stored", "ndvi"]


def era_group_means(summers):
    """summers: one row per kept point's valid natural summer with sensor_era,
    veg_group, is_control and the five value columns. Means per era, group and
    side, with the differences between corrections."""
    g = summers.groupby(["sensor_era", "veg_group", "is_control"], as_index=False)
    out = g[VALUE_COLUMNS].mean()
    out.insert(3, "n", g.size()["size"].to_numpy())
    out["bandmap_minus_raw_nbr"] = out["nbr"] - out["nbr_raw"]
    out["indexmap_minus_raw_nbr"] = out["nbr_indexmap"] - out["nbr_raw"]
    out["bandmap_minus_indexmap_nbr"] = out["nbr"] - out["nbr_indexmap"]
    out["bandmap_minus_stored_ndvi"] = out["ndvi"] - out["ndvi_stored"]
    return out


def kept_summers(con):
    return con.execute(f"""
        SELECT s.sensor_era, p.veg_group, p.is_control, {", ".join("s." + c for c in VALUE_COLUMNS)}
        FROM stg_point_summer AS s JOIN stg_points AS p USING (point_id) JOIN stg_point_screen AS k USING (point_id)
        WHERE k.keep AND s.valid AND s.is_natural
    """).df()


def thresholds(con, label):
    return con.execute("""
        SELECT veg_group, idx, bin, any_value(tau_pool) AS tau_pool, avg(tau_f) AS mean_tau_f, count(*) AS fires
        FROM int_thresholds_binned GROUP BY veg_group, idx, bin ORDER BY idx, veg_group, bin
    """).df().assign(build=label)


def main():
    pd.set_option("display.width", 250)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(MAIN), read_only=True)
    means = era_group_means(kept_summers(con))
    t_main = thresholds(con, "main (band correction)")
    con.close()
    parts = [t_main]
    if BUILD_10.exists():
        con = duckdb.connect(str(BUILD_10), read_only=True)
        parts.append(thresholds(con, "build 10 (index line, stored NDVI)"))
        con.close()
    th = pd.concat(parts, ignore_index=True)
    wide = th.pivot_table(index=["idx", "veg_group", "bin"], columns="build", values="tau_pool").reset_index()
    means.to_csv(OUT / "comparison_means.csv", index=False)
    th.to_csv(OUT / "comparison_thresholds.csv", index=False)
    print(means.round(4).to_string(index=False))
    print(wide.round(4).to_string(index=False))
    print(f"wrote {OUT.relative_to(ROOT)}/comparison_*.csv")


if __name__ == "__main__":
    main()
