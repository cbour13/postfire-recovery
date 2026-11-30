"""Current against new correction (section 8 of the amendment, which switched
to band-level calibration, to the written plan for the second round of
analysis, kept outside the repository): mean NBR and NDVI by sensor era and
vegetation group under the stored values, the first-round index-level line
and the band-level lines, over the kept points' valid
natural summers; and the pooled thresholds by vegetation group and
years-since-fire bin from the main warehouse and from the stored-NDVI build.

Since the decision on which correction to adopt, made after no band-level
candidate had qualified and before the full rerun, the main build takes NBR
from the index-level line (unchanged from the sample-rule rebuild) and NDVI
from the band lines of candidate 1 (pooled band lines); the stored-NDVI build
(builds 6 and 10) holds the values the main build had before that decision.
nbr_bandmap, the band lines' NBR, was not adopted and is shown for
information.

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
STORED_NDVI_BUILD = ROOT / "data" / "warehouse_ndvistored.duckdb"
OUT = ROOT / "data" / "results_v2" / "band_calibration"
VALUE_COLUMNS = ["nbr_raw", "nbr_indexmap", "nbr_bandmap", "nbr", "ndvi_stored", "ndvi_bandmap", "ndvi"]


def era_group_means(summers):
    """summers: one row per kept point's valid natural summer with sensor_era,
    veg_group, is_control and the five value columns. Means per era, group and
    side, with the differences between corrections."""
    g = summers.groupby(["sensor_era", "veg_group", "is_control"], as_index=False)
    out = g[VALUE_COLUMNS].mean()
    out.insert(3, "n", g.size()["size"].to_numpy())
    out["main_minus_raw_nbr"] = out["nbr"] - out["nbr_raw"]
    out["bandmap_minus_indexmap_nbr"] = out["nbr_bandmap"] - out["nbr_indexmap"]
    out["main_minus_stored_ndvi"] = out["ndvi"] - out["ndvi_stored"]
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
    t_main = thresholds(con, "main (index-line NBR, band-line NDVI)")
    con.close()
    parts = [t_main]
    if STORED_NDVI_BUILD.exists():
        con = duckdb.connect(str(STORED_NDVI_BUILD), read_only=True)
        parts.append(thresholds(con, "builds 6 and 10 (index-line NBR, stored NDVI)"))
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
