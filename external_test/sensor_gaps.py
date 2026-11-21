"""Sensor gaps at the external test fires (docs/external_test_spec.md, rule o
and its reading; amendments 1 and 2 for the breakdown). No recovery outcome
is read: only the run's scenes, its points and the frozen corrections.

Three links, each from the run's own scenes, on pairs of the same point and
summer with at least 3 clear scenes from each satellite, after the
calibration's drop rules (extract/nbr_calibration.keep_for_calibration: no
summer in or after a reburn or management year, in the ignition year, or in
an earlier fire's year), as the 36 fires' pairs were formed
(extract/band_calibration.pairs_from_medians):
  Landsat 7 against 8, 2013 to 2016, after correction
  Landsat 5 against 7, 1999 to 2011, after correction
  Landsat 8 against 9, 2022 to 2026 (neither is corrected)
"After correction" is the frozen correction as the pipeline applies it:
  NBR   the index-level line (calibration/nbr_l7_to_l8.csv) on the summer
        median of Landsat 5 or 7; Landsat 8 and 9 unchanged
  NDVI  the frozen band lines on every scene (Landsat 5 chained through 7,
        Landsat 7 by the second link; extract/band_calibration), the index
        per scene, then the summer median
A gap is the older satellite's corrected value minus the newer one's. Tables:
by vegetation group (original tolerance 0.005) and by fifth of level
(0.01; level is the mean of the pair's two uncorrected values, fifths over
all pairs of the link, as in extract/band_calibration.gap_tables), for all
fires and for each reported-only breakdown (amendments 2 and 3b). Reported against the
tolerances; there is no pass rule.

Usage: .venv/bin/python external_test/sensor_gaps.py data/results_external/NAME
Writes <run>/checks/sensor_gaps/groups.csv and fifths.csv.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("extract", "external_test"):
    sys.path.insert(0, str(ROOT / sub))

LINKS = (("Landsat 7 against 8, 2013 to 2016", "L7", "L8", 2013, 2016),
         ("Landsat 5 against 7, 1999 to 2011", "L5", "L7", 1999, 2011),
         ("Landsat 8 against 9, 2022 to 2026", "L8", "L9", 2022, 2026))
GROUP_LIMIT, FIFTH_LIMIT = 0.005, 0.01
NBR_LINE_CSV = ROOT / "calibration" / "nbr_l7_to_l8.csv"
CORRECTED_BY_LINE = ("L5", "L7")      # the NBR line applies to Landsat 5 and 7 (Landsat 5 treated as 7)


def nbr_line(nbr, intercept, slope):
    """The index-level NBR line: Landsat 8 scale = intercept + slope x value."""
    return intercept + slope * np.asarray(nbr, dtype=float)


def group_table(pairs):
    """Per vegetation group: pairs, fires, the mean uncorrected and corrected
    gap, and whether the corrected mean is within the 0.005 tolerance."""
    g = pairs.groupby("veg_group", sort=True)
    t = pd.DataFrame({"pairs": g.size(), "fires": g["event_id"].nunique(), "raw_mean": g["raw"].mean(),
                      "gap_mean": g["gap"].mean()}).reset_index()
    t["within_0.005"] = t["gap_mean"].abs() < GROUP_LIMIT
    return t


def fifth_table(pairs):
    """Per fifth of level (equal counts by rank, over all pairs): pairs, the
    mean level and gaps, and whether the corrected mean is within 0.01."""
    import harmonization_check as hc
    p = pairs.assign(fifth=hc.level_bins(pairs["level"], np.zeros(len(pairs)), 5) + 1)
    g = p.groupby("fifth", sort=True)
    t = pd.DataFrame({"pairs": g.size(), "level_mean": g["level"].mean(), "raw_mean": g["raw"].mean(),
                      "gap_mean": g["gap"].mean()}).reset_index()
    t["within_0.01"] = t["gap_mean"].abs() < FIFTH_LIMIT
    return t


def link_pairs(duck, source, info, maps, line, older, newer, lo, hi):
    """One link's pairs with, per index, the uncorrected gap, the corrected
    gap and the level."""
    import band_calibration as bc
    medians = duck.execute(bc.index_medians_sql(source, (older, newer), lo, hi)).df()
    pairs = bc.pairs_from_medians(medians, older, newer, info)
    if pairs.empty:
        return pairs
    out = pairs[["point_id", "summer", "event_id", "veg_group", "is_control"]].copy()
    corrected = {}
    for side, sat in (("older", older), ("newer", newer)):
        nbr = pairs[f"nbr_{side}"].to_numpy(float)
        corrected[("nbr", side)] = nbr_line(nbr, *line) if sat in CORRECTED_BY_LINE else nbr
        scenes = bc.older_scenes_for(duck, source, pairs, sat)
        mapped = bc.mapped_index_medians(scenes, {"pooled": {sat: maps["pooled"][sat]}})
        idx = pd.MultiIndex.from_frame(pairs[["point_id", "summer"]])
        corrected[("ndvi", side)] = mapped["ndvi"].reindex(idx).to_numpy()
    for v in ("nbr", "ndvi"):
        out[f"raw_{v}"] = pairs[f"{v}_older"].to_numpy(float) - pairs[f"{v}_newer"].to_numpy(float)
        out[f"gap_{v}"] = corrected[(v, "older")] - corrected[(v, "newer")]
        out[f"level_{v}"] = (pairs[f"{v}_older"].to_numpy(float) + pairs[f"{v}_newer"].to_numpy(float)) / 2
    return out


def main(run):
    import band_calibration as bc
    import evaluate as ev
    import frozen_pipeline as fp
    run = fp.check_out(run)
    fp.verify_frozen()
    con = duckdb.connect(str(run / "warehouse.duckdb"), read_only=True)
    info = bc.point_info(con)
    con.close()
    coef = pd.read_csv(fp.BAND_LINES_CSV, float_precision="round_trip")
    lines = bc.lines_from_coefficients(coef)
    maps = bc.satellite_maps(lines["l5_to_l7"], lines["l7_to_l8"], False)
    nl = pd.read_csv(NBR_LINE_CSV, float_precision="round_trip").iloc[0]
    line = (float(nl["intercept"]), float(nl["slope"]))
    source = "read_parquet('" + str(run / "raw" / "scenes" / "*" / "*.parquet") + "')"
    fires = pd.read_csv(run / "fires.csv")
    subsets = dict(zip(("all", "inside", "without CLOVER, SESNON and ISLAND"), ev.subsets_for(fires, ev.ecoregions(fires)).values()))
    duck = duckdb.connect()
    groups, fifths = [], []
    for name, older, newer, lo, hi in LINKS:
        pairs = link_pairs(duck, source, info, maps, line, older, newer, lo, hi)
        print(f"{name}: {len(pairs):,} pairs", flush=True)
        if pairs.empty:
            continue
        for subset, part in ((k, pairs[pairs["event_id"].isin(v)]) for k, v in subsets.items()):
            if part.empty:
                continue
            for v in ("nbr", "ndvi"):
                p = part.rename(columns={f"raw_{v}": "raw", f"gap_{v}": "gap", f"level_{v}": "level"})
                p = p[p["gap"].notna()]
                groups.append(group_table(p).assign(link=name, index=v, subset=subset))
                fifths.append(fifth_table(p).assign(link=name, index=v, subset=subset))
    out = run / "checks" / "sensor_gaps"
    out.mkdir(parents=True, exist_ok=True)
    groups = pd.concat(groups, ignore_index=True)[["subset", "link", "index", "veg_group", "pairs", "fires", "raw_mean",
                                                   "gap_mean", "within_0.005"]]
    fifths = pd.concat(fifths, ignore_index=True)[["subset", "link", "index", "fifth", "pairs", "level_mean", "raw_mean",
                                                   "gap_mean", "within_0.01"]]
    groups.to_csv(out / "groups.csv", index=False)
    fifths.to_csv(out / "fifths.csv", index=False)
    print(groups.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(fifths.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"cells over tolerance: {int((~groups['within_0.005']).sum())} of {len(groups)} group cells, "
          f"{int((~fifths['within_0.01']).sum())} of {len(fifths)} fifths")


if __name__ == "__main__":
    main(sys.argv[1])
