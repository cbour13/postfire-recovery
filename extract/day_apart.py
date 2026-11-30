"""The day-apart check (section 5.4 of the amendment to my written plan for the
second round of analysis, kept outside the repository). Chen et al. (2024) fit
their band lines on Landsat 7 and 8 observations acquired one day apart; this
project fits on same-summer medians. The check counts observations of the
same point by Landsat 7 and Landsat 8 within one day of each other, 2013 to
2016 (clear on both, after the calibration's drop rules), and, with at least
5,000 such pairs across at least 10 fires, refits the selected candidate's
Landsat 7 to 8 lines on those scene pairs and reports their held-out gaps
beside the main fit's: lines fitted on the day-apart pairs of the other
clusters (or years), the held-out summer-median pairs evaluated exactly as in
the main fit (T1 to T4 of extract/band_calibration.py: leave one inference
cluster out, leave one year out, burned points by years since fire, fifths of
the level; on NBR and NDVI). It does not change the selection.

Run from the project folder (after extract/band_calibration.py):
    .venv/bin/python -I extract/day_apart.py [--candidate NAME]
Writes data/results_v2/band_calibration/day_apart_*.csv and day_apart_report.txt.
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import band_calibration as bc  # noqa: E402
import nbr_calibration as nc  # noqa: E402

YEARS = (2013, 2016)
MIN_PAIRS, MIN_FIRES = 5000, 10
MAX_DAYS = 1


def enough(n_pairs, n_fires):
    return bool(n_pairs >= MIN_PAIRS and n_fires >= MIN_FIRES)


def pairs_sql(source):
    """Every (Landsat 7 scene, Landsat 8 scene) of the same point within one
    day, 2013 to 2016, both with non-negative NIR and SWIR2 (the NBR rule)."""
    bands = ", ".join(f"a.{b} AS {b}_older, b.{b} AS {b}_newer" for b in bc.BANDS)
    return f"""
        SELECT a.point_id, a.summer, a.date AS date_older, b.date AS date_newer, {bands}
        FROM {source} AS a JOIN {source} AS b ON a.point_id = b.point_id AND a.summer = b.summer
        WHERE a.satellite = 'L7' AND b.satellite = 'L8' AND a.summer BETWEEN {YEARS[0]} AND {YEARS[1]}
          AND abs(date_diff('day', a.date, b.date)) <= {MAX_DAYS}
          AND a.red IS NOT NULL AND b.red IS NOT NULL
          AND a.nir >= 0 AND a.swir2 >= 0 AND b.nir >= 0 AND b.swir2 >= 0
    """


def day_apart_pairs(scenes, info):
    """scenes: a DataFrame with the export's columns or a DuckDB source string.
    Returns the scene pairs with the point's fire, group and cluster, after
    the calibration drop rules."""
    con = duckdb.connect()
    if isinstance(scenes, pd.DataFrame):
        con.register("scene_frame", scenes)
        source = "scene_frame"
    else:
        source = scenes
    pairs = con.execute(pairs_sql(source)).df()
    con.close()
    pairs = pairs.merge(info, on="point_id", how="inner", validate="many_to_one")
    if {"ignition_year", "reburn_year", "mgmt_year", "prev_fire_year"} <= set(pairs.columns) and len(pairs):
        pairs = pairs[nc.keep_for_calibration(pairs)]
    for v, (hi, lo) in {"nbr": ("nir", "swir2"), "ndvi": ("nir", "red")}.items():
        for side in ("older", "newer"):
            pairs[f"{v}_{side}"] = (pairs[f"{hi}_{side}"] - pairs[f"{lo}_{side}"]) / (pairs[f"{hi}_{side}"] + pairs[f"{lo}_{side}"])
    return pairs.sort_values(["point_id", "date_older", "date_newer"]).reset_index(drop=True)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default=None, help="default: the selected candidate in selection.json")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250)
    out = bc.OUT
    selection = json.load(open(out / "selection.json")) if (out / "selection.json").exists() else {}
    candidate = args.candidate or selection.get("selected")
    con = duckdb.connect(str(bc.WAREHOUSE), read_only=True)
    info, rel = bc.point_info(con), bc.rel_years(con)
    con.close()
    normalized = bc.is_normalized(candidate) if candidate else False
    source = bc.scene_source(normalized)
    pairs = day_apart_pairs(source, info)
    by_fire = pairs.groupby(["event_id", "veg_group"]).agg(pairs=("point_id", "size"), points=("point_id", "nunique")).reset_index()
    n_pairs, n_fires = len(pairs), int(by_fire["event_id"].nunique())
    ok = enough(n_pairs, n_fires)
    lines = [f"day-apart pairs (Landsat 7 and 8 within {MAX_DAYS} day, {YEARS[0]} to {YEARS[1]}, "
             f"{'normalized' if normalized else 'unnormalized'} scenes): {n_pairs:,} pairs at {pairs['point_id'].nunique():,} points "
             f"across {n_fires} fires; thresholds {MIN_PAIRS:,} pairs and {MIN_FIRES} fires: {'met' if ok else 'NOT met'}",
             f"scene-level raw gap Landsat 7 minus 8: NBR {pairs['nbr_older'].sub(pairs['nbr_newer']).mean():+.4f}, "
             f"NDVI {pairs['ndvi_older'].sub(pairs['ndvi_newer']).mean():+.4f}" if n_pairs else "no pairs"]
    by_fire.to_csv(out / "day_apart_by_fire.csv", index=False)
    if ok and candidate:
        grouped = bc.by_group(candidate)
        fitted, table = bc.fit_lines(pairs, grouped)
        table.assign(candidate=candidate, fitted_on="day-apart scene pairs").to_csv(out / "day_apart_coefficients.csv", index=False)
        duck = duckdb.connect()
        medians = duck.execute(bc.index_medians_sql(source, ("L7", "L8"), *YEARS)).df()
        main_pairs = bc.pairs_from_medians(medians, "L7", "L8", info)
        older = bc.older_scenes_for(duck, source, main_pairs, "L7")
        duck.close()
        reference = main_pairs[["point_id", "summer"] + [f"{v}_newer" for v in list(bc.INDICES) + list(bc.BANDS)]]
        for tag, by in (("T1", "cluster_id"), ("T2", "summer")):
            for fit_label, fit_pairs in (("day_apart", pairs), ("main", None)):
                gaps = bc.held_out_gaps(main_pairs, older, reference, grouped, by, fit_pairs=fit_pairs)
                for (t, v, kind), tab in bc.gap_tables(main_pairs, gaps, rel, tag).items():
                    tab.assign(fitted_on=fit_label).to_csv(out / f"day_apart_{fit_label}_{t}_{v}_{kind}.csv", index=False)
                    if kind == "group" and v != "bands":
                        for _, r in tab.iterrows():
                            lines.append(f"  {tag} {v:<4} {r['veg_group']:<9} fitted on {fit_label:<9}: held-out gap "
                                         f"{r[f'gap_{v}_mean']:+.4f} (raw {r[f'raw_{v}_mean']:+.4f}, n {int(r['n']):,})")
        lines.append(f"refit of {candidate} on the day-apart pairs: coefficients in day_apart_coefficients.csv")
        print(table.round(5).to_string(index=False))
    elif ok:
        lines.append("no candidate was selected, so no refit was made; counts only")
    (out / "day_apart_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
