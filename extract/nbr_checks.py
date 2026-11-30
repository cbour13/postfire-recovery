"""The remaining tests of the applied NBR map (sections 5.1 and 5.2 of my written
plan for the second round of analysis, kept outside the repository).

The map, Landsat 8 = intercept + slope x Landsat 7, is one pooled line
fitted on 2013 to 2016 pairs (extract/nbr_calibration.py, the tracked
calibration/nbr_l7_to_l8.csv). It was validated leaving one inference cluster
out (T1) and by fifth of level (T4). Here:

  T2  leave one year out: each of 2013 to 2016 is mapped with the line fitted
      on the other three; the held-out gap (mapped Landsat 7 minus Landsat 8)
      must be 0.005 or less in absolute mean in each vegetation group, and no
      larger than the raw gap.
  T3  T1's held-out gaps on burned points in post-fire summers, by years since
      fire (1 to 3, 4 to 10, 11 and over): the same rule in every cell with at
      least 1,000 pairs.
  (a) other years: Landsat 7 and 8 per-satellite summer medians sampled for
      2017 to 2021 at every point; the mapped gap must be within 0.005 in each
      vegetation group in each of 2017, 2018 and 2019 (2020 and 2021 reported,
      not counted, because Landsat 7's orbit drift grows).
  (b) freshly burned land, from the same data: burned points of the 2017 and
      2018 fires in their first three post-fire summers, 2018 to 2019; within
      0.005 in each vegetation group with at least 1,000 pairs, and under 0.01
      in the lowest fifth of M (the mean of the two satellites).
  (d) Landsat 8 against 9: per-satellite medians for 2022 to 2026; the raw gap
      within 0.005 per vegetation group and under 0.01 per fifth.

Pairs follow the calibration's rules (nbr_calibration.sensor_pairs): same
point and summer, at least 3 clear scenes from each satellite, no summer in or
after a reburn or management year, none in a year the point burned, equal
weight per pair; intervals are CR2 by inference cluster. Pass rules are fixed
before the results are seen and never changed after (rule 3 of the same written
plan).

Earth Engine (restricted mode): one request per fire, satellite and summer
(harmonization_check.sample), 360 for (a) and (b) and 360 for (d); each fire's
rows are saved as soon as they arrive, so a rerun skips fires already on disk.

Run from the project folder:
    .venv/bin/python -I extract/nbr_checks.py [--reuse-values]
Writes data/interim/nbr_checks/<window>/<event_id>.csv (sampled values) and
data/results_v2/nbr_checks/{t2,t2_by_year,t3,check_a,check_a_ndvi,check_b,
check_b_fifths,check_d,check_d_fifths,check_d_by_year,verdicts}.csv and
report.txt.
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

ROOT = Path(__file__).resolve().parents[1]
POINTS_CSV = ROOT / "data" / "raw" / "points.csv"
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
CALIBRATION_VALUES = ROOT / "data" / "interim" / "nbr_calibration_values.csv"
MAP_CSV = ROOT / "calibration" / "nbr_l7_to_l8.csv"
VALUES_DIR = ROOT / "data" / "interim" / "nbr_checks"
OUT = ROOT / "data" / "results_v2" / "nbr_checks"

WINDOWS = {"l7_l8_2017_2021": (("L7", "L8"), range(2017, 2022)),
           "l8_l9_2022_2026": (("L8", "L9"), range(2022, 2027))}
GROUP_LIMIT = 0.005
FIFTH_LIMIT = 0.01
MIN_PAIRS = 1000
PARALLEL_REQUESTS = 4   # restricted mode's concurrency limit stopped an earlier run at 8
CHECK_A_YEARS = (2017, 2018, 2019)
CHECK_B_IGNITIONS = (2017, 2018)
CHECK_B_SUMMERS = (2018, 2019)
CHECK_B_YEARS = (1, 2, 3)
YEARS_BINS = [("1-3", 1, 3), ("4-10", 4, 10), ("11+", 11, None)]


# ------------------------------------------------------------------ statistics
def table_by(frame, keys, columns):
    """Mean of each column per combination of keys, with n, the number of
    inference clusters and a CR2 interval by cluster (NaN with one cluster)."""
    rows = []
    for key, g in frame.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row.update(n=len(g), clusters=g["cluster_id"].nunique())
        for col in columns:
            r = hc.cluster_mean_ci(g[col].to_numpy(dtype=float), g["cluster_id"].to_numpy())
            row.update({f"{col}_mean": r["mean"], f"{col}_low": r["low"], f"{col}_high": r["high"]})
        rows.append(row)
    return pd.DataFrame(rows)


def loyo_gaps(pairs):
    """T2: held-out gaps (mapped Landsat 7 minus 8) leaving one year out: each
    year's pairs are mapped with the pooled line fitted on the other years."""
    l7, l8 = pairs["l7"].to_numpy(dtype=float), pairs["l8"].to_numpy(dtype=float)
    d, m, year = l7 - l8, (l7 + l8) / 2, pairs["summer"].to_numpy()
    gaps = np.full(len(pairs), np.nan)
    for y in np.unique(year):
        held = year == y
        c, dd = nc.line_to_map(*nc.fit_line(d[~held], m[~held]))
        gaps[held] = nc.apply_map(l7[held], c, dd) - l8[held]
    return gaps


def years_bin(rel_year):
    """Years since fire 1 to 3, 4 to 10, 11 and over."""
    r = pd.Series(np.asarray(rel_year, dtype=float))
    out = pd.Series([None] * len(r), dtype=object)
    for label, lo, hi in YEARS_BINS:
        here = (r >= lo) & ((r <= hi) if hi is not None else True)
        out[here] = label
    return out.to_numpy()


def t3_cells(pairs, rel):
    """T3: T1's held-out gaps (held_pooled) on burned points' post-fire summers,
    by vegetation group and years-since-fire bin. rel: point_id, summer,
    rel_year from the warehouse."""
    p = pairs.merge(rel, on=["point_id", "summer"], how="left", validate="one_to_one")
    p = p[~p["is_control"] & (p["rel_year"] >= 1)].copy()
    p["years_bin"] = years_bin(p["rel_year"])
    return table_by(p, ["veg_group", "years_bin"], ["d", "held_pooled"])


# ------------------------------------------------------------------ the rules
def group_rule(table, col, raw_col=None, limit=GROUP_LIMIT, label=("veg_group",), min_n=None):
    """Each row's |mean| is at most limit, and no larger than |raw| when a raw
    column is given; rows with fewer than min_n pairs are reported only."""
    failures = []
    for _, r in table.iterrows():
        if min_n is not None and r["n"] < min_n:
            continue
        name = " ".join(str(r[k]) for k in label)
        if abs(r[col]) > limit:
            failures.append(f"{name}: |mean| {abs(r[col]):.4f} over {limit}")
        if raw_col is not None and abs(r[col]) > abs(r[raw_col]):
            failures.append(f"{name}: |mean| {abs(r[col]):.4f} larger than |raw| {abs(r[raw_col]):.4f}")
    return not failures, failures


def t3_rule(cells):
    return group_rule(cells, "held_pooled_mean", "d_mean", label=("veg_group", "years_bin"),
                      min_n=MIN_PAIRS)


def check_a_rule(table):
    """2017, 2018 and 2019: |mapped mean| within 0.005 in each vegetation group."""
    failures = []
    for _, r in table[table["summer"].isin(CHECK_A_YEARS)].sort_values(["summer", "veg_group"]).iterrows():
        if abs(r["mapped_mean"]) > GROUP_LIMIT:
            failures.append(f"{r['summer']} {r['veg_group']}: |mapped mean| {abs(r['mapped_mean']):.4f} "
                            f"over {GROUP_LIMIT}")
    return not failures, failures


def check_b_rule(groups, lowest_fifth_mean):
    failures = []
    for _, r in groups.iterrows():
        if r["n"] >= MIN_PAIRS and abs(r["mapped_mean"]) > GROUP_LIMIT:
            failures.append(f"{r['veg_group']}: |mapped mean| {abs(r['mapped_mean']):.4f} over {GROUP_LIMIT}")
    if not abs(lowest_fifth_mean) < FIFTH_LIMIT:
        failures.append(f"lowest fifth: |mapped mean| {abs(lowest_fifth_mean):.4f} not under {FIFTH_LIMIT}")
    return not failures, failures


def check_d_rule(groups, fifths):
    ok, failures = group_rule(groups, "d_mean")
    for j, mean in enumerate(fifths, start=1):
        if not abs(mean) < FIFTH_LIMIT:
            failures.append(f"fifth {j}: |mean| {abs(mean):.4f} not under {FIFTH_LIMIT}")
    return not failures, failures


# ------------------------------------------------------------------ Earth Engine
def sample_window(window, points, fires, reuse_values):
    """Per-satellite summer medians for one window at every point of every
    fire, one file per fire; fires already on disk are not sampled again."""
    sensors, summers = WINDOWS[window]
    folder = VALUES_DIR / window
    folder.mkdir(parents=True, exist_ok=True)
    todo = [f for f in fires["event_id"] if not (folder / f"{f}.csv").exists()]
    if todo and reuse_values:
        raise SystemExit(f"{window}: {len(todo)} fire(s) not sampled yet; run without --reuse-values")
    if todo:
        hc.ee.Initialize(project=hz.EE_PROJECT)
        started = time.time()
        print(f"{window}: sampling {len(todo)} fire(s), {len(todo) * len(sensors) * len(summers)} requests")
        for i, event_id in enumerate(todo, start=1):
            chunk = points[points["event_id"] == event_id]
            tasks = [(sensor, summer, chunk) for sensor in sensors for summer in summers]
            with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
                rows = pd.DataFrame([row for rows in pool.map(hc.sample, tasks) for row in rows])
            rows["clear"] = rows["clear"].fillna(0).astype(int)
            rows = rows.reindex(columns=["point_id", "sensor", "summer", "clear", "nbr_raw", "ndvi_raw", "ndvi_ols"])
            rows.to_csv(folder / f"{event_id}.csv", index=False)
            print(f"  {i}/{len(todo)} {event_id}: {len(rows):,} rows, {(time.time() - started) / 60:.1f} min so far",
                  flush=True)
        print(f"{window}: done in {(time.time() - started) / 60:.1f} min; retried: {hc.retries or 'none'}")
    return pd.concat([pd.read_csv(folder / f"{f}.csv") for f in fires["event_id"]], ignore_index=True)


# ------------------------------------------------------------------ the run
def load_fires_and_rel():
    import duckdb
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, fire_name, fire_group, veg_group, cluster_id, ignition_year "
                    "FROM stg_fires ORDER BY event_id").df()
    rel = con.sql("SELECT point_id, summer_year AS summer, rel_year FROM stg_point_summer "
                  "WHERE rel_year IS NOT NULL").df()
    con.close()
    return fires, rel


def read_map():
    m = pd.read_csv(MAP_CSV)
    assert len(m) == 1
    return float(m["intercept"].iloc[0]), float(m["slope"].iloc[0])


def main(reuse_values=False):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    OUT.mkdir(parents=True, exist_ok=True)
    fires, rel = load_fires_and_rel()
    points = pd.read_csv(POINTS_CSV)
    c, d = read_map()
    verdicts, lines = [], []

    def record(name, ok, why):
        verdicts.append({"test": name, "verdict": "PASS" if ok else "FAIL", "failures": "; ".join(why)})
        lines.append(f"{name}: {'PASS' if ok else 'FAIL'}" + (f" ({'; '.join(why)})" if why else ""))
        print(lines[-1])

    # T2 and T3 on the calibration pairs already on disk (2013 to 2016).
    values = pd.read_csv(CALIBRATION_VALUES)
    pairs, _ = nc.calibration_pairs(values, points, fires)
    pairs["held_pooled"] = nc.loco_gaps(pairs)
    pairs["loyo"] = loyo_gaps(pairs)
    t2 = table_by(pairs, ["veg_group"], ["d", "loyo"])
    t2_year = table_by(pairs, ["summer", "veg_group"], ["d", "loyo"])
    print("T2, leave one year out (mapped L7 minus L8, mean [CR2 by cluster]):")
    print(t2.round(4).to_string(index=False))
    print(t2_year.round(4).to_string(index=False))
    record("T2 leave one year out", *group_rule(t2, "loyo_mean", "d_mean"))
    t3 = t3_cells(pairs, rel)
    print("T3, T1's held-out gaps on burned points by years since fire:")
    print(t3.round(4).to_string(index=False))
    record("T3 by years since fire", *t3_rule(t3))
    t2.to_csv(OUT / "t2.csv", index=False)
    t2_year.to_csv(OUT / "t2_by_year.csv", index=False)
    t3.to_csv(OUT / "t3.csv", index=False)

    # (a) and (b): Landsat 7 and 8, 2017 to 2021.
    v = sample_window("l7_l8_2017_2021", points, fires, reuse_values)
    p78, counts = nc.sensor_pairs(v, points, fires, "L7", "L8")
    p78["d"] = p78["nbr_raw_l7"] - p78["nbr_raw_l8"]
    p78["mapped"] = c + d * p78["nbr_raw_l7"] - p78["nbr_raw_l8"]
    p78["ndvi_d"] = p78["ndvi_raw_l7"] - p78["ndvi_raw_l8"]
    p78["ndvi_d_stored"] = p78["ndvi_ols_l7"] - p78["ndvi_raw_l8"]
    print(f"\n(a) 2017 to 2021: {counts}; pairs {len(p78):,}")
    a = table_by(p78, ["summer", "veg_group"], ["d", "mapped"])
    a_ndvi = table_by(p78, ["summer", "veg_group"], ["ndvi_d", "ndvi_d_stored"])
    print(a.round(4).to_string(index=False))
    print("NDVI (reported): unadjusted and stored Landsat 7 minus 8")
    print(a_ndvi.round(4).to_string(index=False))
    record("check (a) other years 2017-2019", *check_a_rule(a))
    a.to_csv(OUT / "check_a.csv", index=False)
    a_ndvi.to_csv(OUT / "check_a_ndvi.csv", index=False)

    recent = fires[fires["ignition_year"].isin(CHECK_B_IGNITIONS)]["event_id"]
    b = p78[p78["event_id"].isin(recent) & ~p78["is_control"] & p78["summer"].isin(CHECK_B_SUMMERS)]
    b = b.merge(rel, on=["point_id", "summer"], how="left", validate="one_to_one")
    b = b[b["rel_year"].isin(CHECK_B_YEARS)].copy()
    b["m"] = (b["nbr_raw_l7"] + b["nbr_raw_l8"]) / 2
    b["fifth"] = hc.level_bins(b["m"], np.zeros(len(b)), 5) + 1
    b_groups = table_by(b, ["veg_group"], ["d", "mapped"])
    b_fifths = table_by(b, ["fifth"], ["d", "mapped"])
    b_fifths["m_min"] = b.groupby("fifth")["m"].min().to_numpy()
    b_fifths["m_max"] = b.groupby("fifth")["m"].max().to_numpy()
    print(f"\n(b) freshly burned land: {len(b):,} pairs, {b['event_id'].nunique()} fires")
    print(b_groups.round(4).to_string(index=False))
    print(b_fifths.round(4).to_string(index=False))
    lowest = float(b_fifths.loc[b_fifths["fifth"] == 1, "mapped_mean"].iloc[0]) if len(b_fifths) else np.nan
    record("check (b) freshly burned land", *check_b_rule(b_groups, lowest))
    b_groups.to_csv(OUT / "check_b.csv", index=False)
    b_fifths.to_csv(OUT / "check_b_fifths.csv", index=False)

    # (d): Landsat 8 against 9, 2022 to 2026 (older minus newer: 8 minus 9).
    v = sample_window("l8_l9_2022_2026", points, fires, reuse_values)
    p89, counts = nc.sensor_pairs(v, points, fires, "L8", "L9")
    p89["d"] = p89["nbr_raw_l8"] - p89["nbr_raw_l9"]
    p89["ndvi_d"] = p89["ndvi_raw_l8"] - p89["ndvi_raw_l9"]
    p89["m"] = (p89["nbr_raw_l8"] + p89["nbr_raw_l9"]) / 2
    p89["fifth"] = hc.level_bins(p89["m"], np.zeros(len(p89)), 5) + 1
    print(f"\n(d) Landsat 8 against 9: {counts}; pairs {len(p89):,}")
    d_groups = table_by(p89, ["veg_group"], ["d", "ndvi_d"])
    d_fifths = table_by(p89, ["fifth"], ["d", "ndvi_d"])
    d_year = table_by(p89, ["summer", "veg_group"], ["d", "ndvi_d"])
    print(d_groups.round(4).to_string(index=False))
    print(d_fifths.round(4).to_string(index=False))
    print(d_year.round(4).to_string(index=False))
    record("check (d) Landsat 8 against 9", *check_d_rule(d_groups, d_fifths["d_mean"].tolist()))
    d_groups.to_csv(OUT / "check_d.csv", index=False)
    d_fifths.to_csv(OUT / "check_d_fifths.csv", index=False)
    d_year.to_csv(OUT / "check_d_by_year.csv", index=False)

    pd.DataFrame(verdicts).to_csv(OUT / "verdicts.csv", index=False)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main(reuse_values="--reuse-values" in sys.argv[1:])
