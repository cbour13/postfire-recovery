"""Landsat 7 to Landsat 8 NBR calibration from this project's own data
(decided Nov 10, after Roy et al.'s functions failed the harmonization check).

1. Calibration data: all 36 fires, control and burned points, summers 2013 to
   2016. Landsat 7 and Landsat 8 summer-median NBR and NDVI, each sensor on
   its own, raw, with at least 3 clear scenes from each. Dropped: summers in
   or after the point's reburn or management year, and any summer in a year
   the point burned (its own fire for a burned point, a reburn, an earlier
   fire). Scaling and cloud mask are the export's (extract/harmonize.py).
2. Fit: D = a + b M by least squares, D = L7 - L8 and M = (L7 + L8) / 2,
   every point-summer weighted equally; one pooled line, and one per
   vegetation group (reported only). As a map from Landsat 7 to Landsat 8:
       L8 = c + d L7,  c = -a / (1 + b/2),  d = (1 - b/2) / (1 + b/2)
   (from L7 - L8 = a + (b/2) L7 + (b/2) L8). Intervals: CR2 standard errors
   clustered by the 33 inference clusters, t on clusters - 1 df.
3. Validation, leaving one inference cluster out: fit on the other 32,
   apply the map to the held-out cluster, pool the held-out gaps (mapped L7
   minus L8). Pass rule (fixed before results): |mean held-out gap| < 0.005
   in both vegetation groups, < 0.01 in every fifth of NBR level (pooled
   fifths of the raw M), and no larger than |mean raw gap| in either group.
4. NDVI, reported only: Landsat 7 minus 8, raw and with the existing
   adjustment (Roy et al. OLS on red and NIR, as extract/ndvi_annual.py
   applies it), against the same thresholds, fifths of NDVI level.

Run from the project folder:  .venv/bin/python -I extract/nbr_calibration.py [--reuse-values]
Writes data/interim/nbr_calibration_values.csv (sampled values),
data/interim/nbr_calibration_tables.csv, and, only if the pooled line passes,
calibration/nbr_l7_to_l8.csv (the tracked map run_sql.py loads).

References (docs/references_checked.md):
  Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between
    two methods of clinical measurement. The Lancet, 327(8476), 307–310.
    https://doi.org/10.1016/S0140-6736(86)90837-8
  Pustejovsky, J. E., & Tipton, E. (2018). Small-sample methods for cluster-robust variance
    estimation and hypothesis testing in fixed effects models. Journal of Business & Economic
    Statistics, 36(4), 672–683. https://doi.org/10.1080/07350015.2016.1247004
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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I leaves it off the path
import harmonization_check as hc  # noqa: E402
import harmonize as hz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POINTS_CSV = ROOT / "data" / "raw" / "points.csv"
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
VALUES_CSV = ROOT / "data" / "interim" / "nbr_calibration_values.csv"
TABLES_CSV = ROOT / "data" / "interim" / "nbr_calibration_tables.csv"
MAP_CSV = ROOT / "calibration" / "nbr_l7_to_l8.csv"

SUMMERS = range(2013, 2017)
MIN_CLEAR = 3
LAST_MAPPED_SUMMER = 2012      # Landsat 5 and 7 summers, mapped in the warehouse
GROUP_LIMIT = 0.005
FIFTH_LIMIT = 0.01
LEVEL = 0.95


# ------------------------------------------------------------------ the line and the map
def fit_line(d, m):
    """Least-squares D = a + b M; returns (a, b)."""
    b, a = np.polyfit(np.asarray(m, dtype=float), np.asarray(d, dtype=float), 1)
    return float(a), float(b)


def line_to_map(a, b):
    """The map L8 = c + d L7 implied by D = a + b M; returns (c, d)."""
    return -a / (1 + b / 2), (1 - b / 2) / (1 + b / 2)


def apply_map(l7, c, d):
    return c + d * np.asarray(l7, dtype=float) if np.ndim(l7) else c + d * l7


def cr2_ols(y, X, cluster, level=LEVEL):
    """Least squares with CR2 standard errors (Pustejovsky and Tipton 2018, as
    analysis/cr2.py, unweighted) and t intervals on clusters - 1 df.

    Per cluster g, A_g = (I - H_gg)^-1/2 with H_gg = X_g M X_g' of rank at most k:
    with X_g = Q R (thin QR) and R M R' = V L V', H_gg = U L U' for U = Q V, so
    A_g = I + U diag((1 - l)^-1/2 - 1) U', which avoids n_g x n_g matrices."""
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float)
    M = np.linalg.inv(X.T @ X)
    beta = M @ X.T @ y
    e = y - X @ beta
    ids, pos = np.unique(np.asarray(cluster), return_inverse=True)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in range(len(ids)):
        rows = pos == g
        Xg, eg = X[rows], e[rows]
        Q, R = np.linalg.qr(Xg)
        lam, V = np.linalg.eigh(R @ M @ R.T)
        U = Q @ V
        left = 1 - lam
        factor = np.where(left > 1e-12, 1 / np.sqrt(np.clip(left, 1e-12, None)) - 1, -1.0)
        ag = eg + U @ (factor * (U.T @ eg))
        u = Xg.T @ ag
        meat += np.outer(u, u)
    vcov = M @ meat @ M
    se = np.sqrt(np.diag(vcov))
    df = len(ids) - 1
    half = stats.t.ppf(0.5 + level / 2, df) * se if df > 0 else np.full(len(se), np.nan)
    return {"beta": beta, "se": se, "df": df, "low": beta - half, "high": beta + half}


def loco_gaps(pairs, by_group=False):
    """Held-out gaps (mapped L7 - L8) leaving one inference cluster out: each
    cluster's pairs are mapped with the line fitted on every other cluster (on
    the same vegetation group's pairs only, when by_group)."""
    l7, l8 = pairs["l7"].to_numpy(dtype=float), pairs["l8"].to_numpy(dtype=float)
    d, m = l7 - l8, (l7 + l8) / 2
    cluster, group = pairs["cluster_id"].to_numpy(), pairs["veg_group"].to_numpy()
    gaps = np.full(len(pairs), np.nan)
    for k in np.unique(cluster):
        held = cluster == k
        for g in (np.unique(group[held]) if by_group else [None]):
            target = held & (group == g) if by_group else held
            train = ~held & (group == g) if by_group else ~held
            c, dd = line_to_map(*fit_line(d[train], m[train]))
            gaps[target] = apply_map(l7[target], c, dd) - l8[target]
    return gaps


def keep_for_calibration(t):
    """t: summer, is_control, ignition_year, reburn_year, mgmt_year, prev_fire_year.
    False for summers in or after a reburn or management year, and for any summer
    in a year the point burned."""
    s = t["summer"].to_numpy(dtype=float)
    reburn, mgmt = t["reburn_year"].to_numpy(dtype=float), t["mgmt_year"].to_numpy(dtype=float)
    after = (s >= reburn) | (s >= mgmt)            # comparisons with NaN are False
    own_fire = ~t["is_control"].to_numpy(dtype=bool) & (s == t["ignition_year"].to_numpy(dtype=float))
    burned_before = s == t["prev_fire_year"].to_numpy(dtype=float)
    return ~(after | own_fire | burned_before)


def sensor_pairs(values, points, fires, older, newer):
    """Summers of the same point and year from two sensors, both with at least
    MIN_CLEAR clear scenes and values, after keep_for_calibration. Columns per
    sensor s (lower case): clear_s, nbr_raw_s, ndvi_raw_s and ndvi_ols_s (NDVI
    with the existing adjustment), plus the point's fire, surface, vegetation
    group and inference cluster. Returns (pairs, counts)."""
    info = points.set_index("point_id")[["event_id", "is_control", "reburn_year", "mgmt_year",
                                         "prev_fire_year"]].join(
        fires.set_index("event_id")[["veg_group", "cluster_id", "ignition_year"]], on="event_id")
    v = values.join(info, on="point_id")
    usable = (v["clear"] >= MIN_CLEAR) & v["nbr_raw"].notna() & v["ndvi_raw"].notna()
    kept = keep_for_calibration(v)
    counts = {"sampled": len(v), "usable": int(usable.sum()), "dropped_by_rule": int((usable & ~kept).sum())}
    v = v[usable & kept]
    value_cols = ["clear", "nbr_raw", "ndvi_raw", "ndvi_ols"]
    old, new = (v[v["sensor"] == s].set_index(["point_id", "summer"]) for s in (older, newer))
    pairs = (old[["event_id", "is_control", "veg_group", "cluster_id"]]
             .join(old[value_cols].add_suffix(f"_{older.lower()}"))
             .join(new[value_cols].add_suffix(f"_{newer.lower()}"), how="inner").reset_index())
    return pairs, counts


def calibration_pairs(values, points, fires):
    """Landsat 7 and 8 pairs (sensor_pairs) with the calibration's columns: l7, l8
    (raw NBR), ndvi_l7 (raw), ndvi_l7_adj (with the existing adjustment, as
    stored), ndvi_l8, d = l7 - l8 and m = (l7 + l8) / 2. Returns (pairs, counts)."""
    p, counts = sensor_pairs(values, points, fires, "L7", "L8")
    pairs = p[["point_id", "summer", "event_id", "is_control", "veg_group", "cluster_id"]].assign(
        l7=p["nbr_raw_l7"], ndvi_l7=p["ndvi_raw_l7"], ndvi_l7_adj=p["ndvi_ols_l7"],
        l8=p["nbr_raw_l8"], ndvi_l8=p["ndvi_raw_l8"])
    pairs["d"], pairs["m"] = pairs["l7"] - pairs["l8"], (pairs["l7"] + pairs["l8"]) / 2
    return pairs, counts


def landsat5_gate(gaps, limit=GROUP_LIMIT):
    """gaps: vegetation group -> mean Landsat 5 minus 7 gap. The map may treat
    Landsat 5 like Landsat 7 only if no |gap| exceeds the limit."""
    failures = [f"{g}: |L5 - L7| {abs(x):.4f} exceeds {limit}" for g, x in gaps.items() if abs(x) > limit]
    return not failures, failures


def validation_pass(groups, fifths, group_at_most=False):
    """groups: vegetation group -> (held-out mean gap, raw mean gap); fifths: the
    held-out mean gap per fifth. The group limit is strict (under 0.005), or with
    group_at_most 0.005 or less (the Landsat 5 to 7 rule, Nov 11). Returns
    (passed, list of failures)."""
    failures = []
    for g, (held, raw) in groups.items():
        if not (abs(held) <= GROUP_LIMIT if group_at_most else abs(held) < GROUP_LIMIT):
            failures.append(f"{g}: |held-out mean| {abs(held):.4f} "
                            f"{'over' if group_at_most else 'not under'} {GROUP_LIMIT}")
        if abs(held) > abs(raw):
            failures.append(f"{g}: |held-out mean| {abs(held):.4f} larger than |raw| {abs(raw):.4f}")
    for j, held in enumerate(fifths, start=1):
        if not abs(held) < FIFTH_LIMIT:
            failures.append(f"fifth {j}: |held-out mean| {abs(held):.4f} not under {FIFTH_LIMIT}")
    return not failures, failures


# ------------------------------------------------------------------ tables
def gap_table(frame, by, columns):
    """Mean of each gap column per group, with a CR2 interval by inference cluster."""
    rows = []
    for key, g in frame.groupby(by, sort=True):
        row = {by: key, "n": len(g), "clusters": g["cluster_id"].nunique()}
        for col in columns:
            r = hc.cluster_mean_ci(g[col].to_numpy(), g["cluster_id"].to_numpy())
            row.update({f"{col}_mean": r["mean"], f"{col}_low": r["low"], f"{col}_high": r["high"]})
        rows.append(row)
    return pd.DataFrame(rows)


def show(t, by, columns, labels):
    out = t[[by, "n", "clusters"]].copy()
    for col, label in zip(columns, labels):
        out[label] = [f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]" for m, lo, hi in
                      zip(t[f"{col}_mean"], t[f"{col}_low"], t[f"{col}_high"])]
    print(out.to_string(index=False))


def main(reuse_values=False):
    import duckdb
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    started = time.time()
    assert (hz.COEFFICIENTS["ols"]["red"], hz.COEFFICIENTS["ols"]["nir"]) == ((0.9047, 0.0061), (0.8462, 0.0412)), \
        "the existing NDVI adjustment (extract/ndvi_annual.py) is Roy et al. OLS on red and NIR"

    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, fire_name, fire_group, veg_group, cluster_id, ignition_year "
                    "FROM stg_fires").df()
    con.close()
    points = pd.read_csv(POINTS_CSV)
    if reuse_values:
        values = pd.read_csv(VALUES_CSV)
        print(f"read {len(values):,} sampled point-sensor-summers from {VALUES_CSV.relative_to(ROOT)}")
    else:
        hc.ee.Initialize(project=hz.EE_PROJECT)
        tasks = [(sensor, summer, points[points["event_id"] == f])
                 for f in fires["event_id"] for sensor in ("L7", "L8") for summer in SUMMERS]
        print(f"{len(tasks)} Earth Engine requests")
        with ThreadPoolExecutor(max_workers=hc.PARALLEL_REQUESTS) as pool:
            values = pd.DataFrame([row for rows in pool.map(hc.sample, tasks) for row in rows])
        values["clear"] = values["clear"].fillna(0).astype(int)
        keep_cols = ["point_id", "sensor", "summer", "clear", "nbr_raw", "ndvi_raw", "ndvi_ols"]
        values = values.reindex(columns=keep_cols)
        values.to_csv(VALUES_CSV, index=False)
        print(f"sampled {len(values):,} point-sensor-summers in {(time.time() - started) / 60:.1f} min; "
              f"retried: {hc.retries or 'none'}")

    pairs, counts = calibration_pairs(values, points, fires)
    print(f"point-sensor-summers: {counts['sampled']:,}; with >= {MIN_CLEAR} clear scenes and values: "
          f"{counts['usable']:,}; of those dropped by the reburn, management and burn-year rule: "
          f"{counts['dropped_by_rule']:,}")
    print(f"pairs: {len(pairs):,} ({pairs['is_control'].sum():,} control, {(~pairs['is_control']).sum():,} "
          f"burned), {pairs['event_id'].nunique()} fires, {pairs['cluster_id'].nunique()} clusters")
    print(pairs.groupby(["veg_group", "summer"]).size().unstack().to_string())

    tables = []
    # 2. Fit.
    print("\n" + "=" * 78 + "\nFIT: D = a + b M (D = L7 - L8, M = mean of the two), equal weight; "
          "CR2 by inference cluster, t on clusters - 1 df")
    lines = []
    for name, sub in [("pooled", pairs)] + [(g, s) for g, s in pairs.groupby("veg_group")]:
        r = cr2_ols(sub["d"].to_numpy(), np.column_stack([np.ones(len(sub)), sub["m"]]),
                    sub["cluster_id"].to_numpy())
        a, b = r["beta"]
        c, d = line_to_map(a, b)
        lines.append({"line": name, "n": len(sub), "clusters": sub["cluster_id"].nunique(), "df": r["df"],
                      "a": a, "a_low": r["low"][0], "a_high": r["high"][0],
                      "b": b, "b_low": r["low"][1], "b_high": r["high"][1], "c": c, "d": d})
    lines = pd.DataFrame(lines)
    tables.append(lines.assign(table="fitted_lines"))
    print(lines.round(5).to_string(index=False))
    pooled = lines.iloc[0]
    print(f"Map (pooled): L8 = c + d x L7 with c = -a / (1 + b/2) = {pooled['c']:.5f} and "
          f"d = (1 - b/2) / (1 + b/2) = {pooled['d']:.5f}")

    # 3. Validation.
    pairs["held_pooled"] = loco_gaps(pairs)
    pairs["held_group"] = loco_gaps(pairs, by_group=True)
    pairs["fifth"] = hc.level_bins(pairs["m"], np.zeros(len(pairs)), 5) + 1
    cols, labels = ["d", "held_pooled", "held_group"], ["raw gap", "held-out, pooled line",
                                                        "held-out, per-group lines"]
    by_group = gap_table(pairs, "veg_group", cols)
    by_fifth = gap_table(pairs, "fifth", cols)
    levels = pairs.groupby("fifth")["m"].agg(["min", "max", "mean"]).round(4)
    tables += [by_group.assign(table="validation_by_group"), by_fifth.assign(table="validation_by_fifth")]
    print("\n" + "=" * 78 + "\nVALIDATION, leaving one inference cluster out (33): mean gap, L7 (mapped) "
          "minus L8 [95%, CR2 by cluster]")
    show(by_group, "veg_group", cols, labels)
    print("By fifth of NBR level (pooled fifths of the raw mean of L7 and L8):")
    show(by_fifth, "fifth", cols, labels)
    print("Fifth NBR ranges:\n" + levels.to_string())
    verdicts = {}
    for name, col in (("pooled line", "held_pooled"), ("per-group lines", "held_group")):
        ok, why = validation_pass(
            {r["veg_group"]: (r[f"{col}_mean"], r["d_mean"]) for _, r in by_group.iterrows()},
            by_fifth[f"{col}_mean"].tolist())
        verdicts[name] = ok
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" ({'; '.join(why)})"))

    # 4. NDVI, reported only.
    pairs["ndvi_d"] = pairs["ndvi_l7"] - pairs["ndvi_l8"]
    pairs["ndvi_d_adj"] = pairs["ndvi_l7_adj"] - pairs["ndvi_l8"]
    pairs["ndvi_fifth"] = hc.level_bins((pairs["ndvi_l7"] + pairs["ndvi_l8"]) / 2, np.zeros(len(pairs)), 5) + 1
    ncols = ["ndvi_d", "ndvi_d_adj"]
    n_group = gap_table(pairs, "veg_group", ncols)
    n_fifth = gap_table(pairs, "ndvi_fifth", ncols)
    tables += [n_group.assign(table="ndvi_by_group"), n_fifth.assign(table="ndvi_by_fifth")]
    print("\n" + "=" * 78 + "\nNDVI, Landsat 7 minus 8 (reported only; NDVI isn't changed)")
    show(n_group, "veg_group", ncols, ["raw", "existing adjustment"])
    print("By fifth of NDVI level:")
    show(n_fifth, "ndvi_fifth", ncols, ["raw", "existing adjustment"])
    for name, col in (("raw", "ndvi_d"), ("existing adjustment", "ndvi_d_adj")):
        ok, why = validation_pass(
            {r["veg_group"]: (r[f"{col}_mean"], r["ndvi_d_mean"]) for _, r in n_group.iterrows()},
            n_fifth[f"{col}_mean"].tolist())
        print(f"  NDVI {name} against the same thresholds: {'PASS' if ok else 'FAIL'}"
              + ("" if ok else f" ({'; '.join(why)})"))

    pd.concat(tables, ignore_index=True).to_csv(TABLES_CSV, index=False)
    if verdicts["pooled line"]:
        pd.DataFrame([{"intercept": pooled["c"], "slope": pooled["d"], "last_summer": LAST_MAPPED_SUMMER,
                       "line_a": pooled["a"], "line_b": pooled["b"], "n_pairs": int(pooled["n"]),
                       "summers": "2013-2016"}]).to_csv(MAP_CSV, index=False)
        print(f"\nPOOLED LINE PASSES: wrote the map to {MAP_CSV.relative_to(ROOT)}")
    elif verdicts["per-group lines"]:
        print("\nPOOLED LINE FAILS, PER-GROUP LINES PASS: stop and ask (no map written)")
    else:
        print("\nBOTH FAIL: stop and report (no map written)")
    print(f"Wrote {TABLES_CSV.relative_to(ROOT)}; {(time.time() - started) / 60:.1f} min in all")


if __name__ == "__main__":
    main(reuse_values="--reuse-values" in sys.argv[1:])
