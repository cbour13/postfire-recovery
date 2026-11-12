"""Sensor harmonization check, run before the harmonized export (decided Nov 10).

Does the Roy et al. (2016) Table 2 OLS transform (extract/harmonize.py) bring
Landsat 7 NBR in line with Landsat 8?

Points: the unburned control points of 6 fires, 3 forest and 3 shrubland,
drawn with default_rng(42) from the fires sorted by event_id. Reported only:
the burned points of the older fires among them.

Per point, sensor and summer (June 1 to August 31): the median of per-scene
NBR and NDVI, raw and harmonized (OLS and RMA), with the export's scaling and
cloud mask, and the clear-scene count. A sensor-summer counts with at least 3
clear scenes (the warehouse's valid-summer rule).

Pairs, same point and summer, older sensor minus newer:
  L7 - L8, 2013 to 2021: controls, summers before the point's reburn or
           management year (the Nov 7 overlap check's rule). Harmonized:
           Landsat 7 harmonized minus Landsat 8, which is never changed.
  L5 - L7, 1999 to 2011 (both flying): the same controls; both harmonized.
  Burned, L7 - L8, 2013 to 2016: burned points of the older fires, before
           any reburn or management year (reported only).

Statistics, every point-summer weighted equally:
  mean    CR2 cluster-robust standard error by fire (closed form for a mean),
          t interval on fires - 1 degrees of freedom
  median  percentile interval from 999 draws resampling fires (seed 42);
          approximate with so few fires
Thirds of NBR level: within each vegetation group, on the mean of the raw
Landsat 7 and 8 NBR. Fifths (controls and burned together, 2013 to 2016):
the same level, pooled; mean difference, mean ratio (L7 / L8) and the ratio
of the means, plus a line fitted to difference against level.

Pass rule (fixed before any result): controls, summers 2013 to 2016, in both
vegetation groups, |OLS-harmonized mean NBR gap| <= |raw mean gap| / 2 and
< 0.01. Summers 2017 to 2021 are reported by year and don't count.

Run from the project folder:  .venv/bin/python -I extract/harmonization_check.py [--reuse-values]
Writes data/interim/harmonization_check_values.csv (every sampled value) and
data/interim/harmonization_check_tables.csv (every table), and prints the report.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I leaves it off the path
import harmonize as hz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POINTS_CSV = ROOT / "data" / "raw" / "points.csv"
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
VALUES_CSV = ROOT / "data" / "interim" / "harmonization_check_values.csv"
TABLES_CSV = ROOT / "data" / "interim" / "harmonization_check_tables.csv"

SEED = 42
FIRES_PER_GROUP = 3
MIN_CLEAR = 3
BOOT_DRAWS = 999
PARALLEL_REQUESTS = 8
TEMPORARY_ERRORS = ("internal error", "timed out", "too many concurrent", "too many requests",
                    "concurrency limit")
INDICES = ("nbr", "ndvi")
VERSIONS = ("raw", "ols", "rma")
SUMMERS = {"L5": range(1999, 2012), "L7": range(1999, 2022), "L8": range(2013, 2022)}
L78_SUMMERS = range(2013, 2022)
PASS_SUMMERS = range(2013, 2017)
L57_SUMMERS = range(1999, 2012)
BURNED_SUMMERS = range(2013, 2017)
MAX_GAP = 0.01
retries = []   # temporary Earth Engine errors that were retried


# ------------------------------------------------------------------ statistics
def cluster_mean_ci(values, fire, level=0.95):
    """Mean with a CR2 standard error clustered by fire and a t interval on
    fires - 1 df. For an intercept-only fit, fire g's CR2 adjustment is
    (1 - n_g / N)^-1/2, so V = sum_g (sum of g's residuals)^2 / (1 - n_g / N) / N^2."""
    values, fire = np.asarray(values, dtype=float), np.asarray(fire)
    n = len(values)
    ids, pos = np.unique(fire, return_inverse=True)
    mean = float(values.mean())
    out = {"mean": mean, "se": np.nan, "df": len(ids) - 1, "low": np.nan, "high": np.nan,
           "n": n, "fires": len(ids)}
    if len(ids) < 2:
        return out
    sums = np.bincount(pos, weights=values - mean)
    sizes = np.bincount(pos)
    se = float(np.sqrt((sums ** 2 / (1 - sizes / n)).sum()) / n)
    half = stats.t.ppf(0.5 + level / 2, len(ids) - 1) * se
    return {**out, "se": se, "low": mean - half, "high": mean + half}


def median_ci(values, fire, draws=BOOT_DRAWS, seed=SEED):
    """Median with a 95% percentile interval from draws that resample whole fires."""
    values, fire = np.asarray(values, dtype=float), np.asarray(fire)
    groups = [values[fire == f] for f in np.unique(fire)]
    rng = np.random.default_rng(seed)
    meds = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
            for _ in range(draws)]
    low, high = np.percentile(meds, [2.5, 97.5])
    return {"median": float(np.median(values)), "low": float(low), "high": float(high)}


def level_bins(level, group, k):
    """Equal-count bins 0..k-1 of level within each group, by rank (ties in order)."""
    level, group = pd.Series(np.asarray(level, dtype=float)), pd.Series(np.asarray(group))
    ranks = level.groupby(group).rank(method="first")
    counts = group.map(group.value_counts())
    return np.floor((ranks - 1) * k / counts).astype(int).to_numpy()


def pass_rule(raw_mean, harmonized_mean):
    """Harmonization cuts the mean gap by at least half and leaves it under 0.01."""
    return bool(abs(harmonized_mean) <= 0.5 * abs(raw_mean) and abs(harmonized_mean) < MAX_GAP)


# ------------------------------------------------------------------ selection
def draw_fires(fires, n=FIRES_PER_GROUP, seed=SEED):
    """n fires per vegetation group, forest first, from the fires sorted by event_id."""
    rng = np.random.default_rng(seed)
    picked = []
    for group in ("forest", "shrubland"):
        s = fires[fires["veg_group"] == group].sort_values("event_id").reset_index(drop=True)
        picked.append(s.loc[sorted(rng.choice(len(s), n, replace=False))])
    return pd.concat(picked, ignore_index=True)


def before_events(summer, reburn_year, mgmt_year):
    """Summers before the point's reburn year and management year (missing = never)."""
    summer = np.asarray(summer, dtype=float)
    reburn, mgmt = np.asarray(reburn_year, dtype=float), np.asarray(mgmt_year, dtype=float)
    return (np.isnan(reburn) | (summer < reburn)) & (np.isnan(mgmt) | (summer < mgmt))


def pair_up(values, older, newer, min_clear=MIN_CLEAR):
    """Same point and summer, both sensors with at least min_clear clear scenes and a
    value: older and newer values, differences (older - newer) and ratios (older /
    newer) per index and version, and each index's level (mean of the raw values)."""
    cols = [f"{i}_{v}" for i in INDICES for v in VERSIONS]

    def side(sensor):
        return values[(values["sensor"] == sensor) & (values["clear"] >= min_clear)
                      & values["nbr_raw"].notna() & values["ndvi_raw"].notna()]

    m = side(older).merge(side(newer)[["point_id", "summer", "clear"] + cols],
                          on=["point_id", "summer"], suffixes=("_older", "_newer"))
    for i in INDICES:
        for v in VERSIONS:
            m[f"{i}_older_{v}"] = m[f"{i}_{v}_older"]
            m[f"{i}_newer_{v}"] = m[f"{i}_{v}_newer"]
            m[f"{i}_diff_{v}"] = m[f"{i}_older_{v}"] - m[f"{i}_newer_{v}"]
            m[f"{i}_ratio_{v}"] = m[f"{i}_older_{v}"] / m[f"{i}_newer_{v}"]
        m[f"{i}_level"] = (m[f"{i}_older_raw"] + m[f"{i}_newer_raw"]) / 2
    return m.drop(columns=[f"{c}_{s}" for c in cols for s in ("older", "newer")]).reset_index(drop=True)


# ------------------------------------------------------------------ tables
def summarize(pairs, by, index):
    """Per group: n, fires, and for each version the mean gap with its cluster
    interval and the median with its fire-bootstrap interval."""
    rows = []
    for key, g in pairs.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key), n=len(g), fires=g["event_id"].nunique())
        for v in VERSIONS:
            d = g[f"{index}_diff_{v}"].to_numpy()
            m = cluster_mean_ci(d, g["event_id"].to_numpy())
            md = median_ci(d, g["event_id"].to_numpy())
            row.update({f"mean_{v}": m["mean"], f"low_{v}": m["low"], f"high_{v}": m["high"],
                        f"median_{v}": md["median"], f"med_low_{v}": md["low"],
                        f"med_high_{v}": md["high"]})
        rows.append(row)
    return pd.DataFrame(rows)


def level_table(pairs, k, index="nbr"):
    """Pooled equal-count bins of the index level: mean difference, mean ratio and
    ratio of the means per version, and how many newer values are at or below 0."""
    b = level_bins(pairs[f"{index}_level"], np.zeros(len(pairs)), k)
    rows = []
    for j in range(k):
        g = pairs[b == j]
        row = {"bin": j + 1, "n": len(g), "level_low": g[f"{index}_level"].min(),
               "level_high": g[f"{index}_level"].max(), "mean_level": g[f"{index}_level"].mean()}
        for v in VERSIONS:
            row.update({f"mean_diff_{v}": g[f"{index}_diff_{v}"].mean(),
                        f"mean_ratio_{v}": g[f"{index}_ratio_{v}"].mean(),
                        f"ratio_of_means_{v}": g[f"{index}_older_{v}"].mean() / g[f"{index}_newer_{v}"].mean()})
        row["newer_at_or_below_0"] = int((g[f"{index}_newer_raw"] <= 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def level_fit(pairs, index="nbr"):
    """Least-squares line of the difference on the level, per version: a fixed
    amount shows as a flat line (slope 0), a fixed proportion as a line through 0."""
    rows = []
    for v in VERSIONS:
        slope, intercept = np.polyfit(pairs[f"{index}_level"], pairs[f"{index}_diff_{v}"], 1)
        rows.append({"version": v, "intercept": intercept, "slope": slope})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Earth Engine
def per_scene(image, sensor):
    refl = hz.scaled_reflectance(image, sensor)
    return ee.Image.cat([hz.image_indices(hz.harmonize_image(refl, sensor, "ols"), "_ols"),
                         hz.image_indices(hz.harmonize_image(refl, sensor, "rma"), "_rma"),
                         hz.image_indices(refl, "_raw")])


def composite(sensor, summer, region):
    """Per-pixel summer medians of every index and version, and the clear-scene count."""
    names = [f"{i}_{v}" for v in VERSIONS for i in ("ndvi", "nbr")]
    scenes = (ee.ImageCollection(hz.SENSORS[sensor]["collection"]).filterBounds(region)
              .filterDate(f"{summer}-06-01", f"{summer}-09-01")
              .map(lambda image: per_scene(image, sensor)))
    empty = ee.Image.constant([0] * len(names)).rename(names).updateMask(0)
    medians = ee.Image(ee.Algorithms.If(scenes.size().gt(0), scenes.median(), empty)).select(names)
    clear = ee.Image(ee.Algorithms.If(scenes.size().gt(0), scenes.select("nbr_raw").count(),
                                      ee.Image.constant(0))).rename("clear")
    return medians.addBands(clear)


def sample(task):
    """One sensor-summer composite sampled at one fire's points; temporary errors retried."""
    sensor, summer, chunk = task
    features = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]), {"point_id": pid})
        for pid, lon, lat in zip(chunk["point_id"], chunk["longitude"], chunk["latitude"])])
    image = composite(sensor, summer, features)
    for attempt in range(4):
        try:
            result = image.reduceRegions(features, ee.Reducer.first(), scale=30).getInfo()["features"]
            return [{"sensor": sensor, "summer": summer, **f["properties"]} for f in result]
        except ee.EEException as error:
            # Restricted mode also answers "Too Many Requests: Exceeded Earth
            # Engine concurrency limit" (HTTP 429); that is temporary too.
            temporary = any(w in str(error).lower() for w in TEMPORARY_ERRORS)
            if not temporary or attempt == 3:
                raise
            retries.append(f"{sensor} {summer}: {str(error)[:60]}")
            time.sleep(10 * (attempt + 1))


# ------------------------------------------------------------------ report
def fmt(t, keys, index_label):
    """Mean [interval] and median [interval] per version as text columns."""
    out = t[keys + ["n", "fires"]].copy()
    for v in VERSIONS:
        out[f"{v} mean [95%]"] = [f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]" if np.isfinite(lo) else f"{m:+.4f} [n/a]"
                                  for m, lo, hi in zip(t[f"mean_{v}"], t[f"low_{v}"], t[f"high_{v}"])]
        out[f"{v} median [95%]"] = [f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]" for m, lo, hi in
                                    zip(t[f"median_{v}"], t[f"med_low_{v}"], t[f"med_high_{v}"])]
    print(f"  {index_label}:")
    print(out.to_string(index=False))


def main(reuse_values=False):
    """reuse_values: read the values saved by an earlier run instead of sampling again."""
    import duckdb
    if not reuse_values:
        ee.Initialize(project=hz.EE_PROJECT)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    started = time.time()

    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, fire_name, fire_group, veg_group FROM stg_fires").df()
    con.close()
    picked = draw_fires(fires)
    print("Fires drawn (default_rng(42), sorted by event_id):")
    print(picked.to_string(index=False))

    points = pd.read_csv(POINTS_CSV)   # carries each fire's veg_group already
    points = points[points["event_id"].isin(picked["event_id"])]
    if reuse_values:
        values = pd.read_csv(VALUES_CSV)
        print(f"\nread {len(values):,} sampled point-sensor-summers from {VALUES_CSV.relative_to(ROOT)}")
    else:
        older_burned = (~points["is_control"]) & (points["fire_group"] == "older")
        tasks = []
        for f in picked.itertuples():
            controls = points[(points["event_id"] == f.event_id) & points["is_control"]]
            burned = points[(points["event_id"] == f.event_id) & older_burned]
            for sensor, summers in SUMMERS.items():
                for summer in summers:
                    with_burned = sensor in ("L7", "L8") and summer in BURNED_SUMMERS and len(burned)
                    tasks.append((sensor, summer, pd.concat([controls, burned]) if with_burned else controls))
        print(f"\n{len(tasks)} Earth Engine requests")
        with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
            values = pd.DataFrame([row for rows in pool.map(sample, tasks) for row in rows])
        for c in [f"{i}_{v}" for i in INDICES for v in VERSIONS] + ["clear"]:
            if c not in values:
                values[c] = np.nan
        values["clear"] = values["clear"].fillna(0).astype(int)
        values.to_csv(VALUES_CSV, index=False)
        print(f"sampled {len(values):,} point-sensor-summers in {(time.time() - started) / 60:.1f} min; "
              f"retried: {retries or 'none'}")

    info = points.set_index("point_id")[["event_id", "fire_name", "fire_group", "veg_group", "is_control",
                                         "reburn_year", "mgmt_year"]]
    values = values.join(info, on="point_id")
    ok = before_events(values["summer"], values["reburn_year"], values["mgmt_year"])
    controls = values[values["is_control"] & ok]
    burned = values[~values["is_control"] & (values["fire_group"] == "older") & ok
                    & values["summer"].isin(BURNED_SUMMERS)]

    c78 = pair_up(controls[controls["summer"].isin(L78_SUMMERS)], "L7", "L8")
    c78p = c78[c78["summer"].isin(PASS_SUMMERS)].copy()
    c57 = pair_up(controls[controls["summer"].isin(L57_SUMMERS)], "L5", "L7")
    b78 = pair_up(burned, "L7", "L8")
    c78p["third"] = level_bins(c78p["nbr_level"], c78p["veg_group"], 3) + 1
    b78["third"] = level_bins(b78["nbr_level"], b78["veg_group"], 3) + 1

    l8 = values[values["sensor"] == "L8"]
    untouched = all((l8[f"{i}_{v}"].fillna(-9) == l8[f"{i}_raw"].fillna(-9)).all()
                    for i in INDICES for v in ("ols", "rma"))
    in_range = (values[[f"{i}_{v}" for i in INDICES for v in VERSIONS]].abs().le(1)
                | values[[f"{i}_{v}" for i in INDICES for v in VERSIONS]].isna()).all().all()
    print(f"\nChecks: Landsat 8 harmonized values equal raw: {untouched}; every index in -1 to 1: "
          f"{in_range}; smallest clear count in a pair: "
          f"{int(min(p[['clear_older', 'clear_newer']].min().min() for p in (c78, c57, b78)))}")

    tables = []

    def show(name, pairs, keys, title):
        """Print and keep the NBR and NDVI tables; returns the NBR one."""
        print(f"\n{title}")
        out = {}
        for index in INDICES:
            out[index] = summarize(pairs, keys, index)
            tables.append(out[index].assign(table=name, index=index))
            fmt(out[index], keys, index.upper())
        return out["nbr"]

    print("\n" + "=" * 78)
    raw_t = show("controls_l7_l8_2013_2016", c78p, ["veg_group"],
                 "A. Controls, Landsat 7 minus 8, summers 2013 to 2016 (the pass-rule period)"
                 ).set_index("veg_group")
    print("\nPass rule (NBR, OLS; |OLS mean| <= |raw mean| / 2 and < 0.01):")
    verdicts = {}
    for g, r in raw_t.iterrows():
        verdicts[g] = pass_rule(r["mean_raw"], r["mean_ols"])
        print(f"  {g}: raw {r['mean_raw']:+.4f}, OLS {r['mean_ols']:+.4f} "
              f"(|OLS| / |raw| = {abs(r['mean_ols']) / abs(r['mean_raw']):.2f}) -> "
              f"{'PASS' if verdicts[g] else 'FAIL'};  reported only, RMA {r['mean_rma']:+.4f} "
              f"-> would {'pass' if pass_rule(r['mean_raw'], r['mean_rma']) else 'fail'}")
    overall = all(verdicts.values())
    print(f"  CHECK {'PASSES' if overall else 'FAILS'} (both vegetation groups must pass)")

    show("controls_l7_l8_by_year", c78, ["veg_group", "summer"],
         "B. Controls, Landsat 7 minus 8, by year (2017 to 2021 reported only, not counted)")
    show("controls_l7_l8_by_third", c78p, ["veg_group", "third"],
         "C. Controls, Landsat 7 minus 8, 2013 to 2016, by third of NBR level within vegetation group")
    show("controls_l5_l7", c57, ["veg_group"],
         "D. Controls, Landsat 5 minus 7, summers 1999 to 2011 (both harmonized alike)")
    show("burned_l7_l8", b78, ["veg_group"],
         "E. Burned points of the older fires, Landsat 7 minus 8, 2013 to 2016 (reported only)")
    show("burned_l7_l8_by_year", b78, ["veg_group", "summer"], "E2. Burned, by year")
    show("burned_l7_l8_by_third", b78, ["veg_group", "third"], "E3. Burned, by third of NBR level")

    both = pd.concat([c78p.assign(surface="control"), b78.assign(surface="burned")], ignore_index=True)
    fifths = level_table(both, 5)
    fit = level_fit(both)
    tables += [fifths.assign(table="fifths_controls_and_burned", index="nbr"),
               fit.assign(table="level_fit_controls_and_burned", index="nbr")]
    print("\nF. Controls and burned together, 2013 to 2016, by fifth of NBR level (pooled): "
          "Landsat 7 minus 8 and Landsat 7 over 8")
    cols = ["bin", "n", "level_low", "level_high", "mean_level"] + [
        f"{s}_{v}" for v in VERSIONS for s in ("mean_diff", "mean_ratio", "ratio_of_means")] + ["newer_at_or_below_0"]
    print(fifths[cols].round(4).to_string(index=False))
    print("Line fitted to difference against level (all pairs):")
    print(fit.round(5).to_string(index=False))

    pd.concat(tables, ignore_index=True).to_csv(TABLES_CSV, index=False)
    print(f"\nWrote {VALUES_CSV.relative_to(ROOT)} and {TABLES_CSV.relative_to(ROOT)}; "
          f"{(time.time() - started) / 60:.1f} min in all")


if __name__ == "__main__":
    main(reuse_values="--reuse-values" in sys.argv[1:])
