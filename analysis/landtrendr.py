"""LandTrendr cross-check of recovery years, point by point (a robustness check).

Fires (decided after the 4D questions): 2 older forest fires and 1 older
shrubland fire, drawn at random with seed 42 before anything is computed
(pick_fires; written to data/results/landtrendr_fires.txt by --pick). Older
fires, because their 16 to 24 post-fire summers show recovery or its
absence; stratified by vegetation, because forest is where NBR's measure is
most in doubt.

Series: per fire, one NBR image per summer from ignition year - 7 through
2026, built as the first-round extraction built them (extract/ndvi_annual.py:
median of clear Landsat scenes June 1 to August 31; Landsat 5 and 7 through
2011, 7 alone in 2012, 8 from 2013, 9 from 2022; QA_PIXEL bits 1 to 4 masked;
unadjusted reflectance). A summer with fewer than 3 clear scenes is masked, as
the warehouse build treats it as a gap. LandTrendr treats increasing values as
disturbance, so the segmented band is -NBR (Earth Engine's algorithm description; the LT-GEE
guide, section 3.1: "NBR must be multiplied by -1 before being segmented").

Settings: maxSegments 6 (required, no default; the value in the LT-GEE
guide's worked example), every other argument at Earth Engine's own default
(SETTINGS). Sensitivity (added after the 4D questions): the shrubland
fire again with recoveryThreshold = 1, which removes the cap on how fast a
fitted recovery may be (the default 0.25 disallows recoveries faster than
about 4 years).

Recovery year (Y2R80): the first post-fire year whose fitted NBR is at or
above 80% of the point's mean fitted NBR over years -3 to -1, the same
summers as our baseline. Masked summers have no column in LandTrendr's
output; their fitted value is interpolated linearly between the neighbouring
observed summers, which is exact because every vertex is an observed summer.

Comparison: kept burned points of the three fires whose natural record runs
to the end of the data (no reburn or management), against our NBR recovery
year (recovery_upper, sql/rules/recovery.sql). Reported per fire: the
Spearman correlation and the median (and quartiles) of LandTrendr minus ours
among points recovered under both, and agreement on "recovered by year 15"
(ours: year15_status recovered_by_15 vs not_recovered_by_15; LandTrendr:
Y2R80 <= 15). Source values (LandTrendr's row 2) are checked against the
warehouse's stored summer NBR.

Writes data/results/landtrendr_fires.txt (--pick), landtrendr_points.csv and
landtrendr_agreement.csv. --summaries (no Earth Engine; reads
landtrendr_points.csv and the warehouse's severity) writes
landtrendr_year1_subset.csv: per fire, the points LandTrendr calls recovered
in year 1 that we call recovered later, and their share at severity 1 or 2
(year1_subset; quoted in docs/findings.md).
--from-saved (no Earth Engine; Part 2 rerun, Nov 11) redoes the comparison
from the saved LandTrendr values in landtrendr_points.csv against the current
warehouse (refresh_ours) and rewrites both files; the source check is left
empty, since it needs LandTrendr's input series.

Corrected inputs (the choice made for the second round's LandTrendr inputs,
applied in the full rerun): the series takes
the warehouse's own NBR correction. With the index-level line as the main NBR
(raw_correction_switches), each summer's median through 2012 becomes
intercept + slope x median before segmentation, and the source check compares
with the warehouse's corrected nbr. The frozen pick of fires and the saved
raw-input run stay in the archive (data/results); when the results folder is
another one (RESULTS_DIR), --from-saved writes the raw-input comparison
beside the corrected run as landtrendr_points_rawinput.csv and
landtrendr_agreement_rawinput.csv.
Usage: .venv/bin/python -I analysis/landtrendr.py --pick   (once, first)
       .venv/bin/python -I analysis/landtrendr.py
       .venv/bin/python -I analysis/landtrendr.py --summaries
       .venv/bin/python -I analysis/landtrendr.py --from-saved

References (docs/references_checked.md):
  Kennedy, R. E., Yang, Z., & Cohen, W. B. (2010). Detecting trends in forest disturbance and
    recovery using yearly Landsat time series: 1. LandTrendr — Temporal segmentation algorithms.
    Remote Sensing of Environment, 114(12), 2897–2910. https://doi.org/10.1016/j.rse.2010.07.008
  Kennedy, R. E., Yang, Z., Gorelick, N., Braaten, J., Cavalcante, L., Cohen, W. B., & Healey,
    S. (2018). Implementation of the LandTrendr algorithm on Google Earth Engine. Remote
    Sensing, 10(5), 691. https://doi.org/10.3390/rs10050691
  Pickell, P. D., Hermosilla, T., Frazier, R. J., Coops, N. C., & Wulder, M. A. (2016). Forest
    recovery trends derived from Landsat time series for North American boreal forests.
    International Journal of Remote Sensing, 37(1), 138–149.
"""
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
FIRES_FILE = result_paths.ARCHIVE / "landtrendr_fires.txt"   # the frozen pick, made before any result
EE_PROJECT = "postfire-recovery-512320"        # extract/ndvi_annual.py
SEED = 42
YEARS_BEFORE = 7
LAST_SUMMER = 2026
MIN_CLEAR = 3
SHARE = 0.8
BASELINE_YEARS = (-3, -2, -1)
HORIZON = 15
CHUNK = 50                      # points per Earth Engine request (200 was "too large")
TILE_SCALE = 4
# Earth Engine's defaults for TemporalSegmentation.LandTrendr (ee.data.getAlgorithms(),
# read Nov 9), with maxSegments set because it has none.
SETTINGS = {"maxSegments": 6, "spikeThreshold": 0.9, "vertexCountOvershoot": 3,
            "preventOneYearRecovery": False, "recoveryThreshold": 0.25, "pvalThreshold": 0.1,
            "bestModelProportion": 0.75, "minObservationsNeeded": 6}
SENSITIVITY = {"recoveryThreshold": 1.0}       # shrubland fire only
SENSORS = {
    "L5": ("LANDSAT/LT05/C02/T1_L2", "SR_B4", "SR_B7"),
    "L7": ("LANDSAT/LE07/C02/T1_L2", "SR_B4", "SR_B7"),
    "L8": ("LANDSAT/LC08/C02/T1_L2", "SR_B5", "SR_B7"),
    "L9": ("LANDSAT/LC09/C02/T1_L2", "SR_B5", "SR_B7"),
}


# ---------------------------------------------------------------- the rules

def pick_fires(fires, seed=SEED):
    """2 older forest fires, then 1 older shrubland fire, drawn without
    replacement from each group's event_ids in sorted order."""
    rng = np.random.default_rng(seed)
    older = fires[fires["fire_group"] == "older"]
    picked = []
    for veg, k in (("forest", 2), ("shrubland", 1)):
        ids = sorted(older.loc[older["veg_group"] == veg, "event_id"])
        picked.extend(rng.choice(ids, size=k, replace=False))
    return older.set_index("event_id").loc[picked].reset_index()


def y2r80(fitted, share=SHARE):
    """fitted: point_id, rel_year, fitted (NBR) for every summer. Per point:
    pre_fitted (mean over BASELINE_YEARS), defined (pre_fitted > 0) and
    y2r80, the first rel_year >= 1 with fitted >= share x pre_fitted (NaN if
    never or undefined). A 1e-12 tolerance absorbs rounding at the target."""
    f = fitted.sort_values(["point_id", "rel_year"])
    pre = (f[f["rel_year"].isin(BASELINE_YEARS)].groupby("point_id")["fitted"].mean()
           .rename("pre_fitted"))
    post = f[f["rel_year"] >= 1].merge(pre, on="point_id")
    hit = post[(post["pre_fitted"] > 0)
               & (post["fitted"] >= share * post["pre_fitted"] - 1e-12)]
    first = hit.groupby("point_id")["rel_year"].min().rename("y2r80")
    out = pre.to_frame().join(first)
    out["defined"] = out["pre_fitted"] > 0
    out.loc[~out["defined"], "y2r80"] = np.nan
    return out.reset_index()[["point_id", "pre_fitted", "defined", "y2r80"]]


def agreement(df, horizon=HORIZON):
    """df: ours_year (NaN if not recovered), lt_year (NaN if never),
    ours_status15 (year15_status). See the module docstring."""
    both = df.dropna(subset=["ours_year", "lt_year"])
    diff = both["lt_year"] - both["ours_year"]
    st = df[df["ours_status15"].isin(["recovered_by_15", "not_recovered_by_15"])]
    ours = (st["ours_status15"] == "recovered_by_15").to_numpy()
    theirs = (st["lt_year"] <= horizon).to_numpy()
    rho = stats.spearmanr(both["ours_year"], both["lt_year"]).statistic if len(both) > 2 else np.nan
    return {"n_points": len(df), "n_both_recovered": len(both), "spearman": float(rho),
            "median_diff": float(diff.median()) if len(both) else np.nan,
            "diff_q25": float(diff.quantile(0.25)) if len(both) else np.nan,
            "diff_q75": float(diff.quantile(0.75)) if len(both) else np.nan,
            "n_status": len(st), "status_agreement": float((ours == theirs).mean()),
            "both_recovered_by_15": int((ours & theirs).sum()),
            "neither_recovered_by_15": int((~ours & ~theirs).sum()),
            "only_ours_by_15": int((ours & ~theirs).sum()),
            "only_landtrendr_by_15": int((~ours & theirs).sum())}


def year1_subset(points, severity):
    """Per fire (main run): points with LandTrendr's recovery in year 1 and
    ours in a later year, how many are severity 1 or 2, and that share.
    points: landtrendr_points.csv rows; severity: point_id -> class."""
    main_run = points[points["run"] == "main"]
    rows = []
    for fire, g in main_run.groupby("fire_name", sort=True):
        sub = g[(g["lt_year"] == 1) & (g["ours_year"] > 1)]
        low = int(sub["point_id"].map(severity).isin([1, 2]).sum())
        rows.append({"fire_name": fire, "n_points": len(sub), "n_severity_1_2": low,
                     "share_severity_1_2": low / len(sub) if len(sub) else np.nan})
    return pd.DataFrame(rows)


def write_summaries():
    import duckdb
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    sev = con.execute("SELECT point_id, severity_class FROM mart_point_recovery").df()
    con.close()
    out = year1_subset(pd.read_csv(RESULTS / "landtrendr_points.csv"),
                       sev.set_index("point_id")["severity_class"])
    out.to_csv(RESULTS / "landtrendr_year1_subset.csv", index=False)
    print(out.to_string(index=False))


def refresh_ours(saved, ours):
    """The comparison redone without Earth Engine (Part 2 rerun, Nov 11).
    saved: landtrendr_points.csv rows; ours: point_id, event_id, recovered_nbr,
    recovery_upper_nbr, year15_status_nbr of the current comparison points (kept
    burned points whose natural record runs to the end of the data). LandTrendr's
    columns come from saved, ours from the current warehouse; a current point
    LandTrendr never saw has no LandTrendr values, as in a fresh run where it
    returned nothing. Returns (points, dropped): dropped counts, per (event_id,
    run), saved points no longer in the comparison set."""
    lt_cols = ["point_id", "pre_fitted", "defined", "lt_year"]
    parts, dropped = [], {}
    for (event_id, run), g in saved.groupby(["event_id", "run"], sort=False):
        cur = ours[ours["event_id"] == event_id].sort_values("point_id")
        res = cur.merge(g[lt_cols], on="point_id", how="left")
        res = res.assign(fire_name=g["fire_name"].iloc[0], veg_group=g["veg_group"].iloc[0], run=run,
                         ours_year=res["recovery_upper_nbr"].where(res["recovered_nbr"].astype(bool)),
                         ours_status15=res["year15_status_nbr"])
        parts.append(res[saved.columns])
        dropped[(event_id, run)] = int((~g["point_id"].isin(cur["point_id"])).sum())
    return pd.concat(parts, ignore_index=True), dropped


def write_from_saved():
    """landtrendr_points.csv and landtrendr_agreement.csv from the saved
    LandTrendr values and the current warehouse (no Earth Engine). The source
    check (LandTrendr's input against stored NBR) needs Earth Engine, so
    source_vs_stored_max_gap and seconds are left empty."""
    import duckdb
    saved = pd.read_csv(result_paths.ARCHIVE / "landtrendr_points.csv").drop(columns="inputs", errors="ignore")
    points_path, agreement_path = saved_run_targets(RESULTS, result_paths.ARCHIVE)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    ours = con.execute("""
        SELECT m.point_id, m.event_id, m.recovered_nbr, m.recovery_upper_nbr, m.year15_status_nbr
        FROM mart_point_recovery AS m JOIN stg_points AS s USING (point_id)
        WHERE s.censor_reason = 'none'
    """).df()
    con.close()
    points, dropped = refresh_ours(saved, ours[ours["event_id"].isin(saved["event_id"])])
    summary = []
    for (event_id, run), res in points.groupby(["event_id", "run"], sort=False):
        a = agreement(res[res["defined"].fillna(False).astype(bool)])
        summary.append({"fire_name": res["fire_name"].iloc[0], "event_id": event_id,
                        "veg_group": res["veg_group"].iloc[0], "run": run, **a,
                        "n_sampled": int(res["pre_fitted"].notna().sum()),
                        "n_undefined": int((~res["defined"].fillna(True).astype(bool)).sum()),
                        "share_ours_recovered": float(res["ours_year"].notna().mean()),
                        "share_lt_recovered": float(res["lt_year"].notna().mean()),
                        "source_vs_stored_max_gap": np.nan, "seconds": np.nan,
                        "n_no_longer_compared": dropped[(event_id, run)]})
        print(summary[-1])
    RESULTS.mkdir(parents=True, exist_ok=True)
    points.assign(inputs="raw (the saved first-round run)").to_csv(points_path, index=False)
    pd.DataFrame(summary).assign(inputs="raw (the saved first-round run)").to_csv(agreement_path, index=False)


def line_value(nbr, summer, line):
    """A summer's NBR under the index-level line (intercept, slope, last
    summer), or unchanged when there is no line or the summer is later."""
    if line is None or summer > line[2]:
        return nbr
    return line[0] + line[1] * nbr


def series_line(con):
    """The line the LandTrendr series takes so that it follows the warehouse's
    NBR: (intercept, slope, last_summer) when the warehouse's NBR is the
    index-level line, None when it is the stored value."""
    correction = con.execute("SELECT nbr_correction FROM raw_correction_switches").fetchone()[0]
    if correction == "none":
        return None
    if correction != "indexmap":
        raise SystemExit("the warehouse's NBR is the band correction; the LandTrendr series cannot follow it")
    intercept, slope, last, on = con.execute("SELECT intercept, slope, last_summer, switch_on FROM raw_nbr_calibration").fetchone()
    return (float(intercept), float(slope), int(last)) if on else None


def saved_run_targets(results, archive):
    """Where --from-saved writes: in place when the results folder is the
    archive (as --from-saved first ran), under _rawinput names beside a new run."""
    if Path(results) == Path(archive):
        return Path(results) / "landtrendr_points.csv", Path(results) / "landtrendr_agreement.csv"
    return Path(results) / "landtrendr_points_rawinput.csv", Path(results) / "landtrendr_agreement_rawinput.csv"


def fill_years(years, fitted, all_years):
    """Fitted values on all_years, linear between the observed years (and
    the first/last observed value outside them, as LandTrendr does)."""
    return np.interp(all_years, years, fitted)


# ------------------------------------------------------------- Earth Engine

def sensors_for(summer):
    if summer <= 2011:
        return ["L5", "L7"]
    if summer == 2012:
        return ["L7"]
    return ["L8", "L9"] if summer >= 2022 else ["L8"]


def summer_nbr(ee, summer, region, line=None):
    """The first-round extraction's summer median NBR (unadjusted bands; with a
    line, the median through its last summer becomes intercept + slope x
    median, the warehouse's index-level correction), masked below MIN_CLEAR
    clear scenes.
    Dated July 15: LandTrendr labels an image dated January 1 00:00 UTC with the
    year before (seen on a test point), so the date sits mid-summer."""
    def scene(image, nir, swir2):
        clear = image.select("QA_PIXEL").bitwiseAnd(0b11110).eq(0)
        red_band = "SR_B4" if nir == "SR_B5" else "SR_B3"
        refl = (image.select([red_band, nir, swir2], ["red", "nir", "swir2"])
                .multiply(0.0000275).add(-0.2).updateMask(clear))
        refl = refl.updateMask(refl.mask().reduce(ee.Reducer.min()))
        return refl.normalizedDifference(["nir", "swir2"]).rename("nbr")
    merged = None
    for s in sensors_for(summer):
        coll, nir, swir2 = SENSORS[s]
        c = (ee.ImageCollection(coll).filterBounds(region)
             .filterDate(f"{summer}-06-01", f"{summer}-09-01")
             .map(lambda im, nir=nir, swir2=swir2: scene(im, nir, swir2)))
        merged = c if merged is None else merged.merge(c)
    empty = ee.Image.constant(0).rename("nbr").updateMask(0)
    med = ee.Image(ee.Algorithms.If(merged.size().gt(0), merged.median(), empty)).select("nbr")
    n = ee.Image(ee.Algorithms.If(merged.size().gt(0), merged.count(), ee.Image.constant(0)))
    if line is not None and summer <= line[2]:
        med = med.multiply(line[1]).add(line[0])
    # toFloat: Earth Engine's LandTrendr wants every image of the series to carry
    # the same band type; the line narrows the declared value range of the
    # summers it touches, which a cast to plain float undoes (values unchanged).
    seg = med.multiply(-1).toFloat().updateMask(n.gte(MIN_CLEAR)).rename("neg_nbr")
    return seg.set("system:time_start", ee.Date.fromYMD(summer, 7, 15).millis())


def run_fire(ee, points, first_summer, settings, line=None):
    """LandTrendr on one fire's points; long table point_id, summer_year,
    source_nbr, fitted_nbr (observed summers only)."""
    region = ee.Geometry.MultiPoint(points[["longitude", "latitude"]].to_numpy().tolist())
    series = ee.ImageCollection([summer_nbr(ee, y, region, line)
                                 for y in range(first_summer, LAST_SUMMER + 1)])
    result = ee.Algorithms.TemporalSegmentation.LandTrendr(timeSeries=series, **settings)
    image = result.select("LandTrendr")
    rows = []
    for start in range(0, len(points), CHUNK):
        part = points.iloc[start:start + CHUNK]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lon, lat]), {"point_id": pid})
                                   for pid, lon, lat in zip(part["point_id"], part["longitude"],
                                                            part["latitude"])])
        for attempt in range(4):
            try:
                feats = image.reduceRegions(fc, ee.Reducer.first(), scale=30,
                                           tileScale=TILE_SCALE).getInfo()["features"]
                break
            except ee.EEException as error:
                if attempt == 3 or not any(w in str(error).lower() for w in
                                           ("internal error", "timed out", "too many concurrent")):
                    raise
                time.sleep(10 * (attempt + 1))
        for feat in feats:
            # A one-band image reduced with Reducer.first() names the output "first".
            arr = feat["properties"].get("first")
            if arr is None:
                continue
            years, source, fitted = (np.asarray(arr[i], dtype=float) for i in range(3))
            rows.append(pd.DataFrame({"point_id": feat["properties"]["point_id"],
                                      "summer_year": years.astype(int),
                                      "source_nbr": -source, "fitted_nbr": -fitted}))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------- main

def write_pick(con):
    fires = con.execute("SELECT event_id, fire_name, veg_group, fire_group, ignition_year "
                        "FROM stg_fires").df()
    picked = pick_fires(fires)
    lines = [
        "LandTrendr cross-check (robustness check 9 of the first analysis): fires and settings.",
        "Written before any LandTrendr result was computed.",
        "",
        "Draw: numpy.random.default_rng(42); rng.choice(sorted older forest event_ids, 2,",
        "replace=False), then rng.choice(sorted older shrubland event_ids, 1).",
        "",
        *[f"{r.veg_group:<10} {r.fire_name} ({r.event_id}, ignition {r.ignition_year})"
          for r in picked.itertuples()],
        "",
        "Settings (ee.Algorithms.TemporalSegmentation.LandTrendr):",
        *[f"  {k} = {v}" for k, v in SETTINGS.items()],
        "  maxSegments has no default; 6 is the LT-GEE guide's worked-example value. The",
        "  others are Earth Engine's defaults. (The LT-GEE guide's Table 3.1 lists",
        "  bestModelProportion 1.25; Earth Engine's default, used here, is 0.75.)",
        f"Sensitivity: the shrubland fire rerun with recoveryThreshold = "
        f"{SENSITIVITY['recoveryThreshold']} (no cap on",
        "  recovery speed; the default 0.25 disallows recoveries faster than about 4 years).",
        "Segmented band: NBR x -1 (LandTrendr treats increases as disturbance).",
        f"Series: one image per summer, ignition year - {YEARS_BEFORE} through {LAST_SUMMER}; "
        "the yearly export's median",
        "  composite (June 1 to August 31, unadjusted NBR, QA_PIXEL bits 1-4 masked);",
        f"  summers with fewer than {MIN_CLEAR} clear scenes masked.",
        f"Recovery year: Y2R80, the first post-fire year with fitted NBR >= {SHARE} x the mean",
        "  fitted NBR over years -3 to -1. Masked summers: fitted value interpolated.",
        "Points: kept burned points whose natural record runs to the end of the data.",
        "Compared with: our NBR recovery year (recovery_upper); Spearman and median",
        "  difference among points recovered under both; agreement on recovered by 15.",
    ]
    FIRES_FILE.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    import duckdb
    import ee
    ee.Initialize(project=EE_PROJECT)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    if not FIRES_FILE.exists():
        raise SystemExit("run with --pick first")
    fires = pick_fires(con.execute("SELECT event_id, fire_name, veg_group, fire_group, "
                                   "ignition_year FROM stg_fires").df())
    written = FIRES_FILE.read_text()
    if not all(e in written for e in fires["event_id"]):
        raise SystemExit(f"{FIRES_FILE.name} does not list the drawn fires")
    line = series_line(con)
    inputs = "raw" if line is None else f"index-level line through {line[2]}"
    stored_column = "nbr_raw" if line is None else "nbr"
    print(f"LandTrendr inputs: {inputs}")

    point_rows, summary = [], []
    for fire in fires.itertuples():
        pts = con.execute("""
            SELECT m.point_id, m.event_id, s.longitude, s.latitude, m.recovered_nbr,
                   m.recovery_upper_nbr, m.year15_status_nbr
            FROM mart_point_recovery AS m JOIN stg_points AS s USING (point_id)
            WHERE m.event_id = ? AND s.censor_reason = 'none'
            ORDER BY m.point_id
        """, [fire.event_id]).df()
        years = con.execute("""
            SELECT DISTINCT y.summer_year, y.rel_year FROM mart_point_year AS y
            WHERE y.event_id = ? AND NOT y.is_control
        """, [fire.event_id]).df().set_index("summer_year")["rel_year"]
        # The source check compares LandTrendr's series with the column it is
        # built to match: the raw NBR, or the warehouse's corrected nbr when the
        # series takes the index-level line.
        stored = con.execute(f"""
            SELECT y.point_id, s.summer_year, s.{stored_column} AS nbr FROM mart_point_year AS y
            JOIN stg_point_summer AS s USING (point_id, summer_year)
            WHERE y.event_id = ? AND NOT y.is_control AND y.valid
        """, [fire.event_id]).df()
        runs = [("main", SETTINGS)]
        if fire.veg_group == "shrubland":
            runs.append(("recovery_threshold_1", {**SETTINGS, **SENSITIVITY}))
        for run, settings in runs:
            start = time.perf_counter()
            lt_rows = run_fire(ee, pts, int(fire.ignition_year) - YEARS_BEFORE, settings, line)
            src = lt_rows.merge(stored, on=["point_id", "summer_year"], how="inner")
            gap = float((src["source_nbr"] - src["nbr"]).abs().max())
            all_years = np.arange(int(fire.ignition_year) - YEARS_BEFORE, LAST_SUMMER + 1)
            filled = []
            for pid, g in lt_rows.groupby("point_id"):
                filled.append(pd.DataFrame({"point_id": pid, "summer_year": all_years,
                                            "fitted": fill_years(g["summer_year"], g["fitted_nbr"],
                                                                 all_years)}))
            filled = pd.concat(filled, ignore_index=True)
            filled["rel_year"] = filled["summer_year"].map(years)
            y = y2r80(filled.dropna(subset=["rel_year"]))
            res = pts.merge(y, on="point_id", how="left")
            res = res.assign(fire_name=fire.fire_name, veg_group=fire.veg_group, run=run,
                             ours_year=res["recovery_upper_nbr"].where(res["recovered_nbr"]),
                             lt_year=res["y2r80"], ours_status15=res["year15_status_nbr"])
            a = agreement(res[res["defined"].fillna(False)])
            summary.append({"fire_name": fire.fire_name, "event_id": fire.event_id,
                            "veg_group": fire.veg_group, "run": run, **a,
                            "n_sampled": int(res["pre_fitted"].notna().sum()),
                            "n_undefined": int((~res["defined"].fillna(True)).sum()),
                            "share_ours_recovered": float(res["ours_year"].notna().mean()),
                            "share_lt_recovered": float(res["lt_year"].notna().mean()),
                            "source_vs_stored_max_gap": gap,
                            "seconds": time.perf_counter() - start})
            point_rows.append(res[["fire_name", "event_id", "veg_group", "run", "point_id",
                                   "ours_year", "ours_status15", "pre_fitted", "defined",
                                   "lt_year"]])
            print(summary[-1])
    con.close()
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(point_rows, ignore_index=True).assign(inputs=inputs).to_csv(RESULTS / "landtrendr_points.csv", index=False)
    pd.DataFrame(summary).assign(inputs=inputs).to_csv(RESULTS / "landtrendr_agreement.csv", index=False)


if __name__ == "__main__":
    if "--pick" in sys.argv:
        import duckdb
        c = duckdb.connect(str(WAREHOUSE), read_only=True)
        if FIRES_FILE.exists():
            raise SystemExit(f"{FIRES_FILE} exists; the fires were drawn already")
        write_pick(c)
    elif "--summaries" in sys.argv:
        write_summaries()
    elif "--from-saved" in sys.argv:
        write_from_saved()
    else:
        main()
