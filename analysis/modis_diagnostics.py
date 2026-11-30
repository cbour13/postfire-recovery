"""Four diagnostics on the MODIS end-to-end check of the NBR correction,
specified after the results of the NBR-correction checks were seen, as part
of deciding what to do after those checks (the MODIS check is check (c) of
section 5.2 of the written plan for the second round of analysis, kept
outside the repository). They are not registered tests: the pass rule of 5.2
(c) is printed beside the steps only as a reading, and nothing here chooses a
correction.

Inputs already on disk, no Earth Engine: the MODIS ring series saved by
extract/modis_check.py (data/interim/modis_check/<fire>_series.csv) and the
main warehouse (Landsat means over kept controls; each fire's water-year rain
as a percent of its 1991 to 2020 normal, stg_weather_water_year, where the
water year ending September 30 of year Y holds summer Y).

Test 1 (the step at the 2012 to 2013 sensor switch) as in the NBR-correction
checks (extract/modis_check.py): Landsat minus MODIS per fire and summer on
fire effects, a linear year trend (summer - 2001), an indicator for 2013
onward (the step) and one for 2012; wild cluster bootstrap by inference cluster
(Webb weights, 9,999 draws, seed 42, test-inversion intervals); raw and
corrected, all fires and by vegetation group, with and without the trend.

  1. Without the drought years: Test 1 with summers 2013 to 2016 left out, so
     the step compares 2001 to 2011 (2012 keeps its own indicator) with 2017
     to 2019.
  2. Controlling for rain: Test 1 on all years 2001 to 2019 with rain per 10
     points of normal as one more column.
  3. Rain where no satellite changes: within 2013 to 2019 (Landsat 8 only;
     the stored data hold no Landsat 7 scene after 2012) and within 2001 to
     2011, the difference on fire effects, the linear year trend and rain per
     10 points; the rain coefficient with the same intervals.
  4. Each of 1 to 3 twice: with the registered Landsat means (kept controls
     natural and valid that summer, as in the NBR-correction checks) and with
     the means over kept controls that are never disturbed (no reburn, no
     management), a set fixed over time like the MODIS ring.

Run from the project folder:
    .venv/bin/python -I analysis/modis_diagnostics.py
Writes data/results_v2/nbr_checks/post_phase2_diagnostics/: series_<controls>.csv,
diag1_without_drought_years.csv, diag2_rain_control.csv,
diag3_rain_within_windows.csv, report.txt and manifest.json.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "extract"))
import modis_check as mc  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
PHASE2_SERIES = mc.OUT / "modis_series_nbr.csv"
OUT = mc.OUT / "post_phase2_diagnostics"
SPECIFIED = "specified on 2026-11-12 after the Phase 2 results were seen (Q8, option iv); not a registered test"

DROUGHT_SUMMERS = (2013, 2014, 2015, 2016)
WINDOWS = {"2001_2011": (2001, 2011), "2013_2019_landsat8": (2013, 2019)}
CONTROL_SETS = ("registered", "never_disturbed")
DIFFERENCES = ("d_raw", "d_corrected")


# ------------------------------------------------------------------ pure parts
def without_summers(frame, summers):
    return frame[~frame["summer"].isin(list(summers))].copy()


def in_window(frame, window):
    lo, hi = window
    return frame[frame["summer"].between(lo, hi)].copy()


def with_water_year_rain(frame, rain):
    """Summer Y takes the fire's percent of normal for water year Y. A
    fire-summer without a rain row stops the run; nothing is interpolated."""
    r = rain.rename(columns={"water_year": "summer"})[["event_id", "summer", "rain_pct_normal"]]
    out = frame.merge(r, on=["event_id", "summer"], how="left", validate="one_to_one")
    missing = out[out["rain_pct_normal"].isna()]
    if len(missing):
        pairs = [f"{e} {s}" for e, s in zip(missing["event_id"], missing["summer"])]
        raise ValueError(f"no water-year rain for {len(missing)} fire-summer(s): {pairs[:5]}")
    return out


def rain_step_design(frame, trend=True):
    X = mc.step_design(frame, trend)
    X["rain10"] = (frame["rain_pct_normal"] / 10).astype(float).to_numpy()
    return X


def rain_window_design(frame):
    X = mc.fire_dummies(frame)
    X["trend"] = (frame["summer"] - mc.FIRST_YEAR).astype(float).to_numpy()
    X["rain10"] = (frame["rain_pct_normal"] / 10).astype(float).to_numpy()
    return X


def ols(y, X):
    beta, *_ = np.linalg.lstsq(np.asarray(X, dtype=float), np.asarray(y, dtype=float), rcond=None)
    return beta


# ------------------------------------------------------------------ Landsat side
def landsat_means(con, never_disturbed):
    """Per fire and summer, the mean over kept controls that are natural and
    valid that summer (the registered set, as extract/modis_check.py) or,
    with never_disturbed, only over those with no reburn and no management
    on record, so the same points enter every summer."""
    fixed = "AND p.reburn_year IS NULL AND p.mgmt_year IS NULL" if never_disturbed else ""
    return con.execute(f"""
        SELECT p.event_id, s.summer_year AS summer,
               avg(s.nbr_raw) AS landsat_nbr_raw, avg(s.nbr) AS landsat_nbr_corrected,
               sum(s.n_l5) * 1.0 / sum(s.clear_scenes) AS l5_share,
               count(*) AS n_controls
        FROM stg_point_summer AS s
        JOIN stg_points AS p USING (point_id)
        JOIN stg_point_screen AS k USING (point_id)
        WHERE p.is_control AND k.keep AND s.valid AND s.is_natural {fixed}
          AND s.summer_year BETWEEN {mc.SUMMERS.start} AND {mc.SUMMERS.stop - 1}
        GROUP BY p.event_id, s.summer_year
        ORDER BY p.event_id, s.summer_year
    """).df()


# ------------------------------------------------------------------ one coefficient
def term_test(y, X, cluster, term):
    """Estimate, CR1 standard error, wild cluster bootstrap p-value and the
    90% and 95% test-inversion intervals for one column of X."""
    import stage1
    import wild_bootstrap as wb
    j = list(X.columns).index(term)
    M = X.to_numpy(dtype=float)
    out = wb.wcr_test(y, M, cluster, j, n_draws=mc.N_DRAWS, seed=mc.SEED)
    ci90 = stage1.wcr_interval(y, M, cluster, j, n_draws=mc.N_DRAWS, seed=mc.SEED, level=0.90)
    ci95 = stage1.wcr_interval(y, M, cluster, j, n_draws=mc.N_DRAWS, seed=mc.SEED, level=0.95)
    return {"est": out["beta"], "se_cr1": out["se"], "p_wcr": out["p"], "ci90_lo": ci90[0], "ci90_hi": ci90[1],
            "ci95_lo": ci95[0], "ci95_hi": ci95[1], "n": len(y), "clusters": len(np.unique(cluster)),
            "n_draws": mc.N_DRAWS}


def samples(frame):
    return [("all", frame)] + [(g, s) for g, s in frame.groupby("veg_group")]


def step_table(frame, design, label):
    """Test 1's table (as modis_check.step_tests) with a given design: raw and
    corrected, all fires and by group, with and without the trend. With a
    rain column in the design its coefficient and CR1 SE are added."""
    rows = []
    for column in DIFFERENCES:
        for sample, part in samples(frame):
            part = part.reset_index(drop=True)
            y, cl = part[column].to_numpy(dtype=float), part["cluster_id"].to_numpy()
            for trend in (True, False):
                X = design(part, trend)
                t = term_test(y, X, cl, "post2013")
                row = {"diagnostic": label, "difference": column, "sample": sample, "trend": trend,
                       "step": t.pop("est"), **t}
                row["verdict"] = mc.step_verdict(row["step"], (row["ci90_lo"], row["ci90_hi"]),
                                                 (row["ci95_lo"], row["ci95_hi"]))
                if "rain10" in X:
                    import wild_bootstrap as wb
                    r = wb.wcr_test(y, X.to_numpy(dtype=float), cl, list(X.columns).index("rain10"),
                                    n_draws=mc.N_DRAWS, seed=mc.SEED)
                    row["rain10_coef"], row["rain10_se_cr1"] = r["beta"], r["se"]
                rows.append(row)
    return pd.DataFrame(rows)


def rain_table(frame, label):
    """Diagnostic 3: the rain coefficient within each window, raw and
    corrected (identical within 2013 to 2019, where nothing is mapped), all
    fires and by group."""
    rows = []
    for window, span in WINDOWS.items():
        w = in_window(frame, span)
        for column in DIFFERENCES:
            for sample, part in samples(w):
                part = part.reset_index(drop=True)
                y, cl = part[column].to_numpy(dtype=float), part["cluster_id"].to_numpy()
                t = term_test(y, rain_window_design(part), cl, "rain10")
                rows.append({"diagnostic": label, "window": window, "difference": column, "sample": sample,
                             "rain10_coef": t.pop("est"), **t})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ assembly
def modis_series(fires):
    files = [mc.VALUES_DIR / f"{f}_series.csv" for f in fires["event_id"]]
    missing = [p.name for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"MODIS series missing for {len(missing)} fire(s); extract/modis_check.py must run first: {missing[:3]}")
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def build_frame(series, landsat, fires, rain):
    frame = (series.merge(landsat, on=["event_id", "summer"], how="inner", validate="one_to_one")
             .merge(fires, on="event_id", validate="many_to_one"))
    frame["d_raw"] = frame["landsat_nbr_raw"] - frame["modis_nbr"]
    frame["d_corrected"] = frame["landsat_nbr_corrected"] - frame["modis_nbr"]
    frame = frame.dropna(subset=list(DIFFERENCES)).sort_values(["event_id", "summer"]).reset_index(drop=True)
    return with_water_year_rain(frame, rain)


def same_as_phase2(frame, saved):
    """The registered frame must reproduce the series saved by the NBR-correction
    checks (modis_series_nbr.csv) row for row."""
    a = frame[["event_id", "summer", *DIFFERENCES]].reset_index(drop=True)
    b = saved[["event_id", "summer", *DIFFERENCES]].sort_values(["event_id", "summer"]).reset_index(drop=True)
    if len(a) != len(b) or not (a[["event_id", "summer"]] == b[["event_id", "summer"]]).all().all():
        return False
    return bool(np.allclose(a[list(DIFFERENCES)], b[list(DIFFERENCES)], atol=1e-12, rtol=0))


def fmt(r, est, lo90, hi90, lo95, hi95):
    return (f"{r[est]:+.4f} 90% [{r[lo90]:+.4f}, {r[hi90]:+.4f}] 95% [{r[lo95]:+.4f}, {r[hi95]:+.4f}]")


def report_lines(d1, d2, d3, notes):
    lines = [f"Post-Phase-2 diagnostics of the MODIS check: {SPECIFIED}.",
             "Verdict columns apply the 5.2 (c) reading (90% inside +-0.01 pass; 95% excluding 0 and |step| > 0.01 fail) "
             "to a diagnostic; they decide nothing.", *notes, ""]
    for title, table in (("1. Test 1 without the drought years (2013 to 2016 left out)", d1),
                         ("2. Test 1 with water-year rain per 10 points of normal", d2)):
        lines.append(title)
        for controls, part in table.groupby("controls", sort=False):
            lines.append(f"  controls = {controls}")
            for _, r in part.iterrows():
                extra = f"  rain10 {r['rain10_coef']:+.4f} (se {r['rain10_se_cr1']:.4f})" if "rain10_coef" in r else ""
                lines.append(f"    {r['difference']:<12} {r['sample']:<10} trend={str(r['trend']):<5} step "
                             f"{fmt(r, 'step', 'ci90_lo', 'ci90_hi', 'ci95_lo', 'ci95_hi')} {r['verdict']}{extra}")
        lines.append("")
    lines.append("3. Landsat minus MODIS on rain per 10 points of normal, within windows with no satellite change "
                 "(fire effects and a linear year trend)")
    for (controls, window), part in d3.groupby(["controls", "window"], sort=False):
        lines.append(f"  controls = {controls}, window = {window}")
        for _, r in part.iterrows():
            lines.append(f"    {r['difference']:<12} {r['sample']:<10} rain10 "
                         f"{fmt(r, 'rain10_coef', 'ci90_lo', 'ci90_hi', 'ci95_lo', 'ci95_hi')} p {r['p_wcr']:.3f} "
                         f"n {r['n']}")
    return lines


def main():
    import duckdb
    import manifest
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, fire_name, fire_group, veg_group, cluster_id FROM stg_fires "
                    "ORDER BY event_id").df()
    rain = con.sql("SELECT event_id, water_year, rain_pct_normal FROM stg_weather_water_year").df()
    landsat = {c: landsat_means(con, never_disturbed=(c == "never_disturbed")) for c in CONTROL_SETS}
    con.close()
    series = modis_series(fires)[["event_id", "summer", "n_pixels_ring", "modis_nbr", "n_nbr"]]

    frames, notes, d1, d2, d3 = {}, [], [], [], []
    for controls in CONTROL_SETS:
        frame = build_frame(series, landsat[controls], fires, rain)
        frames[controls] = frame
        if controls == "registered":
            ok = same_as_phase2(frame, pd.read_csv(PHASE2_SERIES))
            notes.append(f"registered inputs reproduce the Phase 2 series ({len(frame)} fire-summers): {ok}")
            if not ok:
                raise SystemExit("the registered Landsat means no longer reproduce modis_series_nbr.csv; stop")
        notes.append(f"{controls}: {len(frame)} fire-summers, {frame['event_id'].nunique()} fires, "
                     f"controls per fire-summer median {frame['n_controls'].median():.0f}")
        print(notes[-1], flush=True)
        d1.append(step_table(without_summers(frame, DROUGHT_SUMMERS), mc.step_design,
                             "without_drought_years").assign(controls=controls))
        d2.append(step_table(frame, rain_step_design, "rain_control").assign(controls=controls))
        d3.append(rain_table(frame, "rain_within_windows").assign(controls=controls))
        frame.to_csv(OUT / f"series_{controls}.csv", index=False)
    d1, d2, d3 = (pd.concat(t, ignore_index=True) for t in (d1, d2, d3))
    for table in (d1, d2, d3):
        table.insert(0, "controls", table.pop("controls"))
        table["specified"] = SPECIFIED
    d1.to_csv(OUT / "diag1_without_drought_years.csv", index=False)
    d2.to_csv(OUT / "diag2_rain_control.csv", index=False)
    d3.to_csv(OUT / "diag3_rain_within_windows.csv", index=False)
    lines = report_lines(d1, d2, d3, notes)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    manifest.write(OUT, manifest.build(
        {"main": WAREHOUSE},
        {"specified": SPECIFIED, "drought_summers_left_out": list(DROUGHT_SUMMERS), "windows": WINDOWS,
         "rain": "stg_weather_water_year.rain_pct_normal / 10, water year = summer year",
         "never_disturbed": "kept controls with reburn_year and mgmt_year both null",
         "n_draws": mc.N_DRAWS, "seed": mc.SEED, "modis_series": str(mc.VALUES_DIR.relative_to(ROOT))},
        note="Diagnostics on the MODIS check, no Earth Engine; inputs from Phase 2 and the main warehouse."))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
