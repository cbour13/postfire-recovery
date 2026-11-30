"""The checks of the NBR sensor correction, the MODIS tests and the four MODIS
diagnostics, rerun on a band candidate's corrected values, and the candidate
judged against the committed list of cells the current index-level correction
passed (sections 5.3 and 5.4 of the amendment to my written plan for the
second round of analysis, kept outside the repository; analysis/passed_cells.py).
No Earth Engine: everything comes from the scene export, the candidate's
corrected point-summer medians, the warehouse and the MODIS series on disk.

  (a) Other years: Landsat 7 and 8 pairs 2017 to 2021 (the calibration's pair
      rules), the Landsat 7 scenes mapped by the candidate's 7 to 8 lines,
      indices per scene, summer medians; gap by year and vegetation group.
      Rule: within 0.005 and not above the raw gap in 2017 to 2019; 2020 and
      2021 reported.
  (b) Freshly burned land: the same pairs on burned points of the 2017 and
      2018 fires in 2018 and 2019, years 1 to 3; gap by group and by fifth of
      level (the lowest fifth is the listed cell).
  (d) Landsat 8 against 9, 2022 to 2026: no map; both normalized for the
      normalized candidates; gap by group (0.005) and fifth (0.01), NBR and
      NDVI.
  MODIS Test 1 (the Landsat-minus-MODIS step at the 2012 to 2013 sensor
      switch) and Test 2 (the Landsat 5 share), both in extract/modis_check.py,
      and the four diagnostics (analysis/modis_diagnostics.py), for NBR and
      NDVI, with the Landsat
      means over kept controls (natural and valid that summer) taken from the
      candidate's corrected medians; raw means from the stored values.
  The list: each listed cell's statistic for the candidate, its excess beyond
      the cell's limit (analysis/passed_cells.excess) and the verdict (at most
      one miss of at most 0.001, set before any band fit).
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import band_calibration as bc  # noqa: E402
import harmonization_check as hc  # noqa: E402
import modis_check as mc  # noqa: E402
import modis_diagnostics as md  # noqa: E402
import nbr_checks as nk  # noqa: E402
import passed_cells as pc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECK_A_YEARS = (2017, 2018, 2019, 2020, 2021)
CHECK_B_IGNITIONS, CHECK_B_SUMMERS, CHECK_B_YEARS = (2017, 2018), (2018, 2019), (1, 2, 3)
CHECK_D_YEARS = (2022, 2026)
MODIS_SUMMERS = range(2001, 2020)


# ------------------------------------------------------------------ gaps and tables
def with_gaps(pairs):
    p = pairs.copy()
    for v in bc.INDICES:
        p[f"gap_{v}"] = p[f"{v}_older"] - p[f"{v}_newer"]
        p[f"raw_{v}"] = p[f"{v}_older_raw"] - p[f"{v}_newer"] if f"{v}_older_raw" in p else p[f"gap_{v}"]
        p[f"fifth_{v}"] = hc.level_bins((p[f"{v}_older"] + p[f"{v}_newer"]) / 2, np.zeros(len(p)), 5) + 1
    return p


def freshly_burned(pairs, rel):
    """Burned points of the 2017 and 2018 fires in 2018 and 2019, years 1 to 3."""
    p = pairs.merge(rel, on=["point_id", "summer"], how="left", validate="one_to_one")
    return p[~p["is_control"] & p["ignition_year"].isin(CHECK_B_IGNITIONS) & p["summer"].isin(CHECK_B_SUMMERS)
             & p["rel_year"].isin(CHECK_B_YEARS)].reset_index(drop=True)


def check_a_tables(pairs):
    p = with_gaps(pairs)
    cols = [c for v in bc.INDICES for c in (f"raw_{v}", f"gap_{v}")]
    return nk.table_by(p, ["summer", "veg_group"], cols)


def check_b_tables(pairs):
    p = with_gaps(pairs)
    cols = [c for v in bc.INDICES for c in (f"raw_{v}", f"gap_{v}")]
    groups = nk.table_by(p, ["veg_group"], cols) if len(p) else pd.DataFrame()
    fifths = nk.table_by(p, ["fifth_nbr"], cols).rename(columns={"fifth_nbr": "fifth"}) if len(p) else pd.DataFrame()
    return groups, fifths


def check_d_tables(pairs):
    p = with_gaps(pairs)
    cols = [f"gap_{v}" for v in bc.INDICES]
    groups = nk.table_by(p, ["veg_group"], cols)
    fifths = nk.table_by(p, ["fifth_nbr"], cols).rename(columns={"fifth_nbr": "fifth"})
    return groups, fifths


# ------------------------------------------------------------------ MODIS side
def landsat_means_from_medians(medians, summers, controls, never_disturbed):
    """Per fire and summer: means over kept controls natural and valid that
    summer of the stored raw NBR, the candidate's corrected NBR, the stored
    NDVI and the corrected NDVI, Landsat 5's share and the control count.
    summers: point_id, summer, valid, is_natural, nbr_raw, ndvi_stored, n_l5,
    clear_scenes; controls: point_id, event_id, is_control, keep, reburn_year,
    mgmt_year."""
    c = controls[controls["is_control"] & controls["keep"]]
    if never_disturbed:
        c = c[c["reburn_year"].isna() & c["mgmt_year"].isna()]
    s = summers[summers["valid"] & summers["is_natural"]]
    m = (s.merge(c[["point_id", "event_id"]], on="point_id", validate="many_to_one")
         .merge(medians[["point_id", "summer", "nbr_bandmap", "ndvi_bandmap"]], on=["point_id", "summer"],
                how="left", validate="one_to_one"))
    g = m.groupby(["event_id", "summer"], as_index=False)
    out = g.agg(landsat_nbr_raw=("nbr_raw", "mean"), landsat_nbr_corrected=("nbr_bandmap", "mean"),
                landsat_ndvi_stored=("ndvi_stored", "mean"), landsat_ndvi_corrected=("ndvi_bandmap", "mean"),
                n_l5=("n_l5", "sum"), clear=("clear_scenes", "sum"), n_controls=("point_id", "size"))
    out["l5_share"] = out["n_l5"] / out["clear"]
    return out.drop(columns=["n_l5", "clear"])


def modis_frame(series, landsat, fires, rain, index):
    before = "landsat_nbr_raw" if index == "nbr" else "landsat_ndvi_stored"
    after = "landsat_nbr_corrected" if index == "nbr" else "landsat_ndvi_corrected"
    frame = (series.merge(landsat, on=["event_id", "summer"], how="inner", validate="one_to_one")
             .merge(fires, on="event_id", validate="many_to_one"))
    frame["d_raw"] = frame[before] - frame[f"modis_{index}"]
    frame["d_corrected"] = frame[after] - frame[f"modis_{index}"]
    frame = frame.dropna(subset=["d_raw", "d_corrected"]).sort_values(["event_id", "summer"]).reset_index(drop=True)
    return md.with_water_year_rain(frame, rain)


def modis_and_diagnostics(frame, index, controls_label):
    tests = pd.concat([mc.step_tests(frame, "d_raw"), mc.step_tests(frame, "d_corrected")], ignore_index=True)
    l5 = pd.DataFrame([mc.l5_share_test(frame, "d_raw"), mc.l5_share_test(frame, "d_corrected")])
    diag1 = md.step_table(md.without_summers(frame, md.DROUGHT_SUMMERS), mc.step_design, "without_drought_years")
    diag2 = md.step_table(frame, md.rain_step_design, "rain_control")
    diag3 = md.rain_table(frame, "rain_within_windows")
    out = {"tests": tests, "l5": l5, "diag1": diag1, "diag2": diag2, "diag3": diag3}
    return {k: v.assign(index=index, controls=controls_label) for k, v in out.items()}


# ------------------------------------------------------------------ the list
def judge(cells, statistics):
    """Each listed cell's excess beyond its limit for a candidate; NaN (a
    failure) when the candidate has no statistic for the cell."""
    rows = []
    for _, c in cells.iterrows():
        s = statistics.get(c["cell"])
        if s is None:
            rows.append({**c.to_dict(), "value": np.nan, "excess": np.nan})
            continue
        e = pc.excess(c["limit_kind"], s.get("value"), c["limit"], raw_abs=s.get("raw_abs"),
                      ci90=s.get("ci90", (None, None)), scaled=s.get("scaled"), flagged=s.get("flagged"))
        rows.append({**c.to_dict(), "value": s.get("value"), "excess": e})
    return pd.DataFrame(rows)


def list_result(judged):
    if judged["excess"].isna().any():
        return False, {c: float("nan") for c in judged.loc[judged["excess"].isna(), "cell"]}
    return pc.list_verdict(judged.set_index("cell")["excess"])


def cell_statistics(result, a_table, b_groups, b_fifths, d_groups, d_fifths, modis_nbr):
    """The candidate's statistic for every kind of listed cell (NBR, the
    Landsat 7 to 8 link)."""
    stats = {}
    t = result["tables"]
    for tag in ("T1", "T2"):
        for _, r in t[("l7_to_l8", tag, "nbr", "group")].iterrows():
            stats[f"{tag}|{r['veg_group']}"] = {"value": r["gap_nbr_mean"], "raw_abs": abs(r["raw_nbr_mean"])}
    for _, r in t[("l7_to_l8", "T1", "nbr", "years")].iterrows():
        stats[f"T3|{r['veg_group']}|{r['years_bin']}"] = {"value": r["gap_nbr_mean"], "raw_abs": abs(r["raw_nbr_mean"])}
    for _, r in t[("l7_to_l8", "T1", "nbr", "fifth")].iterrows():
        stats[f"T4|fifth={int(r['fifth'])}"] = {"value": r["gap_nbr_mean"]}
    for _, r in a_table.iterrows():
        stats[f"a|{int(r['summer'])}|{r['veg_group']}"] = {"value": r["gap_nbr_mean"], "raw_abs": abs(r["raw_nbr_mean"])}
    for _, r in b_groups.iterrows():
        stats[f"b|{r['veg_group']}"] = {"value": r["gap_nbr_mean"], "raw_abs": abs(r["raw_nbr_mean"])}
    for _, r in b_fifths.iterrows():
        stats[f"b_fifth|fifth={int(r['fifth'])}"] = {"value": r["gap_nbr_mean"]}
    for _, r in d_groups.iterrows():
        stats[f"d|{r['veg_group']}"] = {"value": r["gap_nbr_mean"]}
    for _, r in d_fifths.iterrows():
        stats[f"d_fifth|fifth={int(r['fifth'])}"] = {"value": r["gap_nbr_mean"]}
    reg = modis_nbr["registered"]
    for _, r in reg["tests"][reg["tests"]["difference"] == "d_corrected"].iterrows():
        stats[f"modis1|{r['sample']}|trend={bool(r['trend'])}"] = {"value": r["step"], "ci90": (r["ci90_lo"], r["ci90_hi"])}
    l5 = reg["l5"][reg["l5"]["difference"] == "d_corrected"].iloc[0]
    stats["modis2|corrected"] = {"value": l5["scaled_0_3"], "scaled": l5["scaled_0_3"], "flagged": bool(l5["flagged"])}
    for name in ("diag1", "diag2"):
        for label, tables in modis_nbr.items():
            d = tables[name]
            for _, r in d[d["difference"] == "d_corrected"].iterrows():
                stats[f"{name}|{label}|{r['sample']}|trend={bool(r['trend'])}"] = {"value": r["step"], "ci90": (r["ci90_lo"], r["ci90_hi"])}
    return stats


# ------------------------------------------------------------------ orchestration
def run_all(candidate, medians, result, con, info, rel, out_folder):
    """Everything above for one candidate; writes the tables and returns the
    list verdict with the misses."""
    source = bc.scene_source(bc.is_normalized(candidate))
    grouped = bc.by_group(candidate)
    lines78 = result["lines"]["l7_to_l8"]
    maps78 = {g: {"L7": lines78[g]} for g in lines78}
    duck = duckdb.connect()
    duck.register("info_frame", info)

    # (a) and (b): Landsat 7 mapped against Landsat 8, 2017 to 2021.
    medians_78 = duck.execute(bc.index_medians_sql(source, ("L7", "L8"), CHECK_A_YEARS[0], CHECK_A_YEARS[-1])).df()
    pairs_78 = bc.pairs_from_medians(medians_78, "L7", "L8", info)
    l7 = bc.older_scenes_for(duck, source, pairs_78, "L7")
    mapped = bc.mapped_index_medians(l7, maps78).reset_index()
    for v in bc.INDICES:
        pairs_78[f"{v}_older_raw"] = pairs_78[f"{v}_older"]
    pairs_78 = pairs_78.drop(columns=[f"{v}_older" for v in bc.INDICES]).merge(
        mapped[["point_id", "summer"] + list(bc.INDICES)].rename(columns={v: f"{v}_older" for v in bc.INDICES}),
        on=["point_id", "summer"], validate="one_to_one")
    a_table = check_a_tables(pairs_78)
    b_groups, b_fifths = check_b_tables(freshly_burned(pairs_78, rel))

    # (d): Landsat 8 against 9, 2022 to 2026.
    medians_89 = duck.execute(bc.index_medians_sql(source, ("L8", "L9"), *CHECK_D_YEARS)).df()
    pairs_89 = bc.pairs_from_medians(medians_89, "L8", "L9", info)
    d_groups, d_fifths = check_d_tables(pairs_89)
    duck.close()

    # MODIS tests and diagnostics for NBR and NDVI, both control sets.
    # Stored values straight from raw_point_summer, so the result does not
    # depend on which correction the warehouse's nbr and ndvi columns carry.
    summers = con.execute(f"""
        SELECT s.point_id, s.summer_year AS summer, s.valid, s.is_natural,
               r.nbr AS nbr_raw, r.ndvi AS ndvi_stored, r.n_l5, r.clear_scenes
        FROM stg_point_summer AS s JOIN raw_point_summer AS r USING (point_id, summer_year)
        WHERE s.summer_year BETWEEN {MODIS_SUMMERS.start} AND {MODIS_SUMMERS.stop - 1}
    """).df()
    fires = con.execute("SELECT event_id, fire_name, fire_group, veg_group, cluster_id FROM stg_fires ORDER BY event_id").df()
    rain = con.execute("SELECT event_id, water_year, rain_pct_normal FROM stg_weather_water_year").df()
    series = md.modis_series(fires)[["event_id", "summer", "n_pixels_ring", "modis_nbr", "modis_ndvi"]]
    modis = {idx: {} for idx in bc.INDICES}
    for label, never in (("registered", False), ("never_disturbed", True)):
        landsat = landsat_means_from_medians(medians, summers, info, never)
        for idx in bc.INDICES:
            frame = modis_frame(series, landsat, fires, rain, idx)
            modis[idx][label] = modis_and_diagnostics(frame, idx, label)

    # Judge against the committed list.
    cells = pd.read_csv(pc.OUT)
    stats = cell_statistics(result, a_table, b_groups, b_fifths, d_groups, d_fifths, modis["nbr"])
    judged = judge(cells, stats)
    passes, misses = list_result(judged)

    out_folder.mkdir(parents=True, exist_ok=True)
    c = candidate
    a_table.to_csv(out_folder / f"{c}_check_a.csv", index=False)
    b_groups.to_csv(out_folder / f"{c}_check_b.csv", index=False)
    b_fifths.to_csv(out_folder / f"{c}_check_b_fifths.csv", index=False)
    d_groups.to_csv(out_folder / f"{c}_check_d.csv", index=False)
    d_fifths.to_csv(out_folder / f"{c}_check_d_fifths.csv", index=False)
    for idx in bc.INDICES:
        for name in ("tests", "l5", "diag1", "diag2", "diag3"):
            pd.concat([modis[idx][label][name] for label in modis[idx]], ignore_index=True).to_csv(
                out_folder / f"{c}_modis_{name}_{idx}.csv", index=False)
    judged.to_csv(out_folder / f"{c}_passed_cells.csv", index=False)
    return {"list_passes": passes, "misses": misses, "judged": judged, "check_a": a_table, "check_b": b_groups,
            "check_b_fifths": b_fifths, "check_d": d_groups, "check_d_fifths": d_fifths, "modis": modis,
            "n_pairs_a": len(pairs_78), "n_pairs_d": len(pairs_89)}
