"""Write the frozen values of the 36 fires for the external test (docs/freeze.md),
once, from the main warehouse and the saved results, which it only reads.

Writes calibration/frozen/ (pooling.csv, common_bars.csv, censoring_model.csv,
censoring_caps.csv, fires_36.csv, settings.json, manifest.json) and copies
the three saved model fits to data/frozen/model/. Before writing the
manifest it checks that the frozen copies give back what is stored:
  the NBR censoring weights of all 36 fires, recomputed from the frozen
    coefficients and caps on the main warehouse, equal ipcw_weights.parquet;
  the binned thresholds of all 36 fires, recomputed with the frozen pooling,
    equal int_thresholds_binned, and the one-per-fire thresholds equal
    int_thresholds;
  the common bars equal robustness_thresholds.csv and the second round's
    equal-weight table;
  the full-precision NDVI band lines equal calibration/band_maps.csv within
    1e-15 (it is printed to 16 decimal places), and the corrected medians of all 36 fires,
    recomputed from them on the stored scenes, equal the stored file.
The manifest records the SHA-256 of every frozen file and of every file of
the input layers a run reads (data/external/, the FACTS code table).

Usage: .venv/bin/python external_test/freeze_export.py
"""
import json
import shutil
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "sql", "model", "extract", "external_test"):
    sys.path.insert(0, str(ROOT / sub))
import frozen_pipeline as fp  # noqa: E402
import intermediate_models as im  # noqa: E402
import ipcw  # noqa: E402
import recovery_models as rm  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
RESULTS = ROOT / "data" / "results_v2"
FINAL_FIT = RESULTS / "model" / "final_fit"
FIT_FILES = ("final_fit.joblib", "final_fit_numbers.csv", "final_fit_recipe.json",
             "final_fit_logistic_x.joblib", "final_fit_logistic_x_numbers.csv", "final_fit_logistic_x_recipe.json",
             "final_fit_hgb_mono.joblib", "final_fit_hgb_mono_recipe.json")
LAYERS = ("mtbs_ca", "ca_boundary", "frap", "facts", "ownership", "padus")
TRACKED_INPUTS = ("calibration/nbr_l7_to_l8.csv", "calibration/band_maps.csv")
BINS = ("1-5", "6-10", "11-15", "16+")


def pooling_table(con):
    binned = con.execute("""
        SELECT DISTINCT idx, bin, veg_group, tau_pool, sigma2_between FROM int_thresholds_binned ORDER BY ALL
    """).df()
    single = con.execute("""
        SELECT DISTINCT idx, 'all' AS bin, veg_group, tau_pool, sigma2_between FROM int_thresholds ORDER BY ALL
    """).df()
    t = pd.concat([binned, single], ignore_index=True)
    if t.duplicated(["idx", "bin", "veg_group"]).any():
        raise SystemExit("a pool or sigma2_between is not unique within an index, bin and vegetation group")
    return t


def common_bars():
    r = pd.read_csv(RESULTS / "robustness_thresholds.csv", float_precision="round_trip")
    r = r[(r["variant"] == "common_threshold") & (r["idx"] == "nbr")].set_index("bin")["tau"]
    e = pd.read_csv(RESULTS / "followup2" / "a_h4_common_bar_equal_fire_weight.csv", float_precision="round_trip")
    within = e[e["bar"].str.startswith("equal weight per fire, control")].iloc[0]
    equal = e[e["bar"].str.startswith("equal weight per fire, every")].iloc[0]
    return pd.DataFrame({"bin": list(BINS), "control_weights": [r[b] for b in BINS],
                         "equal_weight_per_fire": [within[f"bar_{b}"] for b in BINS],
                         "equal_weight_per_fire_equal_within": [equal[f"bar_{b}"] for b in BINS]})


def censoring_tables(stored):
    coef = pd.read_csv(RESULTS / "ipcw_coefficients.csv", float_precision="round_trip")
    coef = coef[(coef["idx"] == "nbr") & (coef["lam"] == ipcw.LAMBDA)][["model", "term", "coef"]]
    raw = stored.loc[stored["idx"] == "nbr", "weight_raw"].to_numpy()
    lo, hi = np.percentile(raw, list(ipcw.TRIM))
    return coef.reset_index(drop=True), pd.DataFrame([{"idx": "nbr", "trim_lo": lo, "trim_hi": hi,
                                                       "percentiles": f"{ipcw.TRIM[0]} and {ipcw.TRIM[1]}"}])


def check_censoring(con, frozen, stored):
    mine, new = fp.censoring_weights(con, frozen)
    s = stored[stored["idx"] == "nbr"].sort_values(["point_id", "rel_year"]).reset_index(drop=True)
    m = mine.sort_values(["point_id", "rel_year"]).reset_index(drop=True)
    same_keys = s[["point_id", "rel_year"]].equals(m[["point_id", "rel_year"]])
    raw_gap = float(np.max(np.abs(s["weight_raw"].to_numpy() - m["weight_raw"].to_numpy()))) if same_keys else np.inf
    gap = float(np.max(np.abs(s["weight"].to_numpy() - m["weight"].to_numpy()))) if same_keys else np.inf
    exact = same_keys and np.array_equal(s["weight"].to_numpy(), m["weight"].to_numpy()) \
        and np.array_equal(s["weight_raw"].to_numpy(), m["weight_raw"].to_numpy())
    return {"rows": len(m), "new_fires": new, "same_rows": bool(same_keys), "largest_gap_weight": gap,
            "largest_gap_weight_raw": raw_gap, "bit_for_bit": bool(exact)}


def check_pooling(con, frozen_table):
    block = con.execute("SELECT DISTINCT block_size_m FROM int_block_size").fetchall()[0][0]
    fires = con.execute("SELECT event_id FROM stg_fires ORDER BY event_id").df()["event_id"].tolist()
    got = rm.binned_thresholds(rm.load_control_ri(con, block), fires, frozen=frozen_table)
    stored = con.execute("SELECT * FROM int_thresholds_binned").df()
    keys = ["event_id", "idx", "bin"]
    a = got.sort_values(keys).reset_index(drop=True)
    b = stored.sort_values(keys).reset_index(drop=True)[a.columns]
    cols = ["tau_f", "se_f", "w_f", "tau_pool", "sigma2_between", "tau_pooled"]
    binned = {c: bool(np.array_equal(a[c].to_numpy(), b[c].to_numpy())) for c in cols}
    # the one threshold per fire, as sql/intermediate_models.py computes it
    points = im.load_kept_points(con)
    weights = con.execute("SELECT event_id, point_id, weight FROM int_control_weights").df()
    ri = con.execute("SELECT * FROM int_point_year_ri").df()
    _, detail = im.fit_thresholds(ri, weights, im.to_albers(points), block, im.load_veg_groups(con), frozen_table)
    single_stored = con.execute("SELECT * FROM int_thresholds").df()
    k2 = ["event_id", "idx"]
    c = detail.sort_values(k2).reset_index(drop=True)
    d = single_stored.sort_values(k2).reset_index(drop=True)
    single = {col: bool(np.array_equal(c[col].to_numpy(), d[col].to_numpy())) for col in
              ["tau_f", "se_f", "w_f", "tau_pool", "sigma2_between", "tau_hat_f"]}
    return {"block_size_m": block, "binned_rows": len(a), "binned_equal": binned, "single_rows": len(c),
            "single_equal": single}


def band_lines():
    """The adopted lines at full precision from the calibration run's own
    coefficients, checked against the tracked file's 16 digits."""
    maps = pd.read_csv(ROOT / "calibration" / "band_maps.csv", float_precision="round_trip")
    candidate = maps["candidate"].unique()
    if len(candidate) != 1:
        raise SystemExit("calibration/band_maps.csv holds more than one candidate")
    coef = pd.read_csv(RESULTS / "band_calibration" / f"{candidate[0]}_coefficients.csv", float_precision="round_trip")
    lines = coef[["link", "group", "band", "a", "b", "c", "d"]].assign(candidate=candidate[0], normalized=False)
    m = lines.merge(maps, on=["link", "group", "band"], suffixes=("", "_tracked"), validate="one_to_one")
    gap = max(float((m[k] - m[f"{k}_tracked"]).abs().max()) for k in "abcd")
    if len(m) != len(maps) or not gap <= 1e-15:
        raise SystemExit(f"the calibration run's lines differ from calibration/band_maps.csv by {gap:.3g}, "
                         "beyond the tracked file's printed precision")
    print(f"band lines: full precision against calibration/band_maps.csv, largest gap {gap:.3g}")
    return lines


def check_corrected(lines):
    sys.path.insert(0, str(ROOT / "extract"))
    import band_calibration as bc
    stored = pd.read_parquet(ROOT / "data" / "raw" / "corrected" / "point_summer_corrected.parquet")
    lk = bc.lines_from_coefficients(lines)
    maps = bc.satellite_maps(lk["l5_to_l7"], lk["l7_to_l8"], bc.by_group(lines["candidate"].iloc[0]))
    points = pd.read_csv(ROOT / "data" / "raw" / "points.csv", usecols=["point_id", "veg_group"])
    again = bc.corrected_medians(bc.scene_source(False), points, maps).assign(candidate=lines["candidate"].iloc[0])
    keys = ["point_id", "summer"]
    a = stored.sort_values(keys).reset_index(drop=True)[sorted(stored.columns)]
    b = again.sort_values(keys).reset_index(drop=True)[sorted(again.columns)]
    return {"rows": len(b), "bit_for_bit": bool(a.equals(b))}


def layer_files():
    files = []
    for layer in LAYERS:
        files += [p for p in sorted((ROOT / "data" / "external" / layer).rglob("*")) if p.is_file()]
    return files + [ROOT / "data" / "interim" / "facts_management_codes.csv"]


def main():
    fp.FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    fp.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires = con.execute("SELECT event_id, fire_name, veg_group, fire_group, cluster_id FROM stg_fires ORDER BY event_id").df()
    pooling = pooling_table(con)
    bars = common_bars()
    stored_w = pd.read_parquet(RESULTS / "ipcw_weights.parquet")
    coef, caps = censoring_tables(stored_w)
    lines = band_lines()
    rows_at_risk = pd.read_csv(RESULTS / "ipcw_summary.csv")
    rows_at_risk = int(rows_at_risk[(rows_at_risk["idx"] == "nbr") & (rows_at_risk["lam"] == ipcw.LAMBDA)]["rows_at_risk"].iloc[0])
    block = con.execute("SELECT DISTINCT block_size_m FROM int_block_size").fetchall()
    if len(block) != 1:
        raise SystemExit("int_block_size holds more than one block size")
    import joblib
    cutoffs = joblib.load(FINAL_FIT / "final_fit.joblib")["cutoffs"]
    settings = {
        "written_from": {"warehouse": str(WAREHOUSE.relative_to(ROOT)), "results": str(RESULTS.relative_to(ROOT))},
        "block_size_m": float(block[0][0]),
        "label_cutoffs": {g: float(c["chosen"]) for g, c in cutoffs.items()},
        "label": "slow = year-3 recovery index (NBR) below the vegetation group's chosen cutoff",
        "censoring_lambda": ipcw.LAMBDA,
        "censoring_design_rows": rows_at_risk,
        "threshold_quantile": im.QUANTILE, "year_bins": [list(b) for b in im.YEAR_BINS],
        "screens": {"nbr_low_mean_of_6_summers_below": 0.10, "nbr_baseline_summer_at_or_below": 0.0,
                    "read_by_the_nbr_screens": "original NBR (nbr_raw)", "ndvi_screens": "the corrected NDVI",
                    "source": "sql/staging/stg_point_screen.sql"},
        "seed": 42, "wild_bootstrap_draws": {"family": 9999, "other": 999},
        "models": list(fp.MODELS),
    }
    pooling.to_csv(fp.POOLING_CSV, index=False, float_format="%.17g")
    bars.to_csv(fp.COMMON_BARS_CSV, index=False, float_format="%.17g")
    coef.to_csv(fp.CENSORING_CSV, index=False, float_format="%.17g")
    caps.to_csv(fp.CAPS_CSV, index=False, float_format="%.17g")
    fires.to_csv(fp.FIRES_36_CSV, index=False)
    lines.to_csv(fp.BAND_LINES_CSV, index=False, float_format="%.17g")
    fp.SETTINGS_JSON.write_text(json.dumps(settings, indent=1) + "\n")
    for name in FIT_FILES:
        shutil.copy2(FINAL_FIT / name, fp.MODEL_DIR / name)

    frozen = fp.load_frozen()
    checks = {"censoring": check_censoring(con, frozen, stored_w),
              "pooling": check_pooling(con, im.read_frozen_pooling(fp.POOLING_CSV))}
    stored_bars = pd.read_csv(RESULTS / "robustness_thresholds.csv", float_precision="round_trip")
    stored_bars = stored_bars[(stored_bars["variant"] == "common_threshold") & (stored_bars["idx"] == "nbr")].set_index("bin")["tau"]
    checks["common_bars"] = {"control_weights_equal_robustness_thresholds": bool(np.array_equal(
        frozen["common_bars"].set_index("bin")["control_weights"].reindex(stored_bars.index).to_numpy(), stored_bars.to_numpy()))}
    checks["fits_copied"] = {n: fp.sha256(fp.MODEL_DIR / n) == fp.sha256(FINAL_FIT / n) for n in FIT_FILES}
    checks["corrected_medians"] = check_corrected(pd.read_csv(fp.BAND_LINES_CSV, float_precision="round_trip"))
    con.close()
    print(json.dumps(checks, indent=1))
    ok = (checks["censoring"]["bit_for_bit"] and all(checks["pooling"]["binned_equal"].values())
          and all(checks["pooling"]["single_equal"].values()) and all(checks["common_bars"].values())
          and all(checks["fits_copied"].values()) and checks["corrected_medians"]["bit_for_bit"])
    if not ok:
        raise SystemExit("STOP: a frozen copy does not give back what is stored; no manifest written")

    files = {}
    for p in sorted(fp.FROZEN_DIR.glob("*")):
        if p.name != "manifest.json":
            files[str(p.relative_to(ROOT))] = fp.sha256(p)
    for rel in TRACKED_INPUTS:
        files[rel] = fp.sha256(ROOT / rel)
    for p in sorted(fp.MODEL_DIR.glob("*")):
        files[str(p.relative_to(ROOT))] = fp.sha256(p)
    for p in layer_files():
        files[str(p.relative_to(ROOT))] = fp.sha256(p)
    sources = {str(p.relative_to(ROOT)): fp.sha256(p) for p in
               [WAREHOUSE, RESULTS / "ipcw_weights.parquet", RESULTS / "ipcw_coefficients.csv",
                RESULTS / "robustness_thresholds.csv", RESULTS / "followup2" / "a_h4_common_bar_equal_fire_weight.csv"]
               + [FINAL_FIT / n for n in FIT_FILES]}
    manifest = {"written": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "checks": checks,
                "sources_read": sources, "files": files}
    fp.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {fp.FROZEN_DIR.relative_to(ROOT)}/ and {fp.MODEL_DIR.relative_to(ROOT)}/; manifest lists {len(files)} files")


if __name__ == "__main__":
    main()
