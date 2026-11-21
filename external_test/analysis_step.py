"""The analysis of a frozen-pipeline run (docs/freeze.md): censoring weights
from the frozen model, H1, H4, the common-bar year-15 comparison and the
scores of the three saved model fits, with no refit.

Run by run_external.py with RESULTS_DIR set to the run's results folder, so
every analysis module reads and writes there and nowhere else.

  censoring   frozen_pipeline.censoring_weights -> ipcw_weights.parquet
  H1          stage 1 (analysis/stage1.fit_main) on the run's fires: severity
              2, 3 and 4 against 1, wild cluster restricted bootstrap (Webb,
              seed 42; 999 draws for 2 and 3, 9,999 for 4) by inference
              cluster; the interval for 4 by test inversion when there are
              at least 3 clusters
  H4          analysis/h4.H4Data and test_h4 on the run's older fires,
              upper and lower bound, with the run's thresholds (each fire's
              own, shrunk toward the frozen pool)
  common bar  H4's sample judged on the first passage, the year-15 summer
              and the mean of years 14 to 16, under each fire's own bar and
              the frozen common bars (control weights; equal weight per fire,
              both readings), as in docs/followup_checks_2_spec.md check a
  scores      the three saved fits' risk and severity alone, scored per fire
              on the labeled points (frozen cutoffs) with weights area x the
              year-3 censoring weight (model/scores.py): recall at each
              budget, AUC, Brier; the mean over fires

Usage: RESULTS_DIR=<run>/results .venv/bin/python external_test/analysis_step.py <run>
"""
import json
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "sql", "model", "extract", "external_test"):
    sys.path.insert(0, str(ROOT / sub))
import frozen_pipeline as fp  # noqa: E402


def write(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    (df.to_parquet(path, index=False) if path.suffix == ".parquet" else df.to_csv(path, index=False))
    print(f"wrote {path.relative_to(ROOT)} ({len(df):,} rows)", flush=True)


def h1(con, results):
    import stage1
    import wild_bootstrap as wb
    df = stage1.load(con)
    X, _, _ = stage1.fit_main(df)
    y, w, cl, cols = df["ri_y3"].to_numpy(), df["weight"].to_numpy(), df["cluster_id"].to_numpy(), list(X.columns)
    G = len(np.unique(cl))
    rows = []
    for term, draws in (("sev2", 999), ("sev3", 999), ("sev4", 9999)):
        r = wb.wcr_test(y, X.to_numpy(), cl, cols.index(term), weights=w, n_draws=draws, seed=42)
        row = {"term": term, "beta": r["beta"], "se_cr1": r["se"], "p_wcr": r["p"], "n_draws": draws, "points": len(df),
               "fires": df["event_id"].nunique(), "clusters": G, "ci_lo": np.nan, "ci_hi": np.nan,
               "interval": "not computed: fewer than 3 clusters" if not fp.interval_possible(G) else ""}
        if term == "sev4" and fp.interval_possible(G):
            row["ci_lo"], row["ci_hi"] = stage1.wcr_interval(y, X.to_numpy(), cl, cols.index(term), weights=w,
                                                             n_draws=draws, seed=42)
            row["interval"] = "test inversion, 95%"
        rows.append(row)
    write(pd.DataFrame(rows), results / "h1.csv")


def h4_rows(d, label, extra):
    import h4
    G = len(np.unique(d["fire"]))
    r = h4.test_h4(d, interval=fp.interval_possible(G))
    return {**label, **r, "clusters": G, **extra,
            "interval": "test inversion, 95%" if fp.interval_possible(G) else "not computed: fewer than 3 clusters"}


def h4_and_common_bar(con, results, frozen):
    import followup_checks as fc
    import followup_checks_2 as f2
    import h4
    import robustness as rb
    from points4c import Points, warehouse_outcomes
    pts = Points(con)
    h = h4.H4Data(pts)
    if not h.sample.any():
        note = pd.DataFrame([{"note": "no older fire in the list: H4 and the year-15 comparison need year 15"}])
        write(note, results / "h4.csv")
        write(note, results / "common_bar_comparison.csv")
        return
    out = pts.outcomes(warehouse_outcomes(con))
    own_all = con.execute("SELECT event_id, idx, bin, tau_pooled FROM int_thresholds_binned").df()
    write(pd.DataFrame([h4_rows(h.build(out, own_all, pts.ipcw, bound), {"bound": bound}, {})
                        for bound in ("upper", "lower")]), results / "h4.csv")

    fires = con.execute("SELECT event_id FROM stg_fires ORDER BY event_id").df()["event_id"].tolist()
    bars = frozen["common_bars"].set_index("bin")

    def common(col):
        return pd.DataFrame([{"event_id": f, "idx": "nbr", "bin": b, "tau_pooled": float(bars.loc[b, col])}
                             for f in fires for b in bars.index])
    versions = {"each fire's own bar": own_all[own_all["idx"] == "nbr"].reset_index(drop=True),
                "common bar, control weights": common("control_weights"),
                "common bar, equal weight per fire": common("equal_weight_per_fire"),
                "common bar, equal weight per fire, every control-summer equal (other reading)":
                    common("equal_weight_per_fire_equal_within")}
    inp = rb.load_inputs(con)
    forest = (pts.df["veg_group"] == "forest").to_numpy(float)
    fire = pts.df["event_id"].to_numpy()
    rows = []
    for name, thr in versions.items():
        o = out if name.startswith("each") else pts.outcomes(rb.recovery(inp, thr, "nbr"))
        rows.append(h4_rows(h.build(o, thr, pts.ipcw, "upper"), {"bar": name, "judged_on": "first passage"},
                            {"weights": "area x censoring weight at the settling summer"}))
        for judged_on, years in (("the year-15 summer", (15,)), ("the mean of years 14 to 16", (14, 15, 16))):
            if pts.W.shape[1] < years[-1]:
                continue
            ri = np.column_stack([pts.ri_at(t) for t in years])
            judged, above = f2.window_state(ri, f2.bars_for_years(thr, fire, years))
            d = fc.state_h4_inputs(pts.older, pts.severity, forest, fire, above, judged, pts.W[:, years[-1] - 1])
            rows.append(h4_rows(d, {"bar": name, "judged_on": judged_on},
                                {"weights": f"area x censoring weight at year {years[-1]}",
                                 "points_judged": int((h.sample & judged).sum())}))
    write(pd.DataFrame(rows), results / "common_bar_comparison.csv")


def scores_step(con, results, frozen):
    import final_fit
    import scores
    from points4c import Points
    pts = Points(con)
    raw = con.execute("""
        SELECT point_id, event_id, veg_group, severity_class, elevation_m, slope_deg, northness, dist_to_edge_m,
               baseline_ndvi, fire_acres, censor_reason_nbr, ri_y3_nbr
        FROM mart_point_recovery ORDER BY point_id
    """).df()
    if not np.array_equal(raw["point_id"].to_numpy(), pts.df["point_id"].to_numpy()):
        raise SystemExit("point order differs between the mart and the shared loader")
    ri3 = pts.ri_at(3)
    if not np.allclose(ri3, raw["ri_y3_nbr"].to_numpy(dtype=float), equal_nan=True, rtol=0, atol=0):
        raise SystemExit("the year-3 index differs between the mart and the shared loader")
    cutoffs = frozen["settings"]["label_cutoffs"]
    labeled, y = fp.labels(ri3, raw["veg_group"], raw["censor_reason_nbr"], cutoffs)
    w = pts.area * pts.ipcw[:, 2]
    if np.any(w[labeled] <= 0):
        raise SystemExit("a labeled point has no year-3 censoring weight")
    risk = {"severity": raw["severity_class"].to_numpy(dtype=float)}
    for m in fp.MODELS:
        saved = final_fit.load(fp.MODEL_DIR, m)
        if {g: c["chosen"] for g, c in saved["cutoffs"].items()} != cutoffs:
            raise SystemExit(f"the saved {m} fit's cutoffs differ from the frozen ones")
        risk[m] = final_fit.risk(saved, raw[final_fit.RAW])
    preds = raw[["point_id", "event_id", "veg_group", "severity_class"]].assign(
        labeled=labeled, slow=y, weight=np.where(labeled, w, 0.0), **{f"risk_{k}": v for k, v in risk.items()})
    write(preds, results / "predictions.parquet")
    by_fire, summary = [], []
    lab = np.flatnonzero(labeled)
    for name, p in risk.items():
        t = scores.fire_table(p[lab], y[lab], w[lab], raw["event_id"].to_numpy()[lab])
        by_fire.append(t.reset_index().assign(model=name))
        summary.append({"model": name, **scores.summarize(t, p[lab], y[lab], w[lab]), "fires": len(t),
                        "labeled_points": len(lab), "slow_points": int(np.nansum(y[lab]))})
    by_fire = pd.concat(by_fire, ignore_index=True)
    summary = pd.DataFrame(summary)
    sev = by_fire[by_fire["model"] == "severity"].set_index("event_id")["recall_20"]
    lead = [{"model": m, "mean_lead_over_severity_recall_20": float(np.nanmean(
        by_fire[by_fire["model"] == m].set_index("event_id")["recall_20"] - sev))} for m in fp.MODELS]
    write(by_fire, results / "scores_by_fire.csv")
    write(summary.merge(pd.DataFrame(lead), on="model", how="left"), results / "scores.csv")


def main(run):
    run = fp.check_out(run)
    results = run / "results"
    if Path(os.environ.get("RESULTS_DIR", "")).resolve() != results:
        raise SystemExit(f"RESULTS_DIR must be {results}")
    frozen = fp.load_frozen()
    con = duckdb.connect(str(run / "warehouse.duckdb"), read_only=True)
    weights, new = fp.censoring_weights(con, frozen)
    write(weights, results / "ipcw_weights.parquet")
    h1(con, results)
    h4_and_common_bar(con, results, frozen)
    scores_step(con, results, frozen)
    con.close()
    (results / "analysis_manifest.json").write_text(json.dumps({
        "fires_new_to_the_censoring_model": new, "frozen_manifest_sha256": fp.sha256(fp.MANIFEST),
        "written": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
