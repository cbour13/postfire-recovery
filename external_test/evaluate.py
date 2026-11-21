"""The external test's evaluation (docs/external_test_spec.md, rules j to p
with their readings; amendment 1, sections 2 and 3; amendment 2). Run once,
after the frozen pipeline's analysis step (external_test/analysis_step.py)
has written the run's results. Nothing is fitted or tuned here.

For the full set of test fires and for the breakdown (the test fires inside
an ecoregion holding one of the 36's fires of their own vegetation group):

  j  The frozen logistic on set A against severity alone: each fire's score
     is the frozen step's (results/scores_by_fire.csv, recall at the 20%
     budget); the lead is the mean over test fires of model minus severity;
     the 95% interval is the 2.5th and 97.5th percentiles over 9,999 draws
     (seed 42) that resample the test clusters with replacement, a drawn
     cluster bringing all its fires; the one-sided p is (1 + draws with a
     lead at or below 0) / (9,999 + 1). Read against +0.061 (the committed
     benchmark) and against +0.034 (the 29-fire validation value). The
     interaction logistic and constrained boosting beside it.
  k  Recent shrubland: the lead over its fires and each fire's own lead.
     Reported only.
  l  H1 and H4 by the registered test: the wild cluster restricted bootstrap
     (Webb, null imposed, 9,999 draws, seed 42) on the test fires' inference
     clusters, one-sided p = the share of bootstrap t at or below the
     observed t, interval by test inversion (at least 3 clusters). Replicates
     if the estimate is negative with p below 0.05.
  m  The common-bar year-15 comparison on the older test fires: the frozen
     common bar pooled with control weights (main) and with equal weight per
     fire (beside), judged on the year-15 summer, with the mean of years 14
     to 16 beside; "consistent" if the interval holds zero.
  n  The model on the actual year-15 outcome, older test fires: the
     validation's outcome score (model/outcome.py, as model/validate_v2.py
     builds its sample). Reported only.
  o  Sensor gaps: external_test/sensor_gaps.py, run before any outcome.
  p  No adjustment across j and l.
A second reported-only breakdown (amendment 3b): the full set without CLOVER,
SESNON and ISLAND. Each fire's score is listed with its number of labeled
points (amendment 3c).

Clusters are rule h's: test fires whose 5 km areas touch form one cluster
(extract/external_candidates.clusters on the saved MTBS perimeters). The
frozen build gives every new fire its own cluster (docs/freeze.md), so H1 is
computed here with rule h's clusters from the same sample and fit; the
frozen step's own-cluster table stays beside it. In the breakdown a cluster
keeps only its fires inside.

Usage: RESULTS_DIR=<run>/results .venv/bin/python external_test/evaluate.py <run>
Writes <run>/results/evaluation/.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "sql", "model", "extract", "external_test"):
    sys.path.insert(0, str(ROOT / sub))

BENCHMARKS = (0.061, 0.034)      # the committed benchmark; the 29-fire validation value (amendment 1, section 3)
ECO36 = {"forest": {"1", "4", "5", "8", "9", "78"}, "shrubland": {"6", "8", "85"}}   # amendment 2
N_DRAWS, SEED = 9999, 42
MAIN_MODEL, MODELS = "logistic", ("logistic", "logistic_x", "hgb_mono")
CANDIDATES_CSV = ROOT / "extract" / "external_candidates.csv"
WITHOUT_THREE = ("CLOVER", "SESNON", "ISLAND")   # amendment 3b: flagged at integrity, before any outcome


# ------------------------------------------------------------------ the rules

def reading(lo, hi, ref):
    """Rule j's pre-set reading of the lead's interval against a reference."""
    if lo > 0:
        size = "smaller than" if hi < ref else "larger than" if lo > ref else "consistent with"
        return f"a gain confirmed, {size} +{ref:.3f}"
    if hi < 0:
        return "contradicts validation"
    if hi >= ref:
        return f"consistent with validation (+{ref:.3f}), but no gain can't be ruled out"
    return f"weaker than validation (+{ref:.3f}), no detectable gain"


def lead(diff):
    """The mean over fires of model minus severity, over fires with a score."""
    d = pd.Series(diff, dtype=float).dropna()
    return float(d.mean()) if len(d) else np.nan


def cluster_sums(diff, cluster):
    """Per cluster: the sum of its fires' leads and the number with a score."""
    d = pd.Series(diff, dtype=float)
    c = pd.Series({f: cluster[f] for f in d.index})
    ids = sorted(set(c))
    sums = np.array([d[c == i].sum(skipna=True) for i in ids], dtype=float)
    counts = np.array([int(d[c == i].notna().sum()) for i in ids])
    return sums, counts, ids


def draw_lead(sums, counts, idx):
    """The lead of one draw of clusters (idx: positions, with replacement)."""
    n = counts[idx].sum()
    return float(sums[idx].sum() / n) if n else np.nan


def lead_interval(diff, cluster, n_draws=N_DRAWS, seed=SEED):
    """The lead, its percentile interval over cluster resamples and the
    one-sided p-value (spec, reading for rule j)."""
    sums, counts, ids = cluster_sums(diff, cluster)
    G = len(ids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_draws, G))
    n = counts[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = np.where(n > 0, sums[idx].sum(axis=1) / n, np.nan)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"lead": lead(diff), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_one_sided": float((1 + np.sum(draws <= 0)) / (n_draws + 1)),
            "fires": int(pd.Series(diff, dtype=float).notna().sum()), "clusters": G,
            "draws_without_a_score": int(np.isnan(draws).sum())}


def one_sided_p(t, t_boot):
    """The share of bootstrap t-statistics at or below the observed one."""
    return float(np.mean(np.asarray(t_boot, dtype=float) <= t))


def replicates(estimate, p_one_sided):
    """Rule l: the same (negative) sign with a one-sided p below 0.05."""
    return bool(estimate < 0 and p_one_sided < 0.05)


def is_inside(veg_group, eco_code, eco36=ECO36):
    """Amendment 2: the fire's ecoregion holds one of the 36's fires of its own vegetation group."""
    return str(eco_code) in eco36[veg_group]


def subset_clusters(cluster, fires):
    """Rule h's clusters among a subset's fires: a member outside is left out."""
    return {f: cluster[f] for f in fires}


# ------------------------------------------------------------- the run's fires

def subsets_for(fires, eco):
    """The full set and the two reported-only breakdowns, name -> event_ids:
    the fires inside an ecoregion of the 36's fires of their own vegetation
    group (amendment 2; eco: event_id -> ecoregion code), and the full set
    without CLOVER, SESNON and ISLAND (amendment 3b)."""
    every = set(fires["event_id"])
    inside = {e for e, g in zip(fires["event_id"], fires["veg_group"]) if is_inside(g, eco[e])}
    rest = set(fires.loc[~fires["fire_name"].isin(WITHOUT_THREE), "event_id"])
    return {"all test fires": every, "inside the 36's ecoregions (amendment 2)": inside,
            "without CLOVER, SESNON and ISLAND (amendment 3)": rest}


def ecoregions(fires):
    """Each fire's ecoregion from the draw's file (extract/external_candidates.csv,
    placed by a point inside its perimeter); ECO36 must be the 36's own there."""
    c = pd.read_csv(CANDIDATES_CSV, dtype={"eco_l3_code": str})
    of36 = c[c["is_one_of_the_36"]]
    found = {g: set(d["eco_l3_code"]) for g, d in of36.groupby("veg_group")}
    if found != ECO36:
        raise SystemExit(f"STOP: the 36's ecoregions by vegetation group are {found}, not amendment 2's")
    eco = c.set_index("event_id")["eco_l3_code"]
    missing = sorted(set(fires["event_id"]) - set(eco.index))
    if missing:
        raise SystemExit(f"STOP: no ecoregion for {missing}")
    return {e: eco[e] for e in fires["event_id"]}


def rule_h_clusters(event_ids):
    import geopandas as gpd
    import external_candidates as xc
    mtbs = xc.repair(gpd.read_file(xc.MTBS_CA).to_crs(xc.CA_ALBERS))
    outline = mtbs.set_index("Event_ID").geometry
    return xc.clusters({e: outline[e] for e in event_ids})


# ------------------------------------------------------------ j and k: scores

def score_rows(by_fire, fires, cluster, subset, name):
    """Rule j and k rows for one subset of fires."""
    sev_rows = by_fire[by_fire["model"] == "severity"].set_index("event_id")
    sev = sev_rows["recall_20"]
    info = fires.set_index("event_id")
    j_rows, k_rows, fire_rows = [], [], []
    for m in MODELS:
        score = by_fire[by_fire["model"] == m].set_index("event_id")["recall_20"]
        diff = (score - sev).reindex(sorted(subset))
        r = lead_interval(diff, subset_clusters(cluster, diff.index))
        row = {"subset": name, "model": m, "main": m == MAIN_MODEL, "severity_mean": float(sev.reindex(diff.index).mean()),
               "model_mean": float(score.reindex(diff.index).mean()), **r}
        for ref in BENCHMARKS:
            row[f"reading_against_{ref:.3f}"] = reading(r["ci_lo"], r["ci_hi"], ref)
        j_rows.append(row)
        rs = [e for e in diff.index if info.loc[e, "veg_group"] == "shrubland" and info.loc[e, "fire_group"] == "recent"]
        d_rs = diff.reindex(rs)
        k_rows.append({"subset": name, "model": m, "fires": int(d_rs.notna().sum()), "lead": lead(d_rs),
                       "fires_ahead": int((d_rs > 0).sum())})
        for e in diff.index:
            fire_rows.append({"subset": name, "model": m, "event_id": e, "fire_name": info.loc[e, "fire_name"],
                              "veg_group": info.loc[e, "veg_group"], "fire_group": info.loc[e, "fire_group"],
                              "cluster": cluster[e], "severity": sev.get(e, np.nan), "score": score.get(e, np.nan),
                              "lead": diff[e],
                              "labeled_points": int(sev_rows["n"].get(e, 0)) if "n" in sev_rows else np.nan,
                              "slow_share": sev_rows["slow_share"].get(e, np.nan) if "slow_share" in sev_rows else np.nan})
    return j_rows, k_rows, fire_rows


# ------------------------------------------------------------------ l: H1, H4

def h1_row(df, cluster, name):
    """H1 on a stage 1 sample (stage1.load) with rule h's clusters."""
    import frozen_pipeline as fp
    import stage1
    import wild_bootstrap as wb
    if df["event_id"].nunique() < 2 or not (df["severity_class"] == 4).any():
        return {"subset": name, "hypothesis": "H1", "note": "not computable: fewer than 2 fires or no severity-4 point"}
    X, _, _ = stage1.fit_main(df)
    y, w, cols = df["ri_y3"].to_numpy(), df["weight"].to_numpy(), list(X.columns)
    cl = df["event_id"].map(cluster).to_numpy()
    G = len(np.unique(cl))
    j = cols.index("sev4")
    r = wb.wcr_test(y, X.to_numpy(), cl, j, weights=w, n_draws=N_DRAWS, seed=SEED)
    p1 = one_sided_p(r["t"], r["t_boot"])
    row = {"subset": name, "hypothesis": "H1", "estimate": r["beta"], "se_cr1": r["se"], "t": r["t"],
           "p_one_sided": p1, "p_two_sided": r["p"], "replicates": replicates(r["beta"], p1), "points": len(df),
           "fires": int(df["event_id"].nunique()), "clusters": G, "ci_lo": np.nan, "ci_hi": np.nan,
           "interval": "not computed: fewer than 3 clusters"}
    if fp.interval_possible(G):
        row["ci_lo"], row["ci_hi"] = stage1.wcr_interval(y, X.to_numpy(), cl, j, weights=w, n_draws=N_DRAWS, seed=SEED)
        row["interval"] = "test inversion, 95%"
    return row


def take(d, keep):
    """An H4 input (h4.H4Data.build's dict) restricted to the points in keep."""
    n = len(d["y"])
    return {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in d.items()}


def h4_row(d, cluster, label):
    """The forest minus shrubland share on one H4 input, with rule h's
    clusters: estimate, one-sided and two-sided p, interval."""
    import frozen_pipeline as fp
    import stage1
    import wild_bootstrap as wb
    f = d["forest"] == 1
    if len(d["y"]) == 0 or f.all() or not f.any():
        return {**label, "note": "not computable: the older test fires here are not both forest and shrubland"}
    X = np.column_stack([np.ones(len(d["y"])), d["forest"]])
    cl = pd.Series(d["fire"]).map(cluster).to_numpy()
    G = len(np.unique(cl))
    r = wb.wcr_test(d["y"], X, cl, 1, weights=d["w"], n_draws=N_DRAWS, seed=SEED)
    p1 = one_sided_p(r["t"], r["t_boot"])
    row = {**label, "estimate": r["beta"], "se_cr1": r["se"], "t": r["t"], "p_one_sided": p1, "p_two_sided": r["p"],
           "forest_share": float((d["w"][f] * d["y"][f]).sum() / d["w"][f].sum()),
           "shrubland_share": float((d["w"][~f] * d["y"][~f]).sum() / d["w"][~f].sum()),
           "points": len(d["y"]), "fires": int(len(np.unique(d["fire"]))), "clusters": G, "ci_lo": np.nan, "ci_hi": np.nan,
           "interval": "not computed: fewer than 3 clusters"}
    if fp.interval_possible(G):
        row["ci_lo"], row["ci_hi"] = stage1.wcr_interval(d["y"], X, cl, 1, weights=d["w"], n_draws=N_DRAWS, seed=SEED)
        row["interval"] = "test inversion, 95%"
        row["interval_holds_zero"] = bool(row["ci_lo"] <= 0 <= row["ci_hi"])
    return row


def h4_inputs(con, frozen):
    """Every H4 input the frozen step tests (analysis_step.h4_and_common_bar,
    the same calls): the registered H4 at both bounds, and H4's sample under
    each bar judged on the first passage, the year-15 summer and the mean of
    years 14 to 16. {(item, bar, judged_on): input}; empty with no older fire."""
    import followup_checks as fc
    import followup_checks_2 as f2
    import h4
    import robustness as rb
    from points4c import Points, warehouse_outcomes
    pts = Points(con)
    h = h4.H4Data(pts)
    if not h.sample.any():
        return {}
    out = pts.outcomes(warehouse_outcomes(con))
    own_all = con.execute("SELECT event_id, idx, bin, tau_pooled FROM int_thresholds_binned").df()
    items = {("H4", "each fire's own bar", f"first passage, {b} bound"): h.build(out, own_all, pts.ipcw, b)
             for b in ("upper", "lower")}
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
    for name, thr in versions.items():
        o = out if name.startswith("each") else pts.outcomes(rb.recovery(inp, thr, "nbr"))
        items[("common bar", name, "first passage")] = h.build(o, thr, pts.ipcw, "upper")
        for judged_on, years in (("the year-15 summer", (15,)), ("the mean of years 14 to 16", (14, 15, 16))):
            if pts.W.shape[1] < years[-1]:
                continue
            ri = np.column_stack([pts.ri_at(t) for t in years])
            judged, above = f2.window_state(ri, f2.bars_for_years(thr, fire, years))
            items[("common bar", name, judged_on)] = fc.state_h4_inputs(pts.older, pts.severity, forest, fire, above,
                                                                        judged, pts.W[:, years[-1] - 1])
    return items


# ------------------------------------------------------------ n: the outcome

def outcome_rows(con, preds, subset, name):
    """The validation's outcome score on the older test fires of a subset
    (model/validate_v2.build_pack's outcome sample, every fire held out)."""
    import outcome as oc
    import scores
    from points4c import Points, warehouse_outcomes
    pts = Points(con)
    if not np.array_equal(pts.df["point_id"].to_numpy(), preds["point_id"].to_numpy()):
        raise SystemExit("STOP: the predictions are not in the shared loader's point order")
    fire = pts.df["event_id"].to_numpy()
    status = pts.outcomes(warehouse_outcomes(con))
    t15 = con.execute("SELECT event_id, tau_pooled FROM int_thresholds_binned WHERE idx = 'nbr' AND bin = '11-15'").df()
    tau15 = pd.Series(fire).map(t15.set_index("event_id")["tau_pooled"]).to_numpy(dtype=float)
    test = np.isin(fire, sorted(subset))
    keep, positive, weight = oc.outcome_sample(status["year15_status"], status["recovery_upper"], pts.ri_at(15), tau15,
                                               pts.obs_code, pts.obs_year, pts.area, pts.ipcw, pts.older, test,
                                               preds["labeled"].to_numpy(dtype=bool))
    if not keep.any():
        return [{"subset": name, "note": "no older test fire with settled labeled points"}]
    tables = {m: scores.fire_table(preds[f"risk_{m}"].to_numpy()[keep], positive[keep], weight[keep], fire[keep])
              for m in ("severity",) + MODELS}
    rows = []
    for m, t in tables.items():
        d = t["recall_20"] - tables["severity"]["recall_20"]
        rows.append({"subset": name, "model": m, "fires": len(t), "points": int(keep.sum()),
                     "not_recovered_points": int(positive[keep].sum()), "recall_20": float(np.nanmean(t["recall_20"])),
                     "auc_within": float(np.nanmean(t["auc"])) if t["auc"].notna().any() else np.nan,
                     "lead_over_severity": float(np.nanmean(d)) if m != "severity" else np.nan,
                     "fires_ahead": int((d > 0).sum()) if m != "severity" else np.nan})
    return rows


# ------------------------------------------------------------------ the run

def main(run):
    import duckdb
    import frozen_pipeline as fp
    import stage1
    run = fp.check_out(run)
    results = run / "results"
    if Path(os.environ.get("RESULTS_DIR", "")).resolve() != results:
        raise SystemExit(f"RESULTS_DIR must be {results}")
    frozen = fp.load_frozen()
    fires = pd.read_csv(run / "fires.csv")
    cluster = rule_h_clusters(fires["event_id"].tolist())
    subsets = subsets_for(fires, ecoregions(fires))
    con = duckdb.connect(str(run / "warehouse.duckdb"), read_only=True)
    by_fire = pd.read_csv(results / "scores_by_fire.csv")
    preds = pd.read_parquet(results / "predictions.parquet")
    stage = stage1.load(con)
    inputs = h4_inputs(con, frozen)
    out = {k: [] for k in ("j", "k", "fires", "l", "m", "n")}
    for name, subset in subsets.items():
        j, k, f = score_rows(by_fire, fires, cluster, subset, name)
        out["j"] += j
        out["k"] += k
        out["fires"] += f
        out["l"].append(h1_row(stage[stage["event_id"].isin(subset)].reset_index(drop=True), cluster, name))
        for (item, bar, judged_on), d in inputs.items():
            row = h4_row(take(d, np.isin(d["fire"], sorted(subset))), cluster,
                         {"subset": name, "bar": bar, "judged_on": judged_on})
            if item == "H4":
                if "estimate" in row:
                    row["replicates"] = replicates(row["estimate"], row["p_one_sided"])
                out["l"].append({"hypothesis": "H4", **row})
            else:
                out["m"].append(row)
        out["n"] += outcome_rows(con, preds, subset, name)
    con.close()

    # The frozen step's own tables must agree where they overlap (same sample and fit).
    checks = {}
    frozen_h1 = pd.read_csv(results / "h1.csv").set_index("term").loc["sev4"]
    checks["H1 estimate against the frozen step"] = abs(out["l"][0].get("estimate", np.nan) - frozen_h1["beta"])
    frozen_scores = pd.read_csv(results / "scores.csv").set_index("model")
    checks["main lead against the frozen step"] = abs(out["j"][0]["lead"]
                                                      - frozen_scores.loc[MAIN_MODEL, "mean_lead_over_severity_recall_20"])
    h4_path = results / "h4.csv"
    if inputs:
        frozen_h4 = pd.read_csv(h4_path).set_index("bound").loc["upper"]
        mine = next(r for r in out["l"] if r.get("hypothesis") == "H4" and r["judged_on"].endswith("upper bound"))
        checks["H4 estimate against the frozen step"] = abs(mine.get("estimate", np.nan) - frozen_h4["estimate"])
    bad = {k: v for k, v in checks.items() if not v <= 1e-12}
    folder = results / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    names = {"j": "j_lead.csv", "k": "k_recent_shrubland.csv", "fires": "j_by_fire.csv", "l": "l_h1_h4.csv",
             "m": "m_common_bar.csv", "n": "n_outcome.csv"}
    tables = {}
    for key, file in names.items():
        tables[key] = pd.DataFrame(out[key])
        tables[key].to_csv(folder / file, index=False)
    (folder / "evaluation.json").write_text(json.dumps({
        "fires": fires["event_id"].tolist(), "subsets": {k: sorted(v) for k, v in subsets.items()}, "clusters": cluster, "benchmarks": list(BENCHMARKS),
        "draws": N_DRAWS, "seed": SEED, "checks_against_the_frozen_step": checks,
        "written": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n")
    pd.set_option("display.width", 250)
    for key in ("j", "k", "l", "m", "n", "fires"):
        print(f"\n== {names[key]}")
        print(tables[key].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nchecks against the frozen step:", checks)
    if bad:
        raise SystemExit(f"STOP: the evaluation disagrees with the frozen step: {bad}")


if __name__ == "__main__":
    main(sys.argv[1])
