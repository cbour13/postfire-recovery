"""One robustness row without the seven recent fires that fail the older
fires' written screens: ALAMO, THOMAS, APPLE, RANCH, LAKE, CARR and COUNTY
(docs/without_seven_spec.md, committed first). Exploratory, added after the
results were seen; no pass rule, no adjustment. New code only: nothing
frozen, nothing on the external test's path and no saved result changes.

1. Membership. None of the seven may be in H4's sample (h4.H4Data's own
   rule on the main warehouse), have a post-fire year 15 or later, or have
   a point marked older in the model's saved inputs; otherwise stop.
2. H1, H5 and the rain model without the seven. The seven are dropped as
   robustness check g drops fires (robustness.drop_fires) and the censoring
   weights are refitted on the rest (robustness.censoring_weights, "refit").
   H1: stage 1's severity-4 coefficient at year 3 (robustness.stage1_part),
   Webb p and interval by test inversion, 999 draws, seed 42. H5: stage 2's
   recent coefficient on that fit's fire effects, unweighted, CR2 with
   Bell-McCaffrey df and stage2.fit's t interval. The rain model, versions
   (a) and (g): analysis/rain_model.py's sample, design, fit and bootstrap,
   the seven's point-years left out, the bootstrap called with 999 draws.
   The "with" column is the same code on all 36 fires with the saved weights,
   and must reproduce robustness.csv's main row and the saved rain fits.
3. The model, from the saved held-out scores (calibration_by_fire.csv), no
   refit: a fold's score is the mean over its held-out fires, so leaving out
   the seven's test points leaves them out of that mean. The logistic, the
   interaction logistic and constrained boosting on set A, each minus
   severity alone, overall and in recent shrubland, with the corrected
   resampled t-test (registered ratio 0.2; folds with no fire to average are
   left out). Each recent shrubland fire's own lead. The models, their
   tuning, label cutoffs and censoring models were trained with the seven.
4. One table: each quantity with and without the seven and the difference.

Writes data/results_v2/without_seven/: membership.csv, inference.csv,
rain.csv, model_folds.csv, model.csv, recent_shrubland_by_fire.csv,
table.csv, run_log.txt, manifest.json.
Usage: RESULTS_DIR=data/results_v2 .venv/bin/python analysis/without_seven.py
"""
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "sql", "model"):
    sys.path.insert(0, str(ROOT / sub))
import compare as cp  # noqa: E402  (model/compare.py)
import h4  # noqa: E402
import manifest  # noqa: E402
import rain_model as rm  # noqa: E402
import result_paths  # noqa: E402
import robustness as rb  # noqa: E402
import stage2  # noqa: E402

SEVEN = ("ALAMO", "THOMAS", "APPLE", "RANCH", "LAKE", "CARR", "COUNTY")
N_DRAWS = 999
SEED = 42
MODELS = (("logistic", "A"), ("logistic_x", "A"), ("hgb_mono", "A"))
SEVERITY = ("severity", "-")
GROUP = ("shrubland", "recent")              # (veg_group, fire_group)
V2 = ROOT / "data" / "results_v2"
REPRODUCE_TOL = 1e-9                         # the "with" column against the saved fits
SCORE_TOL = 1e-12                            # fold means against the saved fold scores


def check_close(a, b, tol, what):
    """Stop unless a and b are both finite and within tol."""
    if not (np.isfinite(a) and np.isfinite(b)) or abs(a - b) > tol:
        raise SystemExit(f"STOP: {what}: {a!r} against {b!r} (tolerance {tol})")


# ------------------------------------------------------------- 1. membership

def membership(fires, last, h4_fires, model_older_fires, names=SEVEN):
    """One row per named fire: its fire group, its last post-fire year (last:
    event_id -> year), whether it is in H4's sample or has points marked
    older in the model's inputs, and ok when it is recent, ends before year
    15 and is in neither."""
    rows = []
    for name in names:
        r = fires[fires["fire_name"] == name]
        if len(r) != 1:
            raise SystemExit(f"STOP: fire {name} found {len(r)} times")
        ev, group = r["event_id"].iloc[0], r["fire_group"].iloc[0]
        year = int(last[ev])
        in_h4, older = ev in h4_fires, ev in model_older_fires
        rows.append({"fire_name": name, "event_id": ev, "fire_group": group, "last_post_fire_year": year,
                     "before_year_15": year < h4.HORIZON, "in_h4_sample": in_h4, "older_in_model_inputs": older,
                     "ok": group == "recent" and year < h4.HORIZON and not in_h4 and not older})
    return pd.DataFrame(rows)


def check_membership(table):
    bad = table.loc[~table["ok"], "fire_name"].tolist()
    if bad:
        raise SystemExit(f"STOP: in H4's sample or a year-15 result: {bad}")


# ------------------------------------------- 2. H1, H5 and the rain model

def stage_rows(inp, weights, n_draws=N_DRAWS):
    """H1 and H5 for one set of inputs and censoring weights (point_id,
    rel_year, weight), through the robustness table's own code."""
    pts = rb.VariantPoints(inp.points, inp.summers, "nbr", weights)
    s1, effects = rb.stage1_part(inp, pts, n_draws, n_draws, True)
    s2 = rb.stage2_part(inp, effects)
    fires = inp.fires.merge(effects, on="event_id", validate="one_to_one").sort_values("event_id", ignore_index=True)
    t = stage2.fit("H5", fires["fire_effect"].to_numpy(), stage2.design(fires), fires["cluster_id"].to_numpy())
    r = t[t["term"] == "recent"].iloc[0]
    check_close(r["beta"], s2["M4_recent"], 1e-12, "H5 from stage2.fit against robustness.stage2_part")
    check_close(r["p"], s2["M4_recent_p"], 1e-12, "H5's p from stage2.fit against robustness.stage2_part")
    n = {"fires": inp.fires["event_id"].nunique(), "clusters": inp.fires["cluster_id"].nunique()}
    return {"H1": {"value": s1["M1_sev4"], "lo": s1["M1_sev4_lo"], "hi": s1["M1_sev4_hi"], "p": s1["M1_sev4_p"],
                   "points": s1["n_points_stage1"], "n_draws": n_draws, **n},
            "H5": {"value": r["beta"], "lo": r["ci_lo"], "hi": r["ci_hi"], "p": r["p"], "se": r["se_cr2"],
                   "df": r["df_bm"], "points": len(fires), **n}}


def rain_frame(s, weights, drop_ids, wy):
    """The rain model's point-years (rain_model.point_years) without the
    fires in drop_ids, with w = area weight x the censoring weight at t and
    the fire-wide weather."""
    py = rm.point_years(s)
    py = py[~py["event_id"].isin(set(drop_ids))].reset_index(drop=True)
    py = rm.add_weights(py, weights)
    return rm.add_weather(py, wy, "firewide")


def rain_terms(f, X, terms, n_draws=N_DRAWS, seed=SEED):
    """rain_model._rows with the bootstrap's draws as an argument: the change
    in the index on X, weights w, by inference cluster; the listed terms'
    estimates, cluster SEs, Webb p and interval by test inversion."""
    cols = list(X.columns)
    Xn, y, w = X.to_numpy(dtype=float), f["d_ri"].to_numpy(dtype=float), f["w"].to_numpy(dtype=float)
    if np.linalg.matrix_rank(Xn) < Xn.shape[1]:
        raise ValueError("a measure is an exact combination of the indicators")
    cluster = f["cluster_id"].to_numpy()
    beta = rm.wls(y, Xn, w)
    V = rm.cluster_variance(y, Xn, w, cluster)
    rows = []
    for term in terms:
        j = cols.index(term)
        boot = rm.wcr_test_and_interval(y, Xn, cluster, j, w, n_draws=n_draws, seed=seed)
        if not np.isclose(boot["beta"], beta[j]) or not np.isclose(boot["se"], np.sqrt(V[j, j])):
            raise ValueError("the bootstrap's estimate or standard error disagrees with the fit")
        rows.append({"term": term, "estimate": beta[j], "se_cluster": np.sqrt(V[j, j]), "p_wcr": boot["p"],
                     "ci_lo": boot["ci_lo"], "ci_hi": boot["ci_hi"], "n_draws": n_draws, "point_years": len(f),
                     "points": f["point_id"].nunique(), "fires": f["event_id"].nunique(),
                     "clusters": f["cluster_id"].nunique()})
    return rows


def rain_version(f, version, n_draws=N_DRAWS):
    """Version a (percent of normal and the temperature anomaly) or g (the
    forest and shrubland slopes, their difference and the temperature
    anomaly), as rain_model.fit_version builds them."""
    if version == "a":
        X = rm.design(f, ["pct"])
        rows = rain_terms(f, X, [rm.measure_column(f, "pct")[0], "temp_anomaly"], n_draws)
    elif version == "g":
        slopes = rm.design(f, ["pct"], by_group="slopes")
        gaps = rm.design(f, ["pct"], by_group="difference")
        slope_terms = [c for c in slopes.columns if "|" in c and c.split("|")[0] not in ("fire", "ysf", "sev", "cal")]
        gap_terms = [c for c in gaps.columns if "_minus_" in c]
        rows = rain_terms(f, slopes, slope_terms + ["temp_anomaly"], n_draws)
        rows[len(slope_terms):len(slope_terms)] = rain_terms(f, gaps, gap_terms, n_draws)
        est = {r["term"]: r["estimate"] for r in rows}
        for term in gap_terms:
            name, part = term.split("|")
            other = part.split("_minus_")[0]
            if not np.isclose(est[f"{name}|{other}"] - est[f"{name}|{rm.REFERENCE_GROUP}"], est[term], rtol=0, atol=1e-9):
                raise ValueError("the two forms of the rain by group model disagree")
    else:
        raise ValueError(f"unknown version {version}")
    return [{"version": version, **r} for r in rows]


# ------------------------------------------------------------- 3. the model

def fold_means(B, drop=(), group=None):
    """folds x (model, set): the mean held-out fire score in each fold, over
    the fires not named in drop and, with group = (veg_group, fire_group),
    only that group's fires. Every fold and (model, set) of B is kept; a fold
    with no fire to average is NaN."""
    folds = pd.MultiIndex.from_frame(B[["repeat", "fold"]].drop_duplicates().sort_values(["repeat", "fold"]))
    cols = pd.MultiIndex.from_frame(B[["model", "set"]].drop_duplicates())
    d = B[~B["fire_name"].isin(drop)]
    if group is not None:
        d = d[(d["veg_group"] == group[0]) & (d["fire_group"] == group[1])]
    if d.empty:
        return pd.DataFrame(np.nan, index=folds, columns=cols)
    W = d.groupby(["repeat", "fold", "model", "set"])["score"].mean().unstack(["model", "set"])
    return W.reindex(index=folds, columns=cols)


def versus_severity(W, models, ratio):
    """Per model: the folds where both scores exist, the mean lead over
    severity and the corrected resampled t-test (compare.corrected_ttest)."""
    sev = W[SEVERITY]
    rows = []
    for m, s in models:
        col = W[(m, s)]
        d = (col - sev).dropna()
        t = cp.corrected_ttest(d.to_numpy(), ratio)
        rows.append({"model": m, "set": s, "folds": len(d), "model_mean": float(col[d.index].mean()),
                     "severity_mean": float(sev[d.index].mean()), "lead": t["mean"], "se": t["se"], "t": t["t"],
                     "df": t["df"], "p": t["p"], "ci_lo": t["ci_low"], "ci_hi": t["ci_high"]})
    return pd.DataFrame(rows)


def fire_leads(B, models, group, seven=SEVEN):
    """Each fire of the group: severity's score and each model's averaged
    over the repeats, the model minus severity, and whether it is one of the
    seven."""
    d = B[(B["veg_group"] == group[0]) & (B["fire_group"] == group[1])]
    per = d.groupby(["event_id", "fire_name", "model", "set"])["score"].mean().unstack(["model", "set"])
    reps = d[(d["model"] == SEVERITY[0]) & (d["set"] == SEVERITY[1])].groupby(["event_id", "fire_name"])["repeat"].nunique()
    out = pd.DataFrame({"repeats": reps, "severity": per[SEVERITY]})
    for m, s in models:
        out[f"{m}_score"] = per[(m, s)]
        out[f"{m}_lead"] = per[(m, s)] - per[SEVERITY]
    out = out.reset_index()
    out["one_of_the_seven"] = out["fire_name"].isin(seven)
    return out.sort_values("fire_name", ignore_index=True)


# ------------------------------------------------------------- 4. the table

def table_row(quantity, term, with_, without, saved=None):
    """One row of the table: each side's value, interval, p, fires and
    clusters, and the difference, without minus with. saved: the registered
    or main value at 9,999 draws, where there is one."""
    row = {"quantity": quantity, "term": term}
    for side, v in (("with", with_), ("without", without)):
        row.update({f"{side}_{k}": v.get(k, np.nan) for k in ("value", "lo", "hi", "p", "fires", "clusters")})
    row["difference"] = without["value"] - with_["value"]
    for k in ("value", "lo", "hi", "p"):
        row[f"saved_9999_{k}"] = (saved or {}).get(k, np.nan)
    return row


# ------------------------------------------------------------------ the run

def main():
    if rb.RESULTS != V2 or rm.RESULTS != V2:
        raise SystemExit("this row belongs to the v2 results: set RESULTS_DIR=data/results_v2")
    out = V2 / "without_seven"
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(line):
        print(line, flush=True)
        log.append(line)

    start = time.perf_counter()
    con = duckdb.connect(str(rb.WAREHOUSE), read_only=True)
    inp = rb.load_inputs(con)
    last = dict(con.execute("""SELECT r.event_id, max(y.rel_year) FROM mart_point_year AS y
                               JOIN mart_point_recovery AS r USING (point_id) GROUP BY 1""").fetchall())
    s = rm.load_point_summers(con)
    con.close()
    seven_ids = inp.fires.loc[inp.fires["fire_name"].isin(SEVEN), "event_id"].tolist()
    if len(seven_ids) != len(SEVEN):
        raise SystemExit("STOP: the seven fires are not all in the warehouse")
    ipcw_saved = pd.read_parquet(V2 / "ipcw_weights.parquet")
    saved = rb.censoring_weights(inp, rb.MAIN)

    # 1. membership
    pts = rb.VariantPoints(inp.points, inp.summers, "nbr", saved)
    sample = h4.H4Data(pts).sample
    h4_fires = set(pts.df.loc[sample, "event_id"])
    common = pickle.load(open(V2 / "model" / "common.pkl", "rb"))
    older_fires = set(np.asarray(common["fire"])[np.asarray(common["older"], dtype=bool)])
    members = membership(inp.fires, last, h4_fires, older_fires)
    members.to_csv(out / "membership.csv", index=False)
    say(f"H4's sample: {int(sample.sum())} points in {len(h4_fires)} fires; the model's inputs mark "
        f"{len(older_fires)} fires older")
    say(members.to_string(index=False))
    check_membership(members)

    # 2. H1 and H5
    variant = rb.Variant("without seven", "without_seven", "without " + ", ".join(SEVEN),
                         prepare=lambda i, c: rb.drop_fires(i, SEVEN), weights="refit", parts=("M1", "M4"))
    inp7 = rb.drop_fires(inp, SEVEN)
    refit7 = rb.censoring_weights(inp7, variant)
    refit36 = rb.censoring_weights(inp, replace(variant, prepare=None))
    both = saved.merge(refit36, on=["point_id", "rel_year"], how="outer", suffixes=("_saved", "_refit"), indicator=True)
    unmatched = int((both["_merge"] != "both").sum())
    gap36 = float((both["weight_saved"] - both["weight_refit"]).abs().max())
    say(f"censoring model refitted on all 36 fires against the saved weights: {len(saved):,} rows, "
        f"{unmatched} unmatched, largest gap {gap36:.2e}")
    with_inf = stage_rows(inp, saved)
    without_inf = stage_rows(inp7, refit7)
    main_row = pd.read_csv(V2 / "robustness.csv").set_index("variant").loc["main"]
    for key, col in (("value", "M1_sev4"), ("lo", "M1_sev4_lo"), ("hi", "M1_sev4_hi"), ("p", "M1_sev4_p")):
        check_close(with_inf["H1"][key], main_row[col], REPRODUCE_TOL, f"H1 {key} against robustness.csv's main row")
    for key, col in (("value", "M4_recent"), ("p", "M4_recent_p")):
        check_close(with_inf["H5"][key], main_row[col], REPRODUCE_TOL, f"H5 {key} against robustness.csv's main row")
    say("H1 and H5 with all 36 fires reproduce robustness.csv's main row")
    inference = pd.DataFrame([{"quantity": q, "side": side, **res[q]} for side, res in
                              (("with", with_inf), ("without", without_inf)) for q in ("H1", "H5")])
    inference.to_csv(out / "inference.csv", index=False)

    # 2c. the rain model
    wy = pd.read_csv(V2 / "rain" / "weather_water_year.csv")
    frames = {"with": rain_frame(s, ipcw_saved, (), wy),
              "without": rain_frame(s, refit7.assign(idx="nbr"), seven_ids, wy)}
    rain = []
    for side, f in frames.items():
        for version in ("a", "g"):
            t0 = time.perf_counter()
            rain += [{"side": side, **r} for r in rain_version(f, version)]
            say(f"rain ({version}), {side} the seven: {time.perf_counter() - t0:.0f} s")
    rain = pd.DataFrame(rain)
    coef = pd.read_csv(V2 / "rain" / "rain_model_coefficients.csv")
    coef = coef[((coef["version"] == "a") & (coef["label"] == "main: percent of normal")) | (coef["version"] == "g")]
    saved_rain = coef.set_index(["version", "term"])
    for r in rain[rain["side"] == "with"].itertuples():
        ref = saved_rain.loc[(r.version, r.term)]
        check_close(r.estimate, ref["estimate"], REPRODUCE_TOL, f"rain ({r.version}) {r.term} estimate")
        check_close(r.se_cluster, ref["se_cluster"], REPRODUCE_TOL, f"rain ({r.version}) {r.term} cluster SE")
    say("the rain model with all 36 fires reproduces the saved estimates and cluster SEs")
    rain.to_csv(out / "rain.csv", index=False)

    # 3. the model
    m_out = V2 / "model"
    B = pd.read_csv(m_out / "calibration_by_fire.csv")
    keep = list(MODELS) + [SEVERITY]
    B = B[pd.MultiIndex.from_frame(B[["model", "set"]]).isin(keep)].reset_index(drop=True)
    folds = pd.read_csv(m_out / "model_folds.csv")
    n_test = folds.groupby(["repeat", "fold"])["cluster_id"].nunique()
    ratio = cp.cluster_ratio(n_test.to_numpy(), common["n_clusters"])
    check_close(ratio, 0.2, 1e-12, "the registered test-to-train ratio")
    F = pd.read_csv(m_out / "fold_scores.csv")
    F = F[(F["label"] == "main") & (F["scoring"] == "corrected")]
    saved_main = F.pivot_table(index=["repeat", "fold"], columns=["model", "set"], values="main")
    W_all = fold_means(B)
    for c in keep:
        gap = float((W_all[c] - saved_main[c]).abs().max())
        check_close(gap, 0.0, SCORE_TOL, f"fold means of {c} against fold_scores.csv")
    say(f"the per-fire scores reproduce fold_scores.csv's main score in all {len(W_all)} folds of the four models")
    primary = pd.read_csv(m_out / "primary.csv").set_index(["model", "set"])
    cluster_of = folds.drop_duplicates("event_id").set_index("fire_name")["cluster_id"]
    tables = {}
    for scope, group in (("overall", None), ("recent shrubland", GROUP)):
        for side, drop in (("with", ()), ("without", SEVEN)):
            W = fold_means(B, drop=drop, group=group)
            t = versus_severity(W, MODELS, ratio)
            names = B[~B["fire_name"].isin(drop)]
            if group is not None:
                names = names[(names["veg_group"] == group[0]) & (names["fire_group"] == group[1])]
            names = names["fire_name"].unique()
            t.insert(0, "scope", scope)
            t.insert(1, "side", side)
            t["fires"], t["clusters"] = len(names), cluster_of[names].nunique()
            tables[(scope, side)] = (t, W)
    for r in tables[("overall", "with")][0].itertuples():
        check_close(r.lead, primary.loc[(r.model, r.set), "diff"], 1e-12, f"{r.model}'s lead against primary.csv")
    model = pd.concat([t for t, _ in tables.values()], ignore_index=True)
    model.to_csv(out / "model.csv", index=False)
    per_fold = []
    for (scope, side), (_, W) in tables.items():
        for m, st in MODELS:
            per_fold.append(pd.DataFrame({"scope": scope, "side": side, "model": m, "set": st,
                                          "model_score": W[(m, st)], "severity": W[SEVERITY],
                                          "lead": W[(m, st)] - W[SEVERITY]}).reset_index())
    pd.concat(per_fold, ignore_index=True).to_csv(out / "model_folds.csv", index=False)
    leads = fire_leads(B, MODELS, GROUP)
    by_fire = pd.read_csv(m_out / "by_fire.csv").set_index("event_id")
    for m, _ in MODELS:
        gap = float((leads.set_index("event_id")[f"{m}_lead"] - by_fire.loc[leads["event_id"], f"{m}_minus_severity"]).abs().max())
        check_close(gap, 0.0, 1e-12, f"each recent shrubland fire's {m} lead against by_fire.csv")
    leads.to_csv(out / "recent_shrubland_by_fire.csv", index=False)
    say("the model's held-out scores are those of models trained with the seven in their training folds; "
        "only the scoring leaves them out")

    # 4. the table
    hyp = pd.read_csv(V2 / "hypotheses_results.csv").set_index("hypothesis")
    rows = []
    for q, name in (("H1", "H1, stage 1: severity 4 minus 1 at year 3"), ("H5", "H5, stage 2: recent minus older")):
        h = hyp.loc[q]
        rows.append(table_row(name, "sev4" if q == "H1" else "recent", with_inf[q], without_inf[q],
                              {"value": h["estimate"], "lo": h["ci_lo"], "hi": h["ci_hi"], "p": h["p_raw"]}))
    for version, term in (("a", "pct_per10"), ("a", "temp_anomaly"), ("g", "pct_per10|forest"),
                          ("g", "pct_per10|shrubland"), ("g", "pct_per10|shrubland_minus_forest"), ("g", "temp_anomaly")):
        side = {k: rain[(rain["side"] == k) & (rain["version"] == version) & (rain["term"] == term)].iloc[0]
                for k in ("with", "without")}
        v = {k: {"value": r["estimate"], "lo": r["ci_lo"], "hi": r["ci_hi"], "p": r["p_wcr"], "fires": r["fires"],
                 "clusters": r["clusters"]} for k, r in side.items()}
        ref = saved_rain.loc[(version, term)]
        rows.append(table_row(f"rain ({version})", term, v["with"], v["without"],
                              {"value": ref["estimate"], "lo": ref["ci_lo"], "hi": ref["ci_hi"], "p": ref["p_wcr"]}))
    for scope in ("overall", "recent shrubland"):
        for m, st in MODELS:
            v = {}
            for side in ("with", "without"):
                r = tables[(scope, side)][0].set_index("model").loc[m]
                v[side] = {"value": r["lead"], "lo": r["ci_lo"], "hi": r["ci_hi"], "p": r["p"], "fires": r["fires"],
                           "clusters": r["clusters"]}
            rows.append(table_row(f"model lead over severity, {scope}", f"{m} (set {st})", v["with"], v["without"]))
    table = pd.DataFrame(rows)
    table.to_csv(out / "table.csv", index=False)
    say(table[["quantity", "term", "with_value", "without_value", "difference", "without_lo", "without_hi", "without_p"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    say(f"run time {time.perf_counter() - start:.0f} s")
    (out / "run_log.txt").write_text("\n".join(log) + "\n")
    manifest.write(out, manifest.build(
        {"main": rb.WAREHOUSE}, {"seed": SEED, "draws": N_DRAWS, "fires_left_out": list(SEVEN), "ratio": ratio,
                                  "censoring_weights_without": "refitted", "spec": "docs/without_seven_spec.md"},
        note="One exploratory robustness row without the seven recent fires that fail the written screens "
             "(added after the results were seen; docs/without_seven_spec.md)."))


if __name__ == "__main__":
    main()
