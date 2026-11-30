"""The final fit (docs/model_spec.md, section 12.1; section 5.6, item 6, of my
written plan for the second round of analysis, kept outside the repository):
the chosen model fitted on all 36 fires and saved with its preprocessing and
cutoffs. The logistic regression on feature set A was chosen after the model
validation, as the registered one-standard-error rule picks.

What is fitted. Logistic regression on set A, unpenalized, standardized, on
every labeled point of all 36 fires, with weights area x the year-3
censoring weight rescaled to mean 1: the registered "logistic" of
model/fit.py, the same code every fold used. The labels are the full-data
label step (model/label_engine.LabelEngine.full), which equals the fold's
label step run on all 36 fires.

What is saved, in the model's output folder under final_fit/:
  final_fit.joblib        the fitted model with its columns, the recipe that
                          makes each column from a point's raw values, the
                          label cutoffs and the counts
  final_fit_numbers.csv   the intercept and, per column, the mean and
                          standard deviation used to standardize it and its
                          coefficient, so a prediction can be computed by
                          hand (predict_by_hand)
  final_fit_recipe.json   the columns, the recipe and the cutoffs as text
  manifest.json           commit, package versions, warehouse checksum, the
                          checksums of the three files above

No performance number comes from this fit: it is not scored on the fires it
was fitted on. Every performance number comes from held-out fires
(model/validate_v2.py, model/report_v2.py).

The two comparison models (--comparison; decided after the draft model card:
saved too and tuned as registered, so the external test can report them as
comparisons; spec section 12). The interaction logistic and constrained
boosting on set A are tuned on all 36 fires with the validation's own
tuning: the registered grids, the registered five inner folds of the
clusters, the registered inner score, ties to the simpler setting, and each
inner split with its own label step (docs/model_spec.md, section 6). If an
inner split cannot be built because a censoring model does not converge,
nothing is tuned or saved and the run stops with that message. The chosen setting is fitted on
every labeled point with the labels and weights above. Beside it, as a
diagnostic, the inner scores under the registered tuning of spec section 6
(the full-data labels and weights in every inner split) and the setting it
would choose. Saved under final_fit/ without touching the chosen model's
files:
  final_fit_<model>.joblib        the fitted model, its columns, the rule that
                                  rebuilds its row from set A's columns, the
                                  setting, the cutoffs and the counts
  final_fit_<model>_tuning.csv    every candidate's inner score under both
                                  tunings
  final_fit_<model>_recipe.json   the same as text
  final_fit_logistic_x_numbers.csv  the interaction logistic's numbers, for a
                                  prediction by hand
  manifest_comparison.json        commit, versions, checksums

Usage: .venv/bin/python model/final_fit.py [--comparison]

References (docs/references_checked.md):
  Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine
    Learning Research, 12, 2825–2830.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import fit  # noqa: E402
import fit_v2 as f2  # noqa: E402
import labels as lb  # noqa: E402
import paths  # noqa: E402

MODEL, SET = "logistic", "A"
COLUMNS = list(fit.FEATURES_A)
RAW = ["severity_class", "elevation_m", "slope_deg", "northness", "dist_to_edge_m", "baseline_ndvi", "fire_acres",
       "veg_group"]
RECIPE = {
    "sev2": "1 if the MTBS severity class is 2, else 0 (class 1 is the reference)",
    "sev3": "1 if the MTBS severity class is 3, else 0",
    "sev4": "1 if the MTBS severity class is 4, else 0",
    "elevation_m": "elevation in metres, as is",
    "slope_deg": "slope in degrees, as is",
    "northness": "cos(aspect) x sin(slope), as is",
    "dist_to_edge_m": "distance to the fire's edge in metres, as is",
    "baseline_ndvi": "baseline NDVI, as is",
    "log_acres": "natural log of the fire's acres",
    "forest": "1 for a forest fire, 0 for a shrubland fire",
}
FILES = ("final_fit.joblib", "final_fit_numbers.csv", "final_fit_recipe.json")
COMPARISON = ("logistic_x", "hgb_mono")
ROW_RULE = {
    "logistic": "the ten columns as they are",
    "logistic_x": "the ten columns, then each of the eight point-level columns (all but log_acres and forest) times forest",
    "hgb_mono": "ordered severity, 1 + sev2 + 2 x sev3 + 3 x sev4, then the seven columns other than sev2, sev3, sev4; "
                "predicted risk is constrained not to fall as ordered severity rises",
}


def features(raw):
    """The model's columns from a table of raw values (RAW). Refuses a
    missing value or a severity class outside 1 to 4."""
    raw = pd.DataFrame(raw)
    if raw[RAW].isna().any().any():
        raise ValueError("a raw value is missing")
    if not raw["severity_class"].isin([1, 2, 3, 4]).all():
        raise ValueError("severity class outside 1 to 4")
    if not raw["veg_group"].isin(["forest", "shrubland"]).all():
        raise ValueError("vegetation group is neither forest nor shrubland")
    return fit.design(raw, COLUMNS)


def model_columns(model):
    """The names of the model's own columns, built from set A's."""
    return f2.columns(model, COLUMNS)


def model_rows(model, X):
    """The model's own rows from rows of set A's columns (model/fit_v2.expand)."""
    return f2.expand(model, X, COLUMNS)


def tune_and_fit(model, X, y, w, fire, rows, inner, candidates=None):
    """The validation's own steps (model/fit_v2.run_fold) with the fitted
    model kept: every candidate's inner score, the best one (ties to the
    simpler setting), and that setting fitted on `rows` with weights
    rescaled to mean 1. X: set A's columns for every point. Returns
    (fitted model, setting, tuning table)."""
    cand = f2.candidates(model) if candidates is None else candidates
    sp = f2.spec(model, model_columns(model))
    Xm = model_rows(model, X)
    if len(cand) > 1:
        tuning = f2.tune(sp, cand, Xm, fire, inner)
        best = fit.pick_best(cand, tuning["inner_score"])
    else:
        tuning, best = pd.DataFrame({"params": [fit.label(cand[0])], "inner_score": [np.nan]}), 0
    est = sp.fit(cand[best], Xm[rows], np.asarray(y, dtype=float)[rows], fit.unit_mean(np.asarray(w, dtype=float)[rows]))
    return est, cand[best], tuning


def fit_final(X, y, w):
    """The registered logistic on the given rows, weights rescaled to mean 1."""
    return fit.Spec(MODEL, COLUMNS, [{}]).fit({}, np.asarray(X, dtype=float), np.asarray(y, dtype=float), fit.unit_mean(w))


def numbers(est, columns):
    """One row for the intercept and one per column: the mean and standard
    deviation that standardize it and its coefficient on the standardized
    value."""
    scaler, lr = est.named_steps["standardscaler"], est.named_steps["logisticregression"]
    return pd.DataFrame({"term": ["intercept"] + list(columns), "mean": [np.nan] + scaler.mean_.tolist(),
                         "sd": [np.nan] + scaler.scale_.tolist(),
                         "coefficient": [float(lr.intercept_[0])] + lr.coef_[0].tolist()})


def predict_by_hand(table, X):
    """Risk from the table of numbers: standardize each column, add the
    products with the coefficients to the intercept, apply 1 / (1 + e^-x)."""
    t = table.set_index("term")
    cols = [c for c in t.index if c != "intercept"]
    z = (np.asarray(X, dtype=float) - t.loc[cols, "mean"].to_numpy()) / t.loc[cols, "sd"].to_numpy()
    return 1.0 / (1.0 + np.exp(-(t.loc["intercept", "coefficient"] + z @ t.loc[cols, "coefficient"].to_numpy())))


def save(out, est, cutoffs, counts):
    import joblib
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    saved = {"model": MODEL, "set": SET, "columns": list(COLUMNS), "raw_columns": list(RAW), "recipe": dict(RECIPE),
             "cutoffs": cutoffs, "counts": counts, "estimator": est,
             "label": "slow = year-3 recovery index (NBR) below the vegetation group's chosen cutoff"}
    joblib.dump(saved, out / FILES[0])
    numbers(est, COLUMNS).to_csv(out / FILES[1], index=False, float_format="%.17g")
    (out / FILES[2]).write_text(json.dumps({k: saved[k] for k in ("model", "set", "columns", "raw_columns", "recipe",
                                                                  "cutoffs", "counts", "label")}, indent=1) + "\n")
    return [out / f for f in FILES]


def save_comparison(out, model, est, setting, tuning, cutoffs, counts):
    """Save a comparison model's final fit beside the chosen model's."""
    import joblib
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    saved = {"model": model, "set": SET, "columns": list(COLUMNS), "raw_columns": list(RAW), "recipe": dict(RECIPE),
             "model_columns": model_columns(model), "row_rule": ROW_RULE[model], "setting": dict(setting),
             "cutoffs": cutoffs, "counts": counts, "estimator": est, "role": "comparison model, not the chosen model",
             "label": "slow = year-3 recovery index (NBR) below the vegetation group's chosen cutoff"}
    files = [out / f"final_fit_{model}.joblib", out / f"final_fit_{model}_tuning.csv", out / f"final_fit_{model}_recipe.json"]
    joblib.dump(saved, files[0])
    tuning.to_csv(files[1], index=False, float_format="%.17g")
    files[2].write_text(json.dumps({k: v for k, v in saved.items() if k != "estimator"}, indent=1) + "\n")
    if "standardscaler" in getattr(est, "named_steps", {}):
        files.append(out / f"final_fit_{model}_numbers.csv")
        numbers(est, model_columns(model)).to_csv(files[-1], index=False, float_format="%.17g")
    return files


def load(out, model=None):
    """The chosen model's saved fit, or a comparison model's by name."""
    import joblib
    return joblib.load(Path(out) / (FILES[0] if model in (None, MODEL) else f"final_fit_{model}.joblib"))


def risk(saved, raw):
    """Predicted risk of slow recovery for a table of raw values."""
    return saved["estimator"].predict_proba(model_rows(saved["model"], features(raw)))[:, 1]


def main():
    import duckdb
    import manifest
    from label_engine import LabelEngine
    out = paths.MODEL_OUT / "final_fit"
    con = duckdb.connect(str(paths.WAREHOUSE), read_only=True)
    eng = LabelEngine(con)
    points = con.execute(f"""
        SELECT point_id, event_id, {', '.join(RAW)}
        FROM mart_point_recovery ORDER BY point_id
    """).df()
    con.close()
    if not np.array_equal(points["point_id"].to_numpy(), eng.point_id):
        raise SystemExit("point order differs between the warehouse and the label engine")
    full = eng.full()
    labeled = eng.labeled["nbr"]
    y = lb.slow_labels(eng.ri3["nbr"], eng.veg, full.chosen("nbr"), labeled)
    w = full.train_weight["nbr"]

    # the labels, weights and columns must be the ones the validation used
    lab = pd.read_csv(paths.MODEL_OUT / "model_labels.csv")
    same = (np.array_equal(lab["point_id"].to_numpy(), eng.point_id) and np.array_equal(lab["labeled_nbr"].to_numpy(bool), labeled)
            and np.array_equal(lab["slow_nbr"].to_numpy(float)[labeled], y[labeled])
            and np.allclose(lab["weight_nbr"].to_numpy(float)[labeled], w[labeled], rtol=0, atol=1e-9))
    if not same:
        raise SystemExit("labels or weights differ from model_labels.csv")
    X = features(points.loc[labeled])
    meta = json.loads((paths.MODEL_OUT / "design_columns.json").read_text())
    design = np.load(paths.MODEL_OUT / "design.npy", mmap_mode="r")
    if not np.array_equal(X, np.asarray(design[:, [meta["columns"].index(c) for c in COLUMNS]])[labeled]):
        raise SystemExit("the columns differ from the validation's design")

    est = fit_final(X, y[labeled], w[labeled])
    cutoffs = {v: {"chosen": float(full.chosen("nbr")[v]), "best": float(full.best("nbr")[v])} for v in ("forest", "shrubland")}
    counts = {"points": int(labeled.sum()), "fires": int(len(np.unique(eng.fire[labeled]))),
              "slow_points": int(y[labeled].sum()), "iterations": int(est.named_steps["logisticregression"].n_iter_[0])}
    files = save(out, est, cutoffs, counts)
    table = numbers(est, COLUMNS)
    back = load(out)
    by_hand = predict_by_hand(pd.read_csv(out / FILES[1]), X)
    if not (np.array_equal(risk(back, points.loc[labeled]), est.predict_proba(X)[:, 1])
            and np.allclose(by_hand, est.predict_proba(X)[:, 1], rtol=0, atol=1e-12)):
        raise SystemExit("the saved fit does not reproduce the fitted model")
    m = manifest.build({"main": paths.WAREHOUSE}, {"step": "final fit", "model": MODEL, "set": SET},
                       note="Model validation: final fit (docs/model_spec.md, section 12.1). Not scored on its own fires.")
    m["files"] = {f.name: manifest.sha256_of(f) for f in files}
    manifest.write(out, m)
    print(f"final fit: {MODEL} on set {SET}; {counts['points']} labeled points of {counts['fires']} fires, "
          f"{counts['slow_points']} slow; solver iterations {counts['iterations']}")
    print("cutoffs:", cutoffs)
    print(table.to_string(index=False))
    print("saved and read back; the table of numbers reproduces the fitted model to 1e-12")
    print("files:", ", ".join(str(f.relative_to(ROOT)) for f in files))


def registered_inner(inner, y, w):
    """The same inner splits under the registered tuning of spec section 6:
    the full-data labels and weights in every split."""
    return [{"tr": s["tr"], "va": s["va"], "y": y, "w_fit": w, "w_score": w} for s in inner]


def _tune_job(model, X, y, w, fire, rows, inner, inner_reg):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        est, setting, tuning = tune_and_fit(model, X, y, w, fire, rows, inner)
        sp, cand = f2.spec(model, model_columns(model)), f2.candidates(model)
        reg = f2.tune(sp, cand, model_rows(model, X), fire, inner_reg)
    tuning = tuning.assign(inner_score_registered_tuning=reg["inner_score"].to_numpy())
    return model, est, setting, tuning, cand[fit.pick_best(cand, reg["inner_score"])]


def main_comparison():
    import duckdb
    import manifest
    from joblib import Parallel, delayed
    import checks_v2 as ck
    import compare_models as cm
    from label_engine import LabelEngine
    out = paths.MODEL_OUT / "final_fit"
    con = duckdb.connect(str(paths.WAREHOUSE), read_only=True)
    eng = LabelEngine(con)
    points = con.execute(f"SELECT point_id, event_id, {', '.join(RAW)} FROM mart_point_recovery ORDER BY point_id").df()
    if not np.array_equal(points["point_id"].to_numpy(), eng.point_id):
        raise SystemExit("point order differs between the warehouse and the label engine")
    full = eng.full()
    labeled = eng.labeled["nbr"]
    y = lb.slow_labels(eng.ri3["nbr"], eng.veg, full.chosen("nbr"), labeled)
    w = full.train_weight["nbr"]
    X = np.zeros((len(labeled), len(COLUMNS)))
    X[labeled] = features(points.loc[labeled])
    meta = json.loads((paths.MODEL_OUT / "design_columns.json").read_text())
    design = np.load(paths.MODEL_OUT / "design.npy", mmap_mode="r")
    for m in COMPARISON:
        same = np.array_equal(model_rows(m, X)[labeled], np.asarray(design[:, [meta["columns"].index(c) for c in model_columns(m)]])[labeled])
        if not same:
            raise SystemExit(f"{m}: the rebuilt rows differ from the validation's design")

    # the five inner splits of all 36 fires; stop if a censoring model cannot be fitted in one
    strata, _ = cm.make_folds(eng)
    all_fires = list(eng.fire_table.index)
    inner, failed = ck.inner_entries(eng, strata, all_fires)       # the label engine reads the warehouse here
    con.close()
    name = eng.fire_table["fire_name"]
    for s in inner:
        print(f"inner split built: {len(np.unique(eng.fire[s['va']]))} validation fires, {len(s['va'])} validation points", flush=True)
    if failed:
        for x in failed:
            print(f"inner split {x['inner']} could not be built ({x['reason']}); validation fires: "
                  f"{[name[f] for f in x['validation_fires']]}", flush=True)
        raise SystemExit("STOP: the censoring problem blocks the tuning on all 36 fires; nothing was tuned or saved")
    rows = np.flatnonzero(labeled)
    jobs = Parallel(n_jobs=len(COMPARISON))(
        delayed(_tune_job)(m, X, y, w, eng.fire, rows, inner, registered_inner(inner, y, w)) for m in COMPARISON)
    cutoffs = {v: {"chosen": float(full.chosen("nbr")[v]), "best": float(full.best("nbr")[v])} for v in ("forest", "shrubland")}
    counts = {"points": int(labeled.sum()), "fires": int(len(np.unique(eng.fire[labeled]))), "slow_points": int(y[labeled].sum())}
    files = []
    for model, est, setting, tuning, setting_registered in jobs:
        new = save_comparison(out, model, est, setting, tuning, cutoffs, counts)
        back = load(out, model)
        if not np.array_equal(risk(back, points.loc[labeled]), est.predict_proba(model_rows(model, X[labeled]))[:, 1]):
            raise SystemExit(f"{model}: the saved fit does not reproduce the fitted model")
        if model == "logistic_x":
            by_hand = predict_by_hand(pd.read_csv(out / f"final_fit_{model}_numbers.csv"), model_rows(model, X[labeled]))
            if not np.allclose(by_hand, est.predict_proba(model_rows(model, X[labeled]))[:, 1], rtol=0, atol=1e-12):
                raise SystemExit("logistic_x: the table of numbers does not reproduce the fitted model")
        files += new
        best = tuning.loc[tuning["params"] == fit.label(setting)].iloc[0]
        print(f"{model}: setting {fit.label(setting)} (inner score {best['inner_score']:.4f}; candidates {len(tuning)}); "
              f"the registered tuning of section 6 would choose {fit.label(setting_registered)}"
              f"{' (the same)' if setting_registered == setting else ' (DIFFERENT)'}", flush=True)
    m = manifest.build({"main": paths.WAREHOUSE}, {"step": "final fit, comparison models", "models": list(COMPARISON), "set": SET},
                       note="Model validation: final fits of the comparison models (docs/model_spec.md, section 12). Not scored on their own fires.")
    m["files"] = {f.name: manifest.sha256_of(f) for f in files}
    (out / "manifest_comparison.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    print("saved and read back:", ", ".join(f.name for f in files))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", action="store_true")
    if parser.parse_args().comparison:
        main_comparison()
    else:
        main()
