"""The final fit (docs/model_spec.md, section 12.1; plan brief v13, 5.6,
item 6): the chosen model fitted on all 36 fires and saved with its
preprocessing and cutoffs. Christian chose the logistic regression on
feature set A on Nov 18, 2026, as the registered one-standard-error rule
picks.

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

Usage: .venv/bin/python model/final_fit.py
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


def load(out):
    import joblib
    return joblib.load(Path(out) / FILES[0])


def risk(saved, raw):
    """Predicted risk of slow recovery for a table of raw values."""
    return saved["estimator"].predict_proba(features(raw))[:, 1]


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
                       note="Phase 8 final fit (docs/model_spec.md, section 12.1). Not scored on its own fires.")
    m["files"] = {f.name: manifest.sha256_of(f) for f in files}
    manifest.write(out, m)
    print(f"final fit: {MODEL} on set {SET}; {counts['points']} labeled points of {counts['fires']} fires, "
          f"{counts['slow_points']} slow; solver iterations {counts['iterations']}")
    print("cutoffs:", cutoffs)
    print(table.to_string(index=False))
    print("saved and read back; the table of numbers reproduces the fitted model to 1e-12")
    print("files:", ", ".join(str(f.relative_to(ROOT)) for f in files))


if __name__ == "__main__":
    main()
