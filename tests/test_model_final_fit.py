"""model/final_fit.py: the chosen model fitted on all 36 fires and saved with
its preprocessing and cutoffs (docs/model_spec.md, section 12.1). Written
before the code.

Hand-worked:
  Columns from a point's raw values. Severity class 3, elevation 1200, slope
    10, northness 0.5, distance to edge 300, baseline NDVI 0.6, fire acres
    1000, forest fire: severity indicators 0, 1, 0 (class 1 is the
    reference, so class 1 gives 0, 0, 0 and class 4 gives 0, 0, 1); log
    acres ln(1000) = 6.907755; forest indicator 1. A shrubland fire gives 0.
  A prediction by hand from the table of numbers. Intercept 0.5; feature a
    with mean 2, standard deviation 4, coefficient 1.0; feature b with mean
    0, standard deviation 1, coefficient -2.0. A point with a = 6 and
    b = 0.25: standardized values (6 - 2) / 4 = 1 and 0.25; linear part
    0.5 + 1.0 x 1 - 2.0 x 0.25 = 1.0; risk 1 / (1 + e^-1) = 0.7310586.
    A point at the means (a = 2, b = 0): linear part 0.5; risk
    1 / (1 + e^-0.5) = 0.6224593.
  Comparison models (added Nov 18, late evening, at Christian's request:
    final fits of the interaction logistic and constrained boosting on set
    A). Their rows are rebuilt from set A's columns (model/fit_v2.expand):
    for the raw row above, the interaction logistic gets the ten columns and
    then the eight point-level values times the forest indicator (0, 1, 0,
    1200, 10, 0.5, 300, 0.6 for a forest fire, eight zeros for a shrubland
    fire); constrained boosting gets ordered severity 3 and then the seven
    other columns.
    Tuning then fitting must be the validation's own steps: with the same
    rows, labels, weights, inner splits and candidates, the chosen setting
    and the fitted model's predictions equal model/fit_v2.run_fold's.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import final_fit as ff  # noqa: E402
import fit  # noqa: E402
import fit_v2 as f2  # noqa: E402


def _raw(**changes):
    row = {"severity_class": 3, "elevation_m": 1200.0, "slope_deg": 10.0, "northness": 0.5, "dist_to_edge_m": 300.0,
           "baseline_ndvi": 0.6, "fire_acres": 1000.0, "veg_group": "forest"}
    row.update(changes)
    return pd.DataFrame([row])


def test_columns_are_set_a_in_the_registered_order():
    assert ff.COLUMNS == ["sev2", "sev3", "sev4", "elevation_m", "slope_deg", "northness", "dist_to_edge_m",
                          "baseline_ndvi", "log_acres", "forest"]
    assert set(ff.RECIPE) == set(ff.COLUMNS)


def test_columns_from_raw_values_by_hand():
    x = ff.features(_raw())[0]
    assert x.tolist() == pytest.approx([0, 1, 0, 1200, 10, 0.5, 300, 0.6, 6.907755, 1], abs=1e-6)
    assert ff.features(_raw(severity_class=1))[0][:3].tolist() == [0, 0, 0]
    assert ff.features(_raw(severity_class=4))[0][:3].tolist() == [0, 0, 1]
    assert ff.features(_raw(veg_group="shrubland"))[0][-1] == 0


def test_prediction_by_hand_from_the_table_of_numbers():
    table = pd.DataFrame({"term": ["intercept", "a", "b"], "mean": [np.nan, 2.0, 0.0], "sd": [np.nan, 4.0, 1.0],
                          "coefficient": [0.5, 1.0, -2.0]})
    p = ff.predict_by_hand(table, np.array([[6.0, 0.25], [2.0, 0.0]]))
    assert p.tolist() == pytest.approx([0.7310586, 0.6224593], abs=1e-7)


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({"severity_class": rng.integers(1, 5, n), "elevation_m": rng.uniform(200, 2500, n),
                        "slope_deg": rng.uniform(0, 40, n), "northness": rng.uniform(-0.6, 0.6, n),
                        "dist_to_edge_m": rng.uniform(30, 4000, n), "baseline_ndvi": rng.uniform(0.2, 0.9, n),
                        "fire_acres": np.repeat([8000.0, 20000.0, 95000.0, 300000.0], n // 4),
                        "veg_group": np.repeat(["forest", "shrubland", "forest", "shrubland"], n // 4)})
    X = ff.features(raw)
    lp = 0.8 * (raw["severity_class"] - 2.5) - 2.0 * (raw["baseline_ndvi"] - 0.5) + rng.normal(0, 1, n)
    return raw, X, (lp > 0).astype(float).to_numpy(), rng.uniform(0.5, 3.0, n)


def test_the_table_of_numbers_reproduces_the_fitted_model():
    raw, X, y, w = _toy()
    est = ff.fit_final(X, y, w)
    table = ff.numbers(est, ff.COLUMNS)
    assert table["term"].tolist() == ["intercept"] + ff.COLUMNS
    assert np.allclose(table["mean"].to_numpy()[1:], X.mean(axis=0)) and np.allclose(table["sd"].to_numpy()[1:], X.std(axis=0))
    assert np.allclose(ff.predict_by_hand(table, X), est.predict_proba(X)[:, 1], rtol=0, atol=1e-12)


def test_the_fit_is_the_registered_logistic_with_weights_scaled_to_mean_one():
    raw, X, y, w = _toy()
    a = ff.fit_final(X, y, w).predict_proba(X)[:, 1]
    b = fit.SPECS["logistic"].fit({}, X, y, fit.unit_mean(w)).predict_proba(X)[:, 1]
    assert np.array_equal(a, b)
    c = ff.fit_final(X, y, 7.0 * w).predict_proba(X)[:, 1]          # the weights' scale does not matter
    assert np.allclose(a, c, rtol=0, atol=1e-12)


def test_saved_and_read_back(tmp_path):
    raw, X, y, w = _toy()
    est = ff.fit_final(X, y, w)
    cutoffs = {"forest": {"chosen": 0.61, "best": 0.80}, "shrubland": {"chosen": 0.15, "best": 0.44}}
    files = ff.save(tmp_path, est, cutoffs, {"points": len(y), "fires": 4})
    assert {f.name for f in files} == {"final_fit.joblib", "final_fit_numbers.csv", "final_fit_recipe.json"}
    saved = ff.load(tmp_path)
    assert saved["model"] == "logistic" and saved["set"] == "A" and saved["columns"] == ff.COLUMNS
    assert saved["cutoffs"] == cutoffs and saved["counts"] == {"points": len(y), "fires": 4}
    assert np.array_equal(ff.risk(saved, raw), est.predict_proba(X)[:, 1])
    table = pd.read_csv(tmp_path / "final_fit_numbers.csv")
    assert np.allclose(ff.predict_by_hand(table, X), ff.risk(saved, raw), rtol=0, atol=1e-12)


def test_a_missing_raw_value_is_refused():
    with pytest.raises(ValueError):
        ff.features(_raw(baseline_ndvi=np.nan))
    with pytest.raises(ValueError):
        ff.features(_raw(severity_class=5))


# ------------------------------------------------- the comparison models

def test_comparison_rows_from_raw_values_by_hand():
    x = ff.model_rows("logistic_x", ff.features(_raw()))[0]
    assert x[:10].tolist() == pytest.approx([0, 1, 0, 1200, 10, 0.5, 300, 0.6, 6.907755, 1], abs=1e-6)
    assert x[10:].tolist() == pytest.approx([0, 1, 0, 1200, 10, 0.5, 300, 0.6])
    assert ff.model_rows("logistic_x", ff.features(_raw(veg_group="shrubland")))[0][10:].tolist() == [0] * 8
    b = ff.model_rows("hgb_mono", ff.features(_raw()))[0]
    assert b.tolist() == pytest.approx([3, 1200, 10, 0.5, 300, 0.6, 6.907755, 1], abs=1e-6)
    assert np.array_equal(ff.model_rows("logistic", ff.features(_raw())), ff.features(_raw()))
    assert ff.model_columns("logistic_x") == f2.columns("logistic_x", ff.COLUMNS)
    assert ff.model_columns("hgb_mono") == f2.columns("hgb_mono", ff.COLUMNS)


def _toy_tuning(n=400):
    raw, X, y, w = _toy(n)
    fire = np.repeat(np.array(["F1", "F2", "F3", "F4"]), n // 4)
    rows = np.arange(n)
    inner = []
    for held in ("F1", "F2", "F3", "F4"):
        inner.append({"tr": rows[fire != held], "va": rows[fire == held], "y": y, "w_fit": w, "w_score": w})
    return raw, X, y, w, fire, rows, inner


@pytest.mark.parametrize("model,candidates", [("logistic_x", None), ("hgb_mono", "first two")])
def test_tuning_and_fitting_are_the_validations_own_steps(model, candidates):
    raw, X, y, w, fire, rows, inner = _toy_tuning()
    cand = f2.candidates(model)[:2] if candidates else f2.candidates(model)
    train, test = rows[fire != "F4"], rows[fire == "F4"]
    inner3 = [s for s in inner[:3]]
    inner3 = [{**s, "tr": np.setdiff1d(s["tr"], test)} for s in inner3]            # inner splits of the three training fires
    est, setting, tuning = ff.tune_and_fit(model, X, y, w, fire, train, inner3, candidates=cand)
    cols = ff.model_columns(model)
    ref = f2.run_fold(model, cols, cand, ff.model_rows(model, X), y, w, fire, train, test, inner3)
    assert fit.label(setting) == ref["best"]
    assert np.array_equal(tuning["inner_score"].to_numpy(), ref["tuning"]["inner_score"].to_numpy())
    assert np.array_equal(est.predict_proba(ff.model_rows(model, X[test]))[:, 1], ref["p_test"])


def test_comparison_fit_saved_and_read_back(tmp_path):
    raw, X, y, w, fire, rows, inner = _toy_tuning()
    cutoffs = {"forest": {"chosen": 0.61, "best": 0.80}, "shrubland": {"chosen": 0.15, "best": 0.44}}
    for model, cand in (("logistic_x", f2.candidates("logistic_x")), ("hgb_mono", f2.candidates("hgb_mono")[:2])):
        est, setting, tuning = ff.tune_and_fit(model, X, y, w, fire, rows, inner, candidates=cand)
        files = ff.save_comparison(tmp_path, model, est, setting, tuning, cutoffs, {"points": len(y), "fires": 4})
        names = {f.name for f in files}
        assert f"final_fit_{model}.joblib" in names and f"final_fit_{model}_tuning.csv" in names and f"final_fit_{model}_recipe.json" in names
        assert (f"final_fit_{model}_numbers.csv" in names) == (model == "logistic_x")
        saved = ff.load(tmp_path, model)
        assert saved["model"] == model and saved["set"] == "A" and saved["columns"] == ff.COLUMNS
        assert saved["model_columns"] == ff.model_columns(model) and saved["setting"] == setting and saved["cutoffs"] == cutoffs
        assert np.array_equal(ff.risk(saved, raw), est.predict_proba(ff.model_rows(model, X))[:, 1])
    table = pd.read_csv(tmp_path / "final_fit_logistic_x_numbers.csv")
    saved = ff.load(tmp_path, "logistic_x")
    assert table["term"].tolist() == ["intercept"] + ff.model_columns("logistic_x")
    assert np.allclose(ff.predict_by_hand(table, ff.model_rows("logistic_x", X)), ff.risk(saved, raw), rtol=0, atol=1e-12)


def test_the_chosen_models_files_keep_their_names(tmp_path):
    raw, X, y, w = _toy()
    files = ff.save(tmp_path, ff.fit_final(X, y, w), {"forest": {"chosen": 0.61, "best": 0.8}}, {"points": len(y)})
    assert {f.name for f in files} == {"final_fit.joblib", "final_fit_numbers.csv", "final_fit_recipe.json"}
    assert ff.load(tmp_path)["model"] == "logistic"
