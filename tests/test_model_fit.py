"""Models (model/fit.py): features, grids, tie-breaking, the HGB staged
predictions and the severity-only ties."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import fit  # noqa: E402


def test_design_columns():
    df = pd.DataFrame({"severity_class": [1, 3], "elevation_m": [100, 200], "slope_deg": [5, 10],
                       "northness": [0.5, -0.5], "dist_to_edge_m": [50.0, 900.0],
                       "baseline_ndvi": [0.4, 0.6], "fire_acres": [np.e ** 2, np.e ** 3],
                       "veg_group": ["forest", "shrubland"], "rain_y12_pct": [80.0, 120.0]})
    X = fit.design(df, fit.FEATURES_A)
    assert fit.FEATURES_A == ["sev2", "sev3", "sev4", "elevation_m", "slope_deg", "northness",
                              "dist_to_edge_m", "baseline_ndvi", "log_acres", "forest"]
    np.testing.assert_allclose(X[0], [0, 0, 0, 100, 5, 0.5, 50, 0.4, 2, 1])
    np.testing.assert_allclose(X[1], [0, 1, 0, 200, 10, -0.5, 900, 0.6, 3, 0])
    XB = fit.design(df, fit.FEATURES_B)
    assert fit.FEATURES_B[-1] == "rain_y12_pct"
    np.testing.assert_allclose(XB[:, -1], [80, 120])


def test_unit_mean():
    np.testing.assert_allclose(fit.unit_mean(np.array([1.0, 3.0])), [0.5, 1.5])


def test_grids_and_simplest_first_order():
    np.testing.assert_allclose(fit.C_GRID, 10 ** np.arange(-3, 2.01, 0.5))
    assert len(fit.C_GRID) == 11
    l2 = fit.SPECS["logistic_l2"]
    assert [c["C"] for c in l2.candidates] == list(fit.C_GRID)      # smaller C first
    hgb = fit.SPECS["hgb"]
    assert len(hgb.candidates) == 32
    assert hgb.candidates[0] == dict(max_iter=200, max_leaf_nodes=15, min_samples_leaf=200,
                                     l2_regularization=1.0, learning_rate=0.03)
    assert hgb.candidates[-1] == dict(max_iter=500, max_leaf_nodes=31, min_samples_leaf=50,
                                      l2_regularization=0.0, learning_rate=0.1)
    assert len(fit.SPECS["severity"].candidates) == 1
    assert fit.SPECS["severity"].features == fit.SEVERITY


def test_pick_best_breaks_ties_toward_the_simpler():
    order = [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}]
    scores = [0.5, 0.6, 0.6]
    assert fit.pick_best(order, scores) == 1
    assert fit.pick_best(order, [np.nan, 0.2, 0.1]) == 1


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + rng.normal(size=n) > 0).astype(int)
    return X, y, rng.uniform(0.5, 2, n)


def test_hgb_staged_equals_a_separate_fit():
    X, y, w = toy()
    base = dict(max_leaf_nodes=7, min_samples_leaf=20, l2_regularization=1.0,
                learning_rate=0.1)
    spec = fit.SPECS["hgb"]
    est = spec.fit(dict(base, max_iter=50), X, y, w)
    staged = spec.predict(est, X, iters=(20, 50))
    from sklearn.ensemble import HistGradientBoostingClassifier
    sep = HistGradientBoostingClassifier(max_iter=20, early_stopping=False, random_state=42,
                                         **base).fit(X, y, sample_weight=w)
    np.testing.assert_array_equal(staged[20], sep.predict_proba(X)[:, 1])
    np.testing.assert_array_equal(staged[50], est.predict_proba(X)[:, 1])
    assert est.n_iter_ == 50     # no early stopping


def test_severity_only_ties_within_class():
    rng = np.random.default_rng(1)
    sev = rng.integers(1, 5, 400)
    X = np.column_stack([sev == 2, sev == 3, sev == 4]).astype(float)
    y = (rng.uniform(size=400) < 0.2 * sev).astype(int)
    spec = fit.SPECS["severity"]
    est = spec.fit(spec.candidates[0], X, y, np.ones(400))
    p = spec.predict(est, X)[None]
    for k in range(1, 5):
        assert np.unique(p[sev == k]).size == 1
    # unpenalized: the fitted risk equals the class's observed share
    assert p[sev == 4][0] == pytest.approx(y[sev == 4].mean(), abs=1e-5)


def test_unpenalized_logistic_matches_unscaled_weights():
    # Rescaling weights doesn't move an unpenalized fit.
    X, y, w = toy()
    spec = fit.SPECS["logistic"]
    a = spec.predict(spec.fit(spec.candidates[0], X, y, w), X)[None]
    b = spec.predict(spec.fit(spec.candidates[0], X, y, 50 * w), X)[None]
    np.testing.assert_allclose(a, b, atol=1e-6)
