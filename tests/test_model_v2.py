"""model/fit_v2.py, model/select.py and model/outcome.py: the two added models,
the nested tuning labels, the two-step choice and the outcome score
(docs/model_spec.md, sections 4, 6 and 7). Written before the code.

Hand-worked or known by construction:
  Columns. Feature set [sev2, sev3, sev4, elevation_m, log_acres, forest]:
    severity only uses the three severity indicators; the constrained
    boosting model uses severity_ord in their place; the interaction model
    adds sev2|x|forest, sev3|x|forest, sev4|x|forest and
    elevation_m|x|forest, and nothing for log_acres or forest.
  Candidates: 1 for severity and logistic, 11 for L2 and interaction
    logistic, 72 for both boosting models.
  Constraint. Points with severity 1 to 4 whose share slow is 0.1, 0.8, 0.3,
    0.9: the unconstrained boosting model predicts a lower risk at class 3
    than at class 2; the constrained one never predicts a lower risk at a
    higher class.
  Inner score with each split's own labels. Two fires of five equal-weight
    points, budget 20% (one point). Fire F, predictions 0.9, 0.8, 0.3, 0.2,
    0.1: with labels 1, 0, 1, 0, 0 the top point is slow and catches 1 of 2
    slow points, 0.5; fire G, predictions 0.1, 0.9, 0.5, 0.4, 0.3 with labels
    1, 0, 0, 0, 0: the top point is not slow, 0. Mean 0.25. With labels 0, 1,
    1, 0, 0 and 0, 1, 0, 0, 0 instead: 0 and 1, mean 0.5.
  Choice. Standard error = sqrt(1/30 + 0.2) x SD of the best candidate's 30
    fold scores = 0.483046 x SD.
    Within a model: set means A 0.400, B 0.420, C 0.430 and C's SD 0.06: bar
    0.430 - 0.028983 = 0.401017; A is below it, B is above: B.
    Across models: means severity 0.29, logistic 0.37, logistic_l2 0.365,
    logistic_x 0.38, hgb_mono 0.40, hgb 0.41 with hgb's SD 0.08: bar 0.41 -
    0.038644 = 0.371356; the first model in the order at or above it is
    logistic_x.
  Outcome sample. Five points of held-out fires with area 1, 2, 3, 4, 5 and
    every censoring weight 2: an older fire's points with status
    recovered_by_15, not_recovered_by_15 and spans_15 are kept with positive
    0, 1, 1 and weight 2, 4, 6; a point censored before 15 is left out; a
    recent fire's point is left out; an unlabeled point is left out.
  Leakage. Changing every held-out row's features, labels and weights leaves
    the tuning table and the chosen setting identical.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import fit_v2 as f2  # noqa: E402
import outcome as oc  # noqa: E402
import model_select as ms  # noqa: E402

BASE = ["sev2", "sev3", "sev4", "elevation_m", "log_acres", "forest"]


def test_columns_by_model():
    assert f2.columns("severity", BASE) == ["sev2", "sev3", "sev4"]
    assert f2.columns("logistic", BASE) == BASE and f2.columns("hgb", BASE) == BASE
    assert f2.columns("hgb_mono", BASE) == ["severity_ord", "elevation_m", "log_acres", "forest"]
    assert f2.columns("logistic_x", BASE) == BASE + ["sev2|x|forest", "sev3|x|forest", "sev4|x|forest",
                                                    "elevation_m|x|forest"]
    assert f2.MODEL_ORDER == ("severity", "logistic", "logistic_l2", "logistic_x", "hgb_mono", "hgb")


def test_candidate_counts():
    n = {m: len(f2.candidates(m)) for m in f2.MODEL_ORDER}
    assert n == {"severity": 1, "logistic": 1, "logistic_l2": 11, "logistic_x": 11, "hgb_mono": 72, "hgb": 72}


def test_constraint_keeps_risk_from_falling_with_severity():
    rng = np.random.default_rng(0)
    sev = np.repeat([1, 2, 3, 4], 600)
    share = {1: 0.1, 2: 0.8, 3: 0.3, 4: 0.9}
    y = (rng.uniform(size=len(sev)) < np.vectorize(share.get)(sev)).astype(float)
    other = rng.normal(size=len(sev))
    X = np.column_stack([sev, other])
    grid = np.column_stack([[1, 2, 3, 4], np.zeros(4)])
    params = dict(max_iter=50, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=0.0, learning_rate=0.1)
    free = f2.spec("hgb", ["severity_ord", "other"]).fit(params, X, y, np.ones(len(y))).predict_proba(grid)[:, 1]
    mono = f2.spec("hgb_mono", ["severity_ord", "other"]).fit(params, X, y, np.ones(len(y))).predict_proba(grid)[:, 1]
    assert free[2] < free[1] - 0.2                       # positive control: the dip is there without the constraint
    assert np.all(np.diff(mono) >= -1e-12)
    with pytest.raises(ValueError):
        f2.spec("hgb_mono", ["sev2", "other"])           # the constraint needs the ordered severity


def test_inner_score_uses_each_points_own_split_labels():
    fire = np.array(["F"] * 5 + ["G"] * 5)
    oof = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1, 0.9, 0.5, 0.4, 0.3])
    w = np.ones(10)
    y_a = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=float)
    y_b = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 0], dtype=float)
    assert f2.inner_score(oof, y_a, w, fire) == pytest.approx(0.25)
    assert f2.inner_score(oof, y_b, w, fire) == pytest.approx(0.5)


def toy(seed=0, n_clusters=10, per=40):
    rng = np.random.default_rng(seed)
    cluster = np.repeat(np.arange(n_clusters), per)
    n = len(cluster)
    X = rng.normal(size=(n, 4))
    X[:, 0] = rng.integers(1, 5, n)                      # severity_ord
    y = (0.6 * X[:, 0] + X[:, 1] + rng.normal(size=n) > 2.0).astype(float)
    w = rng.uniform(0.5, 2.0, n)
    test = cluster < 2
    train = ~test
    inner = []
    for k in range(2):
        va = train & (cluster % 2 == k)
        tr = train & ~va
        y_k = np.where(rng.uniform(size=n) < 0.05, 1 - y, y)          # each split has its own labels
        inner.append({"tr": np.flatnonzero(tr), "va": np.flatnonzero(va), "y": y_k, "w_fit": w, "w_score": w})
    return X, y, w, cluster.astype(str), np.flatnonzero(train), np.flatnonzero(test), inner


@pytest.mark.parametrize("model", ["logistic_l2", "hgb_mono"])
def test_tuning_ignores_held_out_rows(model):
    X, y, w, fire, train, test, inner = toy()
    cols = ["severity_ord", "a", "b", "c"]
    cand = (f2.candidates(model)[:3] if model == "logistic_l2" else
            [c for c in f2.candidates(model) if c["min_samples_leaf"] == 50 and c["max_iter"] == 200][:3])
    base = f2.run_fold(model, cols, cand, X, y, w, fire, train, test, inner)
    X2, y2, w2 = X.copy(), y.copy(), w.copy()
    X2[test] = X2[test] * 3 + 1
    y2[test] = 1 - y2[test]
    w2[test] = w2[test] * 9
    inner2 = [dict(d, y=np.where(np.isin(np.arange(len(y)), test), 1 - d["y"], d["y"])) for d in inner]
    other = f2.run_fold(model, cols, cand, X2, y2, w2, fire, train, test, inner2)
    pd.testing.assert_frame_equal(base["tuning"], other["tuning"])
    assert base["best"] == other["best"]
    assert not np.allclose(base["p_test"], other["p_test"])           # the held-out rows did change
    # positive control: a change to training labels moves the tuning scores
    y3 = y.copy()
    y3[train[:200]] = 1 - y3[train[:200]]
    inner3 = [dict(d, y=np.where(np.isin(np.arange(len(y)), train[:200]), 1 - d["y"], d["y"])) for d in inner]
    moved = f2.run_fold(model, cols, cand, X, y3, w, fire, train, test, inner3)
    assert not np.allclose(base["tuning"]["inner_score"], moved["tuning"]["inner_score"])


def test_choice_by_hand():
    rng = np.random.default_rng(1)

    def scores(mean, sd):
        z = rng.normal(size=30)
        z = (z - z.mean()) / z.std(ddof=1)
        return mean + sd * z
    sets = pd.DataFrame({"A": scores(0.400, 0.05), "B": scores(0.420, 0.05), "C": scores(0.430, 0.06)})
    r = ms.choose_feature_set(sets, ratio=0.2)
    assert r["best"] == "C" and r["chosen"] == "B"
    assert r["se"] == pytest.approx(0.483046 * 0.06, abs=1e-6) and r["bar"] == pytest.approx(0.401017, abs=1e-5)
    models = pd.DataFrame({"severity": scores(0.29, 0.07), "logistic": scores(0.37, 0.06),
                           "logistic_l2": scores(0.365, 0.06), "logistic_x": scores(0.38, 0.06),
                           "hgb_mono": scores(0.40, 0.07), "hgb": scores(0.41, 0.08)})
    m = ms.choose_model(models, ratio=0.2)
    assert m["best"] == "hgb" and m["chosen"] == "logistic_x" and m["bar"] == pytest.approx(0.371356, abs=1e-5)
    assert ms.SET_ORDER == ("A", "B", "C")


def test_outcome_sample_by_hand():
    status = np.array(["recovered_by_15", "not_recovered_by_15", "spans_15", "censored_before_15",
                       "not_recovered_by_15", "not_recovered_by_15"], dtype=object)
    n = len(status)
    older = np.array([True, True, True, True, False, True])
    test = np.ones(n, dtype=bool)
    labeled = np.array([True, True, True, True, True, False])
    area = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    C = np.full((n, 20), 2.0)
    obs_code = np.repeat(np.arange(n), 20)
    obs_year = np.tile(np.arange(1, 21), n)
    keep, positive, weight = oc.outcome_sample(status, np.array([5, -1, 15, -1, -1, -1]), np.full(n, 0.5),
                                               np.full(n, 0.9), obs_code, obs_year, area, C, older, test, labeled)
    assert keep.tolist() == [True, True, True, False, False, False]
    assert positive[keep].tolist() == [0, 1, 1] and weight[keep].tolist() == [2.0, 4.0, 6.0]


# ---- Soil (docs/model_spec.md, section 11): the two soil columns are
# point-level and enter the interaction model multiplied by forest; and, as
# for every feature, changing the held-out rows' soil values leaves the
# tuning identical while changing the training rows' values moves it.

def test_soil_columns_in_the_models():
    base = ["sev2", "sev3", "sev4", "soil_awc", "soil_awc_missing", "log_acres", "forest"]
    cols = f2.columns("logistic_x", base)
    assert "soil_awc|x|forest" in cols and "soil_awc_missing|x|forest" in cols
    assert f2.columns("hgb_mono", base) == ["severity_ord", "soil_awc", "soil_awc_missing", "log_acres", "forest"]


@pytest.mark.parametrize("model", ["logistic_l2", "hgb_mono"])
def test_tuning_ignores_held_out_soil_values(model):
    X, y, w, fire, train, test, inner = toy(seed=4)
    cols = ["severity_ord", "soil_awc", "soil_awc_missing", "c"]
    X[:, 2] = (X[:, 2] > 1.2).astype(float)              # the indicator column
    cand = (f2.candidates(model)[:3] if model == "logistic_l2" else
            [c for c in f2.candidates(model) if c["min_samples_leaf"] == 50 and c["max_iter"] == 200][:3])
    base = f2.run_fold(model, cols, cand, X, y, w, fire, train, test, inner)
    X2 = X.copy()
    X2[test, 1] = X2[test, 1] * 5 + 2
    X2[test, 2] = 1 - X2[test, 2]
    other = f2.run_fold(model, cols, cand, X2, y, w, fire, train, test, inner)
    pd.testing.assert_frame_equal(base["tuning"], other["tuning"])
    assert base["best"] == other["best"]
    X3 = X.copy()
    X3[train, 1] = X3[train, 1] + 3 * y[train]           # positive control: the training rows' soil values matter
    moved = f2.run_fold(model, cols, cand, X3, y, w, fire, train, test, inner)
    assert not np.allclose(base["tuning"]["inner_score"], moved["tuning"]["inner_score"])
