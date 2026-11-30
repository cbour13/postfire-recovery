"""The four models and the nested fold (decided before any analysis result; settled in
the model questions).

Features, version A (known at the fire): severity indicators (class 1 the
reference), elevation, slope, northness, distance to edge, baseline NDVI,
log fire acres (natural log), forest indicator. Version B adds rain in
years 1 and 2.

Models:
  severity     logistic regression on the severity indicators, unpenalized
  logistic     logistic regression on all features, unpenalized, standardized
  logistic_l2  L2 logistic regression, standardized, C tuned on C_GRID
  hgb          HistGradientBoostingClassifier on HGB_GRID, no early stopping
               (its internal random split would leak across fires)
Standardization uses the training points' unweighted mean and SD.
Training weights (area x the year-3 censoring weight) are rescaled to mean 1
in every training set, so C and l2_regularization have their usual
per-point scale (sklearn's objective is C * sum(w * loss) + penalty).

Candidates are listed simplest first, and a tie in the inner score goes to
the earlier one: smaller C; for HGB fewer iterations, fewer leaves, larger
min_samples_leaf, larger l2_regularization, smaller learning rate. The HGB
grid adds min_samples_leaf 500 and learning rate 0.01 to the first run's
grid (HGB_GRID_V1, 32 settings), giving 72.

Version B adds rain in years 1 and 2 (features=FEATURES_B); X always holds
the FEATURES_B columns in that order (a version A X, without the last
column, also works). The equal-weight check rescales each training fire's
weights to the same total (equal_fire_weights). inner="random" swaps the
grouped inner folds for plain 5-fold on points (the random K-fold check).

Nested fold: the inner folds (model/folds.point_splits, 5 folds of the
training clusters) give every training point an out-of-fold prediction per
candidate; the inner score is the 20%-budget recall per fire on those
predictions, averaged over the training fires (each fire once, equal
weight). The best candidate is refitted on all training points.
Speed: HGB candidates differing only in max_iter share one fit, read at 200
and 500 iterations (staged_predict_proba); without early stopping that
equals separate fits (tests/test_model_fit.py).

References (docs/references_checked.md):
  Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine
    Learning Research, 12, 2825–2830.
"""
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import folds as fd
import scores as sc

SEVERITY = ["sev2", "sev3", "sev4"]
FEATURES_A = SEVERITY + ["elevation_m", "slope_deg", "northness", "dist_to_edge_m",
                         "baseline_ndvi", "log_acres", "forest"]
FEATURES_B = FEATURES_A + ["rain_y12_pct"]
C_GRID = 10 ** np.arange(-3, 2.01, 0.5)
HGB_ITERS = (200, 500)
HGB_LEAVES = (15, 31)
HGB_MIN_LEAF = (500, 200, 50)
HGB_L2 = (1.0, 0.0)
HGB_LR = (0.01, 0.03, 0.1)
SEED = 42
MAX_ITER_LOGISTIC = 1000


def design(df, features):
    cols = {
        "sev2": df["severity_class"] == 2, "sev3": df["severity_class"] == 3,
        "sev4": df["severity_class"] == 4, "log_acres": np.log(df["fire_acres"].astype(float)),
        "forest": df["veg_group"] == "forest",
    }
    return np.column_stack([np.asarray(cols[f] if f in cols else df[f], dtype=float)
                            for f in features])


def unit_mean(w):
    w = np.asarray(w, dtype=float)
    return w / w.mean()


def equal_fire_weights(w, fire, mask):
    """Each masked fire's weights scaled to sum to the same total, then to
    mean 1 over the masked points; 0 off the mask."""
    w, fire, mask = np.asarray(w, dtype=float), np.asarray(fire), np.asarray(mask, dtype=bool)
    out = np.zeros(len(w))
    totals = pd.Series(w[mask]).groupby(fire[mask]).transform("sum").to_numpy()
    out[mask] = unit_mean(w[mask] / totals)
    return out


def pick_best(candidates, scores):
    """Index of the best score; ties (within 1e-12) go to the earliest candidate."""
    s = np.asarray(scores, dtype=float)
    top = np.nanmax(s)
    return int(np.flatnonzero(s >= top - 1e-12)[0])


def label(params):
    return ",".join(f"{k}={v:g}" for k, v in params.items())


@dataclass
class Spec:
    name: str
    features: list
    candidates: list = field(default_factory=list)

    def groups(self, candidates):
        """Candidates sharing one fit: (fit params, [(candidate index, iterations)])."""
        if self.name != "hgb":
            return [(c, [(i, None)]) for i, c in enumerate(candidates)]
        out = {}
        for i, c in enumerate(candidates):
            base = tuple((k, v) for k, v in c.items() if k != "max_iter")
            out.setdefault(base, []).append((i, c["max_iter"]))
        return [(dict(base, max_iter=max(it for _, it in members)), members)
                for base, members in out.items()]

    def fit(self, params, X, y, w):
        if self.name == "hgb":
            est = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED,
                                                 **params)
            return est.fit(X, y, sample_weight=w)
        lr = LogisticRegression(C=params.get("C", np.inf), max_iter=MAX_ITER_LOGISTIC)
        if self.name == "severity":
            return lr.fit(X, y, sample_weight=w)
        est = make_pipeline(StandardScaler(), lr)
        return est.fit(X, y, logisticregression__sample_weight=w)

    def predict(self, est, X, iters=None):
        """{iterations: P(slow)} for HGB at each of iters, else {None: P(slow)}."""
        if self.name != "hgb" or iters is None:
            return {None: est.predict_proba(X)[:, 1]}
        want, out = set(iters), {}
        for i, p in enumerate(est.staged_predict_proba(X), start=1):
            if i in want:
                out[i] = p[:, 1]
        return out


def _hgb_grid(min_leaf=HGB_MIN_LEAF, lr=HGB_LR):
    grid = [dict(max_iter=it, max_leaf_nodes=lv, min_samples_leaf=ms, l2_regularization=l2,
                 learning_rate=r)
            for it, lv, ms, l2, r in product(HGB_ITERS, HGB_LEAVES, min_leaf, HGB_L2, lr)]
    return grid


HGB_GRID_V1 = _hgb_grid((200, 50), (0.03, 0.1))

SPECS = {
    "severity": Spec("severity", SEVERITY, [{}]),
    "logistic": Spec("logistic", FEATURES_A, [{}]),
    "logistic_l2": Spec("logistic_l2", FEATURES_A, [{"C": float(c)} for c in C_GRID]),
    "hgb": Spec("hgb", FEATURES_A, _hgb_grid()),
}
MODELS = tuple(SPECS)


def _cols(features, X):
    idx = [FEATURES_B.index(f) for f in features]
    return X[:, idx]


def inner_tuning(spec, candidates, X, y, w, fire, cluster, strata, inner="grouped"):
    """The inner score of every candidate (module docstring)."""
    oof = np.full((len(candidates), len(y)), np.nan)
    splits = (fd.point_splits(cluster, strata) if inner == "grouped"
              else fd.random_point_splits(len(y)))
    for tr, va in splits:
        for params, members in spec.groups(candidates):
            est = spec.fit(params, X[tr], y[tr], unit_mean(w[tr]))
            iters = None if members[0][1] is None else [it for _, it in members]
            pred = spec.predict(est, X[va], iters)
            for i, it in members:
                oof[i, va] = pred[it]
    score = [np.nanmean(sc.fire_table(oof[i], y, w, fire, (sc.MAIN_BUDGET,))
                        [sc.recall_col(sc.MAIN_BUDGET)]) for i in range(len(candidates))]
    return pd.DataFrame({"params": [label(c) for c in candidates], "inner_score": score})


def run_outer_fold(name, X, y, w, fire, cluster, strata, train, test, candidates=None,
                   features=None, inner="grouped"):
    """Tune (when there is more than one candidate) and fit on the training
    points, predict both sides. X: the design for every point (module
    docstring); y, w: the fold's labels and training-side weights; train,
    test: point masks (labeled points only). The test points' X, y and w are
    only read for p_test. features: the model's columns (default: its spec's)."""
    spec = SPECS[name]
    candidates = spec.candidates if candidates is None else candidates
    Xs = _cols(spec.features if features is None else features, X)
    tr = np.flatnonzero(train)
    if len(candidates) > 1:
        tuning = inner_tuning(spec, candidates, Xs[tr], y[tr], w[tr], fire[tr], cluster[tr],
                              strata, inner)
        best = pick_best(candidates, tuning["inner_score"])
    else:
        tuning = pd.DataFrame({"params": [label(candidates[0])], "inner_score": [np.nan]})
        best = 0
    est = spec.fit(candidates[best], Xs[tr], y[tr], unit_mean(w[tr]))
    return {"best": label(candidates[best]), "tuning": tuning, "estimator": est,
            "p_train": spec.predict(est, Xs[tr])[None],
            "p_test": spec.predict(est, Xs[np.flatnonzero(test)])[None]}


def run_task(key, *args, drop=()):
    """run_outer_fold in a worker process, one thread (the folds run in
    parallel); drop: output keys not sent back."""
    import time
    from threadpoolctl import threadpool_limits
    start = time.perf_counter()
    with threadpool_limits(1):
        out = run_outer_fold(*args)
    out["seconds"] = time.perf_counter() - start
    for k in drop:
        out.pop(k, None)
    return key, out
