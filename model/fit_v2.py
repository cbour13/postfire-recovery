"""The six models of the model validation and their nested tuning
(docs/model_spec.md, sections 4 and 6; section 5.6 of my written plan for the
second round of analysis, kept outside the repository; decision D16,
docs/deviations.md).

Registered, unchanged (model/fit.py): severity, logistic, logistic_l2, hgb.
Added after the first results were seen:
  logistic_x  logistic regression with every point-level feature also
              multiplied by the forest indicator; standardized, L2 penalty
              tuned on the registered grid
  hgb_mono    the registered boosting grid with predicted risk constrained
              not to fall as severity rises; severity enters as one ordered
              feature, severity_ord, in place of the three indicators

Simplest first, the order of the one-standard-error choice: MODEL_ORDER.

Nested tuning (docs/model_spec.md, section 6). Each inner split brings its own labels
and weights: the label step redone on the inner training fires only, and the
inner validation fires weighted from the inner training fires' censoring
model. A candidate is fitted on the split's training points with the
split's labels and predicts its validation points; the inner score is the
20%-budget recall per fire over all validation points, each judged by the
labels of its own split, averaged over fires. The registered tuning is the
same code with every split given the fold's labels and weights.

References (docs/references_checked.md):
  Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine
    Learning Research, 12, 2825–2830.
"""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import features as ft
import fit
import scores as sc

MODEL_ORDER = ("severity", "logistic", "logistic_l2", "logistic_x", "hgb_mono", "hgb")
KIND = {"severity": "severity", "logistic": "logistic", "logistic_l2": "logistic_l2",
        "logistic_x": "logistic_l2", "hgb_mono": "hgb", "hgb": "hgb"}
ORDERED_SEVERITY = "severity_ord"


def candidates(model):
    if model in ("severity", "logistic"):
        return [{}]
    if KIND[model] == "logistic_l2":
        return [{"C": float(c)} for c in fit.C_GRID]
    return fit._hgb_grid()


def columns(model, set_columns, fire_level=ft.FIRE_LEVEL):
    """The design columns a model uses from a feature set's columns."""
    if model == "severity":
        return list(ft.SEVERITY)
    if model == "hgb_mono":
        return [ORDERED_SEVERITY] + [c for c in set_columns if c not in ft.SEVERITY]
    if model == "logistic_x":
        return list(set_columns) + [f"{c}|x|forest" for c in set_columns if c not in fire_level]
    return list(set_columns)


def expand(model, Z, base=None):
    """The model's own row rebuilt from set A's columns (base, default
    features.SET_A, in that order): the interaction logistic gets the columns
    and then each point-level column times the forest indicator; constrained
    boosting gets the ordered severity, 1 + sev2 + 2 x sev3 + 3 x sev4, and
    then the other columns. The column order is columns(model, base)."""
    base = list(ft.SET_A) if base is None else list(base)
    Z = np.asarray(Z, dtype=float)
    if model in ("logistic", "logistic_l2"):
        return Z
    if model == "logistic_x":
        point_level = [base.index(c) for c in base if c not in ft.FIRE_LEVEL]
        return np.column_stack([Z, Z[:, point_level] * Z[:, [base.index("forest")]]])
    if model == "hgb_mono":
        s2, s3, s4 = (Z[:, base.index(c)] for c in ft.SEVERITY)
        return np.column_stack([1 + s2 + 2 * s3 + 3 * s4, Z[:, [base.index(c) for c in base if c not in ft.SEVERITY]]])
    raise ValueError(f"no row is defined for {model}")


@dataclass
class MonoSpec(fit.Spec):
    monotonic: tuple = ()

    def fit(self, params, X, y, w):
        est = HistGradientBoostingClassifier(early_stopping=False, random_state=fit.SEED,
                                             monotonic_cst=list(self.monotonic), **params)
        return est.fit(X, y, sample_weight=w)


def spec(model, cols):
    """The fitting object for a model on the given columns."""
    if model == "hgb_mono":
        if ORDERED_SEVERITY not in cols:
            raise ValueError("the constrained model needs the ordered severity column")
        return MonoSpec("hgb", list(cols), candidates(model),
                        monotonic=tuple(1 if c == ORDERED_SEVERITY else 0 for c in cols))
    return fit.Spec(KIND[model], list(cols), candidates(model))


def inner_score(oof, y, w, fire):
    """Mean over fires of the 20%-budget recall of out-of-fold predictions,
    each point judged by the label and weight of its own inner split."""
    table = sc.fire_table(oof, y, w, fire, (sc.MAIN_BUDGET,))
    return float(np.nanmean(table[sc.recall_col(sc.MAIN_BUDGET)]))


def tune(sp, cand, X, fire, inner):
    """The inner score of every candidate. inner: one dict per split with tr
    and va (row positions), y, w_fit and w_score (full-length arrays)."""
    n = X.shape[0]
    oof = np.full((len(cand), n), np.nan)
    y_oof, w_oof = np.full(n, np.nan), np.zeros(n)
    for split in inner:
        tr, va = split["tr"], split["va"]
        y_oof[va], w_oof[va] = split["y"][va], split["w_score"][va]
        for params, members in sp.groups(cand):
            est = sp.fit(params, X[tr], split["y"][tr], fit.unit_mean(split["w_fit"][tr]))
            iters = None if members[0][1] is None else [it for _, it in members]
            pred = sp.predict(est, X[va], iters)
            for i, it in members:
                oof[i, va] = pred[it]
    rows = np.flatnonzero(~np.isnan(y_oof))
    score = [inner_score(oof[i, rows], y_oof[rows], w_oof[rows], fire[rows]) for i in range(len(cand))]
    return pd.DataFrame({"params": [fit.label(c) for c in cand], "inner_score": score})


def run_fold(model, cols, cand, X, y, w_fit, fire, train, test, inner):
    """Tune (with more than one candidate) and fit on the fold's training
    rows, predict its held-out rows. X holds the model's columns for every
    point; train and test are row positions; the held-out rows' labels and
    weights are never read."""
    start = time.perf_counter()
    sp = spec(model, cols)
    if len(cand) > 1:
        tuning = tune(sp, cand, X, fire, inner)
        best = fit.pick_best(cand, tuning["inner_score"])
    else:
        tuning = pd.DataFrame({"params": [fit.label(cand[0])], "inner_score": [np.nan]})
        best = 0
    est = sp.fit(cand[best], X[train], y[train], fit.unit_mean(w_fit[train]))
    return {"best": fit.label(cand[best]), "tuning": tuning, "p_test": sp.predict(est, X[test])[None],
            "seconds": time.perf_counter() - start}
