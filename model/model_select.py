"""The two-step choice of the model validation (docs/model_spec.md, section 7;
section 5.6, item 4, of my written plan for the second round of analysis, kept
outside the repository), on the primary score.

1. Within a model: the smallest feature set, in the order A, B, C, whose mean
   is within one corrected standard error of that model's best set.
2. Across models, each with its chosen set: the simplest model within one
   corrected standard error of the best, in MODEL_ORDER.

The standard error is the registered one (model/compare.one_se_best_mean):
sqrt(1/J + ratio) x the SD of the best candidate's own J fold scores. The
paired form (model/compare.one_se_paired) is reported beside it.

References (docs/references_checked.md):
  Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). Classification and
    Regression Trees. Wadsworth.
  Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd
    ed.). Springer.
"""
import compare as cp
from fit_v2 import MODEL_ORDER

SET_ORDER = ("A", "B", "C")


def _choose(scores, order, ratio):
    order = [c for c in order if c in scores.columns]
    means = scores[order].mean().to_dict()
    best = max(order, key=lambda c: means[c])
    out = cp.one_se_best_mean(means, float(scores[best].std(ddof=1)), order, len(scores), ratio)
    paired = cp.one_se_paired(scores[order], order, ratio)
    return {**out, "means": means, "chosen_paired": paired["chosen"]}


def choose_feature_set(scores, ratio):
    """scores: folds x feature sets, one model's primary score."""
    return _choose(scores, SET_ORDER, ratio)


def choose_model(scores, ratio):
    """scores: folds x models, each model on its chosen feature set."""
    return _choose(scores, MODEL_ORDER, ratio)
