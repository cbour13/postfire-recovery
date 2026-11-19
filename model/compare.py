"""Comparing models across the 30 outer folds (decided after the first model
run and the second model questions).

Corrected resampled t-test (Nadeau and Bengio 2003, in the repeated K-fold
form of Bouckaert and Frank 2004). The 30 fold scores share training data,
so the plain variance of their mean, S^2 / J, is too small. The correction
adds the test-to-train ratio:
  corrected variance of the mean = (1/J + n_test / n_train) x S^2
with S^2 the sample variance (ddof 1) of the J fold differences, and
  t = mean / sqrt(corrected variance), df = J - 1, two-sided p;
  95% interval = mean +/- t(0.975, J - 1) x corrected SE.
n_test / n_train is counted in inference clusters: 15 folds hold 5 test
clusters and 15 hold 6 of 33, so the ratio of the means is 5.5 / 27.5 = 0.2
(cluster_ratio).

One-SE rule (decided): the model to present is the simplest one (severity,
logistic, logistic_l2, hgb) whose mean main score is within one corrected SE
of the best model's mean, the SE being the corrected SE of the best model's
own mean (one_se_best_mean). The paired form (one_se_paired: each model's
difference from the best, with the SE of that difference) is reported
alongside.

References (docs/references_checked.md):
  Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. Machine Learning,
    52(3), 239–281. https://doi.org/10.1023/A:1024068626366
  Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for
    comparing learning algorithms. In Advances in Knowledge Discovery and Data Mining (PAKDD
    2004), Lecture Notes in Computer Science 3056 (pp. 3–12). Springer.
  Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). Classification and
    Regression Trees. Wadsworth.
  Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd
    ed.). Springer.
"""
import numpy as np
import pandas as pd
from scipy import stats

ORDER = ("severity", "logistic", "logistic_l2", "hgb")


def cluster_ratio(n_test, n_clusters):
    """Mean test clusters over mean training clusters across folds."""
    n_test = np.asarray(n_test, dtype=float)
    return float(n_test.mean() / (n_clusters - n_test.mean()))


def corrected_ttest(diff, ratio, level=0.95):
    d = np.asarray(diff, dtype=float)
    J = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = float(np.sqrt((1 / J + ratio) * sd ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        t = mean / se if se > 0 else np.nan
    q = stats.t.ppf(0.5 + level / 2, J - 1)
    return {"mean": mean, "sd": sd, "se": se, "se_naive": sd / np.sqrt(J), "t": t, "df": J - 1,
            "p": float(2 * stats.t.sf(abs(t), J - 1)) if np.isfinite(t) else np.nan,
            "ci_low": mean - q * se, "ci_high": mean + q * se, "n_folds": J}


def one_se_best_mean(means, sd_best, order, n_folds, ratio):
    """means: model -> mean score; sd_best: SD of the best model's fold scores."""
    best = max(order, key=lambda m: means[m])
    se = float(np.sqrt(1 / n_folds + ratio) * sd_best)
    bar = means[best] - se
    chosen = next(m for m in order if means[m] >= bar)
    return {"best": best, "se": se, "bar": bar, "chosen": chosen}


def one_se_paired(scores, order, ratio):
    """scores: folds x models. Within when the mean of best - model is at most
    the corrected SE of that difference."""
    means = scores[list(order)].mean()
    best = means.idxmax()
    se, within = {}, {}
    for m in order:
        r = corrected_ttest(scores[best] - scores[m], ratio)
        se[m] = r["se"]
        within[m] = bool(m == best or r["mean"] <= r["se"])
    chosen = next(m for m in order if within[m])
    return {"best": best, "se": pd.Series(se), "within": pd.Series(within), "chosen": chosen}
