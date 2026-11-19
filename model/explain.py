"""Calibration and explanation of held-out predictions (decided after the
second model questions). All weights are area x the year-3 censoring weight.

Calibration per fire: logistic recalibration on x = logit(predicted risk),
  slope      b from fitting y on a + b x
  intercept  calibration-in-the-large: a with the slope fixed at 1 (x as an
             offset), so 0 means the fire's risks are right on average
fitted by weighted Newton-Raphson; undefined (NaN) without both classes, when
x doesn't vary (slope), or when the fit doesn't converge (separation).
Reliability: bins of equal weight by predicted risk, each bin's mean risk
against its observed slow share.

Permutation importance (scored by the caller's score function, the main
score): a feature's columns are shuffled together, within each fire for
features that vary inside fires, and across the held-out fires for the
fire-level ones (forest, log fire acres), which a within-fire shuffle can't
move. Importance = score with the real data - mean score over the shuffles.
Severity is one feature: its three indicator columns move together.

Partial dependence: the weighted mean predicted risk with a feature set to
each value for every point.

For describing fires: weighted standardized mean difference and weighted
rank correlation.

References (docs/references_checked.md):
  Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.
    https://doi.org/10.1023/A:1010933404324
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEVERITY_PATTERNS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
MAX_NEWTON = 100
TOL = 1e-10
MAX_COEF = 50.0
EPS = 1e-12


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _newton(Z, y, w, offset):
    """Weighted logistic regression of y on the columns of Z (with an offset)."""
    beta = np.zeros(Z.shape[1])
    for _ in range(MAX_NEWTON):
        mu = 1 / (1 + np.exp(-(Z @ beta + offset)))
        grad = Z.T @ (w * (y - mu))
        H = Z.T @ (Z * (w * mu * (1 - mu))[:, None])
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return np.full(Z.shape[1], np.nan)
        beta = beta + step
        if np.any(np.abs(beta) > MAX_COEF):
            return np.full(Z.shape[1], np.nan)
        if np.max(np.abs(step)) < TOL:
            return beta
    return np.full(Z.shape[1], np.nan)


def calibration(p, y, w):
    p, y, w = (np.asarray(a, dtype=float) for a in (p, y, w))
    out = {"intercept": np.nan, "slope": np.nan}
    if (w * y).sum() <= 0 or (w * (1 - y)).sum() <= 0:
        return out
    x = logit(p)
    out["intercept"] = float(_newton(np.ones((len(x), 1)), y, w, x)[0])
    if np.ptp(x) > 1e-9:
        out["slope"] = float(_newton(np.column_stack([np.ones(len(x)), x]), y, w,
                                     np.zeros(len(x)))[1])
    return out


def reliability_bins(p, y, w, n_bins=10):
    p, y, w = (np.asarray(a, dtype=float) for a in (p, y, w))
    order = np.argsort(p, kind="stable")
    cum = np.cumsum(w[order])
    mid = (cum - w[order] / 2) / cum[-1]
    b = np.empty(len(p), dtype=int)
    b[order] = np.minimum((mid * n_bins).astype(int), n_bins - 1)
    frame = pd.DataFrame({"bin": b, "pw": p * w, "yw": y * w, "w": w})
    g = frame.groupby("bin").sum()
    return pd.DataFrame({"bin": g.index, "mean_risk": g["pw"] / g["w"],
                         "observed": g["yw"] / g["w"], "weight": g["w"]}).reset_index(drop=True)


def weighted_rank_corr(x, y, w):
    """Weighted Pearson correlation of the ranks (average ranks for ties)."""
    rx, ry = rankdata(x), rankdata(y)
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    dx, dy = rx - (w * rx).sum(), ry - (w * ry).sum()
    vx, vy = (w * dx ** 2).sum(), (w * dy ** 2).sum()
    if vx <= 0 or vy <= 0:
        return np.nan
    return float((w * dx * dy).sum() / np.sqrt(vx * vy))


def weighted_smd(x, slow, w):
    """(slow mean - not-slow mean) / sqrt of the average of the two weighted
    variances."""
    x, slow, w = (np.asarray(a, dtype=float) for a in (x, slow, w))
    stats = []
    for m in (slow == 1, slow == 0):
        ww = w[m] / w[m].sum()
        mean = (ww * x[m]).sum()
        stats.append((mean, (ww * (x[m] - mean) ** 2).sum()))
    pooled = np.sqrt((stats[0][1] + stats[1][1]) / 2)
    return float((stats[0][0] - stats[1][0]) / pooled) if pooled > 0 else np.nan


def weighted_quantiles(x, w, q):
    """Quantiles by linear interpolation between the points' cumulative-weight
    midpoints (clamped to the smallest and largest value)."""
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    mid = (np.cumsum(w) - w / 2) / w.sum()
    return np.interp(np.asarray(q, dtype=float), mid, x)


def partial_dependence(predict, X, w, cols, values):
    """Weighted mean of predict(X with X[:, cols] = v) for each row v of values."""
    w = np.asarray(w, dtype=float)
    out = []
    for v in np.atleast_2d(np.asarray(values, dtype=float)):
        Z = np.array(X, dtype=float, copy=True)
        Z[:, cols] = v
        out.append(float((w * predict(Z)).sum() / w.sum()))
    return np.array(out)


def permute_within(values, fire, rng):
    """Rows shuffled within each fire, all columns by the same shuffle."""
    values = np.asarray(values)
    out = values.copy()
    for f in np.unique(fire):
        idx = np.flatnonzero(fire == f)
        out[idx] = values[rng.permutation(idx)]
    return out


def permute_across_fires(values, fire, rng):
    """Each fire takes another fire's value of a fire-level feature."""
    values = np.asarray(values)
    fires = np.unique(fire)
    first = []
    for f in fires:
        v = values[fire == f]
        if not (v == v[0]).all():
            raise ValueError(f"values vary within fire {f}")
        first.append(v[0])
    shuffled = np.asarray(first)[rng.permutation(len(fires))]
    out = values.copy()
    for f, v in zip(fires, shuffled):
        out[fire == f] = v
    return out


def permutation_importance(predict, X, fire, groups, score, n_repeats, seed):
    """groups: feature -> (columns, "within" or "across"); score(p) -> {split: value}.
    One row per feature and split: base, mean permuted score, importance, SD."""
    rng = np.random.default_rng(seed)
    base = score(predict(X))
    rows = []
    for name, (cols, scheme) in groups.items():
        draws = []
        for _ in range(n_repeats):
            Z = np.array(X, dtype=float, copy=True)
            sub = Z[:, cols]
            Z[:, cols] = (permute_within(sub, fire, rng) if scheme == "within"
                          else permute_across_fires(sub, fire, rng))
            draws.append(score(predict(Z)))
        for split, b in base.items():
            vals = np.array([d[split] for d in draws], dtype=float)
            rows.append({"feature": name, "scheme": scheme, "split": split, "base": b,
                         "permuted": float(np.nanmean(vals)), "importance": b - float(np.nanmean(vals)),
                         "sd": float(np.nanstd(vals, ddof=1)) if n_repeats > 1 else np.nan})
    return pd.DataFrame(rows)
