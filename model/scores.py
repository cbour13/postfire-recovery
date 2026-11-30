"""Model scores (decided before any analysis result; settled in the model questions).

All weights are area x the year-3 censoring weight, over labeled points.

Within-fire budget recall: rank a fire's points by predicted risk and take
them until the budget share of the fire's weight is used; recall is the slow
weight caught / the fire's slow weight. Points with equal risk form one
group, and the group straddling the budget line is taken fractionally (for
severity-only that is a severity class; for a continuous score, one point),
so every model spends exactly the budget: the expected recall under random
tie-breaking. A fire with no slow weight has no recall.

Fold scores average fires with equal weight, leaving out fires where the
score is undefined (counted): recall needs slow weight, within-fire AUC
needs both classes. Pooled AUC and the Brier score pool the fold's points.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BUDGETS = tuple(np.round(np.arange(10, 41, 5) / 100, 2))
MAIN_BUDGET = 0.20


def budget_recall(score, slow, weight, budget):
    score = np.asarray(score, dtype=float)
    slow = np.asarray(slow, dtype=float)
    weight = np.asarray(weight, dtype=float)
    slow_total = (weight * slow).sum()
    if slow_total <= 0:
        return np.nan
    levels, group = np.unique(-score, return_inverse=True)      # highest risk first
    gw = np.bincount(group, weight, len(levels))
    gs = np.bincount(group, weight * slow, len(levels))
    before = np.cumsum(gw) - gw
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(gw > 0, np.clip((budget * gw.sum() - before) / gw, 0, 1), 0)
    return float((frac * gs).sum() / slow_total)


def weighted_auc(score, slow, weight):
    slow = np.asarray(slow)
    if np.unique(slow).size < 2:
        return np.nan
    return float(roc_auc_score(slow, score, sample_weight=weight))


def weighted_brier(p, y, w):
    p, y, w = (np.asarray(a, dtype=float) for a in (p, y, w))
    return float((w * (p - y) ** 2).sum() / w.sum())


def recall_col(budget):
    return f"recall_{int(round(budget * 100))}"


def fire_table(p, y, w, fire, budgets=BUDGETS):
    """One row per fire: recall at each budget, within-fire AUC, Brier, slow
    share, weight and points."""
    rows = {}
    frame = pd.DataFrame({"p": p, "y": y, "w": w, "fire": fire})
    for f, g in frame.groupby("fire", sort=True):
        row = {recall_col(b): budget_recall(g["p"], g["y"], g["w"], b) for b in budgets}
        row.update(auc=weighted_auc(g["p"], g["y"], g["w"]),
                   brier=weighted_brier(g["p"], g["y"], g["w"]),
                   slow_share=float((g["w"] * g["y"]).sum() / g["w"].sum()),
                   weight=float(g["w"].sum()), n=len(g))
        rows[f] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "event_id"
    return out


def summarize(table, p, y, w, budgets=BUDGETS):
    """Fold scores from a fire_table and the fold's pooled points."""
    out = {"main": float(np.nanmean(table[recall_col(MAIN_BUDGET)]))}
    out.update({recall_col(b): float(np.nanmean(table[recall_col(b)])) for b in budgets})
    out.update(auc_within=float(np.nanmean(table["auc"])),
               auc_pooled=weighted_auc(p, y, w),
               brier_pooled=weighted_brier(p, y, w),
               n_fires=len(table),
               n_no_slow=int((table["slow_share"] == 0).sum()),
               n_all_slow=int((table["slow_share"] == 1).sum()))
    return out
