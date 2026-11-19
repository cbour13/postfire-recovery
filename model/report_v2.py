"""The Phase 8 validation report (docs/model_spec.md, sections 6 to 8), from
the saved tasks of model/validate_v2.py. Nothing is fitted here.

Tables written into the model's output folder:
  fold_scores.csv       every task's scores in its fold
  primary.csv           the primary score by model and feature set, with the
                        difference from severity only, the corrected
                        resampled t-test and Holm's adjustment
  outcome.csv           the same for the outcome score
  choice.csv            the two-step one-standard-error choice on the primary
                        score, and the same rule read on the outcome score
  registered_rows.csv   the four registered models on set A under the
                        registered scoring beside the corrected scoring
  budgets.csv           gains over severity at 10%, 20% and 30%, both scores
  label_checks.csv      logistic regression and severity under the other
                        labels and on stable points
  ndvi_models.csv       all six models on set A under the NBR and NDVI labels
  label_2x2.csv         the NBR label against the NDVI label
  feature_auc.csv       each single feature's within-fire AUC against both
  report.txt            what ran and the rule's pick

Three checks added on Nov 18, defined in docs/model_spec.md (section 11)
before any result. They use only the saved held-out predictions:
  by_fire.csv           each fire's primary score averaged over the repeats,
                        for severity and for each model on its chosen set
  lead_by_fire.csv      the mean difference from severity over fires, and
                        again with each fire left out in turn (smallest and
                        largest value and the fire behind each)
  without_three_fires.csv  the model table without BOBCAT, WALKER and THOMAS
  calibration_by_fire.csv  intercept and slope of the label on the logit of
                        the predicted risk, per held-out fire and repeat
  calibration.csv       the spread of those across fires and the pooled values
  reliability.csv       the pooled reliability table in ten bins
  older_recent.csv      the primary score and its difference from severity
                        over older fires and over recent fires separately

One check added on Nov 18 after the results were seen, at Christian's
request (docs/deviations.md). It is reported; the registered rule decides:
  fold_sd.csv           each model on set A: mean, the standard deviation of
                        its 30 fold scores, the standard error of its mean in
                        the rule's form, and its difference from severity
                        with that difference's standard error
  fold_sd_pairs.csv     logistic against the interaction logistic and against
                        constrained boosting: the difference in mean score
                        beside each of the two models' fold-to-fold standard
                        deviations, and whether it is smaller

One side table added on Nov 18 after the results were seen (not part of the
rule, which compares each model on its own chosen feature set):
  step_two_by_set.csv   step 2 of the choice read with every model on the
                        same feature set, for A, B, C and C0: the best model,
                        the bar, the model it lands on and each model's
                        margin over the bar
  lead_by_group.csv     each model's lead over severity by vegetation group
                        and fire group, from by_fire.csv
  label_shares.csv      labeled points and the shares of the labeled burned
                        area that are slow and that carry an unstable label,
                        by vegetation group, from model_labels.csv

Set names: "C" is C with soil; "C0" is C without soil, a secondary set that
stays outside Holm's adjustment and outside the choice.

Every difference is taken from unrounded fold scores (mean_difference).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import compare as cp  # noqa: E402
import explain as ex  # noqa: E402
import fit_v2 as f2  # noqa: E402
import model_select as ms  # noqa: E402
import scores as sc  # noqa: E402
from holm import holm  # noqa: E402

BUDGET_COLS = [sc.recall_col(b) for b in sc.BUDGETS]
MAIN_COL = sc.recall_col(sc.MAIN_BUDGET)
ALL_SETS = ("-",) + tuple(ms.SET_ORDER) + ("C0",)      # C0, C without soil, is the secondary set
NAMED_FIRES = ("BOBCAT", "WALKER", "THOMAS")           # the three fires the Nov 9 to 10 run named
SD_CHECK_PAIRS = (("logistic", "logistic_x"), ("logistic", "hgb_mono"))   # the pairs of the fold-to-fold check


def _mean_over(col, keep):
    part = col[np.asarray(keep, dtype=bool)]
    return float(np.nanmean(part)) if part.notna().any() else np.nan


def task_scores(p, y, w, fire, veg_of_fire, group_of_fire=None):
    """Fold scores of one set of held-out predictions: the 20%-budget recall
    averaged over fires (main), the same over forest and over shrubland
    fires, recall at every budget and the within-fire AUC. With
    group_of_fire (fire -> "older" or "recent"), also the main score over
    the older and over the recent fires."""
    groups = ("older", "recent") if group_of_fire is not None else ()
    if len(p) == 0:
        return {"main": np.nan, "main_forest": np.nan, "main_shrubland": np.nan, "auc_within": np.nan,
                **{c: np.nan for c in BUDGET_COLS}, "n_fires": 0, **{f"main_{g}": np.nan for g in groups}}
    t = sc.fire_table(p, y, w, fire)
    s = sc.summarize(t, p, y, w)
    veg = t.index.map(veg_of_fire)
    col = t[MAIN_COL]
    out = {"main": s["main"], "auc_within": s["auc_within"], "n_fires": s["n_fires"],
           **{c: s[c] for c in BUDGET_COLS}}
    for g in ("forest", "shrubland"):
        out[f"main_{g}"] = _mean_over(col, veg == g)
    for g in groups:
        out[f"main_{g}"] = _mean_over(col, t.index.map(group_of_fire) == g)
    return out


def leave_one_fire_out(d):
    """d: fire -> a model's score minus severity's. The mean over fires, and
    the smallest and largest mean with one fire left out, with that fire."""
    d = pd.Series(d, dtype=float).dropna()
    without = (d.sum() - d) / (len(d) - 1)
    return {"mean": float(d.mean()), "smallest": float(without.min()), "smallest_without": without.idxmin(),
            "largest": float(without.max()), "largest_without": without.idxmax()}


def holm_in_family(out):
    """Holm's adjustment over the rows of sets A, B and C that carry a
    p-value. The secondary set C0 and severity stay outside (NaN)."""
    adj = pd.Series(np.nan, index=out.index)
    tested = out["set"].isin(ms.SET_ORDER) & out["p"].notna()
    adj[tested] = holm(out.loc[tested, "p"].to_numpy())
    return adj


def mean_difference(a, b):
    """Mean of a minus mean of b from the unrounded fold scores."""
    return float(np.mean(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def two_by_two(first, second, w):
    """Weighted shares of the four combinations of two 0/1 labels."""
    first, second, w = np.asarray(first, bool), np.asarray(second, bool), np.asarray(w, float)
    total = w.sum()
    return {"both": float(w[first & second].sum() / total), "first_only": float(w[first & ~second].sum() / total),
            "second_only": float(w[~first & second].sum() / total), "neither": float(w[~first & ~second].sum() / total)}


def feature_auc(x, y, w, fire):
    """Mean over fires of the weighted AUC of one feature against a label."""
    vals = [sc.weighted_auc(x[fire == f], y[fire == f], w[fire == f]) for f in np.unique(fire)]
    return float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan


def test_to_train_ratio(folds, n_clusters):
    n_test = folds.groupby(["repeat", "fold"])["cluster_id"].nunique()
    return cp.cluster_ratio(n_test.to_numpy(), n_clusters)


test_to_train_ratio.__test__ = False       # a function of the report, not a test


# ------------------------------------------------------------ fold scores

def fold_scores(out, extra=None):
    """Every task's scores in its fold. With extra (a dict), the main label's
    held-out predictions are also kept for the three added checks:
    extra["fires"] gets one row per task and held-out fire (score at the 20%
    budget, calibration intercept and slope), extra["pooled"] gets the
    predictions, labels and weights of every fold per (model, set)."""
    common = pickle.load(open(out / "common.pkl", "rb"))
    fire, veg = common["fire"], common["veg"]
    veg_of_fire = dict(zip(fire, veg))
    group_of_fire = {f: "older" if o else "recent" for f, o in zip(fire, common["older"])}
    name_of_fire = dict(zip(fire, common["fire_name"]))
    rows = []
    by_fold = {}
    for path in sorted((out / "tasks").glob("*.pkl")):
        res = pickle.load(open(path, "rb"))
        by_fold.setdefault((res["repeat"], res["fold"]), []).append(res)
    for (r, k), tasks in sorted(by_fold.items()):
        pack = pickle.load(open(out / "packs" / f"fold_{r}_{k}.pkl", "rb"))
        for res in tasks:
            e = pack["labels"][res["label"]]
            te, p = e["test"], np.asarray(res["p_test"], dtype=float)
            idx = "ndvi" if res["label"] == "ndvi" else "nbr"
            y, f = e["y"][te], fire[te]
            w_reg = common["registered_w_test"][idx][te]
            w = w_reg if res["scoring"] == "registered" else e["w_test"][te]
            row = {k2: res[k2] for k2 in ("repeat", "fold", "label", "scoring", "model", "set")}
            row.update(best=res["best"], seconds=res["seconds"], n_test=len(te))
            row.update(task_scores(p, y, w, f, veg_of_fire))
            if res["label"] == "main" and res["scoring"] == "corrected":
                row.update({k2: v for k2, v in task_scores(p, y, w, f, veg_of_fire, group_of_fire).items()
                            if k2 in ("main_older", "main_recent")})
                t = sc.fire_table(p, y, w, f)
                names = t.index.map(name_of_fire)
                row["main_without3"] = _mean_over(t[MAIN_COL], ~names.isin(NAMED_FIRES))
                if extra is not None:
                    for ev, tr in t.iterrows():
                        m = f == ev
                        cal = ex.calibration(p[m], y[m], w[m])
                        extra.setdefault("fires", []).append(
                            {"repeat": res["repeat"], "fold": res["fold"], "model": res["model"], "set": res["set"],
                             "event_id": ev, "fire_name": name_of_fire[ev], "veg_group": veg_of_fire[ev],
                             "fire_group": group_of_fire[ev], "score": tr[MAIN_COL], "points": int(tr["n"]),
                             "slow_share": tr["slow_share"], "cal_intercept": cal["intercept"], "cal_slope": cal["slope"]})
                    extra.setdefault("pooled", {}).setdefault((res["model"], res["set"]), []).append((p, y, w))
                row["main_registered_weights"] = task_scores(p, y, w_reg, f, veg_of_fire)["main"]
                st = ~common["unstable"][te]
                row["main_stable"] = task_scores(p[st], y[st], w[st], f[st], veg_of_fire)["main"]
                o = pack["outcome"]
                keep = o["keep"][te]
                os_ = task_scores(p[keep], o["positive"][te][keep], o["weight"][te][keep], f[keep], veg_of_fire)
                row.update({f"out_{c}": os_[c] for c in BUDGET_COLS + ["auc_within", "n_fires"]})
                row["out_points"] = int(keep.sum())
                row["out_settled_not_labeled"] = pack["outcome"]["settled_not_labeled"]
            rows.append(row)
    return pd.DataFrame(rows), common


def wide(F, value, label="main", scoring="corrected"):
    """folds x (model, set) for one label and scoring."""
    g = F[(F["label"] == label) & (F["scoring"] == scoring)]
    return g.pivot_table(index=["repeat", "fold"], columns=["model", "set"], values=value)


def versus_severity(W, ratio):
    """One row per (model, set): mean, SD, the unrounded mean difference from
    severity only, the corrected resampled t-test and Holm over the rows of
    sets A, B and C. Folds where a score is undefined are left out of that
    row (only the older or recent split can have such folds)."""
    sev = W[("severity", "-")]
    rows = []
    for model in f2.MODEL_ORDER:
        for s in ALL_SETS:
            if (model, s) not in W.columns:
                continue
            col = W[(model, s)]
            row = {"model": model, "set": s, "secondary": s == "C0", "mean": float(col.mean()), "sd": float(col.std(ddof=1)),
                   "folds": int(col.notna().sum())}
            if model != "severity":
                d = (col - sev).dropna()
                t = cp.corrected_ttest(d.to_numpy(), ratio)
                row.update(diff=mean_difference(d, 0.0), se=t["se"], t=t["t"], p=t["p"], ci_low=t["ci_low"], ci_high=t["ci_high"])
            rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_in_family(out)
    return out


def lead_by_fire(B, chosen):
    """Do a few fires carry the lead? B: one row per task and held-out fire.
    Returns (by_fire, lead): each fire's score averaged over the repeats for
    severity and for each model on its chosen set, and per model the mean
    difference over fires with each fire left out in turn."""
    cols = {"severity": ("severity", "-"), **{m: (m, chosen[m]) for m in f2.MODEL_ORDER[1:]}}
    per = B.groupby(["event_id", "model", "set"])["score"].mean().unstack(["model", "set"])
    info = B.drop_duplicates("event_id").set_index("event_id")[["fire_name", "veg_group", "fire_group"]]
    by_fire = info.join(pd.DataFrame({m: per[c] for m, c in cols.items()}))
    rows = []
    for m in f2.MODEL_ORDER[1:]:
        d = by_fire[m] - by_fire["severity"]
        by_fire[f"{m}_minus_severity"] = d
        r = leave_one_fire_out(pd.Series(d.to_numpy(), index=by_fire["fire_name"].to_numpy()))
        rows.append({"model": m, "set": chosen[m], "fires": int(d.notna().sum()), "fires_ahead_of_severity": int((d > 0).sum()),
                     "mean_over_fires": r["mean"], "smallest_without_one": r["smallest"], "fire_left_out_smallest": r["smallest_without"],
                     "largest_without_one": r["largest"], "fire_left_out_largest": r["largest_without"]})
    return by_fire.reset_index().sort_values(["veg_group", "fire_group", "fire_name"]), pd.DataFrame(rows)


def lead_by_group(by_fire, models):
    """One row per vegetation group, fire group and model: the number of
    fires, the mean over them of severity's score and of the model's (each
    fire's score already averaged over the repeats), the mean difference and
    the number of fires where the model is ahead (a tie is not ahead)."""
    rows = []
    for (veg, group), g in by_fire.groupby(["veg_group", "fire_group"], sort=True):
        for m in models:
            d = g[[m, "severity"]].dropna()
            rows.append({"veg_group": veg, "fire_group": group, "model": m, "fires": len(d),
                         "severity": float(d["severity"].mean()), "score": float(d[m].mean()),
                         "minus_severity": float((d[m] - d["severity"]).mean()),
                         "fires_ahead": int((d[m] > d["severity"]).sum())})
    return pd.DataFrame(rows)


def label_share_table(lab):
    """Per vegetation group and for all: labeled points, slow points, the
    share of the labeled burned area (the labels' weights) that is slow, and
    the same for points with an unstable label. lab: model_labels.csv."""
    d = lab[lab["labeled_nbr"].astype(bool)]
    rows = []
    for name, g in [("all", d)] + list(d.groupby("veg_group", sort=True)):
        w = g["weight_nbr"].to_numpy(dtype=float)
        slow, unstable = g["slow_nbr"].to_numpy(dtype=float), g["unstable"].to_numpy(dtype=bool)
        rows.append({"veg_group": name, "labeled_points": len(g), "slow_points": int(slow.sum()),
                     "slow_share": float((w * slow).sum() / w.sum()), "unstable_points": int(unstable.sum()),
                     "unstable_share": float((w * unstable).sum() / w.sum())})
    return pd.DataFrame(rows)


def calibration_tables(B, pooled):
    """Calibration fire by fire. Per (model, set): each fire's intercept and
    slope (its median over the repeats), their spread across fires, and the
    intercept and slope of all held-out predictions pooled. Also the pooled
    reliability table in ten bins."""
    rows, bins = [], []
    for (model, s), g in B.groupby(["model", "set"], sort=False):
        per_fire = g.groupby("event_id")[["cal_intercept", "cal_slope"]].median()
        p, y, w = (np.concatenate([part[i] for part in pooled[(model, s)]]) for i in range(3))
        cal = ex.calibration(p, y, w)
        row = {"model": model, "set": s, "fires": len(per_fire), "pooled_intercept": cal["intercept"], "pooled_slope": cal["slope"]}
        for name in ("intercept", "slope"):
            v = per_fire[f"cal_{name}"].dropna()
            q = v.quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy() if len(v) else [np.nan] * 5
            row.update({f"{name}_fires_defined": len(v), f"{name}_min": q[0], f"{name}_q25": q[1], f"{name}_median": q[2],
                        f"{name}_q75": q[3], f"{name}_max": q[4]})
        rows.append(row)
        bins.append(ex.reliability_bins(p, y, w, 10).assign(model=model, set=s))
    order = {m: i for i, m in enumerate(f2.MODEL_ORDER)}
    table = pd.DataFrame(rows)
    table = table.sort_values(["model", "set"], key=lambda c: c.map(order) if c.name == "model" else c.map(ALL_SETS.index))
    return table.reset_index(drop=True), pd.concat(bins, ignore_index=True)[["model", "set", "bin", "mean_risk", "observed", "weight"]]


def older_recent(F, ratio):
    """The model table over older fires and over recent fires separately."""
    parts = []
    for g in ("older", "recent"):
        t = versus_severity(wide(F, f"main_{g}"), ratio).drop(columns="p_holm")
        t.insert(0, "fire_group", g)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def fold_sd_table(W, ratio, set_name="A"):
    """Each model on one feature set: its mean, the standard deviation of its
    own fold scores, the standard error of its mean in the form the
    one-standard-error rule uses (the square root of 1/folds plus the ratio,
    times that standard deviation), and its difference from severity only
    with the standard error of that difference (the corrected t-test's)."""
    sev = W[("severity", "-")]
    rows = []
    for model in f2.MODEL_ORDER:
        s = "-" if model == "severity" else set_name
        col = W[(model, s)]
        sd = float(col.std(ddof=1))
        row = {"model": model, "set": s, "folds": int(col.notna().sum()), "mean": float(col.mean()), "sd_across_folds": sd,
               "se_of_mean": float(np.sqrt(1 / col.notna().sum() + ratio) * sd), "minus_severity": np.nan, "se_of_difference": np.nan}
        if model != "severity":
            row.update(minus_severity=mean_difference(col, sev), se_of_difference=cp.corrected_ttest((col - sev).to_numpy(), ratio)["se"])
        rows.append(row)
    return pd.DataFrame(rows)


def fold_sd_pairs(W, pairs=SD_CHECK_PAIRS, set_name="A"):
    """For each pair of models on one feature set: the second's mean minus
    the first's (from unrounded fold scores), each model's fold-to-fold
    standard deviation, and whether the difference is smaller than each."""
    rows = []
    for first, second in pairs:
        a, b = W[(first, set_name)], W[(second, set_name)]
        d, sd_a, sd_b = mean_difference(b, a), float(a.std(ddof=1)), float(b.std(ddof=1))
        rows.append({"first": first, "second": second, "set": set_name, "difference_in_mean": d, "sd_first": sd_a, "sd_second": sd_b,
                     "smaller_than_sd_first": bool(abs(d) < sd_a), "smaller_than_sd_second": bool(abs(d) < sd_b)})
    return pd.DataFrame(rows)


def step_two_on_each_set(W, ratio, sets=ALL_SETS[1:]):
    """Step 2 of the choice (the simplest model within one standard error of
    the best) read with every model on the same feature set, one row per
    set. A side table: the rule itself puts each model on its own chosen
    set. A set that lacks a model's column is left out."""
    rows = []
    for s in sets:
        if any((m, s) not in W.columns for m in f2.MODEL_ORDER[1:]):
            continue
        table = pd.DataFrame({"severity": W[("severity", "-")], **{m: W[(m, s)] for m in f2.MODEL_ORDER[1:]}})
        r = ms.choose_model(table, ratio)
        rows.append({"set": s, "best": r["best"], "se": r["se"], "bar": r["bar"], "chosen": r["chosen"],
                     "chosen_paired": r["chosen_paired"], **{f"mean_{k}": v for k, v in r["means"].items()},
                     **{f"margin_{k}": v - r["bar"] for k, v in r["means"].items()}})
    return pd.DataFrame(rows)


def choice(W, ratio):
    """The two-step choice on a folds x (model, set) table."""
    rows, chosen = [], {}
    for model in f2.MODEL_ORDER[1:]:
        r = ms.choose_feature_set(W[model][[s for s in ms.SET_ORDER if s in W[model].columns]], ratio)
        chosen[model] = r["chosen"]
        rows.append({"step": "feature set", "model": model, "best": r["best"], "se": r["se"], "bar": r["bar"],
                     "chosen": r["chosen"], "chosen_paired": r["chosen_paired"], **{f"mean_{k}": v for k, v in r["means"].items()}})
    table = pd.DataFrame({"severity": W[("severity", "-")], **{m: W[(m, chosen[m])] for m in f2.MODEL_ORDER[1:]}})
    r = ms.choose_model(table, ratio)
    rows.append({"step": "model", "model": "all", "best": r["best"], "se": r["se"], "bar": r["bar"], "chosen": r["chosen"],
                 "chosen_paired": r["chosen_paired"], **{f"mean_{k}": v for k, v in r["means"].items()}})
    return pd.DataFrame(rows), chosen, r["chosen"]


def main(out):
    out = Path(out)
    extra = {}
    F, common = fold_scores(out, extra)
    F.to_csv(out / "fold_scores.csv", index=False)
    folds = pd.read_csv(out / "model_folds.csv")
    done = F.groupby(["repeat", "fold"]).ngroups
    ratio = test_to_train_ratio(folds[folds.set_index(["repeat", "fold"]).index.isin(
        F.set_index(["repeat", "fold"]).index.unique())], common["n_clusters"])
    one = F[(F["model"] == "severity") & (F["scoring"] == "corrected")]
    per_repeat = one.groupby(["label", "repeat"])["n_test"].sum().groupby("label").first()
    main_one = one[one["label"] == "main"].groupby("repeat")[["out_points", "out_settled_not_labeled"]].sum().iloc[0]
    lines = [f"folds scored: {done}; tasks: {len(F)}; test-to-train ratio in clusters: {ratio:.4f}",
             "labeled points scored in one repeat, per label: " + ", ".join(f"{k} {int(v)}" for k, v in per_repeat.items()),
             f"outcome score, one repeat: {int(main_one['out_points'])} labeled points of older fires with a settled "
             f"year-15 status; {int(main_one['out_settled_not_labeled'])} settled points left out for lacking a year-3 index"]
    primary = versus_severity(wide(F, "main"), ratio)
    for c in ("main_forest", "main_shrubland", "auc_within") + tuple(BUDGET_COLS):
        primary[c] = [float(wide(F, c)[(m, s)].mean()) for m, s in zip(primary["model"], primary["set"])]
    primary.to_csv(out / "primary.csv", index=False)
    outcome = versus_severity(wide(F, "out_recall_20"), ratio)
    for c in ["out_" + b for b in BUDGET_COLS] + ["out_auc_within"]:
        outcome[c] = [float(wide(F, c)[(m, s)].mean()) for m, s in zip(outcome["model"], outcome["set"])]
    auc = versus_severity(wide(F, "out_auc_within"), ratio).rename(columns=lambda c: c if c in ("model", "set") else f"auc_{c}")
    outcome = outcome.merge(auc, on=["model", "set"])
    outcome.to_csv(out / "outcome.csv", index=False)

    ch_primary, sets_primary, pick = choice(wide(F, "main"), ratio)
    ch_outcome, sets_outcome, pick_outcome = choice(wide(F, "out_recall_20"), ratio)
    pd.concat([ch_primary.assign(score="primary"), ch_outcome.assign(score="outcome")]).to_csv(out / "choice.csv", index=False)

    # the registered scoring beside the corrected scoring, set A
    reg = []
    W, Wreg, Wrw = wide(F, "main"), wide(F, "main", scoring="registered"), wide(F, "main_registered_weights")
    for model in ("severity", "logistic", "logistic_l2", "hgb"):
        s = "-" if model == "severity" else "A"
        registered = Wreg[(model, s)] if (model, s) in Wreg.columns else Wrw[(model, s)]
        reg.append({"model": model, "registered_scoring": float(registered.mean()), "corrected_scoring": float(W[(model, s)].mean()),
                    "difference": mean_difference(W[(model, s)], registered),
                    "registered_minus_severity": mean_difference(registered, Wrw[("severity", "-")]),
                    "corrected_minus_severity": mean_difference(W[(model, s)], W[("severity", "-")])})
    pd.DataFrame(reg).to_csv(out / "registered_rows.csv", index=False)

    # gains over severity at 10%, 20% and 30%, both scores
    rows = []
    for model, s in zip(primary["model"], primary["set"]):
        if model == "severity":
            continue
        row = {"model": model, "set": s, "chosen_set": sets_primary.get(model) == s}
        for b in ("recall_10", "recall_20", "recall_30"):
            row[f"primary_gain_{b[-2:]}"] = mean_difference(wide(F, b)[(model, s)], wide(F, b)[("severity", "-")])
            row[f"outcome_gain_{b[-2:]}"] = mean_difference(wide(F, "out_" + b)[(model, s)], wide(F, "out_" + b)[("severity", "-")])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "budgets.csv", index=False)

    # logistic and severity under the other labels and on stable points
    rows = []
    for label, value in (("main", "main"), ("main, stable points", "main_stable"), ("bestj", "main"), ("own", "main"), ("ndvi", "main")):
        Wl = wide(F, value, label=label.split(",")[0])
        t = cp.corrected_ttest((Wl[("logistic", "A")] - Wl[("severity", "-")]).to_numpy(), ratio)
        rows.append({"label": label, "severity": float(Wl[("severity", "-")].mean()), "logistic": float(Wl[("logistic", "A")].mean()),
                     "diff": mean_difference(Wl[("logistic", "A")], Wl[("severity", "-")]), "se": t["se"], "p": t["p"],
                     "ci_low": t["ci_low"], "ci_high": t["ci_high"]})
    pd.DataFrame(rows).to_csv(out / "label_checks.csv", index=False)

    rows = []
    for label in ("main", "ndvi"):
        Wl = wide(F, "main", label=label)
        for model in f2.MODEL_ORDER:
            s = "-" if model == "severity" else "A"
            row = {"label": label, "model": model, "mean": float(Wl[(model, s)].mean()), "sd": float(Wl[(model, s)].std(ddof=1))}
            if model != "severity":
                t = cp.corrected_ttest((Wl[(model, s)] - Wl[("severity", "-")]).to_numpy(), ratio)
                row.update(diff=mean_difference(Wl[(model, s)], Wl[("severity", "-")]), se=t["se"], p=t["p"])
            for c in ("recall_10", "recall_30", "main_forest", "main_shrubland"):
                row[c] = float(wide(F, c, label=label)[(model, s)].mean())
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "ndvi_models.csv", index=False)

    # the two labels on the full data, and single-feature AUCs
    lab = pd.read_csv(out / "model_labels.csv")
    label_share_table(lab).to_csv(out / "label_shares.csv", index=False)
    both = lab[lab["labeled_nbr"] & lab["labeled_ndvi"]]
    rows = []
    for name, g in [("all", both)] + list(both.groupby("veg_group")):
        rows.append({"veg_group": name, "points": len(g),
                     **two_by_two(g["slow_nbr"] == 1, g["slow_ndvi"] == 1, g["weight_nbr"].to_numpy())})
    pd.DataFrame(rows).rename(columns={"both": "slow_under_both", "first_only": "slow_under_nbr_only",
                                       "second_only": "slow_under_ndvi_only", "neither": "slow_under_neither"}).to_csv(out / "label_2x2.csv", index=False)
    design = np.load(out / "design.npy")
    meta = json.loads((out / "design_columns.json").read_text())
    fire, rows = common["fire"], []
    for col in [f2.ORDERED_SEVERITY] + [c for c in meta["sets"]["C"] if c not in ("sev2", "sev3", "sev4", "forest", "log_acres", "fire_precip_mm", "fire_tmean_c")]:
        x = design[:, meta["columns"].index(col)]
        row = {"feature": col}
        for idx in ("nbr", "ndvi"):
            m = lab[f"labeled_{idx}"].to_numpy(dtype=bool)
            for name, part in (("all", m), ("forest", m & (common["veg"] == "forest")), ("shrubland", m & (common["veg"] == "shrubland"))):
                row[f"auc_{idx}_{name}"] = feature_auc(x[part], lab[f"slow_{idx}"].to_numpy()[part], lab[f"weight_{idx}"].to_numpy()[part], fire[part])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "feature_auc.csv", index=False)

    # the three checks added on Nov 18, from the saved held-out predictions
    B = pd.DataFrame(extra["fires"])
    B.to_csv(out / "calibration_by_fire.csv", index=False)
    by_fire, lead = lead_by_fire(B, sets_primary)
    by_fire.to_csv(out / "by_fire.csv", index=False)
    lead_by_group(by_fire, list(f2.MODEL_ORDER[1:])).to_csv(out / "lead_by_group.csv", index=False)
    lead.to_csv(out / "lead_by_fire.csv", index=False)
    without3 = versus_severity(wide(F, "main_without3"), ratio).drop(columns="p_holm")
    without3.to_csv(out / "without_three_fires.csv", index=False)
    cal, rel = calibration_tables(B, extra["pooled"])
    cal.to_csv(out / "calibration.csv", index=False)
    rel.to_csv(out / "reliability.csv", index=False)
    split = older_recent(F, ratio)
    split.to_csv(out / "older_recent.csv", index=False)
    secondary = "C0" in meta["sets"]
    lines.append("feature set C " + ("includes soil; C0 (C without soil) is a secondary row, outside Holm's adjustment and the choice"
                                     if secondary else "has no soil yet: the soil batch has not been added"))

    agree = "agree" if pick == pick_outcome and sets_primary == sets_outcome else "DISAGREE"
    lines += [f"primary score, chosen feature set per model: {sets_primary}",
              f"primary score, the rule picks: {pick} on set {sets_primary.get(pick, '-')}",
              f"outcome score, the same rule would pick: {pick_outcome} on set {sets_outcome.get(pick_outcome, '-')}; the two scores {agree}",
              f"processor time of the fits: {F['seconds'].sum() / 3600:.1f} hours"]
    if pick != "severity":
        r = lead[lead["model"] == pick].iloc[0]
        c = cal[(cal["model"] == pick) & (cal["set"] == sets_primary[pick])].iloc[0]
        s = split[(split["model"] == pick) & (split["set"] == sets_primary[pick])].set_index("fire_group")
        w3 = without3[(without3["model"] == pick) & (without3["set"] == sets_primary[pick])].iloc[0]
        lines += [f"the pick against severity, fire by fire: ahead in {r['fires_ahead_of_severity']} of {r['fires']} fires; mean over fires "
                  f"{r['mean_over_fires']:+.4f}; with one fire left out between {r['smallest_without_one']:+.4f} (without "
                  f"{r['fire_left_out_smallest']}) and {r['largest_without_one']:+.4f} (without {r['fire_left_out_largest']})",
                  f"the pick without {', '.join(NAMED_FIRES)}: {w3['diff']:+.4f} over severity (p {w3['p']:.4f})",
                  f"the pick's calibration: pooled intercept {c['pooled_intercept']:+.3f}, slope {c['pooled_slope']:.3f}; across fires "
                  f"the slope's quartiles are {c['slope_q25']:.2f}, {c['slope_median']:.2f}, {c['slope_q75']:.2f}",
                  f"the pick over older fires: {s.loc['older', 'diff']:+.4f} over severity (p {s.loc['older', 'p']:.4f}); over recent "
                  f"fires: {s.loc['recent', 'diff']:+.4f} (p {s.loc['recent', 'p']:.4f})"]
    # the fold-to-fold check added on Nov 18 after the results were seen; reported, the rule decides
    sd_table, sd_pairs = fold_sd_table(wide(F, "main"), ratio), fold_sd_pairs(wide(F, "main"))
    sd_table.to_csv(out / "fold_sd.csv", index=False)
    sd_pairs.to_csv(out / "fold_sd_pairs.csv", index=False)
    lines.append("fold-to-fold standard deviation of the primary score on set A (reported check): "
                 + ", ".join(f"{r.model} {r.sd_across_folds:.4f}" for r in sd_table.itertuples()))
    for r in sd_pairs.itertuples():
        lines.append(f"{r.second} minus {r.first} on set {r.set}: {r.difference_in_mean:+.4f}; {r.first}'s standard deviation "
                     f"{r.sd_first:.4f} ({'smaller' if r.smaller_than_sd_first else 'not smaller'}), {r.second}'s {r.sd_second:.4f} "
                     f"({'smaller' if r.smaller_than_sd_second else 'not smaller'})")
    by_set = step_two_on_each_set(wide(F, "main"), ratio)
    by_set.to_csv(out / "step_two_by_set.csv", index=False)
    model_step = ch_primary[ch_primary["step"] == "model"].iloc[0]
    lines.append(f"the pick's mean minus the bar of step 2: {model_step[f'mean_{pick}'] - model_step['bar']:+.4f}")
    lines.append("step 2 read with every model on one feature set (side table, not the rule): "
                 + "; ".join(f"set {r['set']}: {r['chosen']} (bar {r['bar']:.4f}, logistic {r['mean_logistic']:.4f})"
                             for _, r in by_set.iterrows()))
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return F


if __name__ == "__main__":
    import paths
    main(paths.MODEL_OUT)
