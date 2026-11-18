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
import fit_v2 as f2  # noqa: E402
import model_select as ms  # noqa: E402
import scores as sc  # noqa: E402
from holm import holm  # noqa: E402

BUDGET_COLS = [sc.recall_col(b) for b in sc.BUDGETS]


def task_scores(p, y, w, fire, veg_of_fire):
    """Fold scores of one set of held-out predictions: the 20%-budget recall
    averaged over fires (main), the same over forest and over shrubland
    fires, recall at every budget and the within-fire AUC."""
    if len(p) == 0:
        return {"main": np.nan, "main_forest": np.nan, "main_shrubland": np.nan, "auc_within": np.nan,
                **{c: np.nan for c in BUDGET_COLS}, "n_fires": 0}
    t = sc.fire_table(p, y, w, fire)
    s = sc.summarize(t, p, y, w)
    veg = t.index.map(veg_of_fire)
    col = t[sc.recall_col(sc.MAIN_BUDGET)]
    out = {"main": s["main"], "auc_within": s["auc_within"], "n_fires": s["n_fires"],
           **{c: s[c] for c in BUDGET_COLS}}
    for g in ("forest", "shrubland"):
        part = col[veg == g]
        out[f"main_{g}"] = float(np.nanmean(part)) if part.notna().any() else np.nan
    return out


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

def fold_scores(out):
    common = pickle.load(open(out / "common.pkl", "rb"))
    fire, veg = common["fire"], common["veg"]
    veg_of_fire = dict(zip(fire, veg))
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
    severity only, the corrected resampled t-test and Holm over the rows."""
    sev = W[("severity", "-")]
    rows = []
    for model in f2.MODEL_ORDER:
        for s in ("-", "A", "B", "C"):
            if (model, s) not in W.columns:
                continue
            col = W[(model, s)]
            row = {"model": model, "set": s, "mean": float(col.mean()), "sd": float(col.std(ddof=1)), "folds": int(col.notna().sum())}
            if model != "severity":
                t = cp.corrected_ttest((col - sev).to_numpy(), ratio)
                row.update(diff=mean_difference(col, sev), se=t["se"], t=t["t"], p=t["p"], ci_low=t["ci_low"], ci_high=t["ci_high"])
            rows.append(row)
    out = pd.DataFrame(rows)
    tested = out["p"].notna()
    out.loc[tested, "p_holm"] = holm(out.loc[tested, "p"].to_numpy())
    return out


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
    F, common = fold_scores(out)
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

    agree = "agree" if pick == pick_outcome and sets_primary == sets_outcome else "DISAGREE"
    lines += [f"primary score, chosen feature set per model: {sets_primary}",
              f"primary score, the rule picks: {pick} on set {sets_primary.get(pick, '-')}",
              f"outcome score, the same rule would pick: {pick_outcome} on set {sets_outcome.get(pick_outcome, '-')}; the two scores {agree}",
              f"processor time of the fits: {F['seconds'].sum() / 3600:.1f} hours"]
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return F


if __name__ == "__main__":
    import paths
    main(paths.MODEL_OUT)
