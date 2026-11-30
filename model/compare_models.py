"""The recovery model, first run: the slow label, the folds, four models and
their scores on held-out fires.

  1. Full-data labels (model/label_engine.py): the NBR cutoff per vegetation
     group with its J curve, the two robustness labels for the second run
     (model/validate_models.py; below the fire's own 1-5 threshold; NDVI),
     shares labeled slow.
  2. Label stability: the re-pooling bootstrap, 199 draws, seed 42; a point
     is unstable when its label differs from the main label in more than 10%
     of draws (all draws count for every point; its year-3 RI is fixed, so
     only the cutoff moves).
  3. Folds (model/folds.py): StratifiedGroupKFold, 6 folds x 5 repeats,
     seeds 42 to 46, one row per inference cluster.
  4. Fold labels: cutoffs, own thresholds and training weights from each
     fold's training fires only.
  5. Models (model/fit.py), feature version A, nested tuning inside each
     fold's training fires; folds run in parallel processes.
  6. Scores (model/scores.py) on held-out and training fires. Held-out fires
     are weighted with ipcw_weights.parquet; training fires with the fold's
     refitted weights.

Writes model_*.csv into model/paths.MODEL_OUT. Usage: .venv/bin/python model/compare_models.py
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import fit  # noqa: E402
import folds as fd  # noqa: E402
import labels as lb  # noqa: E402
import scores as sc  # noqa: E402
from label_engine import VEG, LabelEngine  # noqa: E402

import paths  # noqa: E402

WAREHOUSE = paths.WAREHOUSE
RESULTS = paths.MODEL_OUT
N_JOBS = 9
UNSTABLE = 0.10
WINDOW = 5
MODEL_ORDER = ("severity", "logistic", "logistic_l2", "hgb")
RESULT_KEYS = ("best_cutoff", "best_j", "se", "chosen_cutoff", "chosen_j", "n_points",
               "n_units", "positive_weight_share", "n_undefined_draws")


def show(df, digits=4):
    print(df.to_string(index=False, float_format=lambda v: f"{v:.{digits}f}"))


def cutoff_rows(fl, scope, repeat=-1, fold=-1):
    rows = []
    for idx, by_veg in fl.cutoffs.items():
        for veg, r in by_veg.items():
            rows.append({"scope": scope, "repeat": repeat, "fold": fold, "idx": idx,
                         "veg_group": veg, **{k: r[k] for k in RESULT_KEYS},
                         "chosen_at_edge": lb.at_edge(r["chosen_cutoff"], r["grid"]),
                         "best_at_edge": lb.at_edge(r["best_cutoff"], r["grid"]),
                         "n_gap_now": fl.n_gap_now[idx]})
    return rows


def curve_rows(fl):
    rows = []
    for idx, by_veg in fl.cutoffs.items():
        for veg, r in by_veg.items():
            grid = r["grid"]
            rows.append(pd.DataFrame({"idx": idx, "veg_group": veg, "cutoff": grid,
                                      "j": r["curve"], "se_bootstrap": r["se_curve"],
                                      "is_best": np.arange(len(grid)) == r["best_index"],
                                      "is_chosen": np.arange(len(grid)) == r["chosen_index"]}))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------ 1. labels

def full_labels(eng, full, points):
    out = points[["point_id", "event_id", "fire_name", "fire_group", "veg_group",
                  "severity_class"]].copy()
    for idx in eng.indices:
        out[f"labeled_{idx}"] = eng.labeled[idx]
        out[f"ri_y3_{idx}"] = eng.ri3[idx]
        out[f"slow_{idx}"] = lb.slow_labels(eng.ri3[idx], eng.veg, full.chosen(idx),
                                            eng.labeled[idx])
        out[f"weight_{idx}"] = np.where(eng.labeled[idx], full.train_weight[idx], 0.0)
    tau = out["event_id"].map(full.own_tau).to_numpy(float)
    out["tau_y3_own"] = tau
    out["slow_own"] = np.where(eng.labeled["nbr"], (eng.ri3["nbr"] < tau).astype(float), np.nan)
    return out


def weighted_share(flag, w):
    return float((w * flag).sum() / w.sum()) if w.sum() > 0 else np.nan


def label_shares(lab):
    rows = []
    for (veg, sev), g in lab.groupby(["veg_group", "severity_class"]):
        n, d = g[g["labeled_nbr"]], g[g["labeled_ndvi"]]
        rows.append({"veg_group": veg, "severity": sev, "n_labeled": len(n),
                     "slow_main": weighted_share(n["slow_nbr"], n["weight_nbr"]),
                     "slow_own_threshold": weighted_share(n["slow_own"], n["weight_nbr"]),
                     "slow_ndvi": weighted_share(d["slow_ndvi"], d["weight_ndvi"])})
    for veg, g in lab.groupby("veg_group"):
        n, d = g[g["labeled_nbr"]], g[g["labeled_ndvi"]]
        rows.append({"veg_group": veg, "severity": "all", "n_labeled": len(n),
                     "slow_main": weighted_share(n["slow_nbr"], n["weight_nbr"]),
                     "slow_own_threshold": weighted_share(n["slow_own"], n["weight_nbr"]),
                     "slow_ndvi": weighted_share(d["slow_ndvi"], d["weight_ndvi"])})
    return pd.DataFrame(rows)


def print_curve_window(fl, idx="nbr"):
    for veg in VEG:
        r = fl.cutoffs[idx][veg]
        b, c = r["best_index"], r["chosen_index"]
        grid = r["grid"]
        show_idx = sorted(set(range(max(0, b - WINDOW), min(len(grid), b + WINDOW + 1))) | {c})
        print(f"\n  {idx.upper()} {veg}: best {r['best_cutoff']:.2f} (J {r['best_j']:.4f}, "
              f"SE {r['se']:.4f}); chosen {r['chosen_cutoff']:.2f} (J {r['chosen_j']:.4f}); "
              f"bar J >= {r['best_j'] - r['se']:.4f}"
              + ("; CHOSEN AT GRID EDGE" if lb.at_edge(r["chosen_cutoff"], grid) else "")
              + ("; BEST AT GRID EDGE" if lb.at_edge(r["best_cutoff"], grid) else ""))
        t = pd.DataFrame({"cutoff": grid[show_idx], "J": r["curve"][show_idx],
                          "SD_boot": r["se_curve"][show_idx],
                          "mark": ["best" if i == b else "chosen" if i == c else ""
                                   for i in show_idx]})
        show(t)


# --------------------------------------------------------- 2. stability

def stability(eng, full, lab, n_draws=lb.N_DRAWS):
    res = eng.stability("nbr", n_draws=n_draws)
    draws = res.draws
    differ = np.zeros(len(lab))
    for veg in VEG:
        m = (eng.veg == veg) & eng.labeled["nbr"]
        c_main = full.chosen("nbr")[veg]
        c_d = draws[f"{veg}_chosen_cutoff"].to_numpy(dtype=float)
        ri = eng.ri3["nbr"][m]
        main = ri[:, None] < c_main
        alt = ri[:, None] < c_d[None, :]
        differ[m] = (main != alt).mean(axis=1)
    lab["share_draws_differ"] = np.where(eng.labeled["nbr"], differ, np.nan)
    lab["unstable"] = np.where(eng.labeled["nbr"], differ > UNSTABLE, False)
    return res


def stability_tables(lab, res, full):
    n = lab[lab["labeled_nbr"]]
    rows = []
    for keys, g in list(n.groupby(["veg_group", "severity_class"])) + \
            [((v, "all"), g) for v, g in n.groupby("veg_group")]:
        rows.append({"veg_group": keys[0], "severity": keys[1], "n_labeled": len(g),
                     "n_unstable": int(g["unstable"].sum()),
                     "unstable_share_weighted": weighted_share(g["unstable"], g["weight_nbr"])})
    by = pd.DataFrame(rows)
    d = res.draws
    cut = []
    for veg in VEG:
        c = d[f"{veg}_chosen_cutoff"]
        cut.append({"veg_group": veg, "main": full.chosen("nbr")[veg],
                    "draw0": res.estimate[f"{veg}_chosen_cutoff"],
                    "p2.5": c.quantile(0.025), "median": c.median(), "p97.5": c.quantile(0.975),
                    "min": c.min(), "max": c.max(),
                    "share_draws_other_cutoff": float((c != full.chosen("nbr")[veg]).mean()),
                    "n_missing": int(c.isna().sum())})
    return by, pd.DataFrame(cut)


# ------------------------------------------------------- 3-4. folds

def make_folds(eng):
    fires = eng.fire_table.reset_index()
    strata = fd.cluster_strata(fires)
    F = fd.outer_folds(strata)
    F = F.merge(fires, on="cluster_id")[["repeat", "seed", "fold", "cluster_id", "stratum",
                                         "event_id", "fire_name", "fire_group", "veg_group"]]
    return strata, F.sort_values(["repeat", "fold", "cluster_id", "event_id"]).reset_index(drop=True)


def fold_labels(eng, F):
    out, cut_rows, tau_rows = {}, [], []
    for (r, k), g in F.groupby(["repeat", "fold"]):
        test_fires = set(g["event_id"])
        train_fires = [f for f in eng.fire_table.index if f not in test_fires]
        fl = eng.fold(train_fires)
        out[(r, k)] = (fl, sorted(test_fires))
        cut_rows += cutoff_rows(fl, "fold", r, k)
        tau_rows.append(pd.DataFrame({"scope": "fold", "repeat": r, "fold": k,
                                      "event_id": fl.own_tau.index,
                                      "role": np.where(fl.own_tau.index.isin(test_fires),
                                                       "test", "train"),
                                      "tau_y3": fl.own_tau.to_numpy()}))
    return out, cut_rows, tau_rows


# ----------------------------------------------------------- 5. models

def run_models(eng, X, strata, fold_out):
    labeled = eng.labeled["nbr"]
    tasks, ys = [], {}
    for (r, k), (fl, test_fires) in fold_out.items():
        test_fire = np.isin(eng.fire, test_fires)
        y = lb.slow_labels(eng.ri3["nbr"], eng.veg, fl.chosen("nbr"), labeled)
        ys[(r, k)] = y
        for name in ("hgb", "logistic_l2", "logistic", "severity"):
            tasks.append(((r, k, name), name, X, y, fl.train_weight["nbr"], eng.fire,
                          eng.cluster, strata, labeled & ~test_fire, labeled & test_fire))
    results = Parallel(n_jobs=N_JOBS)(delayed(fit.run_task)(*t) for t in tasks)
    return dict(results), ys


# ----------------------------------------------------------- 6. scores

def score_all(eng, fold_out, results, ys, full):
    labeled = eng.labeled["nbr"]
    fire_rows, fold_rows, tune_rows = [], [], []
    for (r, k, name), res in results.items():
        fl, test_fires = fold_out[(r, k)]
        test = labeled & np.isin(eng.fire, test_fires)
        train = labeled & ~np.isin(eng.fire, test_fires)
        y = ys[(r, k)]
        for role, mask, p, w in (("test", test, res["p_test"], full.train_weight["nbr"]),
                                 ("train", train, res["p_train"], fl.train_weight["nbr"])):
            t = sc.fire_table(p, y[mask], w[mask], eng.fire[mask])
            fire_rows.append(t.reset_index().assign(repeat=r, fold=k, model=name, role=role))
            s = sc.summarize(t, p, y[mask], w[mask])
            fold_rows.append({"repeat": r, "fold": k, "model": name, "role": role,
                              "params": res["best"], "seconds": res["seconds"], **s})
        tune_rows.append(res["tuning"].assign(repeat=r, fold=k, model=name,
                                              chosen=res["tuning"]["params"] == res["best"]))
    fires = pd.concat(fire_rows, ignore_index=True)
    folds_ = pd.DataFrame(fold_rows)
    sev = folds_[folds_["model"] == "severity"].set_index(["repeat", "fold", "role"])["main"]
    folds_["diff_vs_severity"] = folds_["main"] - folds_.set_index(
        ["repeat", "fold", "role"]).index.map(sev).to_numpy()
    return fires, folds_, pd.concat(tune_rows, ignore_index=True)


def model_table(folds_):
    rows = []
    for name in MODEL_ORDER:
        g = folds_[folds_["model"] == name]
        te, tr = g[g["role"] == "test"], g[g["role"] == "train"]
        rows.append({"model": name, "main_mean": te["main"].mean(), "main_sd": te["main"].std(),
                     "diff_mean": te["diff_vs_severity"].mean(),
                     "diff_sd": te["diff_vs_severity"].std(),
                     "auc_within": te["auc_within"].mean(), "auc_pooled": te["auc_pooled"].mean(),
                     "brier": te["brier_pooled"].mean(), "train_main": tr["main"].mean(),
                     "train_minus_test": tr["main"].mean() - te["main"].mean(),
                     "train_auc_within": tr["auc_within"].mean(),
                     "n_folds_test_above_train": int((te.set_index(["repeat", "fold"])["main"]
                                                      > tr.set_index(["repeat", "fold"])["main"])
                                                     .sum()),
                     **{f"curve_{sc.recall_col(b)}": te[sc.recall_col(b)].mean()
                        for b in sc.BUDGETS}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main

def main():
    timing = {}
    t0 = time.perf_counter()
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng = LabelEngine(con)
    points = con.execute("""
        SELECT point_id, event_id, fire_name, cluster_id, fire_group, veg_group, severity_class,
               area_weight, elevation_m, slope_deg, northness, dist_to_edge_m, baseline_ndvi,
               fire_acres, rain_y12_pct
        FROM mart_point_recovery ORDER BY point_id
    """).df()
    if not np.array_equal(points["point_id"].to_numpy(), eng.point_id):
        raise ValueError("point order differs")
    X = fit.design(points, fit.FEATURES_A)
    timing["setup"] = time.perf_counter() - t0

    # 1. full-data labels
    t = time.perf_counter()
    full = eng.full()
    lab = full_labels(eng, full, points)
    curves = curve_rows(full)
    cut_rows = cutoff_rows(full, "full")
    timing["full labels"] = time.perf_counter() - t
    print("=" * 78 + "\n1. FULL-DATA CUTOFFS (tuned on older fires; one-SE rule, lower cutoff)")
    show(pd.DataFrame(cut_rows)[["idx", "veg_group", "best_cutoff", "best_j", "se",
                                 "chosen_cutoff", "chosen_j", "n_points",
                                 "positive_weight_share", "chosen_at_edge", "best_at_edge",
                                 "n_undefined_draws"]])
    print_curve_window(full, "nbr")
    print("\nShare labeled slow, weighted by area x year-3 censoring weight "
          "(main = NBR cutoff; own = below the fire's own 1-5 threshold; NDVI cutoff):")
    show(label_shares(lab))
    print(f"labeled points: NBR {int(eng.labeled['nbr'].sum()):,}, "
          f"NDVI {int(eng.labeled['ndvi'].sum()):,}; gap-censored left out: "
          f"NBR {int(eng.gap['nbr'].sum())}, NDVI {int(eng.gap['ndvi'].sum())}")

    # 2. stability
    t = time.perf_counter()
    res = stability(eng, full, lab)
    timing["stability bootstrap"] = time.perf_counter() - t
    by, cut = stability_tables(lab, res, full)
    print("\n" + "=" * 78 + f"\n2. LABEL STABILITY ({len(res.draws)} re-pooling draws; "
          f"{res.seconds_per_draw:.2f} s per draw; {res.undefined_draws} draws with an undefined bin)")
    show(cut)
    print("Unstable points (label differs from the main label in > 10% of draws):")
    show(by)

    # 3-4. folds and fold labels
    t = time.perf_counter()
    strata, F = make_folds(eng)
    fold_out, rows, tau_rows = fold_labels(eng, F)
    cut_rows += rows
    timing["fold labels"] = time.perf_counter() - t
    per_fold = F.groupby(["repeat", "fold"])["cluster_id"].nunique()
    per_stratum = F.drop_duplicates(["repeat", "fold", "cluster_id"]).groupby(
        ["repeat", "fold", "stratum"]).size().unstack(fill_value=0)
    print("\n" + "=" * 78 + "\n3. FOLDS: clusters per fold "
          f"{per_fold.min()} to {per_fold.max()}; per fold and stratum:")
    show(per_stratum.agg(["min", "max"]).T.reset_index())
    cuts = pd.DataFrame(cut_rows)
    fc = cuts[cuts["scope"] == "fold"]
    print("\nChosen cutoffs across the 30 outer folds:")
    show(fc.groupby(["idx", "veg_group"]).agg(
        chosen_min=("chosen_cutoff", "min"), chosen_median=("chosen_cutoff", "median"),
        chosen_max=("chosen_cutoff", "max"), best_min=("best_cutoff", "min"),
        best_median=("best_cutoff", "median"), best_max=("best_cutoff", "max"),
        n_chosen_at_edge=("chosen_at_edge", "sum"), n_best_at_edge=("best_at_edge", "sum"),
        n_gap_now=("n_gap_now", "sum")).reset_index(), 2)
    und = sum(len(fl.undefined) for fl, _ in fold_out.values())
    print(f"fold re-pools with an undefined bin: {und}")

    # 5. models
    t = time.perf_counter()
    results, ys = run_models(eng, X, strata, fold_out)
    timing["models (parallel)"] = time.perf_counter() - t
    fires, folds_, tuning = score_all(eng, fold_out, results, ys, full)

    # verify: every model's held-out fires are the fold file's fires
    expect = F.groupby(["repeat", "fold"])["event_id"].apply(lambda s: tuple(sorted(s)))
    for name in MODEL_ORDER:
        got = (fires[(fires["model"] == name) & (fires["role"] == "test")]
               .groupby(["repeat", "fold"])["event_id"].apply(lambda s: tuple(sorted(s))))
        if not got.equals(expect):
            raise ValueError(f"{name}'s held-out fires differ from model_folds.csv")
    print("\nverify: every model scored the same held-out fires as model_folds.csv: yes")

    ft = eng.fire_table
    fires = fires.merge(ft[["fire_name", "fire_group", "veg_group"]], left_on="event_id",
                        right_index=True)
    table = model_table(folds_)
    print("\n" + "=" * 78 + "\n4. MODELS (held-out fires; mean and SD over 30 folds; "
          "diff = minus severity-only in the same fold)")
    show(table[["model", "main_mean", "main_sd", "diff_mean", "diff_sd", "auc_within",
                "auc_pooled", "brier", "train_main", "train_minus_test",
                "n_folds_test_above_train"]])
    print("\nRecall curve (held-out, mean over folds):")
    show(table[["model"] + [c for c in table.columns if c.startswith("curve_")]]
         .rename(columns=lambda c: c.replace("curve_recall_", "")))
    te = folds_[folds_["role"] == "test"]
    print("\nChosen settings across folds:")
    for name in ("logistic_l2", "hgb"):
        vc = te[te["model"] == name]["params"].value_counts()
        print(f"  {name}: " + "; ".join(f"{p} x{n}" for p, n in vc.head(4).items())
              + (f"; {len(vc) - 4} others" if len(vc) > 4 else ""))

    # fires
    held = fires[fires["role"] == "test"]
    best = table.loc[table["main_mean"].idxmax(), "model"]
    per_fire = (held.groupby(["event_id", "fire_name", "fire_group", "veg_group", "model"])
                [["recall_20", "slow_share"]].mean().reset_index())
    wide = per_fire.pivot_table(index=["event_id", "fire_name", "fire_group", "veg_group"],
                                columns="model", values="recall_20").reset_index()
    share = per_fire[per_fire["model"] == best].set_index("event_id")["slow_share"]
    wide["slow_share"] = wide["event_id"].map(share)
    wide = wide.dropna(subset=[best]).sort_values(best, ascending=False)
    cols = ["fire_name", "fire_group", "veg_group", "slow_share", best] + \
        [m for m in MODEL_ORDER if m != best]
    print(f"\n5. FIRES (held-out recall at 20%, mean over the 5 repeats; best model: {best})")
    print("highest:")
    show(wide[cols].head(5), 3)
    print("lowest:")
    show(wide[cols].tail(5).iloc[::-1], 3)

    sev_held = held[held["model"] == "severity"]
    no_slow = sev_held[sev_held["slow_share"] == 0]
    fire_share = sev_held.groupby(["event_id", "veg_group"])["slow_share"].mean().reset_index()
    rows = []
    for veg in VEG:
        rows.append({"veg_group": veg,
                     "fire_folds_held_out": int((sev_held["veg_group"] == veg).sum()),
                     "fire_folds_no_slow": int((no_slow["veg_group"] == veg).sum()),
                     "distinct_fires_no_slow": int(no_slow[no_slow["veg_group"] == veg]
                                                   ["event_id"].nunique()),
                     "median_slow_share_per_fire": fire_share[fire_share["veg_group"] == veg]
                     ["slow_share"].median()})
    print("\nHeld-out fires left out of the main score for having no slow area:")
    show(pd.DataFrame(rows))
    all_slow = int((sev_held["slow_share"] == 1).sum())
    print(f"held-out fire-folds with only slow area (within-fire AUC undefined): {all_slow}")

    # save
    RESULTS.mkdir(parents=True, exist_ok=True)
    F.to_csv(RESULTS / "model_folds.csv", index=False)
    cuts.to_csv(RESULTS / "model_cutoffs.csv", index=False)
    curves.to_csv(RESULTS / "model_cutoff_curves.csv", index=False)
    full_tau = pd.DataFrame({"scope": "full", "repeat": -1, "fold": -1,
                             "event_id": full.own_tau.index, "role": "all",
                             "tau_y3": full.own_tau.to_numpy()})
    pd.concat([full_tau] + tau_rows, ignore_index=True).to_csv(
        RESULTS / "model_own_thresholds.csv", index=False)
    lab.to_csv(RESULTS / "model_labels.csv", index=False)
    res.draws.reset_index().to_csv(RESULTS / "model_stability_draws.csv", index=False)
    tuning.to_csv(RESULTS / "model_tuning.csv", index=False)
    folds_.to_csv(RESULTS / "model_scores_fold.csv", index=False)
    fires.to_csv(RESULTS / "model_scores_fire.csv", index=False)
    table.to_csv(RESULTS / "model_scores_model.csv", index=False)
    con.close()

    timing["total"] = time.perf_counter() - t0
    secs = folds_[folds_["role"] == "test"].groupby("model")["seconds"].agg(["mean", "max"])
    print("\nTIMING: " + "; ".join(f"{k} {v / 60:.1f} min" for k, v in timing.items()))
    print("seconds per outer fold by model (one core): "
          + "; ".join(f"{m} mean {r['mean']:.1f}, max {r['max']:.1f}" for m, r in secs.iterrows()))


if __name__ == "__main__":
    main()
