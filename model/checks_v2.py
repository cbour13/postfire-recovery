"""Five checks of the Nov 9 to 10 run, rerun after Christian's choice of Nov 18
(docs/model_spec.md, section 12.2): for the chosen model (logistic on set A)
with the interaction logistic and constrained boosting on set A beside it.
Severity only is fitted and scored beside them in the three split checks,
which are read as differences from severity. Main label throughout.

Split checks (--splits). Each split is tuned, fitted and scored like a fold
of the validation (model/validate_v2.build_pack, model/fit_v2.run_fold):
  older to recent   the 18 older fires train, the 18 recent fires are held out
  region            each of the four registered regions held out in turn
                    (model/regions.py)
  random            shuffled five folds of the labeled points, seed 42,
                    ignoring fires (model/folds.random_point_folds); cutoffs
                    tuned on the fold's training points, thresholds, status
                    and censoring weights from the full data; inner folds
                    are plain five folds of the training points, each with
                    its own cutoffs

Explanation (--explain), on the held-out fires of the 30 registered folds.
The validation did not save its fitted models, so each fold's model is
fitted again with the setting its saved fit chose, and must reproduce the
saved held-out predictions (to 1e-12) or the step stops.
  permutation importance  10 shuffles per fold and feature, seeds (42,
                          repeat, fold): within each held-out fire for
                          point-level features, across the held-out fires for
                          log acres and forest; severity's three indicators
                          move together (model/explain.py)
  partial dependence      severity class 1 to 4; distance to the fire's edge
                          and baseline NDVI, each at 25 weighted quantiles
                          (2% to 98%); baseline NDVI added on Nov 18 at
                          Christian's request
Every model is handed a row rebuilt from set A's columns (expand): the
interaction logistic's products with the forest indicator and constrained
boosting's ordered severity are recomputed after every change to a row.

Tables (--report), written under the model's output folder in checks/:
  split_scores.csv    per split and model: the primary score over the held-out
                      fires, severity's, the difference, fires ahead, by
                      vegetation group, and the same fires' 30-fold scores
  split_by_fire.csv   each held-out fire's score per model in each split
  split_cutoffs.csv   the cutoffs each split tuned and the clusters behind them
  region_mean.csv     the mean over the four regions
  random_folds.csv    the five random folds' scores per model
  random_gap.csv      random-fold mean beside the 30 grouped folds' mean
  importance.csv      mean drop in the primary score per model and feature
  partial_dependence.csv  mean predicted risk per model, feature and value
  checks_report.txt   what ran

Usage: .venv/bin/python model/checks_v2.py --splits | --explain | --report [--jobs N]

References (docs/references_checked.md):
  Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.
    https://doi.org/10.1023/A:1010933404324
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import explain as ex  # noqa: E402
import features as ft  # noqa: E402
import fit  # noqa: E402
import fit_v2 as f2  # noqa: E402
import folds as fd  # noqa: E402
import labels as lb  # noqa: E402
import paths  # noqa: E402
import scores as sc  # noqa: E402

MODELS = ("severity", "logistic", "logistic_x", "hgb_mono")     # severity: the reference of the split checks
EXPLAINED = ("logistic", "logistic_x", "hgb_mono")
SET = "A"
BASE = list(ft.SET_A)
POINT_LEVEL = [c for c in BASE if c not in ft.FIRE_LEVEL]
VEG = ("forest", "shrubland")
SPLITS = ("all",) + VEG
REGION_COUNTS = {"north": 10, "sierra": 9, "central": 5, "socal": 12}     # as registered on Nov 9
N_PERM = 10
PD_POINTS = 25
PD_QUANTILE_FEATURES = ("dist_to_edge_m", "baseline_ndvi")     # partial dependence at 25 weighted quantiles each
N_JOBS = 9
TOLERANCE = 1e-12
MAIN_COL = sc.recall_col(sc.MAIN_BUDGET)


def out_dir():
    return paths.MODEL_OUT / "checks"


# ------------------------------------------------------------ small pieces

def expand(model, Z):
    """The model's own row from set A's columns (model/fit_v2.expand)."""
    return f2.expand(model, Z, BASE)


def older_recent_split(fire_table):
    """The held-out fires of the older-to-recent split: the recent fires."""
    return sorted(fire_table.index[fire_table["fire_group"] == "recent"])


def region_splits(regions):
    """[(region, its fires)] in the regions' sorted order. regions: fire -> region."""
    regions = pd.Series(regions)
    return [(r, sorted(regions.index[regions == r])) for r in sorted(regions.unique())]


def check_regions(regions):
    counts = pd.Series(regions).value_counts().to_dict()
    if counts != REGION_COUNTS:
        raise SystemExit(f"the regions are not the registered ones: {counts}")


def against_severity(model_scores, severity_scores, veg_of_fire):
    """One split's per-fire scores against severity's: means over the fires
    where both exist, for all, forest and shrubland fires, and the number of
    fires where the model is ahead (a tie is not ahead)."""
    d = pd.DataFrame({"m": pd.Series(model_scores, dtype=float), "s": pd.Series(severity_scores, dtype=float)}).dropna()
    veg = d.index.map(veg_of_fire)
    out = {"fires": len(d), "fires_ahead": int((d["m"] > d["s"]).sum()), "score": float(d["m"].mean()),
           "severity": float(d["s"].mean()), "minus_severity": float((d["m"] - d["s"]).mean())}
    for g in VEG:
        part = d[veg == g]
        out[f"fires_{g}"] = len(part)
        for name, value in (("score", part["m"]), ("severity", part["s"]), ("minus_severity", part["m"] - part["s"])):
            out[f"{name}_{g}"] = float(value.mean()) if len(part) else np.nan
    return out


def random_fold_of_point(labeled):
    """Fold 0 to 4 of every labeled point (-1 elsewhere): the registered
    shuffled five folds of the labeled points."""
    labeled = np.asarray(labeled, dtype=bool)
    fold = np.full(len(labeled), -1)
    fold[labeled] = fd.random_point_folds(int(labeled.sum()))
    return fold


def random_inner_positions(train_positions):
    """The inner splits of a random fold: plain five folds of its training
    points, as (training positions, validation positions)."""
    train_positions = np.asarray(train_positions)
    return [(train_positions[a], train_positions[b]) for a, b in fd.random_point_splits(len(train_positions))]


def setting(model, name):
    """The candidate setting whose printed name (model/fit.label) is name."""
    for cand in f2.candidates(model):
        if fit.label(cand) == name:
            return cand
    raise ValueError(f"{model} has no setting named {name!r}")


def feature_groups():
    """feature -> (its columns in BASE, how it is shuffled)."""
    g = {"severity": ([BASE.index(c) for c in ft.SEVERITY], "within")}
    for c in BASE:
        if c not in ft.SEVERITY:
            g[c] = ([BASE.index(c)], "across" if c in ft.FIRE_LEVEL else "within")
    return g


def can_run(model, item):
    """A model with one setting needs no inner split. A tuned model runs
    only when every inner split of the item could be built."""
    return len(f2.candidates(model)) == 1 or not item["inner_failed"]


def region_means(S, columns):
    """Per model, the mean of the given columns over the regions where the
    model ran, and over the regions where every model ran. S: the split
    scores (one row per split and model; not_run filled where a cell was not
    run)."""
    reg = S[S["check"] == "region"]
    ran = reg[reg["not_run"].isna()]
    every = ran.groupby("split")["model"].nunique()
    common = every.index[every == reg["model"].nunique()]
    parts = []
    for over, part in (("regions where the model ran", ran), ("regions where every model ran", ran[ran["split"].isin(common)])):
        g = part.groupby("model", sort=False)
        t = g[list(columns)].mean()
        t.insert(0, "regions", g.size())
        t.insert(0, "over", over)
        parts.append(t.reset_index())
    return pd.concat(parts, ignore_index=True)[["over", "model", "regions"] + list(columns)]


def gap(random_scores, grouped_scores):
    """Mean of the random folds' scores minus mean of the grouped folds'."""
    return float(np.mean(np.asarray(random_scores, dtype=float)) - np.mean(np.asarray(grouped_scores, dtype=float)))


def quantile_values(x, w):
    """25 weighted quantiles of a feature, 2% to 98%: the values at which
    its partial dependence is read."""
    return ex.weighted_quantiles(x, w, np.linspace(0.02, 0.98, PD_POINTS))


distance_values = quantile_values          # the name of the first version, for distance to edge


def not_run_note(failed):
    """Why a tuned model has no result in a split: the table note."""
    return ("left empty (Christian, Nov 18): the model is tuned on five inner splits and "
            + "; ".join(f"inner split {x['inner']} could not be built ({x['reason']})" for x in failed)
            + ": the registered censoring model has an ownership group with point-years and no censoring event "
              "among that inner split's training fires (docs/model_spec.md, section 12)")


# ------------------------------------------------------------ shared inputs

def design_part(columns):
    meta = json.loads((paths.MODEL_OUT / "design_columns.json").read_text())
    design = np.load(paths.MODEL_OUT / "design.npy", mmap_mode="r")
    return np.ascontiguousarray(design[:, [meta["columns"].index(c) for c in columns]])


def set_columns():
    return json.loads((paths.MODEL_OUT / "design_columns.json").read_text())["sets"][SET]


def save_atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=5)
    os.replace(tmp, path)


# ------------------------------------------------------------ split checks

def inner_entries(eng, strata, train_fires):
    """The inner tuning splits of a set of training fires, for the main
    label: the registered five folds of their clusters, each with the label
    step redone on its own training fires and its validation fires weighted
    from those fires' censoring models (fix 2). Returns (entries, failed):
    an inner split whose censoring model cannot be fitted is listed in
    failed instead of stopping everything."""
    import validate_v2 as v2
    labeled, area = eng.labeled["nbr"], eng.pts["nbr"].area
    inner, failed = [], []
    for j, (val, inner_train) in enumerate(v2.inner_fires(eng, strata, train_fires)):
        try:
            fl_j = eng.fold(inner_train)
            w_score = area * v2.heldout_matrix(eng, "nbr", inner_train)[:, 2]
        except RuntimeError as err:
            if "did not converge" not in str(err):
                raise
            failed.append({"inner": j, "reason": str(err), "validation_fires": list(val)})
            continue
        _, _, y_j = v2.label_arrays(eng, "main", fl_j)
        tr = np.flatnonzero(labeled & np.isin(eng.fire, inner_train))
        va = np.flatnonzero(labeled & np.isin(eng.fire, val))
        if np.any(fl_j.train_weight["nbr"][tr] <= 0) or np.any(w_score[va] <= 0):
            raise ValueError("an inner split's point has no year-3 censoring weight")
        inner.append({"tr": tr, "va": va, "y": y_j, "w_fit": fl_j.train_weight["nbr"], "w_score": w_score})
    return inner, failed


def split_pack(eng, strata, held):
    """What the fits of a split with the fires `held` held out need, for the
    main label: the same steps as model/validate_v2.build_pack (checked
    against it in split_items), except that an inner split whose censoring
    model cannot be fitted is listed in the third return value instead of
    stopping everything. Returns (entry, inner, failed, fold labels)."""
    import validate_v2 as v2
    train_fires = [f for f in eng.fire_table.index if f not in set(held)]
    fl = eng.fold(train_fires)
    is_test = np.isin(eng.fire, held)
    _, labeled, y = v2.label_arrays(eng, "main", fl)
    area = eng.pts["nbr"].area
    entry = {"y": y, "w_train": fl.train_weight["nbr"], "w_test": area * v2.heldout_matrix(eng, "nbr", train_fires)[:, 2],
             "train": np.flatnonzero(labeled & ~is_test), "test": np.flatnonzero(labeled & is_test)}
    if np.any(entry["w_test"][entry["test"]] <= 0) or np.any(entry["w_train"][entry["train"]] <= 0):
        raise ValueError("a labeled point has no year-3 censoring weight")
    inner, failed = inner_entries(eng, strata, train_fires)
    return entry, inner, failed, fl


def same_as_build_pack(eng, strata, held, entry, inner):
    """True when split_pack's output equals validate_v2.build_pack's for the
    main label (only possible where every inner split can be built)."""
    import validate_v2 as v2
    e = v2.build_pack(eng, strata, 0, 0, held, with_outcome=False)["labels"]["main"]
    same = all(np.array_equal(entry[k], e[k], equal_nan=True) for k in ("y", "w_train", "w_test", "train", "test"))
    same &= len(inner) == len(e["inner"])
    for a, b in zip(inner, e["inner"]):
        same &= all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("tr", "va", "y", "w_fit", "w_score"))
    return bool(same)


def split_items(eng, strata):
    """One dict per split with everything its fits need."""
    items = [("older_recent", "older to recent", older_recent_split(eng.fire_table))]
    regions = pd.read_csv(paths.MODEL_OUT / "model_regions.csv").set_index("event_id")["region"]
    check_regions(regions)
    items += [("region", name, held) for name, held in region_splits(regions)]
    out, checked = [], False
    for check, name, held in items:
        entry, inner, failed, fl = split_pack(eng, strata, held)
        if not failed and not checked:
            if not same_as_build_pack(eng, strata, held, entry, inner):
                raise SystemExit("the split's inputs differ from the validation's fold machinery")
            checked = True
        cut = {v: {"chosen": fl.cutoffs["nbr"][v]["chosen_cutoff"], "best": fl.cutoffs["nbr"][v]["best_cutoff"],
                   "clusters": fl.cutoffs["nbr"][v]["n_units"]} for v in VEG}
        out.append({"check": check, "split": name, "y": entry["y"], "w_fit": entry["w_train"], "w_score": entry["w_test"],
                    "train": entry["train"], "test": entry["test"], "inner": inner, "inner_failed": failed, "cutoffs": cut})
        print(f"prepared {check}: {name} ({len(held)} fires held out; inner splits built {len(inner)} of {len(inner) + len(failed)}"
              + "".join(f"; inner split {x['inner']}: {x['reason']}" for x in failed) + ")", flush=True)
    if not checked:
        raise SystemExit("no split could be checked against the validation's fold machinery")
    labeled, ri3 = eng.labeled["nbr"], eng.ri3["nbr"]
    w = eng.full().train_weight["nbr"]
    fold = random_fold_of_point(labeled)
    for k in range(fd.RANDOM_SPLITS):
        train, test = np.flatnonzero(labeled & (fold != k)), np.flatnonzero(fold == k)

        def labels_from(positions):
            mask = np.zeros(len(labeled), dtype=bool)
            mask[positions] = True
            fl = eng.full(point_mask=mask)
            return lb.slow_labels(ri3, eng.veg, fl.chosen("nbr"), labeled), fl
        y, fl = labels_from(train)
        inner = [{"tr": tr, "va": va, "y": labels_from(tr)[0], "w_fit": w, "w_score": w}
                 for tr, va in random_inner_positions(train)]
        cut = {v: {"chosen": fl.cutoffs["nbr"][v]["chosen_cutoff"], "best": fl.cutoffs["nbr"][v]["best_cutoff"],
                   "clusters": fl.cutoffs["nbr"][v]["n_units"]} for v in VEG}
        out.append({"check": "random", "split": f"fold {k}", "y": y, "w_fit": w, "w_score": w, "train": train,
                    "test": test, "inner": inner, "inner_failed": [], "cutoffs": cut})
    print("prepared random: five folds", flush=True)
    return out


def run_split_task(model, X, item, fire, path):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        res = f2.run_fold(model, f2.columns(model, set_columns()), f2.candidates(model), X, item["y"], item["w_fit"],
                          fire, item["train"], item["test"], item["inner"])
    res.update(check=item["check"], split=item["split"], model=model)
    save_atomic(Path(path), res)
    return res["seconds"]


def run_splits(jobs=N_JOBS):
    import duckdb
    from joblib import Parallel, delayed
    import compare_models as cm
    from label_engine import LabelEngine
    out = out_dir()
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    con = duckdb.connect(str(paths.WAREHOUSE), read_only=True)
    eng = LabelEngine(con)
    common = pickle.load(open(paths.MODEL_OUT / "common.pkl", "rb"))
    if not np.array_equal(common["point_id"], eng.point_id):
        raise SystemExit("point order differs between the validation and the label engine")
    strata, _ = cm.make_folds(eng)
    items = split_items(eng, strata)
    con.close()
    save_atomic(out / "split_items.pkl", [{k: v for k, v in it.items() if k != "inner"} for it in items])
    X = {m: design_part(f2.columns(m, set_columns())) for m in MODELS}
    todo = []
    for it in items:
        for m in MODELS:
            path = out / "tasks" / f"{it['check']}__{it['split'].replace(' ', '_')}__{m}.pkl"
            if not can_run(m, it):
                print(f"not run: {m} in {it['check']}, {it['split']} (an inner tuning split could not be built)", flush=True)
            elif not path.exists():
                todo.append(delayed(run_split_task)(m, X[m], it, eng.fire, str(path)))
    print(f"{len(items)} splits prepared in {(time.perf_counter() - start) / 60:.1f} min; {len(todo)} fits to run "
          f"on {jobs} workers", flush=True)
    start = time.perf_counter()
    seconds = Parallel(n_jobs=jobs, batch_size=1)(todo)
    print(f"ran {len(seconds)} fits in {(time.perf_counter() - start) / 60:.1f} min ({sum(seconds) / 3600:.2f} CPU-hours)", flush=True)


# -------------------------------------------------------------- explanation

def explain_task(model, r, k, grids, path):
    """Permutation importance and partial dependence of one model on one
    fold's held-out fires, after refitting it with its saved setting."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        root = paths.MODEL_OUT
        e = pickle.load(open(root / "packs" / f"fold_{r}_{k}.pkl", "rb"))["labels"]["main"]
        saved = pickle.load(open(root / "tasks" / f"main__corrected__{model}__{SET}__{r}_{k}.pkl", "rb"))
        common = pickle.load(open(root / "common.pkl", "rb"))
        fire, veg_of_fire = common["fire"], dict(zip(common["fire"], common["veg"]))
        cols = f2.columns(model, set_columns())
        X, base = design_part(cols), design_part(BASE)
        train, test = e["train"], e["test"]
        if not np.array_equal(expand(model, base[test]), X[test]):
            raise SystemExit(f"{model}: the rebuilt rows differ from the design")
        sp = f2.spec(model, cols)
        est = sp.fit(setting(model, saved["best"]), X[train], e["y"][train], fit.unit_mean(e["w_train"][train]))
        p = sp.predict(est, X[test])[None]
        worst = float(np.max(np.abs(p - np.asarray(saved["p_test"], dtype=float))))
        if not worst <= TOLERANCE:
            raise SystemExit(f"{model}, repeat {r} fold {k}: the refit differs from the saved predictions by {worst:.3g}")
        y, w, f = e["y"][test], e["w_test"][test], fire[test]
        fire_veg = np.array([veg_of_fire[x] for x in f])

        def predict(Z):
            return sp.predict(est, expand(model, Z))[None]

        def score(pred):
            t = sc.fire_table(pred, y, w, f, (sc.MAIN_BUDGET,))
            col, v = t[MAIN_COL].to_numpy(), np.array([veg_of_fire[x] for x in t.index])
            return {"all": _mean(col), "forest": _mean(col[v == "forest"]), "shrubland": _mean(col[v == "shrubland"])}

        imp = ex.permutation_importance(predict, base[test], f, feature_groups(), score, N_PERM, [42, r, k])
        rows = []
        sev_cols = [BASE.index(c) for c in ft.SEVERITY]
        for split in SPLITS:
            m = np.ones(len(y), dtype=bool) if split == "all" else fire_veg == split
            if not m.any():
                continue
            sev = ex.partial_dependence(predict, base[test][m], w[m], sev_cols, ex.SEVERITY_PATTERNS)
            rows += [{"split": split, "feature": "severity", "value": c + 1, "risk": v} for c, v in enumerate(sev)]
            for feature in PD_QUANTILE_FEATURES:
                d = ex.partial_dependence(predict, base[test][m], w[m], [BASE.index(feature)], grids[feature][:, None])
                rows += [{"split": split, "feature": feature, "value": g, "risk": v} for g, v in zip(grids[feature], d)]
    res = {"model": model, "repeat": r, "fold": k, "importance": imp, "partial_dependence": pd.DataFrame(rows),
           "refit_difference": worst, "setting": saved["best"]}
    save_atomic(Path(path), res)
    return worst


def _mean(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def run_explain(jobs=N_JOBS):
    from joblib import Parallel, delayed
    out = out_dir()
    (out / "explain").mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(paths.MODEL_OUT / "model_labels.csv")
    labeled = lab["labeled_nbr"].to_numpy(dtype=bool)
    values = design_part(list(PD_QUANTILE_FEATURES))
    grids = {f: quantile_values(values[labeled, i], lab["weight_nbr"].to_numpy(dtype=float)[labeled])
             for i, f in enumerate(PD_QUANTILE_FEATURES)}
    folds_ = sorted(tuple(int(v) for v in p.stem.split("_")[1:]) for p in (paths.MODEL_OUT / "packs").glob("fold_*.pkl"))
    todo = []
    for r, k in folds_:
        for m in EXPLAINED:
            path = out / "explain" / f"{m}__{r}_{k}.pkl"
            if not path.exists():
                todo.append(delayed(explain_task)(m, r, k, grids, str(path)))
    print(f"{len(folds_)} folds, {len(EXPLAINED)} models; {len(todo)} refits to run on {jobs} workers", flush=True)
    start = time.perf_counter()
    worst = Parallel(n_jobs=jobs, batch_size=1)(todo)
    print(f"ran {len(worst)} refits in {(time.perf_counter() - start) / 60:.1f} min; largest difference from the saved "
          f"held-out predictions: {max(worst) if worst else 0.0:.3g}", flush=True)


# ------------------------------------------------------------------ report

def report():
    import manifest
    out = out_dir()
    root = paths.MODEL_OUT
    common = pickle.load(open(root / "common.pkl", "rb"))
    fire = common["fire"]
    veg_of_fire = dict(zip(fire, common["veg"]))
    name_of_fire = dict(zip(fire, common["fire_name"]))
    group_of_fire = {f: "older" if o else "recent" for f, o in zip(fire, common["older"])}
    items = pickle.load(open(out / "split_items.pkl", "rb"))
    cv = pd.read_csv(root / "by_fire.csv").set_index("event_id")           # each fire's mean over the five repeats, set A
    lines = []

    score_rows, fire_rows, cut_rows, random_rows = [], [], [], []
    for it in items:
        te = it["test"]
        y, w, f = it["y"][te], it["w_score"][te], fire[te]
        per_fire, auc, best = {}, {}, {}
        for m in MODELS:
            path = out / "tasks" / f"{it['check']}__{it['split'].replace(' ', '_')}__{m}.pkl"
            if not can_run(m, it):
                continue                                  # a tuned model where an inner split could not be built
            res = pickle.load(open(path, "rb"))
            t = sc.fire_table(np.asarray(res["p_test"], dtype=float), y, w, f)
            per_fire[m], auc[m], best[m] = t[MAIN_COL], float(np.nanmean(t["auc"])), res["best"]
            if it["check"] == "random":
                veg = t.index.map(veg_of_fire)
                random_rows.append({"fold": it["split"], "model": m, "main": _mean(t[MAIN_COL]),
                                    "main_forest": _mean(t[MAIN_COL][veg == "forest"]),
                                    "main_shrubland": _mean(t[MAIN_COL][veg == "shrubland"]), "auc_within": auc[m],
                                    "fires": len(t), "test_points": len(te), "setting": res["best"]})
        info = t[["n", "slow_share"]]
        for ev in per_fire["severity"].index:
            fire_rows.append({"check": it["check"], "split": it["split"], "event_id": ev, "fire_name": name_of_fire[ev],
                              "veg_group": veg_of_fire[ev], "fire_group": group_of_fire[ev], "points": int(info.loc[ev, "n"]),
                              "slow_share": float(info.loc[ev, "slow_share"]),
                              **{m: float(per_fire[m][ev]) if m in per_fire else np.nan for m in MODELS}})
        cut_rows.append({"check": it["check"], "split": it["split"],
                         **{f"{v}_{k}": it["cutoffs"][v][k] for v in VEG for k in ("chosen", "best", "clusters")},
                         "inner_splits_built": fd.INNER_SPLITS - len(it["inner_failed"]),
                         "inner_splits_failed": "; ".join(f"inner split {x['inner']}: {x['reason']}" for x in it["inner_failed"])})
        if it["check"] == "random":
            continue
        for m in MODELS[1:]:
            if m not in per_fire:
                score_rows.append({"check": it["check"], "split": it["split"], "model": m,
                                   "not_run": not_run_note(it["inner_failed"])})
                continue
            r = against_severity(per_fire[m], per_fire["severity"], veg_of_fire)
            same = against_severity(cv[m].reindex(per_fire[m].index), cv["severity"].reindex(per_fire[m].index), veg_of_fire)
            score_rows.append({"check": it["check"], "split": it["split"], "model": m, **r, "auc_within": auc[m],
                               "auc_within_severity": auc["severity"], "setting": best[m],
                               **{f"same_fires_30fold_{k}": v for k, v in same.items()
                                  if k in ("score", "severity", "minus_severity", "fires_ahead", "minus_severity_forest",
                                           "minus_severity_shrubland")}})
    S, Fr, Cu, R = (pd.DataFrame(x) for x in (score_rows, fire_rows, cut_rows, random_rows))
    S.to_csv(out / "split_scores.csv", index=False)
    Fr.to_csv(out / "split_by_fire.csv", index=False)
    Cu.to_csv(out / "split_cutoffs.csv", index=False)
    R.to_csv(out / "random_folds.csv", index=False)
    if "not_run" not in S.columns:
        S["not_run"] = np.nan
    num = ["score", "severity", "minus_severity", "score_forest", "severity_forest", "minus_severity_forest",
           "score_shrubland", "severity_shrubland", "minus_severity_shrubland", "same_fires_30fold_minus_severity"]
    region_mean = region_means(S, num)
    region_mean.to_csv(out / "region_mean.csv", index=False)

    # random folds beside the 30 grouped folds (corrected scoring, set A)
    G = pd.read_csv(root / "fold_scores.csv")
    G = G[(G["label"] == "main") & (G["scoring"] == "corrected")]
    rows = []
    for m in MODELS:
        g = G[(G["model"] == m) & (G["set"] == ("-" if m == "severity" else SET))]
        rr, rs = R[R["model"] == m], R[R["model"] == "severity"]
        gs = G[(G["model"] == "severity")]
        row = {"model": m, "random_folds": len(rr), "grouped_folds": len(g)}
        for col in ("main", "main_forest", "main_shrubland"):
            row.update({f"random_{col}": float(rr[col].mean()), f"grouped_{col}": float(g[col].mean()),
                        f"gap_{col}": gap(rr[col], g[col]),
                        f"random_{col}_minus_severity": float(rr[col].mean() - rs[col].mean()),
                        f"grouped_{col}_minus_severity": float(g[col].mean() - gs[col].mean())})
        row["random_main_sd"] = float(rr["main"].std(ddof=1))
        rows.append(row)
    RG = pd.DataFrame(rows)
    RG.to_csv(out / "random_gap.csv", index=False)

    # explanation
    files = sorted((out / "explain").glob("*.pkl"))
    if files:
        E = [pickle.load(open(p, "rb")) for p in files]
        imp = pd.concat([e["importance"].assign(model=e["model"], repeat=e["repeat"], fold=e["fold"]) for e in E], ignore_index=True)
        pdp = pd.concat([e["partial_dependence"].assign(model=e["model"], repeat=e["repeat"], fold=e["fold"]) for e in E],
                        ignore_index=True)
        imp_t = (imp.groupby(["model", "feature", "scheme", "split"], sort=False)
                 .agg(importance=("importance", "mean"), sd_over_folds=("importance", "std"), base=("base", "mean"),
                      folds=("importance", "count")).reset_index())
        imp_t.to_csv(out / "importance.csv", index=False)
        pd_t = (pdp.groupby(["model", "split", "feature", "value"], sort=False)
                .agg(risk=("risk", "mean"), folds=("risk", "count")).reset_index())
        pd_t.to_csv(out / "partial_dependence.csv", index=False)
        worst = max(e["refit_difference"] for e in E)
        lines.append(f"explanation: {len(E)} refits ({len(E) // len(EXPLAINED)} folds x {len(EXPLAINED)} models); largest "
                     f"difference between a refit's held-out predictions and the saved ones: {worst:.3g}")

    for it in items:
        if it["check"] != "random":
            part = S[(S["check"] == it["check"]) & (S["split"] == it["split"])]
            lines.append(f"{it['check']}, {it['split']}: " + "; ".join(
                f"{r.model} not run" if isinstance(r.not_run, str) else
                f"{r.model} {r.score:.4f} against severity {r.severity:.4f} ({r.minus_severity:+.4f}, ahead in "
                f"{int(r.fires_ahead)} of {int(r.fires)} fires; same fires in the 30 folds {r.same_fires_30fold_minus_severity:+.4f})"
                for r in part.itertuples()))
    for over, part in region_mean.groupby("over", sort=False):
        lines.append(f"mean over the {over}, minus severity: " + "; ".join(
            f"{r.model} {r.minus_severity:+.4f} ({r.regions} regions)" for r in part.itertuples()))
    for it in items:
        if it["inner_failed"]:
            lines.append(f"note, {it['check']}, {it['split']}: the tuned models (interaction logistic, constrained boosting) are "
                         + not_run_note(it["inner_failed"]))
    lines.append("random five folds on points against the 30 grouped folds (gap = random minus grouped): " + "; ".join(
        f"{r.model} {r.random_main:.4f} against {r.grouped_main:.4f} ({r.gap_main:+.4f})" for r in RG.itertuples()))
    (out / "checks_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    manifest.write(out, manifest.build({"main": paths.WAREHOUSE}, {"step": "checks report", "models": list(MODELS), "set": SET},
                                       note="Phase 8 checks after the choice (docs/model_spec.md, section 12.2)."))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", action="store_true")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--jobs", type=int, default=N_JOBS)
    args = parser.parse_args(argv)
    if args.splits:
        run_splits(args.jobs)
    if args.explain:
        run_explain(args.jobs)
    if args.report:
        report()


if __name__ == "__main__":
    main()
