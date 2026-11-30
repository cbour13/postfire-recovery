"""The recovery model, second run: rerun with the widened grids, compare the
models, test the result and explain it (decided after the first model run
and the second model questions).

  0. The first run's main results again with the cutoff grid -1.00 to 1.20
     and the 72-setting HGB grid (model/compare_models.py's steps, including
     the stability bootstrap); what moved against the first run (*_v1.csv).
  1. Corrected resampled t-tests (model/compare.py) on the 30 fold scores,
     the one-SE choice of the model to present, every score for all fires,
     forest fires and shrubland fires, and the recall curve.
  2. BOBCAT, WALKER and THOMAS: slow vs not-slow points on every feature, and
     the model table with and without them (scored without them; same fits).
  3. Checks, all four models: plain random 5-fold on points (cutoffs, inner
     folds and test folds ignore fires), older fires -> recent fires, leave
     one region out (model/regions.py), equal weight per fire in training,
     feature version B (rain in years 1 and 2; severity-only unchanged).
  4. Label checks, the chosen model and severity only: the best-J cutoff,
     below the fire's own 1-5 threshold, the NDVI label (each refit in the 30
     folds), and scores on stable-label points only (same fits).
  5. Calibration (reliability; per-fire slope and intercept), permutation
     importance by the main score and partial dependence (distance to edge,
     severity), for the chosen model and HGB, on held-out folds.
  6. A map of the older forest fire with the median held-out score.
  7. model_predictions.csv for the dashboard.

Every 30-fold check uses model_folds.csv (regenerated and checked identical
to the first run's). Fits run in parallel processes in two batches (the
label checks need the chosen model); each batch is checkpointed in
data/interim/ so --resume can restart after it.

Usage: .venv/bin/python -I model/validate_models.py [--smoke] [--resume]
"""
import argparse
import pickle
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import compare as cp  # noqa: E402
import compare_models as cm  # noqa: E402
import explain as ex  # noqa: E402
import fit  # noqa: E402
import folds as fd  # noqa: E402
import labels as lb  # noqa: E402
import plots  # noqa: E402
import scores as sc  # noqa: E402
from holm import holm  # noqa: E402
from label_engine import VEG, LabelEngine  # noqa: E402

import paths  # noqa: E402

# Superseded by model/validate_v2.py for the model validation. Its comparison with the first
# run reads *_v1.csv files from V1; none exist in the new folder, so this
# script stops there if run. No path here points at the archived results.
V1 = paths.MODEL_OUT
N_JOBS = 9
ORDER = cp.ORDER
SPLITS = ("all", "forest", "shrubland")
THREE = ("BOBCAT", "WALKER", "THOMAS")
N_BINS = 10
PD_POINTS = 25
FIRE_LEVEL = ("log_acres", "forest")
POINT_FEATURES = ["severity_class", "elevation_m", "slope_deg", "northness", "dist_to_edge_m",
                  "baseline_ndvi"]
CHECK_DROP = ("estimator", "p_train")
PAIRS = [("logistic", "severity"), ("logistic_l2", "severity"), ("hgb", "severity"),
         ("hgb", "logistic")]
warnings.filterwarnings("ignore", message="Mean of empty slice")


@dataclass
class Config:
    results: Path
    figures: Path
    checkpoint: Path
    repeats: tuple = (0, 1, 2, 3, 4)
    hgb: list = None              # HGB candidates; None = the full grid
    n_stability: int = lb.N_DRAWS
    n_draws: int = lb.N_DRAWS
    n_perm: int = 10


def config(smoke):
    if not smoke:
        return Config(paths.MODEL_OUT, paths.FIGURES, ROOT / "data" / "interim")
    out = Path("/private/tmp/claude-501/-Users-christianbour-Documents-forest-project/"
               "95de3d84-e9b4-43d6-a7c1-03aa6052996a/scratchpad/smoke")
    for d in ("out_tables", "out_figures", "interim"):
        (out / d).mkdir(parents=True, exist_ok=True)
    return Config(out / "out_tables", out / "out_figures", out / "interim", repeats=(0,),
                  hgb=fit.SPECS["hgb"].candidates[:4], n_stability=5, n_draws=49, n_perm=2)


@dataclass
class Ctx:
    cfg: Config
    eng: LabelEngine
    points: pd.DataFrame
    X: np.ndarray
    fire: np.ndarray
    cluster: np.ndarray
    veg: np.ndarray
    labeled: np.ndarray
    fire_veg: dict
    fire_name: dict
    strata: pd.Series = None
    info: dict = field(default_factory=dict)       # check -> (r, k) -> fold info


def fmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def show(df, digits=4):
    cm.show(df, digits)


def header(text):
    print("\n" + "=" * 78 + "\n" + text)


# --------------------------------------------------------------- setup

def load_points(con, eng):
    pts = con.execute("""
        SELECT point_id, event_id, fire_name, cluster_id, fire_group, veg_group, severity_class,
               area_weight, elevation_m, slope_deg, northness, dist_to_edge_m, baseline_ndvi,
               fire_acres, rain_y12_pct
        FROM mart_point_recovery ORDER BY point_id
    """).df()
    if not np.array_equal(pts["point_id"].to_numpy(), eng.point_id):
        raise ValueError("point order differs")
    xy = pd.read_csv(ROOT / "data" / "raw" / "points.csv",
                     usecols=["point_id", "longitude", "latitude"])
    pts = pts.merge(xy, on="point_id", how="left")
    if pts[["longitude", "latitude"]].isna().any().any():
        raise ValueError("points without coordinates")
    return pts


def submit(S, key, name, y, w, train, test, features=None, inner="grouped", drop=CHECK_DROP):
    cand = S.cfg.hgb if name == "hgb" else None
    return (name == "hgb", delayed(fit.run_task)(key, name, S.X, y, w, S.fire, S.cluster,
                                                  S.strata, train, test, cand, features, inner,
                                                  drop=drop))


def run_batch(tasks):
    tasks = [t for _, t in sorted(tasks, key=lambda t: not t[0])]     # HGB first
    return dict(Parallel(n_jobs=N_JOBS)(tasks))


# ------------------------------------------------------------- scoring

def score_one(S, p, y, w, pos):
    fire, veg, yy, ww = S.fire[pos], S.veg[pos], y[pos], w[pos]
    t = sc.fire_table(p, yy, ww, fire)
    t["veg_group"] = t.index.map(S.fire_veg)
    rows = []
    for split in SPLITS:
        m = np.ones(len(yy), dtype=bool) if split == "all" else veg == split
        if not m.any():
            continue
        ft = t if split == "all" else t[t["veg_group"] == split]
        rows.append({"split": split, **sc.summarize(ft, p[m], yy[m], ww[m])})
    return t, rows


def score_check(S, check, results, source=None, submask=None):
    """Fold rows (by split) and fire rows for one check's held-out fits."""
    src = source or check
    fold_rows, fire_rows = [], []
    for (chk, r, k, name), res in results.items():
        if chk != src:
            continue
        inf = S.info[src][(r, k)]
        pos = np.flatnonzero(inf["test"])
        p = res["p_test"]
        if submask is not None:
            keep = submask[pos]
            pos, p = pos[keep], p[keep]
        t, rows = score_one(S, p, inf["y"], inf["w"], pos)
        fire_rows.append(t.reset_index().assign(check=check, repeat=r, fold=k, model=name))
        fold_rows += [{"check": check, "repeat": r, "fold": k, "model": name,
                       "params": res["best"], "seconds": res.get("seconds", np.nan), **row}
                      for row in rows]
    return fire_rows, fold_rows


def with_diff(FR):
    key = ["check", "repeat", "fold", "split"]
    sev = FR[FR["model"] == "severity"].set_index(key)["main"]
    FR = FR.copy()
    FR["diff_vs_severity"] = FR["main"].to_numpy() - FR.set_index(key).index.map(sev).to_numpy()
    return FR


def check_table(FR, check, models=ORDER):
    g = FR[(FR["check"] == check) & FR["model"].isin(models)]
    t = g.groupby(["split", "model"]).agg(
        main_mean=("main", "mean"), main_sd=("main", "std"),
        diff_mean=("diff_vs_severity", "mean"), diff_sd=("diff_vs_severity", "std"),
        auc_within=("auc_within", "mean"), auc_pooled=("auc_pooled", "mean"),
        brier=("brier_pooled", "mean"), n_folds=("main", "size"),
        no_slow=("n_no_slow", "sum")).reset_index()
    t["split"] = pd.Categorical(t["split"], SPLITS)
    t["model"] = pd.Categorical(t["model"], ORDER)
    return t.sort_values(["split", "model"]).reset_index(drop=True)


def pivot_main(FR, check, split, value="main"):
    g = FR[(FR["check"] == check) & (FR["split"] == split)]
    return g.pivot_table(index=["repeat", "fold"], columns="model", values=value)


def fire_means(FIRE, check, model, col="recall_20"):
    """Each fire's held-out score, mean over the repeats it was held out in."""
    g = FIRE[(FIRE["check"] == check) & (FIRE["model"] == model)]
    return g.groupby("event_id")[col].mean()


# --------------------------------------------------------- step 0: labels

def build_labels(S):
    eng, cfg = S.eng, S.cfg
    full = eng.full()
    lab = cm.full_labels(eng, full, S.points)
    curves = cm.curve_rows(full)
    cut_rows = cm.cutoff_rows(full, "full")
    t = time.perf_counter()
    res = cm.stability(eng, full, lab, n_draws=cfg.n_stability)
    stab_seconds = time.perf_counter() - t
    by, cut = cm.stability_tables(lab, res, full)
    strata, F = cm.make_folds(eng)
    saved = pd.read_csv(paths.REGISTERED_FOLDS)
    pd.testing.assert_frame_equal(F.reset_index(drop=True), saved, check_dtype=False)
    F = F[F["repeat"].isin(cfg.repeats)].reset_index(drop=True)
    fold_out, rows, tau_rows = cm.fold_labels(eng, F)
    return {"full": full, "lab": lab, "curves": curves, "cut_rows": cut_rows + rows,
            "tau_rows": tau_rows, "stab_draws": res.draws, "stab_by": by, "stab_cut": cut,
            "stab_seconds_per_draw": res.seconds_per_draw, "stab_undefined": res.undefined_draws,
            "strata": strata, "F": F, "fold_out": fold_out, "stab_seconds": stab_seconds}


# ---------------------------------------------------------- the checks

def main_and_check_tasks(S, L, regions):
    eng, full, lab = S.eng, L["full"], L["lab"]
    ri3 = eng.ri3["nbr"]
    tasks = []
    S.info.update({c: {} for c in ("main", "equal", "B", "random", "older_recent", "loro")})
    for (r, k), (fl, test_fires) in L["fold_out"].items():
        test_fire = np.isin(S.fire, test_fires)
        y = lb.slow_labels(ri3, eng.veg, fl.chosen("nbr"), S.labeled)
        train, test = S.labeled & ~test_fire, S.labeled & test_fire
        w_tr = fl.train_weight["nbr"]
        base = {"y": y, "w": full.train_weight["nbr"], "test": test}
        S.info["main"][(r, k)] = dict(base, train=train)
        S.info["equal"][(r, k)] = base
        S.info["B"][(r, k)] = base
        w_eq = fit.equal_fire_weights(w_tr, S.fire, train)
        for name in ORDER:
            tasks.append(submit(S, ("main", r, k, name), name, y, w_tr, train, test, drop=()))
            tasks.append(submit(S, ("equal", r, k, name), name, y, w_eq, train, test))
            if name != "severity":
                tasks.append(submit(S, ("B", r, k, name), name, y, w_tr, train, test,
                                    features=fit.FEATURES_B))

    # plain random 5-fold on points
    pos = np.flatnonzero(S.labeled)
    point_fold = np.full(len(S.fire), -1)
    point_fold[pos] = fd.random_point_folds(len(pos))
    rand_cut = []
    for k in range(fd.RANDOM_SPLITS):
        test = S.labeled & (point_fold == k)
        train = S.labeled & (point_fold != k)
        fl = eng.full(point_mask=train)
        y = lb.slow_labels(ri3, eng.veg, fl.chosen("nbr"), S.labeled)
        S.info["random"][(0, k)] = {"y": y, "w": full.train_weight["nbr"], "test": test}
        rand_cut.append({"check": "random", "fold": k, **fl.chosen("nbr")})
        for name in ORDER:
            tasks.append(submit(S, ("random", 0, k, name), name, y, full.train_weight["nbr"],
                                train, test, inner="random"))

    # older fires -> recent fires; leave one region out
    ft = eng.fire_table
    splits = [("older_recent", 0, "older -> recent",
               list(ft.index[ft["fire_group"] == "older"]))]
    for k, region in enumerate(sorted(regions.unique())):
        splits.append(("loro", k, region, list(regions.index[regions != region])))
    other_cut = []
    for check, k, label, train_fires in splits:
        fl = eng.fold(train_fires)
        test_fire = ~np.isin(S.fire, train_fires)
        y = lb.slow_labels(ri3, eng.veg, fl.chosen("nbr"), S.labeled)
        train, test = S.labeled & ~test_fire, S.labeled & test_fire
        S.info[check][(0, k)] = {"y": y, "w": full.train_weight["nbr"], "test": test,
                                 "label": label}
        c = fl.cutoffs["nbr"]
        other_cut.append({"check": check, "split": label,
                          **{f"{v}_chosen": c[v]["chosen_cutoff"] for v in VEG},
                          **{f"{v}_best": c[v]["best_cutoff"] for v in VEG},
                          **{f"{v}_tuning_clusters": c[v]["n_units"] for v in VEG},
                          **{f"{v}_at_edge": lb.at_edge(c[v]["chosen_cutoff"], c[v]["grid"])
                             for v in VEG},
                          "undefined_bins": len(fl.undefined)})
        for name in ORDER:
            tasks.append(submit(S, (check, 0, k, name), name, y, fl.train_weight["nbr"],
                                train, test))
    folds_random = pd.DataFrame({"point_id": S.points["point_id"].to_numpy()[pos],
                                 "event_id": S.fire[pos], "fold": point_fold[pos]})
    return tasks, pd.DataFrame(rand_cut), pd.DataFrame(other_cut), folds_random


def label_check_tasks(S, L, models):
    eng, full = S.eng, L["full"]
    lab_ndvi = eng.labeled["ndvi"]
    tasks = []
    S.info.update({c: {} for c in ("best_j", "own", "ndvi")})
    for (r, k), (fl, test_fires) in L["fold_out"].items():
        test_fire = np.isin(S.fire, test_fires)
        train, test = S.labeled & ~test_fire, S.labeled & test_fire
        y_best = lb.slow_labels(eng.ri3["nbr"], eng.veg, fl.best("nbr"), S.labeled)
        tau = pd.Series(S.fire).map(fl.own_tau).to_numpy(dtype=float)
        y_own = np.where(S.labeled, (eng.ri3["nbr"] < tau).astype(float), np.nan)
        y_ndvi = lb.slow_labels(eng.ri3["ndvi"], eng.veg, fl.chosen("ndvi"), lab_ndvi)
        tr_n, te_n = lab_ndvi & ~test_fire, lab_ndvi & test_fire
        S.info["best_j"][(r, k)] = {"y": y_best, "w": full.train_weight["nbr"], "test": test}
        S.info["own"][(r, k)] = {"y": y_own, "w": full.train_weight["nbr"], "test": test}
        S.info["ndvi"][(r, k)] = {"y": y_ndvi, "w": full.train_weight["ndvi"], "test": te_n}
        for name in models:
            tasks.append(submit(S, ("best_j", r, k, name), name, y_best, fl.train_weight["nbr"],
                                train, test))
            tasks.append(submit(S, ("own", r, k, name), name, y_own, fl.train_weight["nbr"],
                                train, test))
            tasks.append(submit(S, ("ndvi", r, k, name), name, y_ndvi, fl.train_weight["ndvi"],
                                tr_n, te_n))
    return tasks


# ----------------------------------------------------- step 5: explain

def explain_fold(name, est, Xs, y, w, fire, veg_of_fire, groups, n_perm, seed, dist_col,
                 dist_grid):
    """Permutation importance and partial dependence for one held-out fold."""
    from threadpoolctl import threadpool_limits
    spec = fit.SPECS[name]

    def predict(Z):
        return spec.predict(est, Z)[None]

    fire_veg = np.array([veg_of_fire[f] for f in fire])

    def score(p):
        t = sc.fire_table(p, y, w, fire, (sc.MAIN_BUDGET,))
        col = t[sc.recall_col(sc.MAIN_BUDGET)].to_numpy()
        v = np.array([veg_of_fire[f] for f in t.index])
        return {"all": fmean(col), "forest": fmean(col[v == "forest"]),
                "shrubland": fmean(col[v == "shrubland"])}

    with threadpool_limits(1):
        imp = ex.permutation_importance(predict, Xs, fire, groups, score, n_perm, seed)
        pdp = []
        for split in SPLITS:
            m = np.ones(len(y), dtype=bool) if split == "all" else fire_veg == split
            if not m.any():
                continue
            sev = ex.partial_dependence(predict, Xs[m], w[m], [0, 1, 2], ex.SEVERITY_PATTERNS)
            pdp += [{"split": split, "feature": "severity", "value": c + 1, "risk": v}
                    for c, v in enumerate(sev)]
            if dist_col is not None:
                d = ex.partial_dependence(predict, Xs[m], w[m], [dist_col], dist_grid[:, None])
                pdp += [{"split": split, "feature": "dist_to_edge_m", "value": g, "risk": v}
                        for g, v in zip(dist_grid, d)]
    return imp, pd.DataFrame(pdp)


def groups_for(features):
    g = {"severity": ([features.index(c) for c in fit.SEVERITY], "within")}
    for f in features:
        if f not in fit.SEVERITY:
            g[f] = ([features.index(f)], "across" if f in FIRE_LEVEL else "within")
    return g


def heldout(S, results, check, name):
    """Held-out risk and fold label per repeat (repeats x points; NaN off the test sets)."""
    n = len(S.fire)
    P = np.full((len(S.cfg.repeats), n), np.nan)
    Y = np.full_like(P, np.nan)
    for (chk, r, k, nm), res in results.items():
        if chk == check and nm == name:
            i = S.cfg.repeats.index(r)
            pos = np.flatnonzero(S.info[check][(r, k)]["test"])
            P[i, pos] = res["p_test"]
            Y[i, pos] = S.info[check][(r, k)]["y"][pos]
    return P, Y


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = config(args.smoke)
    R, FIG = cfg.results, cfg.figures
    timing = {}
    t0 = time.perf_counter()
    con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
    eng = LabelEngine(con, n_draws=cfg.n_draws)
    points = load_points(con, eng)
    ft = eng.fire_table
    S = Ctx(cfg, eng, points, fit.design(points, fit.FEATURES_B), eng.fire, eng.cluster, eng.veg,
            eng.labeled["nbr"], ft["veg_group"].to_dict(), ft["fire_name"].to_dict())
    regions = pd.read_csv(V1 / "model_regions.csv").set_index("event_id")["region"]
    timing["setup"] = time.perf_counter() - t0
    ck1 = cfg.checkpoint / "model_validate_batch1.pkl"
    ck2 = cfg.checkpoint / "model_validate_batch2.pkl"

    # ---------------------------------------------------- batch 1
    if args.resume and ck1.exists():
        with open(ck1, "rb") as fh:
            L, results, S.info, extra = pickle.load(fh)
        S.strata = L["strata"]
        print(f"resumed batch 1 from {ck1}")
    else:
        t = time.perf_counter()
        L = build_labels(S)
        S.strata = L["strata"]
        timing["labels, stability, fold labels"] = time.perf_counter() - t
        t = time.perf_counter()
        tasks, rand_cut, other_cut, folds_random = main_and_check_tasks(S, L, regions)
        timing["check labels"] = time.perf_counter() - t
        t = time.perf_counter()
        results = run_batch(tasks)
        timing["batch 1 fits (parallel)"] = time.perf_counter() - t
        extra = {"rand_cut": rand_cut, "other_cut": other_cut, "folds_random": folds_random}
        with open(ck1, "wb") as fh:
            pickle.dump((L, results, S.info, extra), fh)
    full, lab, F = L["full"], L["lab"], L["F"]
    for (r, k) in list(S.info["main"]):
        results[("B", r, k, "severity")] = results[("main", r, k, "severity")]

    # ------------------------------------------- step 0 outputs, as in model/compare_models.py
    main_res = {(r, k, n): v for (c, r, k, n), v in results.items() if c == "main"}
    ys = {key: S.info["main"][key]["y"] for key in S.info["main"]}
    fires_a, folds_a, tuning_a = cm.score_all(eng, L["fold_out"], main_res, ys, full)
    fires_a = fires_a.merge(ft[["fire_name", "fire_group", "veg_group"]], left_on="event_id",
                            right_index=True)
    table_a = cm.model_table(folds_a)
    cuts = pd.DataFrame(L["cut_rows"])
    F.to_csv(R / "model_folds.csv", index=False)
    cuts.to_csv(R / "model_cutoffs.csv", index=False)
    L["curves"].to_csv(R / "model_cutoff_curves.csv", index=False)
    full_tau = pd.DataFrame({"scope": "full", "repeat": -1, "fold": -1,
                             "event_id": full.own_tau.index, "role": "all",
                             "tau_y3": full.own_tau.to_numpy()})
    pd.concat([full_tau] + L["tau_rows"], ignore_index=True).to_csv(
        R / "model_own_thresholds.csv", index=False)
    lab.to_csv(R / "model_labels.csv", index=False)
    L["stab_draws"].reset_index().to_csv(R / "model_stability_draws.csv", index=False)
    tuning_a.to_csv(R / "model_tuning.csv", index=False)
    folds_a.to_csv(R / "model_scores_fold.csv", index=False)
    fires_a.to_csv(R / "model_scores_fire.csv", index=False)
    table_a.to_csv(R / "model_scores_model.csv", index=False)
    extra["folds_random"].to_csv(R / "model_folds_random.csv", index=False)

    # ----------------------------------------------- score every check
    fire_rows, fold_rows = [], []
    for check in ("main", "equal", "B", "random", "older_recent", "loro"):
        a, b = score_check(S, check, results)
        fire_rows += a
        fold_rows += b
    three_ids = [e for e, n in S.fire_name.items() if n in THREE]
    not_three = ~np.isin(S.fire, three_ids)
    stable = S.labeled & ~lab["unstable"].to_numpy(dtype=bool)
    for check, sub in (("without_three", not_three), ("stable", stable)):
        a, b = score_check(S, check, results, source="main", submask=sub)
        fire_rows += a
        fold_rows += b
        S.info[check] = S.info["main"]
    FR = with_diff(pd.DataFrame(fold_rows))
    FIRE = pd.concat(fire_rows, ignore_index=True)
    FIRE["fire_name"] = FIRE["event_id"].map(S.fire_name)

    # ----------------------------------------------------- step 0 report
    header("STEP 0. WHAT MOVED WITH THE WIDER GRIDS (v1 = first run: cutoffs 0.00 to 1.20, "
           "32 HGB settings)")
    cut_v1 = pd.read_csv(V1 / "model_cutoffs_v1.csv")
    key = ["scope", "repeat", "fold", "idx", "veg_group"]
    both = cuts.merge(cut_v1, on=key, suffixes=("", "_v1"))
    fullc = both[both["scope"] == "full"]
    print("Full-data cutoffs (v1 -> now):")
    show(fullc[["idx", "veg_group", "best_cutoff_v1", "best_cutoff", "chosen_cutoff_v1",
                "chosen_cutoff", "chosen_j", "chosen_at_edge"]], 2)
    fc = both[both["scope"] == "fold"]
    moved = fc.groupby(["idx", "veg_group"]).apply(lambda g: pd.Series({
        "folds_moved": int((g["chosen_cutoff"] != g["chosen_cutoff_v1"]).sum()),
        "v1_min": g["chosen_cutoff_v1"].min(), "v1_median": g["chosen_cutoff_v1"].median(),
        "v1_at_0": int((g["chosen_cutoff_v1"] == 0).sum()),
        "min": g["chosen_cutoff"].min(), "median": g["chosen_cutoff"].median(),
        "max": g["chosen_cutoff"].max(), "at_new_edge": int(g["chosen_at_edge"].sum()),
        "best_moved": int((g["best_cutoff"] != g["best_cutoff_v1"]).sum())}),
        include_groups=False).reset_index()
    for c in ("folds_moved", "v1_at_0", "at_new_edge", "best_moved"):
        moved[c] = moved[c].astype(int)
    print("\nFold cutoffs (chosen), v1 -> now:")
    show(moved, 2)
    ri3 = eng.ri3["nbr"]
    changed = []
    for _, row in fc[fc["idx"] == "nbr"].iterrows():
        key_rk = (int(row["repeat"]), int(row["fold"]))
        if key_rk not in S.info["main"]:
            continue
        te = S.info["main"][key_rk]["test"] & (S.veg == row["veg_group"])
        w = full.train_weight["nbr"][te]
        a = ri3[te] < row["chosen_cutoff_v1"]
        b = ri3[te] < row["chosen_cutoff"]
        changed.append({"veg_group": row["veg_group"], "w_changed": float((w * (a != b)).sum()),
                        "w": float(w.sum()), "n_changed": int((a != b).sum())})
    ch = pd.DataFrame(changed).groupby("veg_group").sum()
    print("\nHeld-out labels that changed (summed over folds): "
          + "; ".join(f"{v} {int(r['n_changed']):,} point-folds, {r['w_changed'] / r['w']:.4f} "
                      f"of held-out weight" for v, r in ch.iterrows()))
    lab_v1 = pd.read_csv(V1 / "model_labels_v1.csv")
    sd_v1 = pd.read_csv(V1 / "model_stability_draws_v1.csv")
    rows = []
    for veg in VEG:
        n1 = lab_v1[lab_v1["labeled_nbr"] & (lab_v1["veg_group"] == veg)]
        n2 = lab[lab["labeled_nbr"] & (lab["veg_group"] == veg)]
        c1, c2 = sd_v1[f"{veg}_chosen_cutoff"], L["stab_draws"][f"{veg}_chosen_cutoff"]
        rows.append({"veg_group": veg, "draws_p2.5_v1": c1.quantile(0.025),
                     "draws_p2.5": c2.quantile(0.025), "draws_min_v1": c1.min(),
                     "draws_min": c2.min(), "draws_at_0_v1": int((c1 == 0).sum()),
                     "draws_below_0": int((c2 < 0).sum()),
                     "unstable_share_v1": cm.weighted_share(n1["unstable"], n1["weight_nbr"]),
                     "unstable_share": cm.weighted_share(n2["unstable"], n2["weight_nbr"]),
                     "n_unstable_v1": int(n1["unstable"].sum()),
                     "n_unstable": int(n2["unstable"].sum())})
    print(f"\nStability ({len(L['stab_draws'])} draws, {L['stab_seconds_per_draw']:.2f} s per draw, "
          f"{L['stab_undefined']} draws with an undefined bin), v1 -> now:")
    show(pd.DataFrame(rows), 3)
    print("Unstable by severity (now):")
    show(L["stab_by"], 4)
    tv1 = pd.read_csv(V1 / "model_scores_model_v1.csv").set_index("model")
    tv2 = table_a.set_index("model")
    cols = ["main_mean", "main_sd", "diff_mean", "diff_sd", "auc_within", "auc_pooled", "brier",
            "train_main"]
    mv = pd.concat({"v1": tv1[cols], "now": tv2[cols]}, axis=1).swaplevel(axis=1)
    mv = mv[[c for col in cols for c in [(col, "v1"), (col, "now")]]]
    mv.columns = [f"{a}_{b}" for a, b in mv.columns]
    print("\nModels, held-out, all fires (v1 -> now):")
    show(mv.reset_index()[["model", "main_mean_v1", "main_mean_now", "diff_mean_v1",
                           "diff_mean_now", "auc_within_v1", "auc_within_now", "brier_v1",
                           "brier_now", "train_main_v1", "train_main_now"]])
    fv1 = pd.read_csv(V1 / "model_scores_fold_v1.csv")
    fv1 = fv1[fv1["role"] == "test"].set_index(["repeat", "fold", "model"])["main"]
    fv2 = folds_a[folds_a["role"] == "test"].set_index(["repeat", "fold", "model"])["main"]
    dd = (fv2 - fv1.reindex(fv2.index)).groupby(level="model").agg(
        lambda s: f"mean {s.mean():+.4f}, |max| {s.abs().max():.4f}, "
                  f"{int((s.abs() > 1e-9).sum())} folds changed")
    print("Per-fold change in the main score: " + "; ".join(f"{m}: {v}" for m, v in dd.items()))
    hp = folds_a[(folds_a["role"] == "test") & (folds_a["model"] == "hgb")]["params"]
    print(f"HGB settings chosen ({len(hp)} folds): min_samples_leaf=500 in "
          f"{int(hp.str.contains('min_samples_leaf=500,').sum())}, learning_rate=0.01 in "
          f"{int(hp.str.contains('learning_rate=0.01').sum())}; most common: "
          + "; ".join(f"{p} x{n}" for p, n in hp.value_counts().head(3).items()))
    lp = folds_a[(folds_a["role"] == "test") & (folds_a["model"] == "logistic_l2")]["params"]
    print("L2 logistic C chosen: " + "; ".join(f"{p} x{n}" for p, n in lp.value_counts().head(5).items()))

    # ----------------------------------------------------- step 1
    header("STEP 1. MODEL COMPARISON (held-out fires, 30 folds)")
    n_test = F.drop_duplicates(["repeat", "fold", "cluster_id"]).groupby(["repeat", "fold"]).size()
    ratio = cp.cluster_ratio(n_test.to_numpy(), eng.fire_table["cluster_id"].nunique())
    print(f"test/train cluster ratio for the correction: {ratio:.4f} "
          f"(test clusters per fold {n_test.min()} to {n_test.max()})")
    main_tab = check_table(FR, "main")
    show(main_tab)
    tests = []
    for split in SPLITS:
        g = pivot_main(FR, "main", split)
        rr = [cp.corrected_ttest(g[a] - g[b], ratio) for a, b in PAIRS]
        adj = holm([x["p"] for x in rr])
        tests += [{"check": "main", "split": split, "comparison": f"{a} - {b}", **x, "p_holm": pa}
                  for (a, b), x, pa in zip(PAIRS, rr, adj)]
    tests = pd.DataFrame(tests)
    print(f"\nCorrected resampled t-tests (two-sided, df {len(pivot_main(FR, 'main', 'all')) - 1}; "
          "Holm over the 4 tests in each split):")
    show(tests[["split", "comparison", "mean", "sd", "se", "t", "p", "p_holm", "ci_low",
                "ci_high"]])
    g_all = pivot_main(FR, "main", "all")
    means = g_all.mean().to_dict()
    best = max(ORDER, key=means.get)
    sel = cp.one_se_best_mean(means, float(g_all[best].std(ddof=1)), ORDER, len(g_all), ratio)
    paired = cp.one_se_paired(g_all, ORDER, ratio)
    CHOSEN = sel["chosen"]
    print(f"\nOne-SE rule (decided form): best {sel['best']} {means[sel['best']]:.4f}; corrected "
          f"SE of its mean {sel['se']:.4f}; bar {sel['bar']:.4f}; "
          + "; ".join(f"{m} {means[m]:.4f}{' (reaches)' if means[m] >= sel['bar'] else ''}"
                      for m in ORDER)
          + f" -> CHOSEN: {CHOSEN}")
    print("Paired form (reported alongside): "
          + "; ".join(f"{m}: best minus it {means[best] - means[m]:.4f}, SE {paired['se'][m]:.4f}"
                      f"{' within' if paired['within'][m] else ''}" for m in ORDER if m != best)
          + f" -> {paired['chosen']}")
    rank = (FR[(FR["check"] == "main") & (FR["split"] == "all")]
            .groupby(["repeat", "model"])["main"].mean().unstack())
    print("Mean per repeat (ranking stability):")
    show(rank.reset_index()[["repeat"] + list(ORDER)])
    tr = folds_a[folds_a["role"] == "train"].groupby("model")["main"].mean()
    print("Training vs held-out (all fires): " + "; ".join(
        f"{m} train {tr[m]:.4f} held-out {means[m]:.4f}" for m in ORDER))
    curves = {}
    for split in SPLITS:
        g = FR[(FR["check"] == "main") & (FR["split"] == split)]
        rows = []
        for b in sc.BUDGETS:
            rows.append({"budget": b, **g.groupby("model")[sc.recall_col(b)].mean().to_dict()})
        curves[split] = pd.DataFrame(rows)
    plots.recall_curve(curves, FIG / "model_recall_curve.png", ORDER)
    print("Recall curve, all fires (budget 10..40%):")
    show(curves["all"])
    selection = pd.DataFrame([{"rule": "one_se_best_mean", "best": sel["best"], "se": sel["se"],
                               "bar": sel["bar"], "chosen": CHOSEN},
                              {"rule": "one_se_paired", "best": paired["best"], "se": np.nan,
                               "bar": np.nan, "chosen": paired["chosen"]}])

    # ----------------------------------------------------- batch 2
    models4 = [m for m in ORDER if m in (CHOSEN, "severity")]
    if args.resume and ck2.exists():
        with open(ck2, "rb") as fh:
            results2, info2 = pickle.load(fh)
        S.info.update(info2)
        print(f"resumed batch 2 from {ck2}")
    else:
        t = time.perf_counter()
        results2 = run_batch(label_check_tasks(S, L, models4))
        timing["batch 2 fits (parallel)"] = time.perf_counter() - t
        with open(ck2, "wb") as fh:
            pickle.dump((results2, {c: S.info[c] for c in ("best_j", "own", "ndvi")}), fh)
    for check in ("best_j", "own", "ndvi"):
        a, b = score_check(S, check, results2)
        fire_rows += a
        fold_rows += b
    FR = with_diff(pd.DataFrame(fold_rows))
    FIRE = pd.concat(fire_rows, ignore_index=True)
    FIRE["fire_name"] = FIRE["event_id"].map(S.fire_name)

    # ----------------------------------------------------- step 2
    header("STEP 2. BOBCAT, WALKER AND THOMAS")
    w_full = full.train_weight["nbr"]
    risk = {m: np.nanmean(heldout(S, results, "main", m)[0], axis=0) for m in ORDER}
    feat_rows = []
    coef = {}
    for (c, r, k, n), res in results.items():
        if c == "main" and n == "logistic":
            test_fires = set(S.fire[S.info["main"][(r, k)]["test"]])
            for f in three_ids:
                if f in test_fires:
                    coef.setdefault(f, []).append(res["estimator"][-1].coef_[0])
    summary3 = []
    for f in three_ids:
        m = S.labeled & (S.fire == f)
        slow = lab["slow_nbr"].to_numpy()[m]
        w = w_full[m]
        cf = np.mean(coef[f], axis=0) if f in coef else np.full(len(fit.FEATURES_A), np.nan)
        for col in POINT_FEATURES:
            x = points[col].to_numpy(dtype=float)[m]
            dcol = "sev4" if col == "severity_class" else col
            feat_rows.append({
                "fire": S.fire_name[f], "feature": col,
                "mean_slow": float((w * slow * x).sum() / (w * slow).sum()),
                "mean_not": float((w * (1 - slow) * x).sum() / (w * (1 - slow)).sum()),
                "smd": ex.weighted_smd(x, slow, w), "auc_feature": sc.weighted_auc(x, slow, w),
                **{f"corr_{mm}": ex.weighted_rank_corr(risk[mm][m], x, w)
                   for mm in ("logistic", "hgb")},
                "logistic_coef_std": float(cf[fit.FEATURES_A.index(dcol)])})
        fm = FIRE[(FIRE["check"] == "main") & (FIRE["event_id"] == f)]
        summary3.append({"fire": S.fire_name[f], "fire_group": ft.loc[f, "fire_group"],
                         "veg_group": ft.loc[f, "veg_group"], "n_points": int(m.sum()),
                         "slow_share": float((w * slow).sum() / w.sum()),
                         **{f"recall_{mm}": fm[fm["model"] == mm]["recall_20"].mean()
                            for mm in ORDER},
                         **{f"auc_{mm}": fm[fm["model"] == mm]["auc"].mean() for mm in ORDER},
                         "corr_hgb_logistic": ex.weighted_rank_corr(risk["hgb"][m],
                                                                    risk["logistic"][m], w)})
    feat3 = pd.DataFrame(feat_rows)
    print("Each fire (held-out, mean of 5 repeats; main label):")
    show(pd.DataFrame(summary3), 3)
    print("\nSlow vs not-slow points on each point-level feature (log acres and forest are the "
          "same for every point in a fire). auc_feature > 0.5: higher values are slower. "
          "corr_*: within-fire rank correlation of the model's held-out risk with the feature. "
          "logistic_coef_std: the standardized coefficient logistic applies to every fire "
          "(severity row: class 4 vs 1), mean over the folds holding the fire out.")
    show(feat3, 3)
    wo3 = check_table(FR, "without_three")
    t_all = check_table(FR, "main")
    cmp3 = t_all[["split", "model", "main_mean", "diff_mean"]].merge(
        wo3[["split", "model", "main_mean", "main_sd", "diff_mean", "auc_within", "auc_pooled",
             "brier"]], on=["split", "model"], suffixes=("_with", "_without"))
    print("\nModel table with and without the three fires (held-out; same fits):")
    show(cmp3)
    t3 = []
    for split in SPLITS:
        g = pivot_main(FR, "without_three", split)
        for a, b in [("hgb", "logistic"), (CHOSEN, "severity")]:
            if a != b:
                t3.append({"check": "without_three", "split": split, "comparison": f"{a} - {b}",
                           **cp.corrected_ttest(g[a] - g[b], ratio)})
    t3 = pd.DataFrame(t3).drop_duplicates(["split", "comparison"])
    print("Without the three, corrected t-tests:")
    show(t3[["split", "comparison", "mean", "se", "t", "p", "ci_low", "ci_high"]])

    # ----------------------------------------------------- step 3
    header("STEP 3. VALIDATION CHECKS (all four models)")
    grouped = check_table(FR, "main").set_index(["split", "model"])
    rnd = check_table(FR, "random").set_index(["split", "model"])
    gap = pd.DataFrame({"random_main": rnd["main_mean"], "random_sd": rnd["main_sd"],
                        "grouped_main": grouped["main_mean"],
                        "gap_main": rnd["main_mean"] - grouped["main_mean"],
                        "random_diff_vs_sev": rnd["diff_mean"],
                        "grouped_diff_vs_sev": grouped["diff_mean"],
                        "gap_auc_within": rnd["auc_within"] - grouped["auc_within"],
                        "gap_auc_pooled": rnd["auc_pooled"] - grouped["auc_pooled"],
                        "gap_brier": rnd["brier"] - grouped["brier"]}).reset_index()
    print("a. Plain random 5-fold on points vs grouped folds (gap = random - grouped; "
          "positive = optimism from nearby points):")
    show(gap)
    print("   random-fold cutoffs: " + "; ".join(
        f"fold {int(r['fold'])} forest {r['forest']:.2f} shrubland {r['shrubland']:.2f}"
        for _, r in extra["rand_cut"].iterrows()))
    rp = FR[(FR["check"] == "random") & (FR["split"] == "all")]
    print("   random-fold settings chosen: " + "; ".join(
        f"{m}: {', '.join(rp[rp['model'] == m]['params'].value_counts().index[:2])}"
        for m in ("logistic_l2", "hgb")))

    def single_split(check):
        rows = []
        for (r, k), inf in S.info[check].items():
            test_fires = sorted(set(S.fire[inf["test"]]))
            g = FR[(FR["check"] == check) & (FR["fold"] == k)]
            for split in SPLITS:
                fires_split = [f for f in test_fires
                               if split == "all" or S.fire_veg[f] == split]
                if not fires_split:
                    continue
                for mdl in ORDER:
                    row = g[(g["split"] == split) & (g["model"] == mdl)]
                    cv = fire_means(FIRE, "main", mdl).reindex(fires_split)
                    cv_sev = fire_means(FIRE, "main", "severity").reindex(fires_split)
                    rows.append({"split_name": inf["label"], "split": split, "model": mdl,
                                 "n_fires": len(fires_split),
                                 "score": float(row["main"].iloc[0]),
                                 "diff_vs_sev": float(row["diff_vs_severity"].iloc[0]),
                                 "cv_same_fires": fmean(cv), "cv_diff_vs_sev": fmean(cv - cv_sev),
                                 "auc_within": float(row["auc_within"].iloc[0]),
                                 "brier": float(row["brier_pooled"].iloc[0])})
        return pd.DataFrame(rows)

    orr = single_split("older_recent")
    print("\nb. Train on the 18 older fires, test on the 18 recent ones (cv_same_fires: the same "
          "recent fires' held-out scores in the 30-fold run, mean of 5 repeats):")
    show(orr.drop(columns="split_name"))
    loro = single_split("loro")
    print("\nc. Leave one region out (score on the region's fires; cv_same_fires as above):")
    lw = loro.pivot_table(index=["split_name", "split", "n_fires"], columns="model",
                          values=["score", "cv_same_fires"]).reset_index()
    lw.columns = [f"{a}_{b}" if b else a for a, b in lw.columns]
    show(lw[["split_name", "split", "n_fires"] + [f"score_{m}" for m in ORDER]
            + [f"cv_same_fires_{m}" for m in ORDER]], 3)
    print("   cutoffs used (older -> recent and each region's training fires):")
    show(extra["other_cut"], 2)

    def paired_vs_main(check, models):
        rows = []
        for split in SPLITS:
            a, b = pivot_main(FR, check, split), pivot_main(FR, "main", split)
            for mdl in models:
                x = cp.corrected_ttest(a[mdl] - b[mdl].reindex(a.index), ratio)
                rows.append({"split": split, "model": mdl, f"{check}_main": a[mdl].mean(),
                             "main": b[mdl].mean(), "diff": x["mean"], "ci_low": x["ci_low"],
                             "ci_high": x["ci_high"], "p": x["p"],
                             f"{check}_diff_vs_sev": (a[mdl] - a["severity"]).mean()})
        return pd.DataFrame(rows)

    eq = paired_vs_main("equal", ORDER)
    print("\nd. Equal weight per fire in training (diff = equal - main, same folds; corrected "
          "95% CI):")
    show(eq)
    vb = paired_vs_main("B", [m for m in ORDER if m != "severity"])
    print("\ne. Feature version B, adding rain in years 1 and 2 (not known at decision time; "
          "diff = B - A; severity-only unchanged):")
    show(vb)
    vbt = check_table(FR, "B")
    print("   version B, other scores:")
    show(vbt[vbt["model"] != "severity"][["split", "model", "auc_within", "auc_pooled", "brier"]])
    bp = FR[(FR["check"] == "B") & (FR["split"] == "all") & (FR["model"] == "hgb")]["params"]
    print("   version B HGB settings: " + "; ".join(f"{p} x{n}" for p, n in
                                                     bp.value_counts().head(2).items()))

    # ----------------------------------------------------- step 4
    header(f"STEP 4. LABEL CHECKS ({CHOSEN} and severity only)")
    share_rows = []
    lab_ndvi = eng.labeled["ndvi"]
    for check, name in (("main", "main (lower cutoff)"), ("best_j", "best-J cutoff"),
                        ("own", "below own 1-5 threshold"), ("ndvi", "NDVI label")):
        for veg in VEG:
            ws, wt = 0.0, 0.0
            for key, inf in S.info[check].items():
                te = inf["test"] & (S.veg == veg)
                ws += float((inf["w"][te] * inf["y"][te]).sum())
                wt += float(inf["w"][te].sum())
            share_rows.append({"label": name, "veg_group": veg, "held_out_slow_share": ws / wt})
    print("Held-out slow share under each label (weighted, pooled over folds):")
    show(pd.DataFrame(share_rows).pivot(index="label", columns="veg_group",
                                        values="held_out_slow_share").reset_index(), 3)
    lrows = []
    for check, name in (("main", "main"), ("best_j", "best-J cutoff"),
                        ("own", "own threshold"), ("ndvi", "NDVI"),
                        ("stable", "stable points only")):
        for split in SPLITS:
            g = pivot_main(FR, check, split)
            for mdl in models4:
                if mdl == "severity":
                    continue
                x = cp.corrected_ttest(g[mdl] - g["severity"], ratio)
                lrows.append({"label": name, "split": split, "model": mdl,
                              "model_main": g[mdl].mean(), "severity_main": g["severity"].mean(),
                              "diff": x["mean"], "ci_low": x["ci_low"], "ci_high": x["ci_high"],
                              "p": x["p"]})
            if CHOSEN == "severity":
                lrows.append({"label": name, "split": split, "model": "severity",
                              "severity_main": g["severity"].mean()})
    lchk = pd.DataFrame(lrows)
    print(f"{CHOSEN} vs severity under each label (30 folds; corrected 95% CI):")
    show(lchk)
    stab_n = FR[(FR["check"] == "stable") & (FR["model"] == "severity")].groupby("split")[
        "n_fires"].mean()
    print("stable-only scoring keeps labeled points with a stable label: "
          f"{int(stable.sum()):,} of {int(S.labeled.sum()):,}; fires per fold "
          + ", ".join(f"{s} {v:.1f}" for s, v in stab_n.items()))
    print(f"NDVI labeled points: {int(lab_ndvi.sum()):,}")

    # ----------------------------------------------------- step 5
    header("STEP 5. CALIBRATION AND EXPLANATION (held-out)")
    models5 = [m for m in ORDER if m in (CHOSEN, "hgb")]
    bins, cal_rows, fire_cal = {s: {} for s in SPLITS}, [], []
    for mdl in models5:
        P, Y = heldout(S, results, "main", mdl)
        nrep = P.shape[0]
        for split in SPLITS:
            m = S.labeled if split == "all" else S.labeled & (S.veg == split)
            p_ = P[:, m].ravel()
            y_ = Y[:, m].ravel()
            w_ = np.tile(w_full[m], nrep) / nrep
            bins[split][mdl] = ex.reliability_bins(p_, y_, w_, N_BINS)
            per_rep = [ex.calibration(P[i, m], Y[i, m], w_full[m]) for i in range(nrep)]
            cal_rows.append({"model": mdl, "split": split,
                             "intercept_pooled": fmean([c["intercept"] for c in per_rep]),
                             "slope_pooled": fmean([c["slope"] for c in per_rep])})
        for f in ft.index:
            m = S.labeled & (S.fire == f)
            per_rep = [ex.calibration(P[i, m], Y[i, m], w_full[m]) for i in range(nrep)]
            ints = np.array([c["intercept"] for c in per_rep])
            slopes = np.array([c["slope"] for c in per_rep])
            fire_cal.append({"model": mdl, "event_id": f, "fire_name": S.fire_name[f],
                             "veg_group": S.fire_veg[f], "fire_group": ft.loc[f, "fire_group"],
                             "intercept": fmean(ints), "slope": fmean(slopes),
                             "n_repeats_defined": int(np.isfinite(slopes).sum()),
                             "mean_risk": float(np.nanmean([(w_full[m] * P[i, m]).sum()
                                                            / w_full[m].sum()
                                                            for i in range(nrep)])),
                             "slow_share": float(np.nanmean([(w_full[m] * Y[i, m]).sum()
                                                             / w_full[m].sum()
                                                             for i in range(nrep)]))})
    fire_cal = pd.DataFrame(fire_cal)
    cal = pd.DataFrame(cal_rows)
    summ = []
    for mdl in models5:
        for split in SPLITS:
            g = fire_cal[(fire_cal["model"] == mdl)
                         & ((fire_cal["veg_group"] == split) if split != "all" else True)]
            pooled = cal[(cal["model"] == mdl) & (cal["split"] == split)].iloc[0]
            summ.append({"model": mdl, "split": split, "pooled_intercept": pooled["intercept_pooled"],
                         "pooled_slope": pooled["slope_pooled"], "fires": len(g),
                         "fires_undefined": int(g["slope"].isna().sum()),
                         "slope_median": g["slope"].median(), "slope_q25": g["slope"].quantile(0.25),
                         "slope_q75": g["slope"].quantile(0.75), "slope_min": g["slope"].min(),
                         "slope_max": g["slope"].max(),
                         "int_median": g["intercept"].median(),
                         "int_q25": g["intercept"].quantile(0.25),
                         "int_q75": g["intercept"].quantile(0.75),
                         "fires_int_abs_gt_1": int((g["intercept"].abs() > 1).sum())})
    print("Calibration: pooled (mean of 5 repeats) and per fire (median, quartiles, range):")
    show(pd.DataFrame(summ), 3)
    for mdl in models5:
        g = fire_cal[fire_cal["model"] == mdl].sort_values("intercept")
        print(f"  {mdl}: most over-predicted fires (intercept < 0): "
              + ", ".join(f"{r.fire_name} {r.intercept:.2f} (risk {r.mean_risk:.2f} vs "
                          f"{r.slow_share:.2f})" for r in g.head(3).itertuples())
              + "; most under-predicted: "
              + ", ".join(f"{r.fire_name} {r.intercept:.2f} (risk {r.mean_risk:.2f} vs "
                          f"{r.slow_share:.2f})" for r in g.dropna(subset=['intercept'])
                          .tail(3).iloc[::-1].itertuples()))
    print("Reliability, all fires (bin: mean risk -> observed):")
    for mdl in models5:
        b = bins["all"][mdl]
        print(f"  {mdl}: " + "; ".join(f"{r.mean_risk:.2f}->{r.observed:.2f}"
                                       for r in b.itertuples()))
    plots.calibration(bins, fire_cal, FIG / "model_calibration.png", models5)

    t = time.perf_counter()
    dist_grid = ex.weighted_quantiles(points["dist_to_edge_m"].to_numpy(dtype=float)[S.labeled],
                                      w_full[S.labeled], np.linspace(0.02, 0.98, PD_POINTS))
    jobs, keys = [], []
    for (c, r, k, mdl), res in results.items():
        if c != "main" or mdl not in models5:
            continue
        feats = fit.SPECS[mdl].features
        te = S.info["main"][(r, k)]["test"]
        Xs = fit._cols(feats, S.X)[te]
        dist_col = feats.index("dist_to_edge_m") if "dist_to_edge_m" in feats else None
        jobs.append(delayed(explain_fold)(mdl, res["estimator"], Xs, S.info["main"][(r, k)]["y"][te],
                                          w_full[te], S.fire[te], S.fire_veg, groups_for(feats),
                                          cfg.n_perm, [42, r, k], dist_col, dist_grid))
        keys.append((r, k, mdl))
    out = Parallel(n_jobs=N_JOBS)(jobs)
    timing["importance and partial dependence"] = time.perf_counter() - t
    imp = pd.concat([o[0].assign(repeat=r, fold=k, model=mdl) for (r, k, mdl), o in zip(keys, out)],
                    ignore_index=True)
    pdp = pd.concat([o[1].assign(repeat=r, fold=k, model=mdl) for (r, k, mdl), o in zip(keys, out)],
                    ignore_index=True)
    imp_t = (imp.groupby(["model", "feature", "scheme", "split"])
             .agg(importance=("importance", "mean"), sd_over_folds=("importance", "std"),
                  base=("base", "mean")).reset_index())
    print(f"\nPermutation importance ({cfg.n_perm} shuffles per fold; mean drop in the main score "
          "over 30 folds; 'across' = fire-level feature shuffled across held-out fires):")
    wide = imp_t.pivot_table(index=["feature", "scheme"], columns=["model", "split"],
                             values="importance")
    wide = wide[[(m, s) for m in models5 for s in SPLITS if (m, s) in wide.columns]]
    wide.columns = [f"{m}_{s}" for m, s in wide.columns]
    wide = wide.reset_index().sort_values(f"{models5[-1]}_all", ascending=False)
    show(wide)
    plots.importance(imp_t, FIG / "model_importance.png", models5)
    pd_t = pdp.groupby(["model", "split", "feature", "value"])["risk"].mean().reset_index()
    dist_pd = {s: pd_t[(pd_t["split"] == s) & (pd_t["feature"] == "dist_to_edge_m")]
               .pivot(index="value", columns="model", values="risk").reset_index()
               for s in SPLITS}
    sev_pd = {s: pd_t[(pd_t["split"] == s) & (pd_t["feature"] == "severity")]
              .pivot(index="value", columns="model", values="risk").reset_index()
              .rename(columns={"value": "class"}) for s in SPLITS}
    pd_models = [m for m in models5 if m != "severity"]
    if pd_models:
        plots.pdp(dist_pd, sev_pd, FIG / "model_pdp.png", models5)
    print("\nPartial dependence, all fires: severity class 1..4 -> "
          + "; ".join(f"{m}: " + ", ".join(f"{v:.3f}" for v in sev_pd["all"][m])
                      for m in models5))
    if pd_models:
        d = dist_pd["all"]
        idx = [0, PD_POINTS // 4, PD_POINTS // 2, 3 * PD_POINTS // 4, PD_POINTS - 1]
        print("distance to edge (m) -> risk: " + "; ".join(
            f"{m}: " + ", ".join(f"{d['value'].iloc[i]:.0f} m {d[m].iloc[i]:.3f}" for i in idx)
            for m in pd_models))

    # ----------------------------------------------------- step 6
    header("STEP 6. MAP")
    sc_fire = fire_means(FIRE, "main", CHOSEN)
    of = ft.index[(ft["fire_group"] == "older") & (ft["veg_group"] == "forest")]
    s_of = sc_fire.reindex(of).dropna().sort_values(kind="stable")
    map_fire = s_of.index[(len(s_of) - 1) // 2]
    print("Older forest fires by held-out recall at 20% (" + CHOSEN + ", mean of 5 repeats): "
          + ", ".join(f"{S.fire_name[f]} {v:.3f}" for f, v in s_of.items()))
    print(f"Map fire (median of {len(s_of)}): {S.fire_name[map_fire]} ({sc_fire[map_fire]:.3f})")
    from pyproj import Transformer
    m = S.labeled & (S.fire == map_fire)
    tr_ = Transformer.from_crs(4326, 3310, always_xy=True)
    x, y = tr_.transform(points["longitude"].to_numpy()[m], points["latitude"].to_numpy()[m])
    slow_m = lab["slow_nbr"].to_numpy()[m]
    plots.fire_map(np.asarray(x), np.asarray(y), risk[CHOSEN][m], slow_m,
                   f"{S.fire_name[map_fire].title()}: the older forest fire with the median "
                   f"held-out recall at a 20% budget ({sc_fire[map_fire]:.2f})",
                   FIG / "model_map.png", CHOSEN)
    wm = w_full[m]
    print(f"  {int(m.sum())} labeled points; slow share {float((wm * slow_m).sum() / wm.sum()):.3f}; "
          f"weighted mean risk {float((wm * risk[CHOSEN][m]).sum() / wm.sum()):.3f}")

    # ----------------------------------------------------- step 7
    header("STEP 7. OUTPUTS")
    lm = S.labeled
    Yfold = heldout(S, results, "main", "severity")[1]
    pred = points.loc[lm, ["point_id", "event_id", "fire_name", "fire_group", "veg_group",
                           "severity_class", "longitude", "latitude"]].copy()
    for mdl in ORDER:
        pred[f"risk_{mdl}"] = risk[mdl][lm]
    pred["ri_y3_nbr"] = eng.ri3["nbr"][lm]
    pred["slow"] = lab["slow_nbr"].to_numpy()[lm]
    pred["slow_fold_share"] = np.nanmean(Yfold, axis=0)[lm]
    pred["weight"] = w_full[lm]
    pred["stable"] = ~lab["unstable"].to_numpy(dtype=bool)[lm]
    pred.to_csv(R / "model_predictions.csv", index=False)
    print(f"model_predictions.csv: {len(pred):,} rows; risk missing: "
          + ", ".join(f"{mdl} {int(pred[f'risk_{mdl}'].isna().sum())}" for mdl in ORDER))
    sev_x = tests[(tests["split"] == "all") & (tests["comparison"] == f"{CHOSEN} - severity")]
    if CHOSEN != "severity" and len(sev_x):
        x = sev_x.iloc[0]
        print(f"README numbers: {CHOSEN} {means[CHOSEN]:.4f} vs severity {means['severity']:.4f}; "
              f"difference {x['mean']:.4f} (95% corrected CI {x['ci_low']:.4f} to {x['ci_high']:.4f})")

    # --------------------------------------------------- save, verify
    FR.to_csv(R / "model_scores_checks.csv", index=False)
    FIRE.to_csv(R / "model_scores_fire_checks.csv", index=False)
    tests_all = pd.concat([tests, t3], ignore_index=True)
    tests_all.to_csv(R / "model_tests.csv", index=False)
    selection.to_csv(R / "model_selection.csv", index=False)
    feat3.to_csv(R / "model_three_fires.csv", index=False)
    pd.concat([gap.assign(check="random"), orr.assign(check="older_recent"),
               loro.assign(check="loro"), eq.assign(check="equal"), vb.assign(check="B")],
              ignore_index=True).to_csv(R / "model_checks.csv", index=False)
    extra["other_cut"].to_csv(R / "model_check_cutoffs.csv", index=False)
    lchk.to_csv(R / "model_label_checks.csv", index=False)
    fire_cal.to_csv(R / "model_calibration_fire.csv", index=False)
    pd.concat([b.assign(model=mdl, split=s) for s, d in bins.items() for mdl, b in d.items()],
              ignore_index=True).to_csv(R / "model_calibration_bins.csv", index=False)
    imp_t.to_csv(R / "model_importance.csv", index=False)
    pd_t.to_csv(R / "model_pdp.csv", index=False)

    header("VERIFY")
    expect = F.groupby(["repeat", "fold"])["event_id"].apply(lambda s: tuple(sorted(s)))
    ok = []
    for check in ("main", "equal", "B", "best_j", "own", "ndvi", "without_three", "stable"):
        g = FIRE[FIRE["check"] == check]
        for mdl in g["model"].unique():
            got = (g[g["model"] == mdl].groupby(["repeat", "fold"])["event_id"]
                   .apply(lambda s: tuple(sorted(s))))
            exp = expect
            if check == "without_three":
                exp = expect.map(lambda t_: tuple(f for f in t_ if f not in three_ids))
            if check == "stable":
                good = all(set(got[i]) <= set(expect[i]) for i in got.index)
            else:
                good = got.equals(exp)
            ok.append((check, mdl, good))
    bad = [o for o in ok if not o[2]]
    print(f"every 30-fold check scored the held-out fires of model_folds.csv: "
          f"{'yes' if not bad else 'NO ' + str(bad)} ({len(ok)} check x model pairs; "
          "without_three drops the three fires, stable keeps fires with stable points)")
    print("model_folds.csv regenerated identical to the first run's: yes (asserted)")
    con.close()
    timing["total"] = time.perf_counter() - t0
    secs = FR[(FR["split"] == "all")].groupby(["check", "model"])["seconds"].mean().unstack()
    print("\nTIMING: " + "; ".join(f"{k} {v / 60:.1f} min" for k, v in timing.items()))
    print("mean seconds per outer fold (one core), HGB: "
          + ", ".join(f"{c} {v:.0f}" for c, v in secs.get("hgb", pd.Series()).dropna().items()))
    if bad:
        raise SystemExit("verify failed")


if __name__ == "__main__":
    main()
