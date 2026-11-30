"""The model validation (docs/model_spec.md; section 5.6 of my written plan
for the second round of analysis, kept outside the repository): six models on
three feature sets in the 30 registered folds, with the checks held over.
Everything that plan adds is labelled "added after the first results were
seen".

Three steps, each resumable:

  --prepare   The design matrix, the registered folds (checked against the
              tracked file), and one pack per fold with everything a fit
              needs: for each label (main; best cutoff; the fire's own
              threshold; NDVI) the labels, the training weights, the
              held-out fires' scoring weights from the training fires'
              censoring models, and for each of the five inner splits the
              labels and weights of the label step redone on the inner
              training fires only (docs/model_spec.md, section 6) beside the registered inner
              labels; the outcome score's sample for the held-out older
              fires; also the full-data labels and the stability bootstrap.
  --run       One task per fold, label, scoring, model and feature set. Each
              task tunes and fits on the fold's training fires and predicts
              its held-out fires, in a worker process on one thread, and
              saves its result as soon as it finishes. A rerun skips saved
              tasks, so an interruption loses at most the tasks in flight.
  --add-soil  Once, after the first batch of fits: relabel the fits of C
              without soil as "C0" and add the soil columns to the design
              (decided before any model result). A following --run then fits
              the five models on the new set C, the extra batch.
  --report    Scores, tests and the choice, from the saved tasks
              (model/report_v2.py).

Tasks:
  main label, corrected scoring   severity; the five other models on sets A,
                                  B and C
  main label, registered scoring  L2 logistic and boosting on set A, tuned
                                  with the registered inner labels (the two
                                  untuned registered models have the same
                                  fits either way and are only rescored)
  best-cutoff and own-threshold   severity and logistic on set A
  NDVI label                      all six models on set A

Usage: .venv/bin/python model/validate_v2.py --prepare | --run [--jobs N] | --report
       add --smoke for a two-fold run with small grids in a scratch folder
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import compare_models as cm  # noqa: E402
import features as ft  # noqa: E402
import fit  # noqa: E402
import fit_v2 as f2  # noqa: E402
import folds as fd  # noqa: E402
import labels as lb  # noqa: E402
import manifest  # noqa: E402
import outcome as oc  # noqa: E402
import paths  # noqa: E402
from label_engine import LabelEngine  # noqa: E402

LABELS = ("main", "bestj", "own", "ndvi")
N_JOBS = 9
SMOKE_DIR = Path("/private/tmp/claude-501/-Users-christianbour-Documents-forest-project/"
                 "95de3d84-e9b4-43d6-a7c1-03aa6052996a/scratchpad/model_smoke")
_CACHE = {}


def out_dir(smoke):
    return SMOKE_DIR if smoke else paths.MODEL_OUT


# ------------------------------------------------------------------ setup

def load(con):
    """The label engine, the points and the design frame with every column
    any model uses."""
    eng = LabelEngine(con)
    points = con.execute("""
        SELECT point_id, event_id, fire_name, cluster_id, fire_group, veg_group, severity_class,
               area_weight, elevation_m, slope_deg, northness, dist_to_edge_m, baseline_ndvi,
               fire_acres, rain_y12_pct
        FROM mart_point_recovery ORDER BY point_id
    """).df()
    feats = pd.read_parquet(paths.MODEL_OUT / "features.parquet")
    if not (np.array_equal(points["point_id"].to_numpy(), eng.point_id)
            and np.array_equal(feats["point_id"].to_numpy(), eng.point_id)):
        raise SystemExit("point order differs between the warehouse, the engine and the features")
    base = pd.DataFrame(fit.design(points, fit.FEATURES_A), columns=fit.FEATURES_A)
    base[f2.ORDERED_SEVERITY] = points["severity_class"].astype(float)
    frame = pd.concat([base, feats.drop(columns="point_id")], axis=1)
    sets = ft.feature_sets([c for c in feats.columns if c.startswith("nlcd_")], soil=False)
    frame, _ = ft.with_interactions(frame, sets["C"])
    if frame.isna().any().any():
        raise SystemExit("the design has missing values")
    return eng, points, frame, sets


def heldout_matrix(eng, idx, train_fires):
    """n x years censoring weights for the fires not in train_fires, from the
    censoring models fitted on train_fires (0 for the training fires)."""
    _, held = eng.refit[idx].weights_with_heldout(pd.Series(1, index=sorted(train_fires)))
    return eng.pts[idx].ipcw_matrix(held)


def label_arrays(eng, label, fl):
    """index, labeled mask and labels (NaN off the labeled points)."""
    idx = "ndvi" if label == "ndvi" else "nbr"
    labeled = eng.labeled[idx]
    if label == "own":
        tau = pd.Series(eng.fire).map(fl.own_tau).to_numpy(dtype=float)
        return idx, labeled, np.where(labeled, (eng.ri3["nbr"] < tau).astype(float), np.nan)
    cut = fl.best(idx) if label == "bestj" else fl.chosen(idx)
    return idx, labeled, lb.slow_labels(eng.ri3[idx], eng.veg, cut, labeled)


def inner_fires(eng, strata, train_fires):
    """For each inner split: (validation fires, inner training fires). The
    splits are the registered ones: folds of the training clusters."""
    cluster_of = eng.fire_table.loc[train_fires, "cluster_id"]
    fold = fd.assign_folds(strata.loc[np.unique(cluster_of.to_numpy())], fd.INNER_SPLITS, fd.INNER_SEED)
    out = []
    for j in range(fd.INNER_SPLITS):
        val = [f for f in train_fires if fold[cluster_of[f]] == j]
        out.append((val, [f for f in train_fires if f not in val]))
    return out


def build_pack(eng, strata, repeat, k, test_fires, with_outcome=True):
    """Everything a fit of this fold needs (module docstring). with_outcome
    False leaves out the outcome score's sample, which belongs to the
    held-out side only (the leakage test changes the held-out fires' data in
    ways that make their recorded status and index disagree)."""
    all_fires = list(eng.fire_table.index)
    train_fires = [f for f in all_fires if f not in set(test_fires)]
    fl = eng.fold(train_fires)
    C_test = {idx: heldout_matrix(eng, idx, train_fires) for idx in eng.indices}
    is_test = np.isin(eng.fire, test_fires)
    inner = []
    for val, inner_train in inner_fires(eng, strata, train_fires):
        inner.append((val, inner_train, eng.fold(inner_train),
                      {idx: heldout_matrix(eng, idx, inner_train) for idx in eng.indices}))
    pack = {"repeat": repeat, "fold": k, "test_fires": sorted(test_fires), "labels": {},
            "cutoffs": {idx: {"chosen": fl.chosen(idx), "best": fl.best(idx)} for idx in eng.indices},
            "inner_cutoffs": [{idx: fl_j.chosen(idx) for idx in eng.indices} for _, _, fl_j, _ in inner]}
    for label in LABELS:
        idx, labeled, y = label_arrays(eng, label, fl)
        area = eng.pts[idx].area
        entry = {"y": y, "w_train": fl.train_weight[idx], "w_test": area * C_test[idx][:, 2],
                 "train": np.flatnonzero(labeled & ~is_test), "test": np.flatnonzero(labeled & is_test),
                 "inner": [], "inner_registered": []}
        if np.any(entry["w_test"][entry["test"]] <= 0) or np.any(entry["w_train"][entry["train"]] <= 0):
            raise ValueError("a labeled point has no year-3 censoring weight")
        for val, inner_train, fl_j, C_val in inner:
            _, _, y_j = label_arrays(eng, label, fl_j)
            tr = np.flatnonzero(labeled & np.isin(eng.fire, inner_train))
            va = np.flatnonzero(labeled & np.isin(eng.fire, val))
            w_fit, w_score = fl_j.train_weight[idx], area * C_val[idx][:, 2]
            if np.any(w_fit[tr] <= 0) or np.any(w_score[va] <= 0):
                raise ValueError("an inner split's point has no year-3 censoring weight")
            entry["inner"].append({"tr": tr, "va": va, "y": y_j, "w_fit": w_fit, "w_score": w_score})
            entry["inner_registered"].append({"tr": tr, "va": va, "y": y, "w_fit": fl.train_weight[idx],
                                              "w_score": fl.train_weight[idx]})
        pack["labels"][label] = entry
    if not with_outcome:
        return pack
    pts = eng.pts["nbr"]
    status = pts.outcomes(eng.warehouse_outcome[eng.warehouse_outcome["idx"] == "nbr"].drop(columns="idx"))
    t15 = eng.warehouse_thresholds[(eng.warehouse_thresholds["idx"] == "nbr")
                                   & (eng.warehouse_thresholds["bin"] == "11-15")]
    tau15 = pd.Series(eng.fire).map(t15.set_index("event_id")["tau_pooled"]).to_numpy(dtype=float)
    keep, positive, weight = oc.outcome_sample(status["year15_status"], status["recovery_upper"], eng.ri15["nbr"],
                                               tau15, pts.obs_code, pts.obs_year, pts.area, C_test["nbr"],
                                               eng.older, is_test, eng.labeled["nbr"])
    settled = np.isin(np.asarray(status["year15_status"], dtype=object),
                      ["recovered_by_15", "not_recovered_by_15", "spans_15"])
    pack["outcome"] = {"keep": keep, "positive": positive, "weight": weight,
                       "settled_not_labeled": int((settled & is_test & eng.older & ~eng.labeled["nbr"]).sum())}
    return pack


def prepare(smoke=False):
    out = out_dir(smoke)
    (out / "packs").mkdir(parents=True, exist_ok=True)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(paths.WAREHOUSE), read_only=True)
    eng, points, frame, sets = load(con)
    np.save(out / "design.npy", frame.to_numpy(dtype=float))
    (out / "design_columns.json").write_text(json.dumps({"columns": list(frame.columns), "sets": sets}, indent=1))
    strata, F = cm.make_folds(eng)
    pd.testing.assert_frame_equal(F.reset_index(drop=True), pd.read_csv(paths.REGISTERED_FOLDS), check_dtype=False)
    F.to_csv(out / "model_folds.csv", index=False)
    t = time.perf_counter()
    full = eng.full()
    lab = cm.full_labels(eng, full, points)
    stab = cm.stability(eng, full, lab, n_draws=5 if smoke else lb.N_DRAWS)
    lab.to_csv(out / "model_labels.csv", index=False)
    stab.draws.reset_index().to_csv(out / "model_stability_draws.csv", index=False)
    pd.DataFrame(cm.cutoff_rows(full, "full")).drop(columns=["curve", "grid"], errors="ignore").to_csv(
        out / "model_cutoffs_full.csv", index=False)
    common = {"point_id": eng.point_id, "fire": eng.fire, "cluster": eng.cluster, "veg": eng.veg, "older": eng.older,
              "fire_name": points["fire_name"].to_numpy(), "severity": points["severity_class"].to_numpy(),
              "registered_w_test": {idx: np.where(eng.labeled[idx], full.train_weight[idx], 0.0) for idx in eng.indices},
              "unstable": lab["unstable"].to_numpy(dtype=bool), "n_clusters": int(eng.fire_table["cluster_id"].nunique())}
    with open(out / "common.pkl", "wb") as f:
        pickle.dump(common, f, protocol=5)
    print(f"full labels and stability bootstrap: {time.perf_counter() - t:.0f} s", flush=True)
    folds_ = F[F["repeat"] == 0] if smoke else F
    groups = list(folds_.groupby(["repeat", "fold"]))[:2] if smoke else list(folds_.groupby(["repeat", "fold"]))
    for (r, k), g in groups:
        path = out / "packs" / f"fold_{r}_{k}.pkl"
        if path.exists():
            continue
        t = time.perf_counter()
        pack = build_pack(eng, strata, int(r), int(k), sorted(set(g["event_id"])))
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(pack, f, protocol=5)
        os.replace(tmp, path)
        print(f"pack repeat {r} fold {k}: {time.perf_counter() - t:.0f} s", flush=True)
    con.close()
    manifest.write(out, manifest.build({"main": paths.WAREHOUSE}, {"step": "prepare", "smoke": smoke},
                                       note="Phase 8 model validation (docs/model_spec.md)."))


# ------------------------------------------------------------------ tasks

def task_list(out, smoke=False):
    sets = json.loads((out / "design_columns.json").read_text())["sets"]
    tasks = []
    for path in sorted((out / "packs").glob("fold_*.pkl")):
        r, k = (int(v) for v in path.stem.split("_")[1:])

        def add(label, scoring, model, set_name):
            tasks.append({"repeat": r, "fold": k, "label": label, "scoring": scoring, "model": model,
                          "set": set_name, "set_columns": sets[set_name if set_name != "-" else "A"],
                          "key": f"{label}__{scoring}__{model}__{set_name}__{r}_{k}", "smoke": smoke})
        add("main", "corrected", "severity", "-")
        for model in f2.MODEL_ORDER[1:]:
            for set_name in [s for s in ("A", "B", "C0", "C") if s in sets]:
                add("main", "corrected", model, set_name)
        for model in ("logistic_l2", "hgb"):
            add("main", "registered", model, "A")
        for label in ("bestj", "own"):
            add(label, "corrected", "severity", "-")
            add(label, "corrected", "logistic", "A")
        add("ndvi", "corrected", "severity", "-")
        for model in f2.MODEL_ORDER[1:]:
            add("ndvi", "corrected", model, "A")
    heavy = {"hgb": 0, "hgb_mono": 0, "logistic_x": 1, "logistic_l2": 2, "logistic": 3, "severity": 3}
    return sorted(tasks, key=lambda t: (heavy[t["model"]], -len(t["set_columns"]), t["repeat"], t["fold"]))


def add_soil(out, soil):
    """The soil step (docs/model_spec.md, section 11), run once after the
    first batch of fits is complete. The fits made for C without soil are
    relabelled "C0" (file name, key and set field; nothing else). The two
    soil columns and their products with the forest indicator are added at
    the end of the design, so every existing column keeps its place. Set C
    becomes the old C plus soil. A second call changes nothing."""
    out = Path(out)
    meta = json.loads((out / "design_columns.json").read_text())
    if "soil_awc" in meta["columns"]:
        return
    missing = [t["key"] for t in task_list(out) if not (out / "tasks" / f"{t['key']}.pkl").exists()]
    if missing:
        raise SystemExit(f"the first batch is not complete: {len(missing)} fit(s) missing, for example {missing[0]}")
    with open(out / "common.pkl", "rb") as f:
        point_id = pickle.load(f)["point_id"]
    if not np.array_equal(soil["point_id"].to_numpy(), np.asarray(point_id)):
        raise SystemExit("the soil table's points differ from the design's")
    for path in sorted((out / "tasks").glob("*__C__*.pkl")):
        with open(path, "rb") as f:
            res = pickle.load(f)
        res["set"], res["key"] = "C0", res["key"].replace("__C__", "__C0__")
        with open(path.with_name(path.name.replace("__C__", "__C0__")), "wb") as f:
            pickle.dump(res, f, protocol=5)
        path.unlink()
    design = np.load(out / "design.npy")
    forest = design[:, meta["columns"].index("forest")]
    a, m = soil["soil_awc"].to_numpy(dtype=float), soil["soil_awc_missing"].to_numpy(dtype=float)
    design = np.column_stack([design, a, m, a * forest, m * forest])
    tmp = out / "design.tmp.npy"
    np.save(tmp, design)
    os.replace(tmp, out / "design.npy")
    meta["columns"] += ft.SOIL + [f"{c}|x|forest" for c in ft.SOIL]
    old_c = meta["sets"]["C"]
    meta["sets"] = {"A": meta["sets"]["A"], "B": meta["sets"]["B"], "C0": old_c, "C": old_c + ft.SOIL}
    (out / "design_columns.json").write_text(json.dumps(meta, indent=1))


def candidates_for(task):
    cand = f2.candidates(task["model"])
    if task.get("smoke") and len(cand) > 2:
        if f2.KIND[task["model"]] == "hgb":
            return [c for c in cand if c["max_iter"] == 200 and c["min_samples_leaf"] == 200][:2]
        return cand[::5]
    return cand


def run_task(task, out):
    from threadpoolctl import threadpool_limits
    out = Path(out)
    path = out / "tasks" / f"{task['key']}.pkl"
    if path.exists():
        return task["key"], 0.0
    with threadpool_limits(1):
        key = (str(out), task["repeat"], task["fold"])
        if key not in _CACHE:
            _CACHE.clear()
            with open(out / "packs" / f"fold_{task['repeat']}_{task['fold']}.pkl", "rb") as f:
                _CACHE[key] = pickle.load(f)
            with open(out / "common.pkl", "rb") as f:
                _CACHE["fire"] = pickle.load(f)["fire"]
            _CACHE["columns"] = json.loads((out / "design_columns.json").read_text())["columns"]
            _CACHE["design"] = np.load(out / "design.npy", mmap_mode="r")
        entry = _CACHE[key]["labels"][task["label"]]
        cols = f2.columns(task["model"], task["set_columns"])
        X = np.ascontiguousarray(_CACHE["design"][:, [_CACHE["columns"].index(c) for c in cols]])
        inner = entry["inner_registered"] if task["scoring"] == "registered" else entry["inner"]
        res = f2.run_fold(task["model"], cols, candidates_for(task), X, entry["y"], entry["w_train"],
                          _CACHE["fire"], entry["train"], entry["test"], inner)
    res.update({k: task[k] for k in ("key", "repeat", "fold", "label", "scoring", "model", "set")})
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(res, f, protocol=5)
    os.replace(tmp, path)
    return task["key"], res["seconds"]


def run(smoke=False, jobs=N_JOBS):
    from joblib import Parallel, delayed
    out = out_dir(smoke)
    tasks = task_list(out, smoke)
    todo = [t for t in tasks if not (out / "tasks" / f"{t['key']}.pkl").exists()]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already saved, {len(todo)} to run on {jobs} workers", flush=True)
    start = time.perf_counter()
    done = Parallel(n_jobs=jobs, batch_size=1, verbose=0)(delayed(run_task)(t, str(out)) for t in todo)
    print(f"ran {len(done)} tasks in {(time.perf_counter() - start) / 60:.1f} min "
          f"({sum(s for _, s in done) / 3600:.1f} CPU-hours)", flush=True)
    manifest.write(out, manifest.build({"main": paths.WAREHOUSE}, {"step": "run", "smoke": smoke, "tasks": len(tasks)},
                                       note="Phase 8 model validation (docs/model_spec.md)."))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--add-soil", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=N_JOBS)
    args = parser.parse_args(argv)
    if args.prepare:
        prepare(args.smoke)
    if args.add_soil:
        add_soil(out_dir(args.smoke), pd.read_parquet(paths.MODEL_OUT / "features_soil.parquet"))
    if args.run:
        run(args.smoke, args.jobs)
    if args.report:
        import report_v2
        report_v2.main(out_dir(args.smoke))


if __name__ == "__main__":
    main()
