"""In-sample check of the risk maps (Nov 26, 2026; docs/in_sample_check_spec.md).
New work added after the results: nothing registered or frozen changes, and
everything is written under data/exports/risk_maps/.

Question: on the maps, a training fire's predictions are in-sample (the
frozen logistic was fitted on its labeled points). How different is the
frozen fit's risk at a training fire's points from the risk of a model that
never saw that fire?

Christian's rulings of Nov 26:
  held-out    the frozen fit's own code (model/final_fit.fit_final), labels,
              weights and cutoffs, refitted on the labeled points of the
              fires outside one cross-validation fold; it predicts every
              kept burned point of that fold's fires
  folds       the existing assignment (data/results_v2/model/model_folds.csv),
              all five repeats, each judged on its own: 30 fits
  top 20%     by area weight: points ranked by risk, highest first, taken
              until 20% of the fire's area weight is used; tied risks form
              one group; the point or group crossing the line is out (the
              rule of top20_in_fire in the Tableau export, with area weight
              in place of label weight); overlap = area weight of the frozen
              top set also in the held-out top set / area weight of the
              frozen top set
  rank        Spearman, unweighted, ties at their average rank
  rule        "essentially unchanged" if every fire, in every repeat, has
              Spearman at least 0.99 and overlap at least 95%; otherwise the
              fires that fall short, and by how much. Set before the result.

Gates before any comparison (each stops the run): the frozen files are as
frozen; the warehouse is the one the model was validated on; the full-data
cutoffs equal the frozen recipe's; the refit on all 36 fires reproduces the
frozen risk at every kept burned point within 1e-12; the fold table equals
the validation packs' test fires; every fire is held out once per repeat.

Usage: .venv/bin/python -I analysis/in_sample_check.py
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("model", "analysis", "external_test"):
    sys.path.insert(0, str(ROOT / sub))
import export_tableau as ex  # noqa: E402  (budget_shares: the top20_in_fire rule)
import final_fit as ff  # noqa: E402

BUDGET = 0.20
RHO_MIN, OVERLAP_MIN = 0.99, 0.95
GATE_TOL = 1e-12
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
MODEL_OUT = ROOT / "data" / "results_v2" / "model"
FROZEN_MODEL = ROOT / "data" / "frozen" / "model"
OUT = ROOT / "data" / "exports" / "risk_maps"
SPEC = "docs/in_sample_check_spec.md"


# ------------------------------------------------------------------ measures
def top_set(risk, weight, share=BUDGET):
    """True for the points wholly inside the top `share` of the weight."""
    return ex.budget_shares(np.asarray(risk, dtype=float), np.asarray(weight, dtype=float), share) == 1


def overlap(frozen, held, weight, share=BUDGET):
    """Area weight of the frozen top set also in the held-out top set, over
    the area weight of the frozen top set."""
    w = np.asarray(weight, dtype=float)
    a, b = top_set(frozen, w, share), top_set(held, w, share)
    if not a.any():
        raise ValueError("the frozen top set is empty")
    return float(w[a & b].sum() / w[a].sum())


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def abs_diff(frozen, held):
    d = np.abs(np.asarray(frozen, dtype=float) - np.asarray(held, dtype=float))
    return float(d.max()), float(np.median(d))


def compare_fire(frozen, held, weight):
    largest, median = abs_diff(frozen, held)
    w = np.asarray(weight, dtype=float)
    return {"points": int(len(w)), "largest_abs_diff": largest, "median_abs_diff": median,
            "spearman": spearman(frozen, held), "top20_overlap": overlap(frozen, held, w),
            "frozen_top_weight_share": float(w[top_set(frozen, w)].sum() / w.sum()),
            "heldout_top_weight_share": float(w[top_set(held, w)].sum() / w.sum())}


def verdict(by_repeat, rho_min=RHO_MIN, overlap_min=OVERLAP_MIN):
    """(essentially unchanged?, table of shortfalls: fire, repeat, measure,
    value, limit, short_by)."""
    rows = []
    for _, r in by_repeat.iterrows():
        for measure, limit in (("spearman", rho_min), ("top20_overlap", overlap_min)):
            if r[measure] < limit:
                rows.append({"fire_name": r["fire_name"], "repeat": int(r["repeat"]), "measure": measure,
                             "value": float(r[measure]), "limit": limit, "short_by": limit - float(r[measure])})
    short = pd.DataFrame(rows, columns=["fire_name", "repeat", "measure", "value", "limit", "short_by"])
    return short.empty, short


def per_fire(by_repeat):
    """Per fire, each measure's worst value over the repeats and its median."""
    worst = {"spearman": "min", "top20_overlap": "min", "largest_abs_diff": "max", "median_abs_diff": "max"}
    g = by_repeat.groupby(["event_id", "fire_name"], sort=False)
    out = g["points"].first().to_frame()
    for m, how in worst.items():
        out[f"{m}_worst"] = g[m].agg(how)
        out[f"{m}_median"] = g[m].median()
    return out.reset_index()


# ------------------------------------------------------------------ fits
def fold_rows(fire, labeled, test_fires):
    """(rows the held-out fit is fitted on: labeled points outside the fold,
    rows it predicts: every point of the fold's fires)."""
    inside = np.isin(np.asarray(fire), list(test_fires))
    return np.flatnonzero(np.asarray(labeled, dtype=bool) & ~inside), np.flatnonzero(inside)


def heldout(X, y, w, fire, labeled, assignment):
    """Each point's risk from the fit without its fire's fold, for one
    repeat. assignment: fire -> fold."""
    fire = np.asarray(fire)
    risk = np.full(len(fire), np.nan)
    for k in sorted(set(assignment.values())):
        test = {f for f, fold in assignment.items() if fold == k}
        train, predict = fold_rows(fire, labeled, test)
        est = ff.fit_final(X[train], y[train], w[train])
        # predicted on every row, then the fold's rows taken, as the frozen
        # risk is (a smaller matrix can differ in the last bits)
        risk[predict] = est.predict_proba(X)[:, 1][predict]
    if np.isnan(risk).any():
        raise ValueError("a point's fire is in no fold")
    return risk


def check_folds(folds, fires):
    """Every fire is held out in exactly one fold of each repeat."""
    for r, d in folds.groupby("repeat"):
        counts = d["event_id"].value_counts()
        if set(counts.index) != set(fires) or (counts != 1).any():
            raise SystemExit(f"STOP: repeat {r}: not every fire is held out exactly once")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ main
def main():
    import duckdb
    import frozen_pipeline as fp
    import labels as lb
    from label_engine import LabelEngine
    from threadpoolctl import threadpool_limits
    start = time.perf_counter()
    fp.verify_frozen()
    manifest = json.loads((MODEL_OUT / "manifest.json").read_text())
    if sha256(WAREHOUSE) != manifest["warehouses"]["main"]["sha256"]:
        raise SystemExit("STOP: data/warehouse.duckdb is not the warehouse the model was validated on")
    saved = ff.load(FROZEN_MODEL)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    eng = LabelEngine(con)
    points = con.execute(f"SELECT point_id, event_id, fire_name, area_weight, {', '.join(ff.RAW)} "
                         "FROM mart_point_recovery ORDER BY point_id").df()
    con.close()
    if not np.array_equal(points["point_id"].to_numpy(), eng.point_id):
        raise SystemExit("STOP: point order differs between the warehouse and the label engine")
    full = eng.full()
    labeled = eng.labeled["nbr"]
    y = lb.slow_labels(eng.ri3["nbr"], eng.veg, full.chosen("nbr"), labeled)
    w = full.train_weight["nbr"]
    gates = {}

    cut = {g: float(full.chosen("nbr")[g]) for g in ("forest", "shrubland")}
    if cut != {g: saved["cutoffs"][g]["chosen"] for g in ("forest", "shrubland")}:
        raise SystemExit(f"STOP: full-data cutoffs {cut} differ from the frozen recipe's")
    gates["cutoffs"] = f"full-data cutoffs equal the frozen recipe's: forest {cut['forest']}, shrubland {cut['shrubland']}"

    X = ff.features(points)
    frozen = ff.risk(saved, points)
    with threadpool_limits(1):
        again = ff.fit_final(X[labeled], y[labeled], w[labeled]).predict_proba(X)[:, 1]
    gap = float(np.abs(again - frozen).max())
    if gap > GATE_TOL:
        raise SystemExit(f"STOP: the refit on all 36 fires differs from the frozen risk by up to {gap:.3g}")
    gates["refit_all"] = (f"refit on all 36 fires ({int(labeled.sum()):,} labeled points) against the frozen risk at "
                          f"{len(points):,} kept burned points: largest difference {gap:.3g}; identical at "
                          f"{int((again == frozen).sum()):,}")

    folds = pd.read_csv(MODEL_OUT / "model_folds.csv")
    for (r, k), d in folds.groupby(["repeat", "fold"]):
        with open(MODEL_OUT / "packs" / f"fold_{r}_{k}.pkl", "rb") as f:
            if sorted(d["event_id"]) != sorted(pickle.load(f)["test_fires"]):
                raise SystemExit(f"STOP: fold {r}_{k} differs from the validation pack's test fires")
    fires = sorted(points["event_id"].unique())
    check_folds(folds, fires)
    gates["folds"] = (f"{folds['repeat'].nunique()} repeats x {folds['fold'].nunique()} folds equal the validation "
                      f"packs' test fires; each of the {len(fires)} fires held out once per repeat")
    for g in gates.values():
        print("gate passed:", g, flush=True)

    rows = []
    fire = points["event_id"].to_numpy()
    area = points["area_weight"].to_numpy(dtype=float)
    names = points.groupby("event_id")["fire_name"].first()
    for r, d in folds.groupby("repeat"):
        assignment = dict(zip(d["event_id"], d["fold"]))
        with threadpool_limits(1):
            held = heldout(X, y, w, fire, labeled, assignment)
        for e in fires:
            m = fire == e
            rows.append({"event_id": e, "fire_name": names[e], "repeat": int(r), "seed": int(d["seed"].iloc[0]),
                         "fold": int(assignment[e]), **compare_fire(frozen[m], held[m], area[m])})
        print(f"repeat {r} done", flush=True)
    by_repeat = pd.DataFrame(rows)
    ok, short = verdict(by_repeat)
    table = per_fire(by_repeat)

    OUT.mkdir(parents=True, exist_ok=True)
    by_repeat.to_csv(OUT / "in_sample_check_by_repeat.csv", index=False, float_format="%.10g")
    table.to_csv(OUT / "in_sample_check.csv", index=False, float_format="%.10g")
    write_note(ok, short, table, by_repeat, gates, time.perf_counter() - start)
    print("essentially unchanged" if ok else f"not essentially unchanged: {len(short)} shortfall(s) in "
          f"{short['fire_name'].nunique()} fire(s)")


def write_note(ok, short, table, by_repeat, gates, seconds):
    stamp = time.strftime("%Y-%m-%d %H:%M")
    if ok:
        result = ("**Essentially unchanged.** Every fire, in every one of the five repeats, has rank correlation at least "
                  f"{RHO_MIN} and top-20% overlap at least {OVERLAP_MIN:.0%}.")
    else:
        lines = "\n".join(f"| {s.fire_name} | {s.repeat} | {s.measure}: {s.value:.4f}, {s.short_by:.4f} below {s.limit} |"
                          for s in short.itertuples())
        result = (f"**Not essentially unchanged.** {short['fire_name'].nunique()} of {len(table)} fires fall short in at "
                  f"least one repeat ({len(short)} shortfalls):\n\n| Fire | Repeat | Shortfall |\n|---|---|---|\n{lines}")
    text = f"""# In-sample check of the risk maps

Written {stamp} by `analysis/in_sample_check.py`, following `{SPEC}` (committed before any code or run). New work added after the results: no frozen file, finding or saved result changed.

The question: how different is the frozen logistic's risk at a training fire's points from the risk of a model that never saw that fire? Each training fire's kept burned points are compared under the frozen fit and under the same fit (same code, labels, weights and cutoffs) refitted without that fire's cross-validation fold, in each of the five fold assignments.

## Result under the reading rule (set before the result)

{result}

## Across the 36 fires and 5 repeats

- Spearman correlation within a fire: lowest {by_repeat['spearman'].min():.4f}, median {by_repeat['spearman'].median():.4f}.
- Top-20% overlap (by area weight): lowest {by_repeat['top20_overlap'].min():.3f}, median {by_repeat['top20_overlap'].median():.3f}.
- Largest absolute difference in risk at any point: {by_repeat['largest_abs_diff'].max():.4f}; the median of each fire's median difference: {by_repeat['median_abs_diff'].median():.4f}.

## Gates (all passed)

{chr(10).join(f"- {g}" for g in gates.values())}

## Files

- `in_sample_check.csv`: one row per fire, each measure's worst value over the five repeats and its median.
- `in_sample_check_by_repeat.csv`: one row per fire and repeat.

Run time {seconds / 60:.1f} min.
"""
    (OUT / "in_sample_check.md").write_text(text)


if __name__ == "__main__":
    main()
