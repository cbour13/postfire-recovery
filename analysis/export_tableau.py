"""Data for a Tableau dashboard (added after the results): five files
and a README in data/exports/tableau/ (git-ignored, like all of data/).

No method change. Every value is read from saved results or from the saved
predictions of the fits; nothing is fitted, re-estimated or re-scored. The
only arithmetic is putting saved values together: the mean of the five
saved out-of-fold predictions per point, a weighted share of saved labels
per fire, one subtraction per external fire (logistic minus severity), and
the per-fire 20% budget of the scoring code applied to points.csv's own
risk and weights (top20_in_fire).

Choices for the export:
  risk, 36 fires    the mean of each labeled point's 5 out-of-fold
                    predictions (one per repeat of the 6-fold split) of the
                    logistic regression on set A, the chosen model
  no label          blank risk for the 36 fires' unlabeled points (the
                    validation never predicted them); the 20 external fires
                    keep the frozen fit's prediction on every point
  slow label        the frozen cutoffs (forest 0.61, shrubland 0.15) for all
                    56 fires; the slow share is weighted by area x the
                    year-3 censoring weight
  index and years   NBR; severity curves for years 1 to 16, as in the README
                    figure

Choices for top20_in_fire (made after the choices above):
  ranking           predicted_risk and label_weight as written to points.csv;
                    for the training fires that is the mean prediction and
                    the full-data weight, not each validation repeat's
  crossing point    the point (or tie group) crossing the 20% line is False:
                    True only for points wholly inside the budget
  unlabeled         blank (the budget never ranks them)

Sources:
  36 fires          data/warehouse.duckdb (main build; its SHA-256 must
                    equal the one the model run recorded), data/raw/points.csv,
                    data/results_v2/model/ (packs, tasks, model_labels.csv,
                    primary.csv, by_fire.csv), data/results_v2/curves.csv and
                    curves_thresholds.csv
  20 fires          data/results_external/external_test_2026-11-21/
                    (warehouse.duckdb, raw/points.csv, results/predictions.parquet,
                    scores.csv, scores_by_fire.csv)
  perimeters        data/external/mtbs_ca/mtbs_ca.gpkg (MTBS burned-area
                    boundaries, simplified to within 30 m when downloaded)

Checks before anything is written (each stops the run):
  - the main warehouse is the one the model was validated on
  - each fold's saved score is reproduced from the predictions read
  - by_fire.csv is reproduced from the same predictions
  - the external scores are reproduced from predictions.parquet
  - every slow label equals the frozen cutoff rule on the saved year-3 index
  - the slow shares equal the saved label_shares.csv and scores_by_fire.csv
  - every kept burned point has coordinates, exactly once
  - in every fire, recall from the budget shares behind top20_in_fire equals
    model/scores.py's budget_recall on the same points, and the True points
    hold at most 20% of the fire's labeled weight
After writing: every fire name matches across points.csv, fires.csv and
perimeters.geojson (read back from disk), and the README names every column.

Usage: .venv/bin/python analysis/export_tableau.py
"""
import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPolygon, Polygon

ROOT = Path(__file__).resolve().parents[1]
for sub in ("sql", "model"):
    sys.path.insert(0, str(ROOT / sub))
from recovery_models import year_bin  # noqa: E402  (the build's own years-since-fire bins)
import scores as sc  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
RESULTS = ROOT / "data" / "results_v2"
MODEL = RESULTS / "model"
RAW_POINTS = ROOT / "data" / "raw" / "points.csv"
EXTERNAL = ROOT / "data" / "results_external" / "external_test_2026-11-21"
FROZEN_RECIPE = ROOT / "data" / "frozen" / "model" / "final_fit_recipe.json"
MTBS = ROOT / "data" / "external" / "mtbs_ca" / "mtbs_ca.gpkg"
OUT = ROOT / "data" / "exports" / "tableau"
LAST_CURVE_YEAR = 16           # the README figure's last year (a choice for the export)
BUDGETS_PCT = (10, 20, 30)
GEOJSON_LIMIT_MB = 10

SEVERITY_LABELS = {1: "unburned to low", 2: "low", 3: "moderate", 4: "high"}


# ---------------------------------------------------------------- helpers

def assemble_repeat(n, folds):
    """One repeat's out-of-fold predictions as a length-n array: each fold is
    (test indices, predictions); blank where no fold tested the point. A
    point in two folds of one repeat is an error."""
    out = np.full(n, np.nan)
    seen = np.zeros(n, dtype=bool)
    for idx, p in folds:
        idx = np.asarray(idx)
        if seen[idx].any() or len(np.unique(idx)) != len(idx):
            raise ValueError("a point is held out twice in one repeat")
        out[idx] = np.asarray(p, dtype=float)
        seen[idx] = True
    return out


def mean_over_repeats(arrays):
    """Per point, the mean over repeats; blank for a point no repeat
    predicted. A point predicted in some repeats but not all is an error."""
    m = np.column_stack(arrays)
    finite = np.isfinite(m)
    every, none = finite.all(axis=1), (~finite).all(axis=1)
    if not (every | none).all():
        raise ValueError("a point is predicted in some repeats but not in all")
    out = np.full(len(m), np.nan)
    out[every] = m[every].mean(axis=1)
    return out


def weighted_share(slow, weight):
    """Weighted share of slow among the labeled points (slow not blank)."""
    slow, weight = np.asarray(slow, dtype=float), np.asarray(weight, dtype=float)
    lab = np.isfinite(slow)
    return float((weight[lab] * slow[lab]).sum() / weight[lab].sum())


def budget_shares(score, weight, budget=sc.MAIN_BUDGET):
    """Per point of one fire, the share of it inside the budget, by the rule
    of model/scores.py budget_recall: rank by score, highest first, and take
    points until the budget share of the fire's weight is used. Points with
    equal score form one group; the group crossing the line is inside in
    part (its share is between 0 and 1)."""
    score, weight = np.asarray(score, dtype=float), np.asarray(weight, dtype=float)
    levels, group = np.unique(-score, return_inverse=True)      # highest risk first
    gw = np.bincount(group, weight, len(levels))
    before = np.cumsum(gw) - gw                                 # weight taken before each group
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(gw > 0, np.clip((budget * gw.sum() - before) / gw, 0, 1), 0)
    return frac[group]


def top_in_fire(risk, weight, labeled, fire, budget=sc.MAIN_BUDGET):
    """top20_in_fire: True for a labeled point wholly inside its fire's
    budget, False for the fire's other labeled points (the crossing point or
    tie group among them), blank for an unlabeled point (choices for
    top20_in_fire in the module docstring).
    Each fire's budget is a share of its labeled points' weight only."""
    risk, weight = np.asarray(risk, dtype=float), np.asarray(weight, dtype=float)
    labeled, fire = np.asarray(labeled, dtype=bool), np.asarray(fire)
    if not (np.isfinite(risk[labeled]).all() and np.isfinite(weight[labeled]).all()):
        raise ValueError("a labeled point has no risk or no weight")
    out = pd.array([pd.NA] * len(risk), dtype="boolean")
    for f in np.unique(fire[labeled]):
        idx = np.flatnonzero(labeled & (fire == f))
        out[idx] = budget_shares(risk[idx], weight[idx], budget) == 1
    return out


def composition(rel_year, recent_last_years):
    """Which fires a year since fire rests on, given each recent fire's last
    observable year (every older fire is observed through year 16)."""
    if rel_year <= min(recent_last_years):
        return "all fires"
    if rel_year <= max(recent_last_years):
        return "older and some recent fires"
    return "older fires only"


def external_lead(by_fire, model="logistic"):
    """Per fire: the model's 20%-budget recall minus severity's (blank when
    either is blank, i.e. the fire has no slow points)."""
    w = by_fire.pivot(index="event_id", columns="model", values="recall_20")
    return w[model] - w["severity"]


def performance_rows(primary, scores, training_fires, model="logistic", feature_set="A"):
    """Recall at 10%, 20% and 30% for the model and severity alone: the
    validation means (primary.csv) and the external test (scores.csv)."""
    rows = []
    val = {"severity": primary[primary["model"] == "severity"],
           model: primary[(primary["model"] == model) & (primary["set"] == feature_set)]}
    ext = {m: scores[scores["model"] == m] for m in ("severity", model)}
    for test, table in (("validation", val), ("external", ext)):
        for m, part in table.items():
            if len(part) != 1:
                raise ValueError(f"{test}: expected one row for {m}, found {len(part)}")
            row = part.iloc[0]
            fires = training_fires if test == "validation" else int(row["fires"])
            for b in BUDGETS_PCT:
                rows.append({"test": test, "model": m, "budget_pct": b, "recall": float(row[f"recall_{b}"]),
                             "fires": fires})
    return pd.DataFrame(rows)


def curve_rows(curves, bars, last_year=LAST_CURVE_YEAR):
    """The severity curves for years 1 to last_year, each row with the
    median bar of its vegetation group and years-since-fire bin."""
    c = curves[(curves["curve"] == "severity") & (curves["rel_year"] <= last_year)].copy()
    c["severity_class"] = c["group"].astype(int)
    c["bar_bin"] = year_bin(c["rel_year"])
    b = bars.set_index(["veg_group", "bin"])["median_tau_pooled"]
    c["bar"] = [float(b[(v, k)]) for v, k in zip(c["veg_group"], c["bar_bin"])]
    c = c.rename(columns={"rel_year": "years_since_fire", "median": "median_ri", "lower": "lower_95",
                          "upper": "upper_95"})
    cols = ["veg_group", "severity_class", "years_since_fire", "median_ri", "lower_95", "upper_95",
            "n_fires", "n_points", "bar", "bar_bin"]
    return c[cols].sort_values(["veg_group", "severity_class", "years_since_fire"]).reset_index(drop=True)


def check_names(ref, tables):
    """Problems with fire names: against the reference (event_id, fire_name),
    each table's fires must be the same set with the same names. One
    problem per missing fire, unknown fire, renamed fire, or fire with two
    names in one table."""
    problems = []
    r = ref.drop_duplicates().set_index("event_id")["fire_name"]
    if r.index.duplicated().any() or r.duplicated().any():
        problems.append("reference: an event ID or a fire name occurs twice")
    for name, t in tables.items():
        pairs = t[["event_id", "fire_name"]].drop_duplicates()
        two = pairs["event_id"][pairs["event_id"].duplicated()].unique()
        problems += [f"{name}: {e} has two names" for e in two]
        got = pairs.drop_duplicates("event_id").set_index("event_id")["fire_name"]
        problems += [f"{name}: {e} is not in the reference" for e in sorted(set(got.index) - set(r.index))]
        problems += [f"{name}: {e} ({r[e]}) is missing" for e in sorted(set(r.index) - set(got.index))]
        problems += [f"{name}: {e} is named {got[e]!r}, not {r[e]!r}"
                     for e in sorted(set(got.index) & set(r.index)) if got[e] != r[e]]
    return problems


def polygon_parts(geom):
    """The polygon parts of a shape (lines and points have no area); the
    project's rule for the MTBS outlines (extract/prepare_sampling_areas.py,
    decided before any analysis was run)."""
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    polys = []
    for part in getattr(geom, "geoms", []):
        if part.geom_type == "Polygon":
            polys.append(part)
        elif part.geom_type == "MultiPolygon":
            polys.extend(part.geoms)
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def stop(msg):
    raise SystemExit(f"STOP: {msg}")


# ---------------------------------------------------------------- loading

MART_COLS = """point_id, event_id, fire_name, fire_group, veg_group, severity_class, severity_label, ri_y3_nbr,
               fire_acres, recovered_nbr, recovery_lower_nbr, recovery_upper_nbr, censor_year_nbr, censor_reason_nbr"""


def load_warehouse(path):
    con = duckdb.connect(str(path), read_only=True)
    mart = con.execute(f"SELECT {MART_COLS} FROM mart_point_recovery ORDER BY point_id").df()
    fires = con.execute("SELECT event_id, fire_name, ignition_year, fire_group, veg_group FROM stg_fires "
                        "ORDER BY event_id").df()
    last_summer = con.execute("SELECT max(summer_year) FROM stg_point_summer").fetchone()[0]
    con.close()
    return mart, fires, int(last_summer)


def coordinates(path, point_ids):
    raw = pd.read_csv(path, usecols=["point_id", "latitude", "longitude"])
    raw = raw[raw["point_id"].isin(point_ids)]
    if raw["point_id"].duplicated().any() or len(raw) != len(point_ids):
        stop(f"{path.relative_to(ROOT)}: {len(raw)} coordinate rows for {len(point_ids)} kept burned points")
    return raw.set_index("point_id").loc[point_ids].reset_index()


def check_cutoffs(slow, ri3, veg, cutoffs, where):
    lab = np.isfinite(slow)
    rule = (ri3 < np.array([cutoffs[v] for v in veg])).astype(float)
    if not np.array_equal(slow[lab], rule[lab]):
        stop(f"{where}: a slow label differs from the frozen cutoff rule")


# ---------------------------------------------------------------- training

def training(recipe):
    model, fset = recipe["model"], recipe["set"]
    manifest = json.loads((MODEL / "manifest.json").read_text())
    if sha256(WAREHOUSE) != manifest["warehouses"]["main"]["sha256"]:
        stop("data/warehouse.duckdb is not the warehouse the model was validated on")
    mart, fires, last_summer = load_warehouse(WAREHOUSE)
    common = pickle.load(open(MODEL / "common.pkl", "rb"))
    lab = pd.read_csv(MODEL / "model_labels.csv")
    if not (np.array_equal(common["point_id"], mart["point_id"]) and np.array_equal(lab["point_id"], mart["point_id"])):
        stop("point order differs between the warehouse, the validation and model_labels.csv")
    n = len(mart)

    # out-of-fold predictions, checked against the saved fold scores
    folds = pd.read_csv(MODEL / "fold_scores.csv")
    folds = folds[(folds["label"] == "main") & (folds["scoring"] == "corrected") & (folds["model"] == model)
                  & (folds["set"] == fset)].set_index(["repeat", "fold"])["main"]
    packs = sorted(MODEL.glob("packs/fold_*_*.pkl"))
    keys = sorted((int(p.stem.split("_")[1]), int(p.stem.split("_")[2])) for p in packs)
    if len(keys) != 30 or sorted(folds.index) != keys:
        stop(f"expected 30 folds with saved scores, found {len(keys)} packs and {len(folds)} scores")
    repeats, per_fire = {}, []
    for r, k in keys:
        e = pickle.load(open(MODEL / "packs" / f"fold_{r}_{k}.pkl", "rb"))["labels"]["main"]
        task = pickle.load(open(MODEL / "tasks" / f"main__corrected__{model}__{fset}__{r}_{k}.pkl", "rb"))
        te, p = e["test"], np.asarray(task["p_test"], dtype=float)
        t = sc.fire_table(p, e["y"][te], e["w_test"][te], common["fire"][te])
        if not np.isclose(np.nanmean(t["recall_20"]), folds[(r, k)], rtol=0, atol=1e-12):
            stop(f"fold {r}_{k}: the saved score is not reproduced from the predictions read")
        per_fire.append(t["recall_20"].rename("score").reset_index().assign(repeat=r))
        repeats.setdefault(r, []).append((te, p))
    risk = mean_over_repeats([assemble_repeat(n, repeats[r]) for r in sorted(repeats)])

    labeled = lab["labeled_nbr"].to_numpy(dtype=bool)
    if not np.array_equal(np.isfinite(risk), labeled):
        stop("out-of-fold predictions do not cover exactly the labeled points")
    slow = np.where(labeled, lab["slow_nbr"].to_numpy(dtype=float), np.nan)
    weight = np.where(labeled, lab["weight_nbr"].to_numpy(dtype=float), np.nan)
    cutoffs = {g: c["chosen"] for g, c in recipe["cutoffs"].items()}
    check_cutoffs(slow, lab["ri_y3_nbr"].to_numpy(dtype=float), mart["veg_group"].to_numpy(), cutoffs, "training")
    shares = pd.read_csv(MODEL / "label_shares.csv").set_index("veg_group")["slow_share"]
    if not np.isclose(weighted_share(slow, weight), shares["all"], rtol=0, atol=1e-12):
        stop("the training slow share differs from label_shares.csv")

    # per-fire leads: by_fire.csv, checked against the fold tables
    by_fire = pd.read_csv(MODEL / "by_fire.csv").set_index("event_id")
    lead_set = pd.read_csv(MODEL / "lead_by_fire.csv").set_index("model").loc[model, "set"]
    if lead_set != fset:
        stop(f"by_fire.csv scores {model} on set {lead_set}, not {fset}")
    mine = pd.concat(per_fire).groupby("event_id")["score"].mean()
    if not np.allclose(mine.loc[by_fire.index], by_fire[model], rtol=0, atol=1e-12, equal_nan=True):
        stop("by_fire.csv is not reproduced from the predictions read")

    pts = mart.assign(sample="training", predicted_risk=risk, labeled=labeled, slow=slow, label_weight=weight)
    lead = pd.DataFrame({"recall20_logistic": by_fire[model], "recall20_severity": by_fire["severity"],
                         "logistic_lead": by_fire[f"{model}_minus_severity"]})
    return pts, fires, lead, last_summer, coordinates(RAW_POINTS, mart["point_id"].tolist())


# ---------------------------------------------------------------- external

def external(recipe):
    model = recipe["model"]
    mart, fires, _ = load_warehouse(EXTERNAL / "warehouse.duckdb")
    pred = pd.read_parquet(EXTERNAL / "results" / "predictions.parquet")
    if not np.array_equal(pred["point_id"], mart["point_id"]):
        stop("external: point order differs between the warehouse and predictions.parquet")
    labeled = pred["labeled"].to_numpy(dtype=bool)
    slow = np.where(labeled, pred["slow"].to_numpy(dtype=float), np.nan)
    weight = np.where(labeled, pred["weight"].to_numpy(dtype=float), np.nan)
    risk = pred[f"risk_{model}"].to_numpy(dtype=float)
    if not np.isfinite(risk).all():
        stop("external: the frozen fit's prediction is missing for a point")
    cutoffs = {g: c["chosen"] for g, c in recipe["cutoffs"].items()}
    check_cutoffs(slow, mart["ri_y3_nbr"].to_numpy(dtype=float), mart["veg_group"].to_numpy(), cutoffs, "external")

    by_fire = pd.read_csv(EXTERNAL / "results" / "scores_by_fire.csv")
    fire = mart["event_id"].to_numpy()
    for m, p in (("severity", pred["risk_severity"].to_numpy(dtype=float)), (model, risk)):
        t = sc.fire_table(p[labeled], slow[labeled], weight[labeled], fire[labeled])
        saved = by_fire[by_fire["model"] == m].set_index("event_id").loc[t.index]
        if not (np.allclose(t["recall_20"], saved["recall_20"], rtol=0, atol=1e-12, equal_nan=True)
                and np.allclose(t["slow_share"], saved["slow_share"], rtol=0, atol=1e-12)):
            stop(f"external: scores_by_fire.csv is not reproduced for {m}")
    lead = external_lead(by_fire, model)
    scores = pd.read_csv(EXTERNAL / "results" / "scores.csv")
    saved_mean = scores.set_index("model").loc[model, "mean_lead_over_severity_recall_20"]
    if not np.isclose(np.nanmean(lead), saved_mean, rtol=0, atol=1e-12):
        stop("external: the mean lead differs from scores.csv")
    w = by_fire.pivot(index="event_id", columns="model", values="recall_20")
    lead = pd.DataFrame({"recall20_logistic": w[model], "recall20_severity": w["severity"], "logistic_lead": lead})

    pts = mart.assign(sample="external", predicted_risk=risk, labeled=labeled, slow=slow, label_weight=weight)
    return pts, fires, lead, scores, coordinates(EXTERNAL / "raw" / "points.csv", mart["point_id"].tolist())


# ---------------------------------------------------------------- tables

POINT_COLS = ["point_id", "event_id", "fire_name", "sample", "latitude", "longitude", "veg_group", "era",
              "severity_class", "severity_label", "predicted_risk", "labeled", "slow", "label_weight",
              "top20_in_fire", "recovered", "recovery_year_lower", "recovery_year_upper", "not_recovered_reason", "censored_at_year"]
FIRE_COLS = ["event_id", "fire_name", "sample", "ignition_year", "veg_group", "era", "acres", "kept_burned_points",
             "labeled_points", "slow_share", "recall20_logistic", "recall20_severity", "logistic_lead"]
PERIMETER_COLS = ["event_id", "fire_name", "sample", "ignition_year", "veg_group", "era", "acres"]


def points_table(parts):
    rows = []
    for pts, xy in parts:
        if not np.array_equal(pts["point_id"], xy["point_id"]):
            stop("coordinates are not in point order")
        rows.append(pts.assign(latitude=xy["latitude"].to_numpy(), longitude=xy["longitude"].to_numpy()))
    p = pd.concat(rows, ignore_index=True).rename(columns={
        "fire_group": "era", "recovered_nbr": "recovered", "recovery_lower_nbr": "recovery_year_lower",
        "recovery_upper_nbr": "recovery_year_upper", "censor_reason_nbr": "not_recovered_reason",
        "censor_year_nbr": "censored_at_year"})
    for c in ("recovery_year_lower", "recovery_year_upper", "censored_at_year"):
        p[c] = p[c].astype("Int64")
    p["slow"] = p["slow"].astype("Int64")
    p["top20_in_fire"] = top_in_fire(p["predicted_risk"], p["label_weight"], p["labeled"], p["event_id"])
    return p[POINT_COLS]


def check_top20(points, budget=sc.MAIN_BUDGET):
    """Stops unless, in every fire, recall from the budget shares behind
    top20_in_fire equals the scoring code's budget_recall on the same labeled
    points (so the flag uses the scored budget rule), and the True points
    hold at most the budget share of the fire's labeled weight."""
    for e, d in points[points["labeled"]].groupby("event_id"):
        r, w, y = (d[c].to_numpy(dtype=float) for c in ("predicted_risk", "label_weight", "slow"))
        shares = budget_shares(r, w, budget)
        slow_w = (w * y).sum()
        mine = (shares * w * y).sum() / slow_w if slow_w > 0 else np.nan
        if not np.isclose(mine, sc.budget_recall(r, y, w, budget), rtol=0, atol=1e-12, equal_nan=True):
            stop(f"top20_in_fire: {e}: recall from the budget shares differs from the scoring code's")
        top = d["top20_in_fire"].to_numpy(dtype=bool)
        if w[top].sum() > budget * w.sum() * (1 + 1e-12):
            stop(f"top20_in_fire: {e}: the True points hold more than {budget:.0%} of the labeled weight")


def fires_table(points, fire_parts):
    rows = []
    for fires, lead in fire_parts:
        rows.append(fires.set_index("event_id").join(lead, how="left"))
    f = pd.concat(rows).rename(columns={"fire_group": "era"})
    g = points.groupby("event_id")
    f["sample"] = g["sample"].first()
    f["acres"] = points.drop_duplicates("event_id").set_index("event_id")["acres"]
    f["kept_burned_points"] = g.size()
    f["labeled_points"] = g["labeled"].sum()
    f["slow_share"] = pd.Series({e: weighted_share(d["slow"].astype(float), d["label_weight"]) for e, d in g})
    f = f.reset_index()
    order = {"training": 0, "external": 1}
    f = f.sort_values(["sample", "veg_group", "era", "fire_name"], key=lambda c: c.map(order) if c.name == "sample" else c)
    return f[FIRE_COLS].reset_index(drop=True)


def perimeters(fires):
    g = gpd.read_file(MTBS)[["Event_ID", "Incid_Name", "geometry"]]
    g = g[g["Event_ID"].isin(fires["event_id"])]
    if len(g) != len(fires) or not g["Event_ID"].is_unique:
        stop(f"MTBS: {len(g)} perimeters for {len(fires)} fires")
    if not g.is_valid.all():
        stop("MTBS: an invalid perimeter")
    collections = int((~g.geom_type.isin(["Polygon", "MultiPolygon"])).sum())
    g["geometry"] = [polygon_parts(x) for x in g.geometry]
    if not (g.is_valid.all() and g.geom_type.isin(["Polygon", "MultiPolygon"]).all()):
        stop("MTBS: a perimeter is not a valid polygon after keeping its polygon parts")
    mtbs_names = g.set_index("Event_ID")["Incid_Name"]
    g = g.drop(columns="Incid_Name").rename(columns={"Event_ID": "event_id"})
    g = fires[PERIMETER_COLS].merge(g, on="event_id", how="left")
    renamed = int((mtbs_names.loc[g["event_id"]].to_numpy() != g["fire_name"].to_numpy()).sum())
    return gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326"), collections, renamed


# ---------------------------------------------------------------- README

DOC = {
    "points.csv": {
        "_": "One row per kept burned point (after the inclusion screens) in the 36 training fires and the 20 external fires.",
        "point_id": "The point's ID: the fire's MTBS event ID, `_b_` and a number.",
        "event_id": "The fire's MTBS event ID; the key to fires.csv and perimeters.geojson.",
        "fire_name": "The fire's name, the same in every file.",
        "sample": "`training` (the 36 study fires) or `external` (the 20 fires of the external test).",
        "latitude": "Latitude of the point, degrees north (WGS84).",
        "longitude": "Longitude of the point, degrees east, negative in California (WGS84).",
        "veg_group": "The fire's vegetation group, `forest` or `shrubland` (one label per fire).",
        "era": "`older` (ignited 2002 to 2010) or `recent` (ignited 2017 to 2020).",
        "severity_class": "MTBS burn severity class, 1 to 4.",
        "severity_label": "The class in words: unburned to low, low, moderate, high.",
        "predicted_risk": "The logistic model's predicted probability that the point is slow, 0 to 1. Training: the mean of the point's 5 out-of-fold predictions from validation (one per repeat, each from a fit that never saw the point's fire); blank for unlabeled points, which validation never predicted. External: the frozen final fit's prediction, on every point.",
        "labeled": "True if the point has a slow label: its year-3 recovery index is observed (at least 3 clear scenes in an undisturbed year-3 summer) and its record is not censored at a gap (not_recovered_reason `gap`).",
        "slow": "1 if the year-3 NBR recovery index is below the vegetation group's frozen cutoff (forest 0.61, shrubland 0.15), else 0; blank if not labeled.",
        "label_weight": "Area weight (hectares of burned land the point stands for) x the year-3 censoring weight: the weight behind every slow share and recall; hectares; blank if not labeled.",
        "top20_in_fire": "True if the point is wholly inside its fire's 20% field budget, the budget behind the recall columns: the fire's labeled points ranked by predicted_risk, highest first, and taken until 20% of the fire's label_weight is used. The one point that crosses the 20% line in each fire is False, so a fire's True points hold at most 20% of its labeled weight. Training fires are ranked by the mean out-of-fold prediction and the full-data weights in this file, not by each validation repeat, so their True points are not exactly the points validation scored. False for the fire's other labeled points; blank if not labeled (the budget never ranks them).",
        "recovered": "True if the point's NBR recovery index reached its fire's bar in two observed summers in a row (NBR, the main measure).",
        "recovery_year_lower": "For a recovered point: earliest year since fire the recovery can have happened; equal to the upper year unless summers with too few clear scenes come just before it; blank if not recovered.",
        "recovery_year_upper": "For a recovered point: the first of the two summers in a row at or above the bar, in years since fire (year 1 = the first summer after the fire); blank if not recovered.",
        "not_recovered_reason": "For a point not recovered: `end_of_data` (not recovered by the 2026 summer, the last in the data), `reburn`, `management` (a recorded treatment), or `gap` (a summer with too few clear scenes in which recovery may have happened); blank if recovered.",
        "censored_at_year": "For a point not recovered: the last year since fire through which it is known not to have recovered (0 if its record ended before year 1); blank if recovered.",
    },
    "curves.csv": {
        "_": "Recovery curves by severity for the 36 training fires (the external test saved none), years 1 to 16, as in the README figure.",
        "veg_group": "`forest` or `shrubland`.",
        "severity_class": "MTBS burn severity class, 1 to 4.",
        "severity_label": "The class in words: unburned to low, low, moderate, high.",
        "years_since_fire": "Year since fire, 1 to 16 (year 1 = the first summer after the fire).",
        "median_ri": "Weighted median NBR recovery index of the kept burned points observed in that year (weight: area x the censoring weight at that year). No unit; 1 is the pre-fire level, adjusted for how the unburned controls changed.",
        "lower_95": "Lower end of the 95% interval (plain cluster bootstrap over the 33 independent clusters, 999 draws, seed 42, percentile).",
        "upper_95": "Upper end of the same interval.",
        "n_fires": "Fires with points in this cell.",
        "n_points": "Points in this cell.",
        "bar": "The median across the group's fires of the bar a point must reach to count as recovered (the partially pooled 10th percentile of the unburned controls' recovery index) in this year's bin; the dashed lines of the README figure. No unit.",
        "bar_bin": "The years-since-fire bin the bar belongs to: 1-5, 6-10, 11-15, 16+.",
        "fires_in_year": "Which fires the year rests on: `all fires`; `older and some recent fires` (recent fires leave once they reach the 2026 summer); `older fires only`.",
    },
    "performance.csv": {
        "_": "Recall at three field budgets for the logistic model and for severity alone, in validation and on the external test.",
        "test": "`validation` (the 36 fires: 5 repeats of 6-fold cross-validation grouped by fire; the mean over the 30 folds of each fold's mean over its held-out fires) or `external` (the 20 test fires, the frozen fit; the mean over fires).",
        "model": "`logistic` (logistic regression on feature set A, the chosen model) or `severity` (ranking points by MTBS severity class alone).",
        "budget_pct": "Share of each fire's labeled burned area (weighted by label_weight) sent to the field, percent: 10, 20 or 30.",
        "recall": "Share of the fire's slow area (weighted) found within that budget, points ranked by predicted risk, averaged over fires with equal weight; 0 to 1.",
        "fires": "Fires in the test. A fire without slow points has no recall and is left out of the mean (one external fire, INDIA).",
    },
    "fires.csv": {
        "_": "One row per fire, 36 training and 20 external.",
        "event_id": "The fire's MTBS event ID.",
        "fire_name": "The fire's name, the same in every file.",
        "sample": "`training` or `external`.",
        "ignition_year": "Calendar year of ignition (MTBS).",
        "veg_group": "`forest` or `shrubland`.",
        "era": "`older` (ignited 2002 to 2010) or `recent` (ignited 2017 to 2020).",
        "acres": "Burned area, acres (MTBS burned-area boundary).",
        "kept_burned_points": "Kept burned points: the fire's rows in points.csv.",
        "labeled_points": "Kept burned points with a slow label.",
        "slow_share": "Share of the fire's labeled burned area that is slow (frozen cutoffs), weighted by label_weight; 0 to 1.",
        "recall20_logistic": "The fire's recall at the 20% budget under the logistic model. Training: averaged over the 5 repeats, each from the fold that held the fire out; external: the frozen fit. Blank for a fire without slow points.",
        "recall20_severity": "The same for severity alone.",
        "logistic_lead": "recall20_logistic minus recall20_severity: how much more slow area the model finds than severity alone at the 20% budget.",
    },
    "perimeters.geojson": {
        "_": "One feature per fire, 56 in all: the MTBS burned-area boundary, as stored in the project (simplified to within 30 m when downloaded from Earth Engine; polygon parts only), WGS84, coordinates to 6 decimals.",
        "event_id": "The fire's MTBS event ID.",
        "fire_name": "The fire's name, the same as in the CSV files and as MTBS's incident name.",
        "sample": "`training` or `external`.",
        "ignition_year": "Calendar year of ignition (MTBS).",
        "veg_group": "`forest` or `shrubland`.",
        "era": "`older` or `recent`.",
        "acres": "Burned area, acres (MTBS).",
    },
}

NOTES = [
    "Every value comes from saved results or the saved predictions of the fits; nothing was refitted. Code: `analysis/export_tableau.py`.",
    "Recall recomputed in Tableau from points.csv will not exactly equal performance.csv or fires.csv for the training fires: validation scored each repeat separately, each held-out fire against labels from cutoffs chosen on that fold's training fires and with censoring weights from those fires; points.csv carries the mean prediction, the frozen-cutoff label and the full-data weight.",
    "For the same reason the training fires' slow_share (frozen cutoffs, full-data weights) is not the share behind their recall columns.",
    "Recovery index (RI): each point's NBR against its own pre-fire level, adjusted by how matched unburned controls changed in the same summer.",
]


def write_readme(files, meta):
    lines = ["# Tableau export", "",
             f"Written by `analysis/export_tableau.py` at commit `{meta['commit']}`. "
             "The data stay out of git.", ""]
    lines += [f"- {n}" for n in NOTES] + [""]
    for name, cols in files.items():
        doc = DOC[name]
        if set(doc) - {"_"} != set(cols):
            stop(f"README: the columns of {name} and their descriptions differ")
        lines += [f"## {name} ({meta['rows'][name]:,} rows)", "", doc["_"], ""]
        lines += [f"- `{c}`: {doc[c]}" for c in cols] + [""]
    lines += ["## Sources", ""] + [f"- {s}" for s in meta["sources"]] + [""]
    (OUT / "README.md").write_text("\n".join(lines))


# ---------------------------------------------------------------- main

def git_commit():
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return head + ("-dirty" if dirty else "")


def main():
    recipe = json.loads(FROZEN_RECIPE.read_text())
    saved = json.loads((MODEL / "final_fit" / "final_fit_recipe.json").read_text())
    if recipe["cutoffs"] != saved["cutoffs"] or (recipe["model"], recipe["set"]) != (saved["model"], saved["set"]):
        stop("the frozen recipe differs from the saved final fit's")
    t_pts, t_fires, t_lead, last_summer, t_xy = training(recipe)
    e_pts, e_fires, e_lead, e_scores, e_xy = external(recipe)
    print(f"read and checked: {len(t_pts):,} training and {len(e_pts):,} external kept burned points")

    points = points_table([(t_pts, t_xy), (e_pts, e_xy)])
    check_top20(points)
    fires = fires_table(points.merge(pd.concat([t_pts, e_pts])[["point_id", "fire_acres"]], on="point_id")
                        .rename(columns={"fire_acres": "acres"}),
                        [(t_fires, t_lead), (e_fires, e_lead)])

    curves = curve_rows(pd.read_csv(RESULTS / "curves.csv"), pd.read_csv(RESULTS / "curves_thresholds.csv"))
    curves.insert(2, "severity_label", curves["severity_class"].map(SEVERITY_LABELS))
    if not curves["severity_label"].notna().all():
        stop("curves: unknown severity class")
    recent = t_fires[t_fires["fire_group"] == "recent"]
    older = t_fires[t_fires["fire_group"] == "older"]
    if (last_summer - older["ignition_year"]).min() < LAST_CURVE_YEAR:
        stop(f"an older fire is not observed through year {LAST_CURVE_YEAR}")
    last = {v: (last_summer - g["ignition_year"]).tolist() for v, g in recent.groupby("veg_group")}
    curves["fires_in_year"] = [composition(t, last[v]) for t, v in zip(curves["years_since_fire"], curves["veg_group"])]
    for (v, kind), g in curves.groupby(["veg_group", "fires_in_year"]):
        top = g.groupby("years_since_fire")["n_fires"].max()
        total, n_old = (t_fires["veg_group"] == v).sum(), (older["veg_group"] == v).sum()
        ok = {"all fires": (top == total).all(), "older fires only": (top == n_old).all(),
              "older and some recent fires": ((top > n_old) & (top < total)).all()}[kind]
        if not ok:
            stop(f"curves: the fire counts of {v}, {kind} do not fit the label")

    performance = performance_rows(pd.read_csv(MODEL / "primary.csv"), e_scores, training_fires=len(t_fires),
                                   model=recipe["model"], feature_set=recipe["set"])
    perims, collections, mtbs_renamed = perimeters(fires)

    OUT.mkdir(parents=True, exist_ok=True)
    points.to_csv(OUT / "points.csv", index=False)
    curves.to_csv(OUT / "curves.csv", index=False)
    performance.to_csv(OUT / "performance.csv", index=False)
    fires.to_csv(OUT / "fires.csv", index=False)
    geo = OUT / "perimeters.geojson"
    geo.unlink(missing_ok=True)
    perims.to_file(geo, driver="GeoJSON", engine="pyogrio", RFC7946="YES", COORDINATE_PRECISION=6)
    mb = geo.stat().st_size / 1e6
    if mb > GEOJSON_LIMIT_MB:
        stop(f"perimeters.geojson is {mb:.1f} MB")

    # read back from disk and check the fire names across files
    back = {"points.csv": pd.read_csv(OUT / "points.csv", usecols=["event_id", "fire_name"]),
            "fires.csv": pd.read_csv(OUT / "fires.csv", usecols=["event_id", "fire_name"]),
            "perimeters.geojson": gpd.read_file(geo)[["event_id", "fire_name"]]}
    ref = pd.concat([t_fires, e_fires])[["event_id", "fire_name"]]
    problems = check_names(ref, back)
    if problems:
        stop("fire names:\n  " + "\n  ".join(problems))

    files = {"points.csv": POINT_COLS, "curves.csv": list(curves.columns), "performance.csv": list(performance.columns),
             "fires.csv": FIRE_COLS, "perimeters.geojson": PERIMETER_COLS}
    rows = {"points.csv": len(points), "curves.csv": len(curves), "performance.csv": len(performance),
            "fires.csv": len(fires), "perimeters.geojson": len(perims)}
    write_readme(files, {
        "written": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "commit": git_commit(), "rows": rows,
        "sources": ["36 training fires: `data/warehouse.duckdb` (main build), `data/raw/points.csv`, "
                    "`data/results_v2/model/` (validation packs and tasks, model_labels.csv, primary.csv, by_fire.csv), "
                    "`data/results_v2/curves.csv`, `curves_thresholds.csv`",
                    "20 external fires: `data/results_external/external_test_2026-11-21/` (warehouse.duckdb, "
                    "raw/points.csv, results/predictions.parquet, scores.csv, scores_by_fire.csv)",
                    "Perimeters: `data/external/mtbs_ca/mtbs_ca.gpkg` (MTBS burned-area boundaries)"]})
    no_slow = fires.loc[fires["recall20_logistic"].isna(), "fire_name"].tolist()
    top = points["top20_in_fire"]
    print(json.dumps({"rows": rows, "top20_in_fire": {"True": int(top.sum()), "False": int((~top).sum()),
                                                      "blank": int(top.isna().sum())}, "perimeters_mb": round(mb, 2), "perimeters_with_lines_removed": collections,
                      "mtbs_name_differs": mtbs_renamed, "fires_without_slow_points": no_slow,
                      "fire_name_problems": len(problems)}, indent=1))


if __name__ == "__main__":
    main()
