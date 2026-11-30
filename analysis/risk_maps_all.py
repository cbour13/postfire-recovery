"""Risk maps for all 56 fires (docs/risk_map_predictions_spec.md).
New work added after the results: nothing registered or frozen changes, and
everything is written under data/exports/risk_maps/.

Choices made after the in-sample check read "not essentially unchanged" under
the rule set beforehand:
  external fires  the frozen logistic, "out-of-sample"
  training fires  two versions of every predicted pixel's risk:
                  held-out (default): the mean of the five fits of the
                  in-sample check that left out the fire's fold (one per
                  repeat; frozen code, labels, weights and cutoffs);
                  frozen (in-sample): the frozen fit, kept beside it
  held-out check  (stage gate) before any training-fire output: at the
                  training fires' kept burned points, the mean held-out risk
                  must equal predicted_risk in data/exports/tableau/points.csv
                  (within 1e-12, a reading); otherwise no training-fire output
  outputs         per fire: risk and reason GeoTIFFs, display PNGs, a severity
                  PNG, rank PNGs (1 to 100), the disagreement PNG (outside the
                  severity band), the hover binary, the points GeoJSON and one
                  JSON describing them (spec section 4)

Revised choices (the spec's addendum; made after that first held-out version
failed its check, because points.csv holds the validation's fits, whose label
cutoffs were re-chosen in each fold):
  held-out        the validation's own 30 fits (model/validate_v2.py, the
                  logistic on set A, main label), rebuilt with its code and
                  settings from its saved packs and design matrix; at a pixel,
                  the mean of the five fits that held its fire out
  held-out check  at every labeled kept burned point of the 36 fires, the mean
                  must equal points.csv's predicted_risk within 1e-12
  ALAMO, THOMAS   re-assembled from the files on disk with the corrected
                  medians computed twice; then a recompute at every
                  pixel-summer (default threads and one thread); then the
                  check at the stored points
  verify          the written risk rasters against a recompute at every
                  predicted pixel, in its own process
  map.json        share_predicted added for all 56 fires
The first version's held-out risks (frozen-cutoff fits: work/heldout/,
work/<event_id>/full_heldout.parquet) stay in work/ and feed no output.

Usage (one stage at a time; nothing else runs beside reassemble or fires):
  .venv/bin/python -I analysis/risk_maps_all.py --stage gate          (the validation's fits and the held-out check)
  .venv/bin/python -I analysis/risk_maps_all.py --stage reassemble --fires ALAMO,THOMAS
  .venv/bin/python -I analysis/risk_maps_all.py --stage recompute --fires ALAMO,THOMAS
  .venv/bin/python -I analysis/risk_maps_all.py --stage fires [--fires ...]   (assemble or check, held-out, outputs)
  .venv/bin/python -I analysis/risk_maps_all.py --stage verify        (risk rasters of the training fires)
  .venv/bin/python -I analysis/risk_maps_all.py --stage share         (share_predicted into existing map.json files)
  .venv/bin/python -I analysis/risk_maps_all.py --stage remove-pilot  (the pilot's in-sample files of SHEEP COMPLEX, HOLY)
  .venv/bin/python -I analysis/risk_maps_all.py --stage readme
"""
import argparse
import gzip
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("extract", "model", "analysis", "external_test"):
    sys.path.insert(0, str(ROOT / sub))
import risk_map_pixels as rp  # noqa: E402
import risk_maps as rm  # noqa: E402

OUT = rp.OUT
WORK = rp.WORK
HELDOUT = WORK / "heldout_validation"     # the validation's fits (the version used)
HELDOUT_NOV26 = WORK / "heldout"          # the first version: frozen-cutoff fits; feeds no output
TABLEAU_POINTS = ROOT / "data" / "exports" / "tableau" / "points.csv"
MODEL_OUT = ROOT / "data" / "results_v2" / "model"
VALIDATION = {"label": "main", "scoring": "corrected", "model": "logistic", "set": "A"}
GATE_TOL = 1e-12
REPEATS = 5
REASSEMBLE_FIRES = ("ALAMO", "THOMAS")
FAILED_DIR = "failed_assembly_2026-11-27"
ASSEMBLY_FILES = ["full_pixels.parquet", "full_point_summer.parquet", "full_corrected.parquet", "full_raw_points.parquet",
                  "full_ownership.parquet", "full_check.csv", "full_checked.json", "full_heldout.parquet"]
CORRECTED_KEYS = ["point_id", "summer_year"]
CORRECTED_COLS = ["nbr_bandmap", "ndvi_bandmap", "clear_scenes_corrected", "candidate"]
PILOT_IN_SAMPLE = ("SHEEP COMPLEX", "HOLY")
VERIFICATION = WORK / "raster_verification.csv"
TAG = {"external": {"default": "out-of-sample", "none": "out-of-sample"},
       "training": {"default": "held-out", "frozen": "frozen-in-sample", "none": "training"}}
PREDICTION_TEXT = {
    "out-of-sample": "out-of-sample: the frozen logistic on one of the 20 external test fires, never seen by the model",
    "held-out": "held-out: the mean of the model validation's five fits (one per repeat of the fold assignment) that "
                "left out this fire's cross-validation fold; each fit's label cutoffs were chosen on its own training "
                "fires, so none used this fire",
    "frozen-in-sample": "frozen (in-sample): the frozen logistic, which was fitted on this fire's labeled points",
}
HOVER_FIELDS = [  # name, dtype, no value, scale (None: whole numbers as stored)
    ("severity_class", "<u1", 0, None), ("slope_deg", "<u1", 255, None), ("elevation_m", "<i2", -32768, None),
    ("northness", "<i2", -32768, 10000), ("dist_to_edge_m", "<u2", 65535, 1), ("baseline_ndvi", "<i2", -32768, 10000)]
SEVERITY_POSITIONS = {1: 0.125, 2: 0.375, 3: 0.625, 4: 0.875}


# ------------------------------------------------------------------ pure parts
def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def file_name(fire, which, ending):
    """<fire>_<event_id>_<tag>_<ending>; which: default, frozen or none."""
    tags = TAG[fire["sample"]]
    if which not in tags:
        raise ValueError(f"no {which} version for a {fire['sample']} fire")
    return f"{slug(fire['fire_name'])}_{fire['event_id']}_{tags[which]}_{ending}"


def round_half_up(x):
    return np.floor(np.asarray(x, dtype=float) + 0.5)


def top_share(risk):
    """ceil(100 x (pixels with risk at or above this one) / pixels), 1 to 100."""
    r = np.asarray(risk, dtype=float)
    n = len(r)
    n_ge = n - np.searchsorted(np.sort(r), r, side="left")
    return ((100 * n_ge + n - 1) // n).astype(np.uint8)


def band_disagreement(risk, severity):
    """Definition 1: how far each pixel's risk position (mid-rank) lies
    outside the band of positions its severity class covers; 0 inside."""
    from scipy.stats import rankdata
    r, s = np.asarray(risk, dtype=float), np.asarray(severity)
    n = len(r)
    q = (rankdata(r, method="average") - 0.5) / n
    classes, counts = np.unique(s, return_counts=True)
    k = np.searchsorted(classes, s)
    lower = (np.cumsum(counts) - counts)[k] / n     # share of pixels with a lower class
    upper = np.cumsum(counts)[k] / n                # share with this class or lower
    return np.where(q > upper, q - upper, np.where(q < lower, q - lower, 0.0))


def encode_disagreement(d):
    v = 128 + round_half_up(100 * np.asarray(d, dtype=float))
    if (v < 0).any() or (v > 255).any():
        raise ValueError("a disagreement outside -1 to 1")
    return v.astype(np.uint8)


def severity_colours():
    rgb = rm.ramp_rgb(np.array([SEVERITY_POSITIONS[c] for c in (1, 2, 3, 4)]))
    return {c: tuple(int(v) for v in rgb[k]) for k, c in enumerate((1, 2, 3, 4))}


def hover_bytes(fields, predicted):
    """Gzipped little-endian arrays, one per field in HOVER_FIELDS order,
    values on predicted pixels only."""
    pred = np.asarray(predicted, dtype=bool)
    parts = []
    for name, dtype, nodata, scale in HOVER_FIELDS:
        v = np.asarray(fields[name], dtype=float)
        if scale is None:
            if not np.array_equal(v[pred], np.round(v[pred])):
                raise ValueError(f"{name} holds a value that is not a whole number")
        else:
            v = round_half_up(v * scale)
        info = np.iinfo(np.dtype(dtype))
        if pred.any() and ((v[pred] < info.min) | (v[pred] > info.max) | (v[pred] == nodata)).any():
            raise ValueError(f"{name} does not fit {dtype}")
        out = np.full(pred.shape, nodata, dtype=dtype)
        out[pred] = v[pred].astype(dtype)
        parts.append(out.tobytes())
    return gzip.compress(b"".join(parts), mtime=0)


def hover_decode(raw, width, height):
    out, at = {}, 0
    for name, dtype, _, _ in HOVER_FIELDS:
        size = np.dtype(dtype).itemsize * width * height
        out[name] = np.frombuffer(raw[at:at + size], dtype=dtype).reshape(height, width)
        at += size
    return out


def write_grey_alpha(path, values, shown):
    from PIL import Image
    shown = np.asarray(shown, dtype=bool)
    a = np.zeros(shown.shape + (2,), dtype=np.uint8)
    a[..., 0] = np.where(shown, values, 0)
    a[..., 1] = np.where(shown, 255, 0)
    Image.fromarray(a, mode="LA").save(path, format="PNG", optimize=True)


def heldout_mean(preds):
    if len(preds) != REPEATS:
        raise ValueError(f"{REPEATS} held-out risks are needed, got {len(preds)}")
    return np.mean(np.vstack(preds), axis=0)


def fire_folds(folds):
    """event_id -> its fold in each repeat, repeats in order."""
    f = folds.sort_values(["repeat", "event_id"])
    return {e: d.sort_values("repeat")["fold"].astype(int).tolist() for e, d in f.groupby("event_id")}


def gate_compare(mine, theirs, tol=GATE_TOL):
    mine, theirs = np.asarray(mine, dtype=float), np.asarray(theirs, dtype=float)
    d = np.abs(mine - theirs)
    ok = np.isfinite(d) & (d <= tol)
    return {"compared": int(len(d)), "equal_within_tolerance": int(ok.sum()), "max_abs_diff": float(np.nanmax(d)),
            "median_abs_diff": float(np.nanmedian(d)), "passed": bool(ok.all()), "tolerance": tol}


def point_properties(point_id, event_id, fire_name, sample, risks, labeled, slow, weight):
    props = {"point_id": point_id, "event_id": event_id, "fire_name": fire_name, "sample": sample}
    props.update({f"risk_{k}": float(v) for k, v in risks.items()})
    labeled = bool(labeled)
    props.update({"labeled": labeled, "slow": int(slow) if labeled else None,
                  "label_weight": float(weight) if labeled else None})
    return props


# ------------------------------------------------------------------ pure parts of the revised held-out version
def validation_fit(X, y, w, train, columns=None):
    """One fold's fit as the validation makes it (model/fit_v2.run_fold for the
    logistic: one candidate, no tuning): the registered logistic on the
    training rows, weights rescaled to mean 1."""
    import final_fit as ff
    import fit
    import fit_v2 as f2
    train = np.asarray(train)
    sp = f2.spec(VALIDATION["model"], list(ff.COLUMNS) if columns is None else list(columns))
    return sp.fit({}, np.asarray(X, dtype=float)[train], np.asarray(y, dtype=float)[train],
                  fit.unit_mean(np.asarray(w, dtype=float)[train]))


def mean_of_heldout_fits(fits, folds_of_fire, X):
    """The mean risk over the fits that held a fire out: folds_of_fire[r] is
    the fire's fold in repeat r; fits[(r, k)] the fit that left fold k out."""
    return heldout_mean([fits[(r, k)].predict_proba(X)[:, 1] for r, k in enumerate(folds_of_fire)])


def check_pack_folds(test_fires, folds):
    """Each pack's held-out fires must be the fold table's fires of that
    repeat and fold."""
    table = {(int(r), int(k)): sorted(d["event_id"]) for (r, k), d in folds.groupby(["repeat", "fold"])}
    packs = {key: sorted(v) for key, v in test_fires.items()}
    if packs != table:
        raise SystemExit("STOP: the validation's packs do not hold the folds of model_folds.csv")


def same_rows(a, b, keys, cols):
    """Exact comparison of two tables on their keys: rows found on one side
    only, and rows whose values differ (a blank equals a blank only)."""
    m = a[keys + cols].merge(b[keys + cols], on=keys, how="outer", suffixes=("_a", "_b"), indicator=True)
    both = m["_merge"] == "both"
    differs = np.zeros(len(m), dtype=bool)
    for c in cols:
        x, y = m[f"{c}_a"], m[f"{c}_b"]
        differs |= ~((x == y) | (x.isna() & y.isna())).to_numpy(bool)
    only_a, only_b = int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum())
    value = int((differs & both.to_numpy()).sum())
    return {"rows_a": int(len(a)), "rows_b": int(len(b)), "only_a": only_a, "only_b": only_b,
            "value_differs": value, "differing": only_a + only_b + value}


def corrected_twice_check(first, second):
    """Stop if two computations of the corrected medians differ anywhere."""
    cols = [c for c in CORRECTED_COLS if c in first.columns]
    d = same_rows(first, second, CORRECTED_KEYS, cols)
    if d["differing"]:
        raise SystemExit(f"STOP: the corrected medians differ between two computations: {d}")
    return d


def gate_rows(mine, theirs, labeled):
    """The held-out check at the labeled points; a labeled point without a risk
    in points.csv stops."""
    labeled = np.asarray(labeled, dtype=bool)
    theirs = np.asarray(theirs, dtype=float)
    if np.isnan(theirs[labeled]).any():
        raise SystemExit("STOP: a labeled kept burned point has no risk in points.csv")
    return gate_compare(np.asarray(mine, dtype=float)[labeled], theirs[labeled])


def raster_origin(upper_left, pixel, origin=rp.MTBS_ORIGIN):
    """(row, column) on the MTBS grid of a raster's upper-left pixel, from its
    tie point; refuses a corner off the grid."""
    c, r = (upper_left[0] - origin[0]) / pixel, (origin[1] - upper_left[1]) / pixel
    if c != round(c) or r != round(r):
        raise ValueError(f"the raster's corner {upper_left} is not on the grid")
    return int(round(r)), int(round(c))


def raster_compare(values, predicted, recomputed, nodata=-9999.0):
    """A written float32 risk raster against a float64 recompute: equal where
    the raster value is the recompute rounded to float32, on every predicted
    pixel; the no-data value on every other pixel."""
    values = np.asarray(values, dtype=np.float32)
    pred = np.asarray(predicted, dtype=bool)
    rec = np.asarray(recomputed, dtype=float)
    with np.errstate(invalid="ignore"):
        eq = np.isfinite(rec[pred]) & (values[pred] == rec[pred].astype(np.float32))
    d = np.abs(values[pred].astype(float) - rec[pred])
    nodata_ok = bool((values[~pred] == np.float32(nodata)).all())
    return {"compared": int(pred.sum()), "equal_float32": int(eq.sum()),
            "max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else float("nan"),
            "nodata_ok": nodata_ok, "passed": bool(eq.all() and nodata_ok)}


def with_share(doc):
    """map.json with counts.share_predicted = predicted / perimeter pixels."""
    c = doc["counts"]
    if c["perimeter_pixels"] <= 0:
        raise ValueError("no perimeter pixels")
    return {**doc, "counts": {**c, "share_predicted": c["predicted_pixels"] / c["perimeter_pixels"]}}


def move_aside(folder, names, sub):
    """Move the named files of folder into folder/sub (kept, not deleted);
    refuses to overwrite. Returns the names moved."""
    folder = Path(folder)
    present = [n for n in names if (folder / n).exists()]
    dest = folder / sub
    clash = [n for n in present if (dest / n).exists()]
    if clash:
        raise SystemExit(f"STOP: {dest} already holds {clash}")
    dest.mkdir(exist_ok=True)
    for n in present:
        (folder / n).rename(dest / n)
    return present


# ------------------------------------------------------------------ held-out fits (the validation's)
# The first version (the in-sample check's fits, with the frozen cutoffs;
# analysis/in_sample_check.py) failed its held-out check. Its fits and risks
# stay in work/heldout/ and work/<event_id>/full_heldout.parquet and feed no
# output (spec addendum A3).
_heldout = {}


def warehouse_points():
    """The 36 fires' kept burned points (mart_point_recovery, in point order)
    with their raw inputs, and the fold table, after the frozen files and the
    validated warehouse are checked. Loaded once."""
    if "points" in _heldout:
        return _heldout["points"]
    import duckdb
    import final_fit as ff
    import frozen_pipeline as fp
    import in_sample_check as isc
    fp.verify_frozen()
    manifest = json.loads((MODEL_OUT / "manifest.json").read_text())
    if isc.sha256(isc.WAREHOUSE) != manifest["warehouses"]["main"]["sha256"]:
        raise SystemExit("STOP: data/warehouse.duckdb is not the warehouse the model was validated on")
    con = duckdb.connect(str(isc.WAREHOUSE), read_only=True)
    points = con.execute(f"SELECT point_id, event_id, fire_name, {', '.join(ff.RAW)} FROM mart_point_recovery "
                         "ORDER BY point_id").df()
    con.close()
    folds = pd.read_csv(MODEL_OUT / "model_folds.csv")
    isc.check_folds(folds, sorted(points["event_id"].unique()))
    _heldout["points"] = (points, folds)
    return _heldout["points"]


def validation_fits():
    """The validation's 30 fits, keyed (repeat, fold), rebuilt from its saved
    packs and design matrix with its own fit call (addendum A2). Before they
    are kept, final_fit.features must give back the design's set A columns
    bit for bit, every pack must hold its fold's fires, and every fit must
    give back its fold's saved held-out predictions within GATE_TOL.
    Saved in work/heldout_validation/ (fits.joblib, refit_check.csv)."""
    if "validation" in _heldout:
        return _heldout["validation"]
    import pickle
    import joblib
    import final_fit as ff
    from threadpoolctl import threadpool_limits
    path = HELDOUT / "fits.joblib"
    if path.exists():
        _heldout["validation"] = joblib.load(path)
        return _heldout["validation"]
    points, folds = warehouse_points()
    meta = json.loads((MODEL_OUT / "design_columns.json").read_text())
    cols = meta["sets"][VALIDATION["set"]]
    if cols != list(ff.COLUMNS):
        raise SystemExit("STOP: set A's columns differ from the frozen fit's columns")
    design = np.load(MODEL_OUT / "design.npy", mmap_mode="r")
    XA = np.ascontiguousarray(design[:, [meta["columns"].index(c) for c in cols]])
    with open(MODEL_OUT / "common.pkl", "rb") as f:
        common = pickle.load(f)
    if not np.array_equal(np.asarray(common["point_id"]), points["point_id"].to_numpy()):
        raise SystemExit("STOP: point order differs between the validation and the warehouse")
    if not np.array_equal(XA, ff.features(points)):
        raise SystemExit("STOP: final_fit.features does not give back the validation's set A columns bit for bit")
    v = VALIDATION
    fits, test_fires, rows = {}, {}, []
    with threadpool_limits(1):
        for r, k in sorted({(int(a), int(b)) for a, b in zip(folds["repeat"], folds["fold"])}):
            with open(MODEL_OUT / "packs" / f"fold_{r}_{k}.pkl", "rb") as f:
                pack = pickle.load(f)
            if (pack["repeat"], pack["fold"]) != (r, k):
                raise SystemExit(f"STOP: pack fold_{r}_{k}.pkl holds repeat {pack['repeat']}, fold {pack['fold']}")
            test_fires[(r, k)] = pack["test_fires"]
            e = pack["labels"][v["label"]]
            est = validation_fit(XA, e["y"], e["w_train"], e["train"])
            key = f"{v['label']}__{v['scoring']}__{v['model']}__{v['set']}__{r}_{k}"
            with open(MODEL_OUT / "tasks" / f"{key}.pkl", "rb") as f:
                saved = np.asarray(pickle.load(f)["p_test"], dtype=float)
            mine = est.predict_proba(XA[e["test"]])[:, 1]
            d = np.abs(mine - saved) if len(mine) == len(saved) else np.array([np.inf])
            rows.append({"repeat": r, "fold": k, "training_points": len(e["train"]), "held_out_points": len(e["test"]),
                         "identical": int((d == 0).sum()), "max_abs_diff": float(d.max()), "passed": bool(d.max() <= GATE_TOL)})
            fits[(r, k)] = est
            del pack
    check_pack_folds(test_fires, folds)
    HELDOUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(HELDOUT / "refit_check.csv", index=False)
    if not all(x["passed"] for x in rows):
        raise SystemExit("STOP: a rebuilt fit does not give back its fold's saved held-out predictions (refit_check.csv)")
    joblib.dump(fits, path)
    _heldout["validation"] = fits
    return fits


def heldout_risk(raw, event_id, fits=None):
    """The mean held-out risk of rows of raw values of one training fire: the
    five fits that held its fire out (one per repeat), each predicting every
    row."""
    import final_fit as ff
    from threadpoolctl import threadpool_limits
    _, folds = warehouse_points()
    X = ff.features(pd.DataFrame(raw)[ff.RAW])
    fits = validation_fits() if fits is None else fits
    with threadpool_limits(1):
        return mean_of_heldout_fits(fits, fire_folds(folds)[event_id], X)


def heldout_at_points(fits):
    """Held-out (mean of five) and frozen risk at every kept burned point of
    the 36 fires, each fit predicting all points."""
    import final_fit as ff
    from threadpoolctl import threadpool_limits
    points, folds = warehouse_points()
    X = ff.features(points)
    fire = points["event_id"].to_numpy()
    per = []
    with threadpool_limits(1):
        for r, d in folds.groupby("repeat"):
            risk = np.full(len(fire), np.nan)
            for k, dk in d.groupby("fold"):
                rows = np.isin(fire, dk["event_id"])
                risk[rows] = fits[(int(r), int(k))].predict_proba(X)[:, 1][rows]
            per.append(risk)
    out = points[["point_id", "event_id", "fire_name"]].copy()
    out["risk_held_out"] = heldout_mean(per)
    out["risk_frozen_in_sample"] = rm.predict(points)
    return out


def gate():
    """Addendum A2: the mean held-out risk of the validation's fits against
    points.csv's predicted_risk at every labeled kept burned point of the 36
    fires. Writes work/heldout_validation/gate.json and points_risk.parquet."""
    mine = heldout_at_points(validation_fits())
    tab = pd.read_csv(TABLEAU_POINTS)
    tab = tab[tab["sample"] == "training"]
    if len(tab) != len(mine):
        raise SystemExit(f"STOP: points.csv has {len(tab)} training points, the warehouse {len(mine)} kept burned points")
    m = mine.merge(tab[["point_id", "predicted_risk", "labeled"]], on="point_id", how="left", validate="one_to_one")
    if m["labeled"].isna().any():
        raise SystemExit("STOP: a kept burned point is missing from points.csv")
    labeled = m["labeled"].astype(bool).to_numpy()
    lab = pd.read_csv(MODEL_OUT / "model_labels.csv")
    if not (np.array_equal(lab["point_id"].to_numpy(), m["point_id"].to_numpy())
            and np.array_equal(lab["labeled_nbr"].to_numpy(bool), labeled)):
        raise SystemExit("STOP: points.csv's labeled points differ from model_labels.csv's")
    if m.loc[~labeled, "predicted_risk"].notna().any():
        raise SystemExit("STOP: an unlabeled point has a risk in points.csv")
    g = gate_rows(m["risk_held_out"], m["predicted_risk"], labeled)
    d = (m["risk_held_out"] - m["predicted_risk"]).abs()
    by_fire = m.loc[labeled].assign(diff=d[labeled]).groupby("fire_name")["diff"].max()
    refit = pd.read_csv(HELDOUT / "refit_check.csv")
    g.update({"fits": "the model validation's 30 fits (model/validate_v2.py; logistic, set A, main label), rebuilt",
              "refit_max_abs_diff": float(refit["max_abs_diff"].max()), "refit_identical": int(refit["identical"].sum()),
              "refit_compared": int(refit["held_out_points"].sum()),
              "identical": int((d[labeled] == 0).sum()),
              "kept_burned_points": int(len(m)), "labeled_points": int(labeled.sum()),
              "fires_max_diff": {k: float(v) for k, v in by_fire.items()},
              "written": time.strftime("%Y-%m-%d %H:%M")})
    HELDOUT.mkdir(parents=True, exist_ok=True)
    (HELDOUT / "gate.json").write_text(json.dumps(g, indent=1) + "\n")
    mine.to_parquet(HELDOUT / "points_risk.parquet", index=False)
    print(json.dumps({k: v for k, v in g.items() if k != "fires_max_diff"}, indent=1))
    return g


def gate_passed():
    p = HELDOUT / "gate.json"
    return p.exists() and json.loads(p.read_text())["passed"]


# ------------------------------------------------------------------ per fire: assemble, check, held-out
def checked(fire):
    """The check at the stored points of the fire's full run. The run is
    assembled here, except for a fire re-assembled by --stage reassemble
    (ALAMO, THOMAS), which must first have passed the recompute at every
    pixel-summer (otherwise it is reported failed and nothing is cached).
    Writes work/<event_id>/full_checked.json; returns it."""
    folder = rp.fire_dir(fire)
    path = folder / "full_checked.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    if (folder / "full_reassembled.json").exists():
        rec = folder / "full_recompute.json"
        if not (rec.exists() and json.loads(rec.read_text())["passed"]):
            return {"passed": False, "reason": "re-assembled, but the recompute at every pixel-summer did not pass: no outputs"}
        passed, table = rm.check(fire, "full")
    else:
        passed, table = rm.run_assemble(fire, "full")
    out = {"fire_name": fire["fire_name"], "event_id": fire["event_id"], "sample": fire["sample"], "passed": bool(passed),
           "mismatched": int(table["mismatched"].sum())}
    pts = table[table["table"] == "points"].set_index("column")
    out["max_abs_diff"] = {c: float(pts.loc[c, "max_abs_diff"]) for c in ("dist_to_edge_m", "risk")}
    out["compared"] = {t: int(table.loc[table["table"] == t, "compared"].iloc[0]) for t in table["table"].unique()}
    out["seconds"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def heldout_pixels(fire):
    """Training fires (addendum A3): the held-out risk of the validation's fits
    at every pixel with a risk (full_heldout_validation.parquet), and the
    second check: at the stored points, the held-out risk from the pixel's
    inputs against the one from the stored inputs, within GATE_TOL
    (full_heldout_validation.json). Returns the check."""
    folder = rp.fire_dir(fire)
    path = folder / "full_heldout_validation.json"
    if path.exists():
        return json.loads(path.read_text())
    pix = pd.read_parquet(folder / "full_pixels.parquet")
    go = pix["risk"].notna().to_numpy()
    held = np.full(len(pix), np.nan)
    held[go] = heldout_risk(pix.loc[go], fire["event_id"])
    pd.DataFrame({"point_id": pix["point_id"], "risk_held_out": held}).to_parquet(
        folder / "full_heldout_validation.parquet", index=False)
    mapping = pd.read_parquet(folder / "stored_pixels.parquet")
    stored = pd.read_parquet(HELDOUT / "points_risk.parquet")
    m = mapping.merge(pd.DataFrame({"point_id": pix["point_id"], "px": held}), on="point_id") \
               .merge(stored, left_on="point_id_stored", right_on="point_id", suffixes=("", "_st"))
    m = m[m["risk_held_out"].notna()]
    diff = (m["px"] - m["risk_held_out"]).abs()
    out = {"fire_name": fire["fire_name"], "event_id": fire["event_id"], "pixels_with_risk": int(go.sum()),
           "stored_points_compared": int(len(m)), "max_abs_diff": float(diff.max()),
           "passed": bool(m["px"].notna().all() and (diff <= GATE_TOL).all())}
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def reassemble(names):
    """Addendum A4: ALAMO and THOMAS re-assembled from the files on disk (no
    Earth Engine request), the corrected medians computed twice (stop if they
    differ). The failed first assembly's files are moved, not deleted."""
    sources = rp.fire_sources()
    for name in names:
        if name not in REASSEMBLE_FIRES:
            raise SystemExit(f"STOP: only {', '.join(REASSEMBLE_FIRES)} are re-assembled")
        fire = sources.loc[name].to_dict()
        folder = rp.fire_dir(fire)
        done = folder / "full_reassembled.json"
        if done.exists():
            print(f"{name}: already re-assembled")
            continue
        if not (folder / "full" / "extraction_done.json").exists():
            raise SystemExit(f"STOP: {name}: no finished extraction on disk")
        old = folder / "full_checked.json"
        if (old.exists() and json.loads(old.read_text())["passed"]) or (folder / "full_outputs.json").exists():
            raise SystemExit(f"STOP: {name}: its check passed or its outputs exist; nothing to re-assemble")
        requests_before = len(pd.read_csv(WORK / "requests.csv"))
        t0 = time.time()
        moved = move_aside(folder, ASSEMBLY_FILES, FAILED_DIR)
        twice = {}
        eligible = pd.read_parquet(folder / "pixels" / "eligible.parquet")
        scr, ps, cor = rm.assemble(fire, "full", eligible[["point_id", "Severity", "lon", "lat", "col", "row"]],
                                   check_corrected=lambda a, b: twice.update(corrected_twice_check(a, b)))
        scr = scr.merge(eligible[["point_id", "col", "row"]], on="point_id")
        scr.to_parquet(folder / "full_pixels.parquet", index=False)
        ps.to_parquet(folder / "full_point_summer.parquet", index=False)
        cor.to_parquet(folder / "full_corrected.parquet", index=False)
        requests_after = len(pd.read_csv(WORK / "requests.csv"))
        rec = {"fire_name": name, "event_id": fire["event_id"], "moved_to": FAILED_DIR, "moved": moved,
               "corrected_computed_twice": twice, "pixel_summers": int(len(cor)), "pixels": int(len(scr)),
               "earth_engine_requests": requests_after - requests_before,
               "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        done.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(rec, indent=1), flush=True)


class _one_thread:
    """DuckDB connections opened inside run on one thread (SET threads TO 1);
    counts them."""
    def __enter__(self):
        import duckdb
        self.duckdb, self.orig, self.calls = duckdb, duckdb.connect, 0

        def connect(*a, **k):
            con = self.orig(*a, **k)
            con.execute("SET threads TO 1")
            self.calls += 1
            return con
        duckdb.connect = connect
        return self

    def __exit__(self, *exc):
        self.duckdb.connect = self.orig


def recompute(names):
    """Addendum A4, in its own process after the re-assembly: the corrected
    medians recomputed from the same scene files, once with DuckDB's default
    threads and once with one thread, must equal the assembled ones at every
    pixel-summer (the comparison the other 54 fires passed after the first
    assembly).
    Writes work/<event_id>/full_recompute.json."""
    sources = rp.fire_sources()
    for name in names:
        fire = sources.loc[name].to_dict()
        folder = rp.fire_dir(fire)
        if not (folder / "full_reassembled.json").exists():
            raise SystemExit(f"STOP: {name} has not been re-assembled")
        t0 = time.time()
        assembled = pd.read_parquet(folder / "full_corrected.parquet")
        raw = pd.read_parquet(folder / "full_raw_points.parquet")[["point_id", "veg_group"]]
        src = "read_parquet('" + str(folder / "full" / "scenes_*.parquet") + "')"
        default = rm.corrected_for(src, raw)
        with _one_thread() as one:
            single = rm.corrected_for(src, raw)
        if one.calls < 1:
            raise SystemExit("STOP: the one-thread recompute opened no DuckDB connection")
        out = {"fire_name": name, "event_id": fire["event_id"], "pixel_summers": int(len(assembled)),
               "default_threads": same_rows(assembled, default, CORRECTED_KEYS, CORRECTED_COLS),
               "one_thread": same_rows(assembled, single, CORRECTED_KEYS, CORRECTED_COLS),
               "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        out["passed"] = out["default_threads"]["differing"] == 0 and out["one_thread"]["differing"] == 0
        (folder / "full_recompute.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1), flush=True)


# ------------------------------------------------------------------ per fire: outputs
def _grid(perim, values, shape, r0c0, fill):
    g = np.full(shape, fill, dtype=np.asarray(values).dtype if fill is not np.nan else float)
    g[perim["row"].to_numpy() - r0c0[0], perim["col"].to_numpy() - r0c0[1]] = values
    return g


def fire_outputs(fire, which=("default",)):
    """Every output of one fire (spec section 4) from its checked full run.
    which: the risk versions to write ('default'; and 'frozen' at training fires)."""
    from PIL import Image
    from pyproj import Transformer
    folder = rp.fire_dir(fire)
    perim, extra = rm.perimeter_reasons(fire, "full")
    pix = pd.read_parquet(folder / "full_pixels.parquet")
    perim = perim.merge(pix[["point_id", "severity_class", "slope_deg", "elevation_m", "northness", "dist_to_edge_m",
                             "baseline_ndvi"]], on="point_id", how="left", validate="one_to_one")
    pred = (perim["reason"] == "predicted").to_numpy()
    risks = {}
    if fire["sample"] == "external":
        risks["default"] = perim["risk"].to_numpy(float)
    else:
        held = pd.read_parquet(folder / "full_heldout_validation.parquet")
        h = perim[["point_id"]].merge(held, on="point_id", how="left")["risk_held_out"].to_numpy(float)
        risks["default"] = np.where(pred, h, np.nan)
        risks["frozen"] = perim["risk"].to_numpy(float)
    for k, r in risks.items():
        if np.isnan(r[pred]).any() or np.isfinite(r[~pred]).any():
            raise SystemExit(f"STOP: {fire['fire_name']}: {k} risk is not given exactly on the predicted pixels")
    code, _, corners = rm.grids(perim)
    h_, w_ = code.shape
    r0, c0 = int(perim["row"].min()), int(perim["col"].min())
    at = (r0, c0)
    lab = rm.label(fire["sample"])
    files, described = [], []

    def put(name, kind, tag, encoding):
        p = rp.check_out(OUT / name)
        files.append(p)
        described.append({"file": name, "kind": kind, "prediction": tag, "encoding": encoding})
        return p

    note = ("new work added after the results; the frozen model applied as it is, nothing refitted"
            if fire["sample"] == "external" else
            "new work added after the results; the held-out risk comes from the model validation's 30 fits, rebuilt "
            "with its own code and settings; the frozen model is not changed")
    meta = {"fire_name": fire["fire_name"], "event_id": fire["event_id"], "sample": fire["sample"],
            "made": time.strftime("%Y-%m-%d"), "note": note}
    for which_ in which:
        tag = TAG[fire["sample"]][which_]
        r = risks[which_]
        risk_grid = _grid(perim, r, (h_, w_), at, np.nan)
        rm.write_geotiff(put(file_name(fire, which_, "risk.tif"), "risk GeoTIFF", tag,
                             "float32 risk 0 to 1; -9999 where there is no prediction"),
                         np.where(np.isnan(risk_grid), -9999.0, risk_grid).astype(np.float32), corners["upper_left"],
                         rp.MTBS_PIXEL_M, 5070, -9999, f"{fire['fire_name']}: predicted risk of slow recovery, {PREDICTION_TEXT[tag]}",
                         {**meta, "prediction": PREDICTION_TEXT[tag]})
        Image.fromarray(rm.display_rgba(code, risk_grid)).save(
            put(file_name(fire, which_, "display.png"), "display PNG", tag,
                "RGBA: risk on the colour scale, not assessed grey, transparent outside the perimeter"),
            format="PNG", optimize=True)
        rank = np.zeros(len(perim), dtype=np.uint8)
        rank[pred] = top_share(r[pred])
        write_grey_alpha(put(file_name(fire, which_, "rank.png"), "rank PNG", tag,
                             "grey = ceil(100 x share of predicted pixels with risk at or above this one), 1 to 100; "
                             "'top X%' is value <= X; alpha 0 where there is no prediction"),
                         _grid(perim, rank, (h_, w_), at, 0), _grid(perim, pred, (h_, w_), at, False))
        if which_ == "default":
            d = np.zeros(len(perim), dtype=np.uint8)
            d[pred] = encode_disagreement(band_disagreement(r[pred], perim.loc[pred, "severity_class"].to_numpy()))
            write_grey_alpha(put(file_name(fire, "default", "disagreement.png"), "disagreement PNG", tag,
                                 "grey = 128 + round_half_up(100 x d), d = how far the risk position lies outside the "
                                 "severity class's band (positive: model ranks it higher); 128 inside the band; alpha 0 "
                                 "where there is no prediction"),
                             _grid(perim, d, (h_, w_), at, 0), _grid(perim, pred, (h_, w_), at, False))
    rm.write_geotiff(put(file_name(fire, "none", "reason.tif"), "reason GeoTIFF", None,
                         "uint8 reason code (README table); 255 outside the perimeter"),
                     code, corners["upper_left"], rp.MTBS_PIXEL_M, 5070, rm.OUTSIDE,
                     f"{fire['fire_name']}: reason code per pixel", meta)
    sev = pd.to_numeric(perim["severity"]).to_numpy()
    colours = severity_colours()
    rgba = np.zeros((h_, w_, 4), dtype=np.uint8)
    for c, rgb in colours.items():
        sel = sev == c
        rgba[perim["row"].to_numpy()[sel] - r0, perim["col"].to_numpy()[sel] - c0] = (*rgb, 255)
    Image.fromarray(rgba).save(put(file_name(fire, "none", "severity.png"), "severity PNG", None,
                                   "RGBA: MTBS class 1 to 4 in the ramp's class-midpoint colours, every class 1 to 4 pixel "
                                   "inside the perimeter; transparent elsewhere"), format="PNG", optimize=True)
    fields = {f: _grid(perim, perim[f].to_numpy(float), (h_, w_), at, np.nan) for f, *_ in HOVER_FIELDS}
    blob = hover_bytes(fields, _grid(perim, pred, (h_, w_), at, False))
    put(file_name(fire, "none", "inputs.bin.gz"), "hover inputs", None, "gzip; see hover_layout").write_bytes(blob)
    points = point_rows(fire)
    feats = [rm.geojson_feature(g, p) for g, p in points]
    put(file_name(fire, "none", "points.geojson"), "points GeoJSON", None, "WGS84, 6 decimals").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")) + "\n")
    to_wgs = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    wgs = {k: [round(v, 7) for v in to_wgs.transform(*xy)] for k, xy in corners.items()}
    lons, lats = [c[0] for c in wgs.values()], [c[1] for c in wgs.values()]
    by_reason = perim["reason"].value_counts()
    described = [{**x, "prediction_text": PREDICTION_TEXT.get(x["prediction"])} for x in described]
    doc = {
        "fire_name": fire["fire_name"], "event_id": fire["event_id"], "sample": fire["sample"], "in_sample_fire": lab["in_sample"],
        "default_prediction": TAG[fire["sample"]]["default"], "note": meta["note"], "made": meta["made"],
        "width": w_, "height": h_, "pixel_size_m": rp.MTBS_PIXEL_M,
        "grid": "the MTBS 30 m grid, EPSG:5070 (NAD83 / Conus Albers); one image pixel is one model pixel",
        "corners_wgs84": wgs,
        "coordinates_for_maplibre_image_source": [wgs["upper_left"], wgs["upper_right"], wgs["lower_right"], wgs["lower_left"]],
        "bounds_wgs84": {"west": min(lons), "south": min(lats), "east": max(lons), "north": max(lats)},
        "rotation": "the Albers grid is turned against north here: place every image by its four corners",
        "files": described,
        "colour_scale": {"min": rm.SCALE["min"], "max": rm.SCALE["max"], "colours": rm.RAMP,
                         "positions": [round(k / (len(rm.RAMP) - 1), 6) for k in range(len(rm.RAMP))],
                         "source": rm.RAMP_SOURCE, "interpolation": "linear in sRGB, channels rounded half up",
                         "not_assessed": rm.NOT_ASSESSED, "outside_perimeter": "transparent",
                         "legend": "higher = more likely slow; not probabilities for a single fire (model card, section 9)"},
        "severity_colours": {str(c): "#%02x%02x%02x" % rgb for c, rgb in colours.items()},
        "hover_layout": {"order": [f for f, *_ in HOVER_FIELDS], "byte_order": "little-endian",
                         "arrays": "one full-grid array per field, row-major over width x height, gzip-compressed",
                         "fields": {f: {"dtype": dt, "no_value": nd, "scale": sc or 1} for f, dt, nd, sc in HOVER_FIELDS}},
        "counts": {"perimeter_pixels": int(len(perim)), "predicted_pixels": int(pred.sum()),
                   "not_assessed_pixels": int((~pred).sum()),
                   "by_reason": {k: int(v) for k, v in by_reason.items()}},
    }
    doc = with_share(doc)
    put(file_name(fire, "none", "map.json"), "map JSON", None, "this file").write_text(json.dumps(doc, indent=1) + "\n")
    summary = {"fire_name": fire["fire_name"], "event_id": fire["event_id"], "sample": fire["sample"],
               "perimeter_pixels": int(len(perim)), "eligible_pixels_not_in_perimeter_list": extra,
               "by_reason": doc["counts"]["by_reason"], "hover_gz_bytes": len(blob), "points": len(feats),
               "files": {f.name: {"bytes": f.stat().st_size, "sha256": rm.sha256(f)} for f in files}}
    (folder / "full_outputs.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


_labels = {}


def point_rows(fire):
    """(geometry, properties) of the fire's kept burned points at their stored
    coordinates, with the risks and labels (spec section 4f)."""
    from shapely.geometry import Point
    import duckdb
    if fire["sample"] == "training":
        if "training" not in _labels:
            lab = pd.read_csv(MODEL_OUT / "model_labels.csv")
            r = pd.read_parquet(HELDOUT / "points_risk.parquet")
            if not np.array_equal(lab["point_id"].to_numpy(), r["point_id"].to_numpy()):
                raise SystemExit("STOP: point order differs between model_labels.csv and the held-out risks")
            _labels["training"] = r.assign(labeled=lab["labeled_nbr"].to_numpy(bool), slow=lab["slow_nbr"].to_numpy(float),
                                           weight=lab["weight_nbr"].to_numpy(float))
        t = _labels["training"]
        t = t[t["event_id"] == fire["event_id"]]
        risk_cols = {"held_out": "risk_held_out", "frozen_in_sample": "risk_frozen_in_sample"}
    else:
        p = pd.read_parquet(rp.EXTERNAL_RUN / "results" / "predictions.parquet")
        con = duckdb.connect(str(rp.EXTERNAL_RUN / "warehouse.duckdb"), read_only=True)
        mart = con.execute("SELECT point_id, event_id FROM mart_point_recovery ORDER BY point_id").df()
        con.close()
        if not np.array_equal(p["point_id"].to_numpy(), mart["point_id"].to_numpy()):
            raise SystemExit("STOP: point order differs between the external warehouse and predictions.parquet")
        t = p.assign(event_id=mart["event_id"].to_numpy())
        t = t[t["event_id"] == fire["event_id"]].rename(columns={"risk_logistic": "risk_out_of_sample"})
        risk_cols = {"out_of_sample": "risk_out_of_sample"}
    tab = pd.read_csv(TABLEAU_POINTS).set_index("point_id")
    sub = tab.loc[t["point_id"]]
    lab_t = t["labeled"].to_numpy(bool)
    if not (np.array_equal(sub["labeled"].to_numpy(bool), lab_t)
            and np.allclose(sub["slow"].to_numpy(float)[lab_t], t["slow"].to_numpy(float)[lab_t], rtol=0, atol=0)
            and np.allclose(sub["label_weight"].to_numpy(float)[lab_t], t["weight"].to_numpy(float)[lab_t], rtol=0, atol=1e-12)):
        raise SystemExit(f"STOP: {fire['fire_name']}: labels differ from points.csv")
    xy = rp.stored_points(fire).set_index("point_id").loc[t["point_id"], ["longitude", "latitude"]]
    rows = []
    for (pid, r), (lon, lat) in zip(t.set_index("point_id").iterrows(), xy.itertuples(index=False)):
        props = point_properties(pid, fire["event_id"], fire["fire_name"], fire["sample"],
                                 {k: r[c] for k, c in risk_cols.items()}, r["labeled"], r["slow"], r["weight"])
        rows.append((Point(lon, lat), props))
    return rows


def disk_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def process(names, follow=False):
    """Assemble, check and write the outputs of every fire whose extraction is
    done; with follow, keep going until all named fires are handled."""
    import shutil
    sources = rp.fire_sources()
    allowed_training = gate_passed()
    pending = list(names)
    while pending:
        for name in list(pending):
            fire = sources.loc[name].to_dict()
            folder = rp.fire_dir(fire)
            if not (folder / "full" / "extraction_done.json").exists():
                continue
            if (folder / "full_outputs.json").exists():
                pending.remove(name)
                continue
            t0 = time.time()
            c = checked(fire)
            note = c.get("reason", "check FAIL: no outputs")
            if c["passed"] and fire["sample"] == "external":
                fire_outputs(fire, ("default",))
                note = "outputs written"
            elif c["passed"] and not allowed_training:
                note = "check PASS; training-fire outputs held back (held-out gate not passed)"
            elif c["passed"]:
                h = heldout_pixels(fire)
                if h["passed"]:
                    fire_outputs(fire, ("default", "frozen"))
                    note = "outputs written"
                else:
                    note = "check PASS; held-out check at the stored points FAIL: no outputs"
            pending.remove(name)
            row = pd.DataFrame([{"fire_name": name, "event_id": fire["event_id"], "sample": fire["sample"],
                                 "check": "PASS" if c["passed"] else "FAIL", "note": note,
                                 "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "work_bytes": disk_bytes(WORK), "disk_free_bytes": shutil.disk_usage(ROOT).free}])
            log = rp.check_out(WORK / "full_fires.csv")
            row.to_csv(log, mode="a", header=not log.exists(), index=False)
            print(f"{name}: {note} ({row['seconds'].iloc[0]} s)", flush=True)
        if pending and follow:
            time.sleep(60)
        elif pending:
            break
    return pending


# ------------------------------------------------------------------ after the outputs
def read_tif(path):
    """A GeoTIFF written by risk_maps.write_geotiff: its array, upper-left
    corner (tie point) and pixel size."""
    from PIL import Image
    with Image.open(path) as im:
        values = np.asarray(im).copy()
        tie, scale = im.tag_v2[33922], im.tag_v2[33550]
    if tuple(tie[:3]) != (0.0, 0.0, 0.0) or scale[0] != scale[1]:
        raise SystemExit(f"STOP: {path.name}: unexpected tie point or pixel size")
    return values, (float(tie[3]), float(tie[4])), float(scale[0])


def verify(names):
    """Addendum A5, in its own process: each training fire's two risk rasters,
    read back from disk and placed by their own tie point, against both risks
    recomputed from the fire's pixel inputs with the fits loaded from disk.
    Also the largest difference between the held-out and frozen risk at the
    predicted pixels. Writes work/raster_verification.csv."""
    import joblib
    import final_fit as ff
    from threadpoolctl import threadpool_limits
    sources = rp.fire_sources()
    fits = joblib.load(HELDOUT / "fits.joblib")
    _, folds = warehouse_points()
    by_fire = fire_folds(folds)
    rows = []
    for name in names:
        fire = sources.loc[name].to_dict()
        if fire["sample"] != "training":
            continue
        folder = rp.fire_dir(fire)
        base = {"fire_name": name, "event_id": fire["event_id"]}
        if not (folder / "full_outputs.json").exists():
            rows.append({**base, "version": None, "passed": False, "note": "no outputs"})
            continue
        t0 = time.time()
        reason, ul_reason, px_reason = read_tif(OUT / file_name(fire, "none", "reason.tif"))
        predicted = reason == rm.REASONS["predicted"]
        pix = pd.read_parquet(folder / "full_pixels.parquet")
        sub = pix[pix["risk"].notna()]
        rec = {"frozen": rm.predict(sub)}       # as at assembly (default threads); the held-out on one thread, as written
        with threadpool_limits(1):
            rec["default"] = mean_of_heldout_fits(fits, by_fire[fire["event_id"]], ff.features(sub[ff.RAW]))
        grids = {}
        for which in ("default", "frozen"):
            values, ul, px = read_tif(OUT / file_name(fire, which, "risk.tif"))
            if ul != ul_reason or px != px_reason or px != rp.MTBS_PIXEL_M or values.shape != reason.shape:
                raise SystemExit(f"STOP: {name}: the {which} risk raster is not on the reason raster's grid")
            r0, c0 = raster_origin(ul, px)
            j, i = sub["row"].to_numpy() - r0, sub["col"].to_numpy() - c0
            if (j < 0).any() or (i < 0).any() or (j >= values.shape[0]).any() or (i >= values.shape[1]).any():
                raise SystemExit(f"STOP: {name}: a pixel with a risk lies outside the raster")
            grid = np.full(values.shape, np.nan)
            grid[j, i] = rec[which]
            grid[~predicted] = np.nan
            grids[which] = grid
            g = raster_compare(values, predicted, grid)
            rows.append({**base, "version": TAG["training"][which], **g, "note": ""})
        d = np.abs(grids["default"][predicted] - grids["frozen"][predicted])
        diff = {"held_minus_frozen_max_abs": float(d.max()), "held_minus_frozen_median_abs": float(np.median(d)),
                "held_minus_frozen_max": float((grids["default"] - grids["frozen"])[predicted].max()),
                "held_minus_frozen_min": float((grids["default"] - grids["frozen"])[predicted].min()),
                "seconds": round(time.time() - t0, 1)}
        rows[-1].update(diff)
        rows[-2].update(diff)
        print(f"{name}: {' / '.join(('PASS' if r['passed'] else 'FAIL') for r in rows[-2:])}; "
              f"largest |held-out - frozen| {diff['held_minus_frozen_max_abs']:.4f}", flush=True)
    table = pd.DataFrame(rows)
    rp.check_out(VERIFICATION)
    table.to_csv(VERIFICATION, index=False)
    print(f"{int(table['passed'].sum())} of {len(table)} rasters pass")
    return table


def share(names):
    """Addendum A5: share_predicted into the map.json of every fire whose
    outputs were written before it existed (the 20 external fires); their
    recorded checksums are updated. A file that has it is left alone."""
    sources = rp.fire_sources()
    changed = []
    for name in names:
        fire = sources.loc[name].to_dict()
        folder = rp.fire_dir(fire)
        out = folder / "full_outputs.json"
        if not out.exists():
            continue
        p = rp.check_out(OUT / file_name(fire, "none", "map.json"))
        doc = json.loads(p.read_text())
        if "share_predicted" in doc["counts"]:
            continue
        p.write_text(json.dumps(with_share(doc), indent=1) + "\n")
        s = json.loads(out.read_text())
        s["files"][p.name] = {"bytes": p.stat().st_size, "sha256": rm.sha256(p)}
        out.write_text(json.dumps(s, indent=1) + "\n")
        changed.append(name)
    print(f"share_predicted added to {len(changed)} map.json files: {', '.join(changed) or 'none'}")
    return changed


def remove_pilot():
    """Addendum A6: once the new SHEEP COMPLEX and HOLY training-fire files
    exist and pass the raster verification, the four-fire pilot's files tagged
    in-sample for those two fires are removed; listed with their checksums in
    work/pilot_in_sample_removed.json."""
    record = WORK / "pilot_in_sample_removed.json"
    ver = pd.read_csv(VERIFICATION)
    sources = rp.fire_sources()
    removed = json.loads(record.read_text())["removed"] if record.exists() else []
    for name in PILOT_IN_SAMPLE:
        fire = sources.loc[name].to_dict()
        v = ver[ver["fire_name"] == name]
        if not ((rp.fire_dir(fire) / "full_outputs.json").exists() and len(v) == 2 and v["passed"].all()):
            raise SystemExit(f"STOP: {name}: the new training-fire files are missing or did not pass")
        for p in sorted(OUT.glob(rm.base_name(fire) + "_*")):
            removed.append({"file": p.name, "bytes": p.stat().st_size, "sha256": rm.sha256(p)})
            rp.check_out(p).unlink()
    record.write_text(json.dumps({"removed": removed, "when": time.strftime("%Y-%m-%d %H:%M"),
                                  "why": "Christian, Nov 28: the Nov 25 pilot's in-sample files of SHEEP COMPLEX and "
                                         "HOLY, replaced by the training-fire files"}, indent=1) + "\n")
    print(f"removed {len(removed)} files: {', '.join(r['file'] for r in removed)}")
    return removed


# ------------------------------------------------------------------ summary, README and manifest
def summary_table(names):
    """One row per fire: the check, pixels by reason, outputs written."""
    sources = rp.fire_sources()
    rows = []
    for name in names:
        fire = sources.loc[name].to_dict()
        folder = rp.fire_dir(fire)
        c = json.loads((folder / "full_checked.json").read_text()) if (folder / "full_checked.json").exists() else None
        row = {"fire_name": name, "event_id": fire["event_id"], "sample": fire["sample"], "veg_group": fire["veg_group"],
               "check": None if c is None else ("PASS" if c["passed"] else "FAIL")}
        if c is not None:
            row.update({"check_mismatches": c["mismatched"], "dist_max_abs_diff_m": c["max_abs_diff"]["dist_to_edge_m"],
                        "risk_max_abs_diff": c["max_abs_diff"]["risk"],
                        "stored_points_compared": c["compared"].get("points"),
                        "clear_scene_rows_compared": c["compared"].get("clear scenes")})
        hv = folder / "full_heldout_validation.json"
        if hv.exists():
            h = json.loads(hv.read_text())
            row.update({"heldout_at_stored_points": "PASS" if h["passed"] else "FAIL",
                        "heldout_at_stored_points_max_abs_diff": h["max_abs_diff"]})
        if VERIFICATION.exists():
            v = pd.read_csv(VERIFICATION)
            v = v[(v["fire_name"] == name) & v["version"].notna()]
            if len(v):
                row.update({"rasters_verified": "PASS" if v["passed"].all() else "FAIL",
                            "rasters_max_abs_diff": float(v["max_abs_diff"].max()),
                            "held_minus_frozen_max_abs": float(v["held_minus_frozen_max_abs"].iloc[0])})
        out = folder / "full_outputs.json"
        if out.exists():
            s = json.loads(out.read_text())
            by, perim, hover = s["by_reason"], s["perimeter_pixels"], s["hover_gz_bytes"]
            row.update({"outputs_written": True, "output_bytes": sum(v["bytes"] for v in s["files"].values())})
        elif c is not None and c["passed"]:
            perim_t, _ = rm.perimeter_reasons(fire, "full")
            by, perim, hover = {k: int(v) for k, v in perim_t["reason"].value_counts().items()}, len(perim_t), None
            row.update({"outputs_written": False, "output_bytes": 0})
        else:
            by, perim, hover = {}, None, None
            row.update({"outputs_written": False, "output_bytes": 0})
        row.update({"perimeter_pixels": perim, "hover_gz_bytes": hover,
                    **{f"px_{k}": int(by.get(k, 0)) for k in rm.REASON_ORDER}})
        rows.append(row)
    return pd.DataFrame(rows)


FAULT_2026_11_27 = WORK / "assembly_fault_2026-11-27.json"     # the fault's diagnosis, recorded afterwards
RECOMPUTE_2026_11_27 = WORK / "corrected_recompute_2026-11-27.csv"


def verification_section():
    if not VERIFICATION.exists():
        return "## The training fires' risk rasters\n\nNot yet verified."
    v = pd.read_csv(VERIFICATION)
    r = v[v["version"].notna()]
    per = r.drop_duplicates("fire_name")
    worst = per.loc[per["held_minus_frozen_max_abs"].idxmax()]
    least = per.loc[per["held_minus_frozen_max_abs"].idxmin()]
    return f"""## The training fires' risk rasters

After writing, a separate process (`--stage verify`) did the following for each training fire's two risk rasters:
- read the raster back from disk and placed its pixels by the file's own tie point;
- recomputed both risks at every predicted pixel from the fire's pixel inputs, with the 30 rebuilt fits and the frozen fit loaded from disk.

**What counts as equal.** The raster value must be the recomputed risk rounded to float32, and -9999 must sit on exactly the pixels without a prediction.

**Result:**
- {int(r['passed'].sum())} of {len(r)} rasters pass, for {per['fire_name'].nunique()} fires;
- {int(r['compared'].sum()):,} predicted pixels in all;
- the largest float64 difference is {r['max_abs_diff'].max():.1e}.

**Held-out against frozen.** The largest difference between the two risks at a fire's predicted pixels runs from {least['held_minus_frozen_max_abs']:.3f} ({least['fire_name']}) to {worst['held_minus_frozen_max_abs']:.3f} ({worst['fire_name']}). Per fire: `fires_summary.csv` and `work/raster_verification.csv`."""


def fault_section(table):
    f = json.loads(FAULT_2026_11_27.read_text())
    lines = []
    for name in REASSEMBLE_FIRES:
        row = table.set_index("fire_name").loc[name]
        folder = rp.fire_dir(rp.fire_sources().loc[name].to_dict())
        ra_, rc, ck, hv = (folder / n for n in ("full_reassembled.json", "full_recompute.json", "full_checked.json",
                                                "full_heldout_validation.json"))
        if not ra_.exists():
            lines.append(f"- **{name}:** not re-assembled.")
            continue
        a = json.loads(ra_.read_text())
        tw = a["corrected_computed_twice"]
        parts = [f"re-assembled in {a['seconds']:.0f} s, with {a['earth_engine_requests']} Earth Engine requests",
                 f"the corrected medians computed twice: {'identical' if tw.get('differing') == 0 else 'DIFFERENT'} "
                 f"at all {a['pixel_summers']:,} pixel-summers"]
        if rc.exists():
            c = json.loads(rc.read_text())
            parts.append(f"recompute at every pixel-summer: {c['default_threads']['differing']} differing with default "
                         f"threads, {c['one_thread']['differing']} with one thread ({'PASS' if c['passed'] else 'FAIL'})")
            old = pd.read_parquet(folder / FAILED_DIR / "full_corrected.parquet")
            new = pd.read_parquet(folder / "full_corrected.parquet")
            d = same_rows(old, new, CORRECTED_KEYS, CORRECTED_COLS)
            m = old.merge(new, on=CORRECTED_KEYS, suffixes=("_old", "_new"))
            more = m["clear_scenes_corrected_new"] - m["clear_scenes_corrected_old"]
            moved_summers = sorted(int(y) for y in m.loc[more != 0, "summer_year"].unique())
            parts.append(f"against the failed first assembly: {d['differing']} pixel-summers differ "
                         f"(summer {', '.join(map(str, moved_summers))}), each with "
                         f"{'one more clear scene' if set(more[more != 0]) == {1} else 'a different clear-scene count'}")
        if ck.exists():
            k = json.loads(ck.read_text())
            parts.append(f"check at the stored points: {'PASS' if k['passed'] else 'FAIL'}")
        if hv.exists():
            h = json.loads(hv.read_text())
            parts.append(f"held-out check at the stored points: {'PASS' if h['passed'] else 'FAIL'}")
        parts.append(f"outputs {'written' if row['outputs_written'] else 'not written'}")
        if isinstance(row.get("rasters_verified"), str):
            parts.append(f"rasters verified {row['rasters_verified']}")
        lines.append(f"- **{name}:**\n" + "\n".join(f"  - {p};" for p in parts[:-1]) + f"\n  - {parts[-1]}.")
    scenes = "\n".join(f"- {x['fire_name']}: {x['pixel_summers']} pixel-summers, all in summer {x['summer']}, "
                       f"scene {x['scene']};" for x in f["fires"])
    return f"""## ALAMO and THOMAS: a fault at assembly

**What happened.** The check at the stored points failed for ALAMO and THOMAS, and for no other fire. In the corrected medians written at assembly, one scene was left out of the median at a scattered subset of pixels:
{scenes.rstrip(';')}.

Both scene files had been written complete 2.5 to 3.5 minutes before the assembly, and neither changed afterwards. The assembly ran while the Earth Engine extraction of later fires was still running in another process.

**The cause was not found.** The medians were then recomputed from the same files, once with DuckDB's default threads and once with one thread:
- the two recomputes agreed with each other at every pixel-summer;
- they agreed with the stored values at all 6,000 stored point-summers of each fire.

The fault did not recur. Record: `{FAULT_2026_11_27.name}` and `{RECOMPUTE_2026_11_27.name}` in `work/`.

**The other 54 fires.** At every pixel-summer ({f['other_54_pixel_summers']:,} in all), the corrected medians written at assembly equal both recomputes. Every one of these fires passed the check at the stored points.

**What I decided.** Each step ran alone, one fire at a time.
- The failed assembly's files were moved to `work/<event_id>/{FAILED_DIR}/` and kept.
- Each fire was re-assembled from the files on disk by the same route, with the same tolerances and no new Earth Engine request, and with the corrected medians computed twice.
- The assembled medians were then compared with a recompute at every pixel-summer, in a separate process, as for the other 54.
- Last came the check at the stored points.

Results:
{chr(10).join(lines)}"""


def write_readme(names):
    table = summary_table(names)
    rp.check_out(OUT / "fires_summary.csv")
    table.to_csv(OUT / "fires_summary.csv", index=False)
    g = json.loads((HELDOUT / "gate.json").read_text())
    before = json.loads((WORK / "snapshot_before.json").read_text())
    now = rm.snapshot()
    changed = sorted(k for k in set(before["files"]) | set(now) if before["files"].get(k) != now.get(k))
    state = rm.git_state()
    stamp = time.strftime("%Y-%m-%d %H:%M")
    reason_rows = "\n".join(f"| {rm.REASONS[n]} | `{n}` | {rm.REASON_TEXT[n]} |" for n in rm.REASON_ORDER)
    fire_rows = []
    for r in table.itertuples():
        pred = "" if pd.isna(r.perimeter_pixels) else f"{r.px_predicted:,} of {int(r.perimeter_pixels):,} ({r.px_predicted / r.perimeter_pixels:.0%})"
        written = "written" if r.outputs_written else ("held back (held-out check)" if r.check == "PASS" else "none")
        verified = "" if r.sample != "training" or pd.isna(getattr(r, "rasters_verified", np.nan)) else \
            f"; rasters verified {r.rasters_verified}"
        fire_rows.append(f"| {r.fire_name} ({r.sample}) | {r.check or 'not run'}; outputs {written}{verified} | {pred} |")
    sev = severity_colours()
    nov26 = json.loads((HELDOUT_NOV26 / "gate.json").read_text())
    gate_line = (f"PASS: equal at all {g['compared']:,} labeled kept burned points (largest difference "
                 f"{g['max_abs_diff']:.1e}; {g['identical']:,} identical). Each rebuilt fit gave back its fold's saved "
                 "held-out predictions: " + (f"all {g['refit_compared']:,} identical" if g["refit_max_abs_diff"] == 0 else
                                             f"largest difference {g['refit_max_abs_diff']:.1e}") if g["passed"] else
                 f"FAIL: equal at {g['equal_within_tolerance']:,} of {g['compared']:,} labeled kept burned points "
                 f"(largest difference {g['max_abs_diff']:.3g}); no training-fire output is written")
    fault = fault_section(table)
    verification = verification_section()
    removed = json.loads((WORK / "pilot_in_sample_removed.json").read_text()) if (WORK / "pilot_in_sample_removed.json").exists() else None
    pilot_line = ("the pilot's `_cells_90m.geojson` and `_display.json` of CANOE and HORSE. The pilot's "
                  f"{len(removed['removed'])} files tagged `in-sample` of SHEEP COMPLEX and HOLY (risk and reason GeoTIFFs, "
                  "display PNG and JSON, 90 m cells) were removed once those fires' training-fire "
                  "files existed and passed the raster check; their names and checksums are in "
                  "`work/pilot_in_sample_removed.json`" if removed else
                  "the pilot's `_cells_90m.geojson` and `_display.json` of SHEEP COMPLEX, HOLY, CANOE and HORSE (the "
                  "`in-sample` files of SHEEP COMPLEX and HOLY predate the choice of two versions for the training fires)")
    text = f"""# Risk maps

Written by `analysis/risk_maps_all.py` (Earth Engine side: `extract/risk_map_pixels.py`, stage `full`) at commit `{state['commit'][:7]}`{' with uncommitted changes' if state['status'] else ''}. The data stay out of git.

**New work added after the results.** A four-fire pilot was made first and then the 56-fire maps. Both came after the study's results, the external test and the freeze; the 56-fire maps also came after the in-sample check. The external fires get the frozen model as it is, with nothing refitted. The training fires' held-out risk comes from the model validation's 30 fits, rebuilt with the validation's own code and settings. No frozen file was edited and no finding or saved result was changed. The maps are not part of `docs/findings.md` or `docs/model_card.md`. Specifications: `docs/in_sample_check_spec.md`, `docs/risk_map_predictions_spec.md` (with its addendum, added after the first held-out version failed its check).

## What a map shows

- **The model.** The logistic regression on feature set A. Its risk is the probability of the label "slow": the year-3 NBR recovery index below the vegetation group's cutoff. The frozen fit uses the frozen cutoffs (forest 0.61, shrubland 0.15). Each of the validation's fits uses the cutoffs chosen on its own training fires.
- **Reading the risk.** Higher = more likely slow. The model card (section 9) finds the risks close to calibrated pooled over held-out fires but not fire by fire, so a legend should not present them as probabilities for a single fire.
- **Pixels.** One pixel is one 30 m MTBS pixel (EPSG:5070). Only pixels that could have been sample points and pass the inclusion screens get a prediction; every other pixel inside the perimeter is "not assessed" and keeps its reason.
- **External fires (20):** the frozen fit, "out-of-sample".
- **Training fires (36):** two versions (my choice after the in-sample check read "not essentially unchanged").
  - "Held-out" (the default): the mean of the model validation's five fits that each left out the fire's cross-validation fold, one per repeat. These are the fits behind the reported held-out scores (I switched to them after the first held-out version failed its check). Their label cutoffs never used the held-out fire.
  - "Frozen (in-sample)": the frozen fit.
- **Held-out check.** The mean held-out risk must equal `predicted_risk` in `data/exports/tableau/points.csv`, within 1e-12, at every labeled kept burned point of the 36 fires, before any training-fire output is written. Result: {gate_line}.
- **The first held-out risks are not used.** These came from fits with the frozen cutoffs (the in-sample check's fits, spec section 1). They failed the same check: equal at {nov26['equal_within_tolerance']:,} of {nov26['compared']:,} points, largest difference {nov26['max_abs_diff']:.3f} ({max(nov26['fires_max_diff'], key=nov26['fires_max_diff'].get)}). They stay in `work/heldout/` and `work/<event_id>/full_heldout.parquet` and feed no output. The risks used are in `work/heldout_validation/` and `work/<event_id>/full_heldout_validation.parquet`.

## Limits

- The risk was validated as a ranking of points within a fire (recall at a field budget), not pixel by pixel. Neighbouring pixels are not independent evidence.
- Landsat is read on a 30 m longitude/latitude grid, as for the points (about 30 m north-south, 25 m east-west), so neighbouring map pixels can repeat or skip a Landsat pixel.
- The Landsat archive is live. The check at the stored points shows it matched them on the day of the run.

## Files, per fire

`<fire>_<event_id>_<tag>_<ending>`. Tag: `out-of-sample` (external fires), `held-out` or `frozen-in-sample` (training risk files), `training` (training files without a risk). Every image is on the fire's window of the MTBS 30 m grid, one image pixel per model pixel; place it by its four corners (the grid is turned against north).

| Ending | What it holds |
|---|---|
| `_risk.tif` | Risk, float32, EPSG:5070; -9999 where there is no prediction (training fires: one per version) |
| `_reason.tif` | Reason code of every pixel (table below), uint8; 255 outside the perimeter |
| `_display.png` | Risk on the colour scale below; not assessed `{rm.NOT_ASSESSED}`; transparent outside the perimeter (training fires: one per version) |
| `_severity.png` | MTBS class 1 to 4 of every pixel inside the perimeter, predicted or not; transparent elsewhere |
| `_rank.png` | Rank within the fire, grey plus alpha (training fires: one per version) |
| `_disagreement.png` | Where risk and severity rank differently (default risk only), grey plus alpha |
| `_inputs.bin.gz` | The predicted pixels' inputs, for a hover readout |
| `_points.geojson` | The fire's kept burned points with their risk and labels |
| `_map.json` | Corners, every file with its prediction and encoding, the colour scales, counts by reason |

**Colour scale** (one for every fire; my choice): risk 0 to 1, linear, {len(rm.RAMP)} evenly spaced colours of matplotlib's `inferno` read from 1.0 down to 0.15 (`{rm.RAMP[0]}` at 0 to `{rm.RAMP[-1]}` at 1), interpolated in sRGB, channels rounded half up. Not assessed `{rm.NOT_ASSESSED}`, the pure grey farthest from every ramp colour (at least 16.3 Delta E under normal, protan and deutan vision; 8.4 under tritan). The pale low end nearly matches white and the dark high end black, so a page should outline the perimeter.

**Severity colours:** the same ramp at the class midpoints: class 1 `{'#%02x%02x%02x' % sev[1]}` (0.125), class 2 `{'#%02x%02x%02x' % sev[2]}` (0.375), class 3 `{'#%02x%02x%02x' % sev[3]}` (0.625), class 4 `{'#%02x%02x%02x' % sev[4]}` (0.875).

**Rank PNG:**
- grey value: `ceil(100 x n_ge / N)`, 1 to 100, where `n_ge` is the number of the fire's predicted pixels with risk at or above this pixel's and `N` the number of predicted pixels.
- "top X%" (X a whole number): exactly the pixels with value <= X; pixels tied at the line are left out.
- alpha: 255 on predicted pixels, 0 elsewhere.

**Disagreement PNG** (definition 1, outside the severity band):
- position: `q = (R - 0.5) / N`, R the pixel's rank by risk from lowest (ties at their average rank).
- band: severity class c covers `L_c` (share of predicted pixels with a lower class) to `U_c` (share with this class or lower).
- d: `q - U_c` above the band, `q - L_c` below it, 0 inside; positive means the model ranks the pixel higher than its severity does.
- grey value: `128 + round_half_up(100 x d)`, 28 to 228; 128 inside the band.
- alpha: 255 on predicted pixels, 0 elsewhere.

**Hover binary** (`_inputs.bin.gz`, gzip, little-endian; one full-grid array per field, row-major over the image's width x height, in this order; values on predicted pixels only):
- `severity_class`: uint8, MTBS class as stored; no value 0.
- `slope_deg`: uint8, whole degrees as stored; no value 255.
- `elevation_m`: int16, whole metres as stored; no value -32768.
- `northness`: int16, northness x 10,000 rounded half up; no value -32768.
- `dist_to_edge_m`: uint16, metres rounded half up; no value 65535.
- `baseline_ndvi`: int16, baseline NDVI x 10,000 rounded half up; no value -32768.

**Points GeoJSON fields** (kept burned points, stored coordinates, WGS84, 6 decimals):
- `point_id`, `event_id`, `fire_name`.
- `sample`: `training` or `external`.
- `risk_out_of_sample`: external fires, the frozen fit's risk.
- `risk_held_out`: training fires, the mean of the validation's five held-out fits' risks at the stored inputs (the default). At labeled points it equals `predicted_risk` in `points.csv` within 1e-12. At unlabeled points, which `points.csv` leaves blank, the same fits give it.
- `risk_frozen_in_sample`: training fires, the frozen fit's risk.
- `labeled`: true if the point has a slow label.
- `slow`: 1 if slow, 0 if not; blank if not labeled.
- `label_weight`: area x the year-3 censoring weight; blank if not labeled.

**Map JSON fields:**
- `fire_name`, `event_id`, `sample`, `in_sample_fire`, `note`, `made`.
- `default_prediction`: the tag of the version shown by default.
- `width`, `height`, `pixel_size_m`, `grid`: the image grid.
- `corners_wgs84`, `coordinates_for_maplibre_image_source`, `bounds_wgs84`, `rotation`: where the images go.
- `files`: each file's name, kind, prediction tag, the prediction in words, and its encoding.
- `colour_scale`: min, max, colours, positions, source, interpolation, not-assessed colour, legend wording.
- `severity_colours`: class to colour.
- `hover_layout`: field order, byte order, and per field its type, no-value code and scale.
- `counts`: perimeter pixels, predicted, not assessed, and pixels by reason.
- `counts.share_predicted`: predicted pixels / pixels inside the perimeter, not rounded (added later to the files of all 56 fires).

Also here:
- `fires_summary.csv`: one row per fire, with the check, the held-out check at the stored points, the raster check, the largest held-out minus frozen difference, pixels by reason and outputs.
- {pilot_line}.
- `side_test_comparison.csv` (the pilot's side test of a faster extraction route).
- `in_sample_check.md`, `.csv` and `_by_repeat.csv` (the in-sample check, `docs/in_sample_check_spec.md`).

{'No other fire has 90 m cells.' if removed else 'No 90 m cells were made for the other fires.'}

## Reason codes

| Code | Name | Meaning |
|---|---|---|
{reason_rows}
| 255 | | outside the perimeter |

## Fires

| Fire | Check at the stored points | Predicted pixels |
|---|---|---|
{chr(10).join(fire_rows)}

## The check at the stored points

Every output of a fire is written only after this check passes (my rule from the pilot on). The pixel of each of the fire's 1,000 stored burned points is compared with the stored point:
- every raw value read from Earth Engine must be identical: MTBS class, terrain, land cover, the six pre-fire summer medians and counts, the corrected medians, and every clear scene's bands and QA;
- ownership, northness, baseline NDVI, the screen outcome, and the fire's acres and group must be identical;
- distance to the edge must be within 1e-6 m;
- risk must be within 1e-12 of the frozen fit's prediction at the stored inputs.

Tables: `work/<event_id>/full_check.csv`.

At training fires, the held-out risk from each stored point's pixel inputs must also equal the held-out risk from the stored inputs, within 1e-12 (`work/<event_id>/full_heldout_validation.json`).

{verification}

{fault}

## Made by

```bash
.venv/bin/python -I extract/risk_map_pixels.py --stage full                          # Earth Engine, resumable
.venv/bin/python -I analysis/risk_maps_all.py --stage gate                           # the validation's 30 fits and the held-out check
.venv/bin/python -I analysis/risk_maps_all.py --stage reassemble --fires ALAMO,THOMAS
.venv/bin/python -I analysis/risk_maps_all.py --stage recompute --fires ALAMO,THOMAS
.venv/bin/python -I analysis/risk_maps_all.py --stage fires                          # assemble or check, held-out, outputs
.venv/bin/python -I analysis/risk_maps_all.py --stage verify                         # the training fires' risk rasters
.venv/bin/python -I analysis/risk_maps_all.py --stage share                          # share_predicted in the earlier map.json files
.venv/bin/python -I analysis/risk_maps_all.py --stage remove-pilot
.venv/bin/python -I analysis/risk_maps_all.py --stage readme
```

The first run made the external fires' outputs with `--stage fires --follow` while the extraction was still running. From the re-assembly of ALAMO and THOMAS on, each stage ran alone.

Composites and scenes come from the faster route: each downloaded once per fire on the points' 30 m longitude/latitude grid, in strips under the documented download limits, sampled at the eligible pixels in memory and dropped; only the sampled rows are kept (`work/<event_id>/full/`). Pixel lists, terrain and land cover come from the pilot's route. `work/` also holds the request log (`requests.csv`, `stages.csv`, `full_fires.csv`). Files outside `data/exports/risk_maps/` changed since the snapshot taken before any risk-map extraction: {len(changed) if changed else 'none'}.

Sources: MTBS annual burn severity mosaics and burned-area boundaries, Landsat Collection 2 Level-2 (USGS), SRTM, NLCD 2019 release, JRC Global Surface Water, CAL FIRE FRAP fire perimeters, prescribed burns and California land ownership, and USDA Forest Service FACTS, as listed in `docs/references_checked.md`.
"""
    rp.check_out(OUT / "README.md").write_text(text)
    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = {"written": stamp, **state, "frozen_manifest_sha256": rm.sha256(ROOT / "calibration" / "frozen" / "manifest.json"),
                "heldout_gate": g, "files": {p.name: {"bytes": p.stat().st_size, "sha256": rm.sha256(p)} for p in files},
                "outside_changed": changed}
    rp.check_out(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"README, fires_summary.csv and manifest written; files outside changed: {changed or 'none'}")


# ------------------------------------------------------------------ main
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["gate", "reassemble", "recompute", "fires", "verify", "share",
                                                           "remove-pilot", "readme"])
    parser.add_argument("--fires", default=None)
    parser.add_argument("--follow", action="store_true", help="wait for extractions still running")
    args = parser.parse_args(argv)
    names = [n.strip() for n in args.fires.split(",")] if args.fires else rp.fires_in_order(rp.fire_sources())
    if args.stage == "gate":
        g = gate()
        print("held-out check:", "PASS" if g["passed"] else "FAIL: no training-fire output will be written")
    elif args.stage in ("reassemble", "recompute"):
        if not args.fires:
            raise SystemExit("name the fires (--fires ALAMO,THOMAS)")
        (reassemble if args.stage == "reassemble" else recompute)(names)
    elif args.stage == "fires":
        import frozen_pipeline as fp
        fp.verify_frozen()
        left = process(names, args.follow)
        print("not yet extracted:", left or "none")
    elif args.stage == "verify":
        verify(names)
    elif args.stage == "share":
        share(names)
    elif args.stage == "remove-pilot":
        remove_pilot()
    elif args.stage == "readme":
        write_readme(names)


if __name__ == "__main__":
    main()
