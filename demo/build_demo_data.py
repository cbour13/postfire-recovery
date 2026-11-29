"""Data for the demo page (Christian's request and decisions of Nov 28, 2026;
added after the results, not part of docs/findings.md or docs/model_card.md).

Copies what the page displays from data/exports/risk_maps/ into
demo/data/<fire>/ and adds, per fire:
  reason.png        the reason code of every pixel inside the perimeter
                    (grey value = code, from the reason GeoTIFF), so the
                    hover can name why grey land was not assessed
  score_<v>.png     the risk of every predicted pixel rounded half up to 2
                    decimals (grey value = 100 x risk, from the risk GeoTIFF;
                    one per version), for the hover's model score
  outline.geojson   the perimeter: the outline of the perimeter's pixels on
                    the MTBS grid, each corner reprojected to WGS84
  counter.json      the share of slow-recovering land found at budgets of 5%
                    to 50%, by the model and by severity alone
  fire.json         the side panel's facts and the grid the page needs
and demo/data/fires.json (the picker) and demo/manifest.json (every file
with its size, SHA-256 and source). No GeoTIFF is copied, nothing is read
from a warehouse.

The counter (Christian, Nov 28), with the project's scoring code
(model/scores.py: fire_table, budget_recall and its tie rule):
  external fires  the external run's predictions.parquet at its labeled
                  points: the frozen logistic's risk and the severity class
                  (the external test's "severity alone"), slow labels and
                  label weights; one value per fire and budget
  training fires  the validation's method: in each repeat, the fold's
                  held-out predictions (tasks/), fold labels and held-out
                  weights (packs/), per fire; then the mean over the five
                  repeats, as model/report_v2.lead_by_fire averages them
  check           at 20% every fire's model and severity values must equal
                  recall20_logistic and recall20_severity in
                  data/exports/tableau/fires.csv; otherwise the build stops
                  before anything is written

Usage: .venv/bin/python -I demo/build_demo_data.py
"""
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("extract", "analysis", "model", "external_test"):
    sys.path.insert(0, str(ROOT / sub))
import risk_map_pixels as rp  # noqa: E402
import risk_maps as rm  # noqa: E402
import risk_maps_all as ra  # noqa: E402
import scores as sc  # noqa: E402

DEMO = ROOT / "demo"
DATA = DEMO / "data"
EXPORTS = rp.OUT
TABLEAU_FIRES = ROOT / "data" / "exports" / "tableau" / "fires.csv"
MODEL = ROOT / "data" / "results_v2" / "model"
EXTERNAL_PREDICTIONS = rp.EXTERNAL_RUN / "results" / "predictions.parquet"
VENDOR = DEMO / "vendor"
BUDGETS_PCT = list(range(5, 51))
BUDGETS = tuple(np.round(np.arange(5, 51) / 100, 2))
COLS = [sc.recall_col(b) for b in BUDGETS]
DEFAULT_FIRE = "CANOE"          # the page opens on an external fire (Christian, Nov 28)
CHECK_TOL = 1e-15               # the counter check at 20% (Christian, Nov 29)


# ------------------------------------------------------------------ pure parts
def recall_table(p, y, w, fire):
    """Recall at every demo budget, one row per fire (model/scores.fire_table)."""
    return sc.fire_table(np.asarray(p, dtype=float), np.asarray(y, dtype=float), np.asarray(w, dtype=float),
                         np.asarray(fire), BUDGETS)[COLS]


def repeat_mean(tables):
    """The mean over repeats of per-repeat tables (index event_id), rows taken
    in repeat order, as model/report_v2.lead_by_fire averages each fire."""
    rows = pd.concat(tables)
    cols = [c for c in rows.columns if c.startswith("recall_")]
    return rows.groupby(level=0)[cols].mean()


def counter_entry(model_row, severity_row):
    def values(row):
        return [None if pd.isna(row[c]) else float(row[c]) for c in COLS]
    m, s = values(model_row), values(severity_row)
    return {"budgets_pct": BUDGETS_PCT, "model": m, "severity": s,
            "no_slow": all(v is None for v in m) and all(v is None for v in s)}


def equal_to_stored(mine, text):
    """Equal to the value stored in fires.csv within CHECK_TOL (Christian,
    Nov 29: fires.csv holds full doubles, and the scoring code itself
    reproduces its saved values only to the last bits); blank equals blank
    only."""
    text = "" if text is None else str(text).strip()
    if text.lower() in ("", "nan"):
        return bool(np.isnan(mine))
    if np.isnan(mine):
        return False
    return abs(mine - float(text)) <= CHECK_TOL


def score_values(risk):
    """Grey = 100 x risk rounded half up on predicted pixels; alpha 255 there."""
    r = np.asarray(risk, dtype=np.float32)
    ok = r != np.float32(-9999)
    grey = np.zeros(r.shape, dtype=np.uint8)
    v = ra.round_half_up(100 * r[ok].astype(float))
    if ok.any() and (v.min() < 0 or v.max() > 100):
        raise ValueError("a risk outside 0 to 1")
    grey[ok] = v.astype(np.uint8)
    return grey, np.where(ok, 255, 0).astype(np.uint8)


def reason_values(code):
    code = np.asarray(code, dtype=np.uint8)
    inside = code != rm.OUTSIDE
    return np.where(inside, code, 0).astype(np.uint8), np.where(inside, 255, 0).astype(np.uint8)


def outline(mask, upper_left, pixel):
    """The outline of the True pixels: one box per run of pixels in a row,
    their union, collinear corners dropped. Coordinates in the grid's CRS."""
    import shapely
    from shapely.geometry import box
    mask = np.asarray(mask, dtype=bool)
    x0, y0 = upper_left
    boxes = []
    for j in range(mask.shape[0]):
        row = np.concatenate([[False], mask[j], [False]])
        d = np.diff(row.astype(np.int8))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            boxes.append(box(x0 + a * pixel, y0 - (j + 1) * pixel, x0 + b * pixel, y0 - j * pixel))
    return shapely.union_all(boxes).simplify(0, preserve_topology=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def label_disagreement(final, folds):
    """Point-repeats whose fold label (the label of the validation fold that
    held the point out) differs from the final label. folds: (held-out rows,
    fold labels over all points) per fold."""
    final = np.asarray(final, dtype=float)
    differ = total = 0
    for test, y in folds:
        differ += int((np.asarray(y, dtype=float)[test] != final[test]).sum())
        total += len(test)
    return {"differ": differ, "point_repeats": total}


def fold_label_disagreement():
    """The page's 3.4%: every labeled point once per repeat, the fold's labels
    (packs/) against the final labels (model_labels.csv, slow_nbr)."""
    lab = pd.read_csv(MODEL / "model_labels.csv")
    with open(MODEL / "common.pkl", "rb") as f:
        if not np.array_equal(pickle.load(f)["point_id"], lab["point_id"].to_numpy()):
            raise SystemExit("STOP: point order differs between the validation and model_labels.csv")
    folds = []
    for p in sorted((MODEL / "packs").glob("fold_*_*.pkl")):
        with open(p, "rb") as f:
            e = pickle.load(f)["labels"]["main"]
        folds.append((e["test"], e["y"]))
    out = label_disagreement(lab["slow_nbr"].to_numpy(float), folds)
    out["share"] = out["differ"] / out["point_repeats"]
    return out


def download_bytes(sizes):
    """What the page loads, by moment: on choosing the fire; the frozen
    version's files when that version is chosen; the hover file on the first
    hover or tap (Christian, Nov 29). map.json is copied for the record and
    not loaded."""
    frozen = {n for n in sizes if n.endswith("_frozen.png")}
    later = frozen | {"map.json", "inputs.bin.gz"}
    return {"on_choosing": sum(b for n, b in sizes.items() if n not in later),
            "frozen_version": sum(b for n, b in sizes.items() if n in frozen),
            "on_first_hover": sizes.get("inputs.bin.gz", 0)}


def copied_files(fire):
    """demo name -> export name of the files copied as they are."""
    versions = ["default"] + (["frozen"] if fire["sample"] == "training" else [])
    out = {}
    for v in versions:
        out[f"rank_{v}.png"] = ra.file_name(fire, v, "rank.png")
        out[f"display_{v}.png"] = ra.file_name(fire, v, "display.png")
    out["disagreement.png"] = ra.file_name(fire, "default", "disagreement.png")
    for e in ("severity.png", "inputs.bin.gz", "points.geojson", "map.json"):
        out[e] = ra.file_name(fire, "none", e)
    return out


# ------------------------------------------------------------------ the counter
def external_counters():
    p = pd.read_parquet(EXTERNAL_PREDICTIONS)
    lab = p[p["labeled"].to_numpy(bool)]
    fire = lab["event_id"].to_numpy()
    return (recall_table(lab["risk_logistic"], lab["slow"], lab["weight"], fire),
            recall_table(lab["risk_severity"], lab["slow"], lab["weight"], fire))


def training_counters():
    with open(MODEL / "common.pkl", "rb") as f:
        fire = pickle.load(f)["fire"]
    model, severity = [], []
    keys = sorted((int(p.stem.split("_")[1]), int(p.stem.split("_")[2])) for p in (MODEL / "packs").glob("fold_*_*.pkl"))
    if len(keys) != 30:
        raise SystemExit(f"STOP: {len(keys)} validation packs, 30 expected")
    for r, k in keys:
        with open(MODEL / "packs" / f"fold_{r}_{k}.pkl", "rb") as f:
            e = pickle.load(f)["labels"]["main"]
        te = e["test"]
        for out, key in ((model, f"main__corrected__logistic__A__{r}_{k}"), (severity, f"main__corrected__severity__-__{r}_{k}")):
            with open(MODEL / "tasks" / f"{key}.pkl", "rb") as f:
                p = np.asarray(pickle.load(f)["p_test"], dtype=float)
            out.append(recall_table(p, e["y"][te], e["w_test"][te], fire[te]).assign(repeat=r))
    return repeat_mean(model), repeat_mean(severity)


def counters_and_check(sources):
    """Every fire's counter, and the check at 20% against fires.csv. Stops
    before anything is written if a fire differs."""
    em, es = external_counters()
    tm, ts = training_counters()
    model, severity = pd.concat([em, tm]), pd.concat([es, ts])
    tab = pd.read_csv(TABLEAU_FIRES, dtype=str, keep_default_na=False).set_index("event_id")
    rows, bad = [], []
    for name in sources.index:
        e = sources.loc[name, "event_id"]
        if e not in model.index or e not in tab.index:
            raise SystemExit(f"STOP: {name} is missing from the counter or from fires.csv")
        row = {"fire_name": name, "event_id": e, "sample": sources.loc[name, "sample"]}
        for kind, frame, col in (("model", model, "recall20_logistic"), ("severity", severity, "recall20_severity")):
            mine, text = float(frame.loc[e, "recall_20"]), tab.loc[e, col]
            stored = float(text) if text else np.nan
            row.update({f"{kind}_20": mine, f"{kind}_stored": text,
                        f"{kind}_abs_diff": 0.0 if np.isnan(mine) and np.isnan(stored) else abs(mine - stored),
                        f"{kind}_identical": bool(mine == stored or (np.isnan(mine) and np.isnan(stored))),
                        f"{kind}_equal": equal_to_stored(mine, text)})
        rows.append(row)
        if not (row["model_equal"] and row["severity_equal"]):
            bad.append(name)
    check = pd.DataFrame(rows)
    if bad:
        print(check[check["fire_name"].isin(bad)].to_string(index=False))
        raise SystemExit(f"STOP: at 20% the counter differs from fires.csv at {len(bad)} fires: {', '.join(bad)}")
    return model, severity, check


# ------------------------------------------------------------------ per fire
def write_fire(fire, folder, model, severity, tab_row):
    """Copies, derived images, outline, counter and side-panel facts of one
    fire; returns the manifest entries."""
    from pyproj import Transformer
    import shapely
    folder.mkdir(parents=True)
    entries = {}

    def record(name, source=None, derived_from=None):
        p = folder / name
        e = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        if source is not None:
            e.update(source=str(source.relative_to(ROOT)), source_sha256=sha256(source))
            if e["source_sha256"] != e["sha256"]:
                raise SystemExit(f"STOP: the copy of {source.name} differs from its source")
        if derived_from is not None:
            e["derived_from"] = [str(s.relative_to(ROOT)) for s in derived_from]
        entries[str(p.relative_to(DEMO))] = e

    for dest, src in copied_files(fire).items():
        shutil.copyfile(EXPORTS / src, folder / dest)
        record(dest, source=EXPORTS / src)
    meta = json.loads((EXPORTS / ra.file_name(fire, "none", "map.json")).read_text())
    reason_tif = EXPORTS / ra.file_name(fire, "none", "reason.tif")
    code, ul, px = ra.read_tif(reason_tif)
    if code.shape != (meta["height"], meta["width"]) or px != rp.MTBS_PIXEL_M:
        raise SystemExit(f"STOP: {fire['fire_name']}: the reason raster is not the map's grid")
    grey, alpha = reason_values(code)
    ra.write_grey_alpha(folder / "reason.png", grey, alpha > 0)
    record("reason.png", derived_from=[reason_tif])
    versions = ["default"] + (["frozen"] if fire["sample"] == "training" else [])
    for v in versions:
        tif = EXPORTS / ra.file_name(fire, v, "risk.tif")
        risk, ul_r, _ = ra.read_tif(tif)
        if ul_r != ul or risk.shape != code.shape:
            raise SystemExit(f"STOP: {fire['fire_name']}: the {v} risk raster is not on the reason raster's grid")
        if not np.array_equal(risk != np.float32(-9999), code == rm.REASONS["predicted"]):
            raise SystemExit(f"STOP: {fire['fire_name']}: the {v} risk is not given exactly on the predicted pixels")
        g, a = score_values(risk)
        ra.write_grey_alpha(folder / f"score_{v}.png", g, a > 0)
        record(f"score_{v}.png", derived_from=[tif])
    to_wgs = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    poly = outline(code != rm.OUTSIDE, ul, px)
    wgs = shapely.transform(poly, lambda xy: np.column_stack(to_wgs.transform(xy[:, 0], xy[:, 1])))
    feature = {"type": "Feature", "properties": {"fire_name": fire["fire_name"]},
               "geometry": json.loads(shapely.to_geojson(shapely.set_precision(wgs, 1e-7)))}
    (folder / "outline.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature]},
                                                       separators=(",", ":")) + "\n")
    record("outline.geojson", derived_from=[reason_tif])
    # the window's exact Web Mercator bounds, from every pixel corner on its edge
    to_merc = Transformer.from_crs("EPSG:5070", "EPSG:3857", always_xy=True)
    W, H = meta["width"], meta["height"]
    ex = np.concatenate([np.arange(W + 1), np.full(H + 1, W), np.arange(W + 1), np.zeros(H + 1)]) * px + ul[0]
    ey = ul[1] - np.concatenate([np.zeros(W + 1), np.arange(H + 1), np.full(W + 1, H), np.arange(H + 1)]) * px
    mx, my = to_merc.transform(ex, ey)
    counter = counter_entry(model.loc[fire["event_id"]], severity.loc[fire["event_id"]])
    counter["method"] = "training" if fire["sample"] == "training" else "external"
    (folder / "counter.json").write_text(json.dumps(counter) + "\n")
    record("counter.json", derived_from=[MODEL / "packs", MODEL / "tasks"] if fire["sample"] == "training"
           else [EXTERNAL_PREDICTIONS])
    row = {}
    for k, v in tab_row.items():
        try:
            row[k] = None if v == "" else (int(v) if v.lstrip("-").isdigit() else float(v))
        except ValueError:
            row[k] = v
    facts = {"fire_name": fire["fire_name"], "event_id": fire["event_id"], "sample": fire["sample"],
             "ignition_year": row["ignition_year"], "veg_group": row["veg_group"], "acres": row["acres"],
             "share_predicted": meta["counts"]["share_predicted"], "perimeter_pixels": meta["counts"]["perimeter_pixels"],
             "predicted_pixels": meta["counts"]["predicted_pixels"], "fire_row": row,
             "width": W, "height": H, "pixel_size_m": px, "albers_upper_left": list(ul),
             "corners_wgs84": meta["corners_wgs84"], "merc_bounds": [min(mx), min(my), max(mx), max(my)],
             "versions": versions, "version_tags": {v: ra.TAG[fire["sample"]][v] for v in versions},
             "hover_layout": meta["hover_layout"], "colour_scale": meta["colour_scale"],
             "severity_colours": meta["severity_colours"]}
    # sizes of the files the page loads, by moment (download_bytes); fire.json itself is in the manifest
    sizes = {p.name: p.stat().st_size for p in sorted(folder.iterdir())}
    facts["files"] = sizes
    facts["download_bytes"] = download_bytes(sizes)
    (folder / "fire.json").write_text(json.dumps(facts, indent=1) + "\n")
    record("fire.json", derived_from=[EXPORTS / ra.file_name(fire, "none", "map.json"), TABLEAU_FIRES, reason_tif])
    return entries, facts


def git_commit():
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    s = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    return {"commit": r.stdout.strip(), "uncommitted_changes": bool(s.stdout.strip())}


def main():
    t0 = time.time()
    sources = rp.fire_sources()
    if len(sources) != 56:
        raise SystemExit(f"STOP: {len(sources)} fires, 56 expected")
    for name in sources.index:
        if not (rp.fire_dir(sources.loc[name].to_dict()) / "full_outputs.json").exists():
            raise SystemExit(f"STOP: {name} has no risk-map outputs")
    model, severity, check = counters_and_check(sources)
    print(f"counter check at 20%: all 56 fires equal; identical doubles: model {int(check['model_identical'].sum())}, "
          f"severity {int(check['severity_identical'].sum())} of 56", flush=True)
    tab = pd.read_csv(TABLEAU_FIRES, dtype=str, keep_default_na=False).set_index("event_id")
    tmp = DEMO / "data.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    entries, index = {}, []
    for name in sources.index:
        fire = sources.loc[name].to_dict()
        slug = ra.slug(name)
        e, facts = write_fire(fire, tmp / slug, model, severity, tab.loc[fire["event_id"]].to_dict())
        entries.update({k.replace("data.tmp/", "data/", 1): v for k, v in e.items()})
        index.append({"slug": slug, "fire_name": name, "event_id": fire["event_id"], "sample": fire["sample"],
                      "ignition_year": facts["ignition_year"], "veg_group": facts["veg_group"],
                      "download_bytes": facts["download_bytes"]})
        print(f"{name}: {facts['download_bytes']['on_choosing'] / 1e6:.2f} MB on choosing", flush=True)
    index.sort(key=lambda f: (f["sample"] != "external", f["fire_name"]))
    (tmp / "fires.json").write_text(json.dumps({"default_fire": ra.slug(DEFAULT_FIRE), "fires": index}, indent=1) + "\n")
    entries["data/fires.json"] = {"bytes": (tmp / "fires.json").stat().st_size, "sha256": sha256(tmp / "fires.json")}
    check.to_csv(tmp / "counter_check.csv", index=False)
    entries["data/counter_check.csv"] = {"bytes": (tmp / "counter_check.csv").stat().st_size,
                                         "sha256": sha256(tmp / "counter_check.csv")}
    if DATA.exists():
        shutil.rmtree(DATA)
    tmp.rename(DATA)
    vendor = {str(p.relative_to(DEMO)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
              for p in sorted(VENDOR.rglob("*")) if p.is_file()}
    manifest = {"written": time.strftime("%Y-%m-%d %H:%M"), "script": "demo/build_demo_data.py", **git_commit(),
                "note": "demo page, added after the results; copies and small derived files only, no GeoTIFF",
                "counter_check": {"fires": int(len(check)), "equal_at_20": int((check["model_equal"] & check["severity_equal"]).sum()),
                                  "identical_model": int(check["model_identical"].sum()),
                                  "identical_severity": int(check["severity_identical"].sum())},
                "fold_label_disagreement": fold_label_disagreement(),
                "files": dict(sorted(entries.items())), "vendor": vendor}
    (DEMO / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"demo data written: {len(entries)} files, {sum(v['bytes'] for v in entries.values()) / 1e6:.1f} MB, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
