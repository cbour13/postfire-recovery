"""The frozen pipeline for the external test: one command for a fire list
(docs/freeze.md). Nothing is refitted that the freeze fixed; nothing is
written outside the run folder.

Steps, in order (each a subprocess, run from the project folder):
  areas      extract/prepare_sampling_areas.py   sampling areas from the frozen input layers
  points     extract/sample_points.py            fire table and points (Earth Engine)
  medians    extract/ndvi_annual.py              summer medians (Earth Engine)
  scenes     extract/scene_export.py --all       every clear scene (Earth Engine)
  weather    extract/weather.py                  gridMET at each fire's centroid (Earth Engine)
  ownership  extract/point_ownership.py          land ownership at the points
  load       extract/load_raw.py                 the raw tables, into the run's raw warehouse
  correct    the frozen NDVI band lines on the run's scenes (extract/band_calibration.corrected_medians)
  build      run_sql.py with the frozen block size and pooling, into the run's warehouse
  counts     fires, points and point-summers against the sampling design
  integrity  extract/scene_integrity.py          the scenes against the summer medians
  analysis   external_test/analysis_step.py      censoring weights from the frozen model,
                                                 H1, H4, the common-bar comparison, the scores
The extraction scripts read their fire list from PIPELINE_FIRES and write
under PIPELINE_OUT (extract/pipeline_paths.py); the analysis reads and writes
under RESULTS_DIR. All three point into the run folder, which must lie under
data/results_external/. Before anything runs, every frozen file and input
layer is checked against calibration/frozen/manifest.json. Before and after,
the project's other data folders are listed (names, sizes, modification
times) and must be unchanged.

Usage: .venv/bin/python run_external.py --fires LIST.csv --out data/results_external/NAME
           [--from STEP] [--to STEP] [--workers N]
LIST.csv has extract/fires.csv's columns (event_id, fire_name, ignition_date,
veg_group, fire_group, ...).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "external_test"))
import frozen_pipeline as fp  # noqa: E402

STEPS = ("areas", "points", "medians", "scenes", "weather", "ownership", "load", "correct", "build", "counts",
         "integrity", "analysis")
REQUIRED = ("event_id", "fire_name", "ignition_date", "veg_group", "fire_group")
WATCHED = [ROOT / "data" / "results_v2", ROOT / "data" / "results", ROOT / "data" / "archive_v1", ROOT / "data" / "raw",
           ROOT / "data" / "interim", ROOT / "data" / "external", ROOT / "data" / "frozen", ROOT / "docs" / "figures",
           ROOT / "docs" / "figures_v2", ROOT / "calibration"]


def snapshot():
    """Every file under the watched folders and the warehouses in data/: size and modification time."""
    files = {}
    for folder in WATCHED:
        for p in folder.rglob("*"):
            if p.is_file():
                s = p.stat()
                files[str(p.relative_to(ROOT))] = (s.st_size, s.st_mtime_ns)
    for p in (ROOT / "data").glob("*.duckdb"):
        s = p.stat()
        files[str(p.relative_to(ROOT))] = (s.st_size, s.st_mtime_ns)
    return files


def run(cmd, env, log):
    print(f"$ {' '.join(map(str, cmd))}", flush=True)
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        p = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise SystemExit(f"STOP: {cmd[1] if len(cmd) > 1 else cmd[0]} failed (exit {p.returncode}); see {log}")


def correct(out):
    """The frozen band lines (calibration/frozen/band_lines.csv, the adopted
    lines of calibration/band_maps.csv at full precision) on the run's scenes:
    each point-summer's corrected NBR and NDVI medians, as the 36 fires'
    were made (extract/band_calibration.corrected_medians)."""
    sys.path.insert(0, str(ROOT / "extract"))
    import band_calibration as bc
    maps = pd.read_csv(fp.BAND_LINES_CSV, float_precision="round_trip")
    candidate = maps["candidate"].unique()
    if len(candidate) != 1:
        raise SystemExit("the frozen band lines hold more than one candidate")
    if bc.is_normalized(candidate[0]):
        raise SystemExit("the adopted band lines are not on normalized scenes; this step applies them to raw scenes")
    lines = bc.lines_from_coefficients(maps)
    satellite = bc.satellite_maps(lines["l5_to_l7"], lines["l7_to_l8"], bc.by_group(candidate[0]))
    points = pd.read_csv(out / "raw" / "points.csv", usecols=["point_id", "veg_group"])
    source = "read_parquet('" + str(out / "raw" / "scenes" / "*" / "*.parquet") + "')"
    medians = bc.corrected_medians(source, points, satellite).assign(candidate=candidate[0])
    target = out / "raw" / "corrected" / "point_summer_corrected.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    medians.to_parquet(target, index=False)
    print(f"wrote {target.relative_to(ROOT)}: {len(medians):,} point-summers", flush=True)


def counts(out, fires):
    import duckdb
    want = fp.expected_counts(fires)
    con = duckdb.connect(str(out / "warehouse.duckdb"), read_only=True)
    tables = {"fires": ["raw_fires_table", "raw_fires_list", "stg_fires", "mart_fire_summary"],
              "points": ["raw_points", "stg_points", "stg_point_screen", "raw_point_ownership"],
              "point_summers": ["raw_point_summer", "stg_point_summer"]}
    got = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for ts in tables.values() for t in ts}
    con.close()
    bad = {t: (n, want[k]) for k, ts in tables.items() for t in ts if (n := got[t]) != want[k]}
    print(f"counts: {got}; expected {want}", flush=True)
    if bad:
        raise SystemExit(f"STOP: table sizes differ from the sampling design: {bad}")
    return {"expected": want, "found": got}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--fires", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--from", dest="start", choices=STEPS, default=STEPS[0])
    parser.add_argument("--to", dest="stop", choices=STEPS, default=STEPS[-1])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    out = fp.check_out(args.out)
    frozen_manifest = fp.verify_frozen()
    settings = fp.load_frozen()["settings"]
    out.mkdir(parents=True, exist_ok=True)
    fires = pd.read_csv(args.fires, dtype={"event_id": str})
    missing = [c for c in REQUIRED if c not in fires]
    if missing or not fires["event_id"].is_unique or fires.empty:
        raise SystemExit(f"the fire list needs unique event_ids and the columns {REQUIRED}; missing {missing}")
    if Path(args.fires).resolve() != (out / "fires.csv").resolve():
        shutil.copyfile(args.fires, out / "fires.csv")
    log = out / "run_log.txt"
    env = {**os.environ, "PIPELINE_OUT": str(out), "PIPELINE_FIRES": str(out / "fires.csv"),
           "RESULTS_DIR": str(out / "results"), "FIGURES_DIR": str(out / "figures")}
    py = [sys.executable, "-I"]
    commands = {
        "areas": py + ["extract/prepare_sampling_areas.py"],
        "points": py + ["extract/sample_points.py"],
        "medians": py + ["extract/ndvi_annual.py"],
        "scenes": py + ["extract/scene_export.py", "--all", "--workers", str(args.workers)],
        "weather": py + ["extract/weather.py"],
        "ownership": py + ["extract/point_ownership.py"],
        "load": py + ["extract/load_raw.py"],
        "build": [sys.executable, "run_sql.py", "--out", out / "warehouse.duckdb",
                  "--block-size", settings["block_size_m"], "--raw-from", out / "warehouse_raw.duckdb",
                  "--corrected", out / "raw" / "corrected" / "point_summer_corrected.parquet",
                  "--ownership", out / "raw" / "point_ownership.csv", "--interim", out / "interim",
                  "--areas", out / "interim" / "sampling_areas.gpkg", "--frozen-pooling", fp.POOLING_CSV,
                  "--skip-test", "row_counts"],
        "integrity": py + ["extract/scene_integrity.py"],
        "analysis": [sys.executable, "external_test/analysis_step.py", out],
    }
    steps = STEPS[STEPS.index(args.start):STEPS.index(args.stop) + 1]
    before = snapshot()
    record = {"fires": fires["event_id"].tolist(), "steps": [], "frozen_manifest_sha256": fp.sha256(fp.MANIFEST),
              "frozen_manifest_written": frozen_manifest["written"],
              "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
              "tree_clean": subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout == ""}
    for step in steps:
        started = time.time()
        print(f"== {step}", flush=True)
        if step == "correct":
            correct(out)
            result = None
        elif step == "counts":
            result = counts(out, fires)
        else:
            run(commands[step], env, log)
            result = None
        record["steps"].append({"step": step, "seconds": round(time.time() - started, 1), **({"result": result} if result else {})})
        (out / "run_manifest.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    after = snapshot()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    record["outside_the_run_folder_changed"] = changed
    (out / "run_manifest.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    if changed:
        raise SystemExit(f"STOP: {len(changed)} file(s) outside the run folder changed: {changed[:5]}")
    print(f"done: {', '.join(steps)}; nothing outside {out.relative_to(ROOT)} changed", flush=True)


if __name__ == "__main__":
    main()
