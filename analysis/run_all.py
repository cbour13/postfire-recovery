"""One script that reruns every stage of the recovery analysis in order into
the rerun's results folder (the second-round full rerun): censoring weights, both
regression stages and their checks, curves, pre-trend tests and bounds, time
to recovery, hazard models, H4, the NDVI check, H1 to H5 with Holm, the
management checks, the sensor-switch check, the robustness table on every
build, the LandTrendr cross-check on raw and on corrected inputs, the plots,
and the old-against-new table. Same code, seeds and draw counts as the
first-round run (analysis/config.py).

Added later, after the results, so that one command reruns everything from
the warehouses to every result file: the rain model, the NDVI change check,
the exploratory checks (followup_checks, followup_checks_2, bar_scale,
without_seven), the model (validation, soil batch, report, split checks,
explanation, final fits) and the comparison with the results under the
registered NDVI screens (data/results_v2_registered_screens_2026-11-17).
Not rerun here, because they come before the warehouses: the sensor
calibration and its checks (nbr_checks, band_calibration, scene_integrity)
and the builds summary.

The scripts added then write to data/results_v2 under the project
folder whatever --results says, so a rerun beside the saved results runs in
a separate git worktree (whose data/results_v2 is its own).

Each step is one of the existing scripts, run as its own process with
RESULTS_DIR and FIGURES_DIR set (analysis/result_paths.py), so nothing is
written to data/results or docs/archive/figures_v1. The figures go to
docs/figures (docs/figures_v2 before a later clean-up). A step that exits
non-zero stops the run; --from resumes at a step. Before the first step the
run checks that every warehouse still has the SHA-256 recorded when the
builds were summarised (data/results_v2/builds/manifest.json) and refuses to
run on a stale one.

The results folder gets logs/<step>.log, run_log.csv (step, exit code,
seconds) and manifest.json (git commit, warehouse hashes, the steps run).

Run from the project folder:
    .venv/bin/python analysis/run_all.py [--from STEP] [--only STEP ...] [--skip STEP ...] [--list]
"""
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import manifest  # noqa: E402

ARCHIVE = ROOT / "data" / "results"
DEFAULT_RESULTS = ROOT / "data" / "results_v2"
DEFAULT_FIGURES = ROOT / "docs" / "figures"
BUILDS_MANIFEST = DEFAULT_RESULTS / "builds" / "manifest.json"


@dataclass(frozen=True)
class Step:
    name: str
    args: tuple
    earth_engine: bool = False


def step(name, *args, earth_engine=False):
    return Step(name, args or (f"analysis/{name}.py",), earth_engine)


STEPS = [
    step("ipcw"),
    step("stage1"),
    step("stage1_checks"),
    step("stage2"),
    step("stage2_re"),
    step("rain_measures"),                      # added to this run later; run on its own before
    step("rain_model"),
    step("curves"),
    step("curves_equalmix"),
    step("pretrend"),
    step("km"),
    step("hazard"),
    step("h4"),
    step("ndvi_check"),
    step("ndvi_change_check"),                  # added later; robustness reads its point list
    step("holm"),
    step("management"),
    step("sensor_switch"),
    step("stage_summary"),
    step("robustness"),
    step("followup_checks"),                    # added later: the exploratory checks added after the results
    step("followup_checks_2"),
    step("bar_scale"),
    step("landtrendr_saved_raw_inputs", "analysis/landtrendr.py", "--from-saved"),
    step("landtrendr_corrected_inputs", "analysis/landtrendr.py", earth_engine=True),
    step("landtrendr_summaries", "analysis/landtrendr.py", "--summaries"),
    step("control_chart"),
    step("pretrend_plots"),
    step("curves_plots"),
    step("survival_plots"),
    step("robustness_plots"),
    # added to this run later: the model validation, in the order it first ran
    step("model_regions", "model/regions.py"),
    step("model_build_features", "model/build_features.py"),
    step("model_prepare", "model/validate_v2.py", "--prepare"),
    step("model_run", "model/validate_v2.py", "--run"),
    step("model_build_soil", "model/build_features.py", "--soil"),
    step("model_add_soil", "model/validate_v2.py", "--add-soil"),
    step("model_run_soil", "model/validate_v2.py", "--run"),
    step("model_report", "model/validate_v2.py", "--report"),
    step("model_checks_splits", "model/checks_v2.py", "--splits"),
    step("model_checks_explain", "model/checks_v2.py", "--explain"),
    step("model_checks_report", "model/checks_v2.py", "--report"),
    step("model_final_fit", "model/final_fit.py"),
    step("model_final_fit_comparison", "model/final_fit.py", "--comparison"),
    step("without_seven"),                      # added later; reads the model's tables
    step("compare_registered_screens", "analysis/compare_versions.py",
         "--old", "data/results_v2_registered_screens_2026-11-17", "--prefix", "comparison_registered_screens"),
    step("compare_versions"),
]


def select_steps(steps, start=None, only=None, skip=None):
    names = [s.name for s in steps]
    for n in ([start] if start else []) + list(only or []) + list(skip or []):
        if n not in names:
            raise SystemExit(f"unknown step {n!r}; steps: {', '.join(names)}")
    chosen = steps[names.index(start):] if start else list(steps)
    if only:
        chosen = [s for s in chosen if s.name in set(only)]
    if skip:
        chosen = [s for s in chosen if s.name not in set(skip)]
    return chosen


def stale_warehouses(manifest_path=BUILDS_MANIFEST, names=None):
    """Warehouses whose file is missing or no longer has the SHA-256 the
    builds manifest recorded."""
    recorded = json.loads(Path(manifest_path).read_text())["warehouses"]
    stale = []
    for name, entry in recorded.items():
        if names is not None and name not in names:
            continue
        path = Path(entry["path"])
        path = path if path.is_absolute() else ROOT / path
        if not path.exists() or manifest.sha256_of(path) != entry["sha256"]:
            stale.append(name)
    return stale


def check_results_dir(results):
    if Path(results).resolve() == ARCHIVE.resolve():
        raise SystemExit("the rerun may not write into data/results, the archived results")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", default=None)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--skip", nargs="+", default=None)
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--figures", default=str(DEFAULT_FIGURES))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    steps = select_steps(STEPS, args.start, args.only, args.skip)
    if args.list:
        print("\n".join(f"{s.name:<30} {' '.join(s.args)}{'  (Earth Engine)' if s.earth_engine else ''}" for s in steps))
        return
    results, figures = Path(args.results).resolve(), Path(args.figures).resolve()
    check_results_dir(results)
    stale = stale_warehouses()
    if stale:
        raise SystemExit(f"stale or missing warehouse(s) {stale}: rebuild them and rerun analysis/builds_summary.py first")
    (results / "logs").mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "RESULTS_DIR": str(results), "FIGURES_DIR": str(figures)}
    recorded = json.loads(BUILDS_MANIFEST.read_text())
    base = manifest.build({}, {"results": str(results.relative_to(ROOT)), "figures": str(figures.relative_to(ROOT)),
                               "builds": recorded.get("switches", {}).get("builds", {})},
                          note="Rerun of the analysis on the corrected warehouses (the full rerun of the written plan for the second "
                               "round of analysis, extended for the one-command rerun).")
    base["warehouses"] = recorded["warehouses"]
    log_path = results / "run_log.csv"
    done = []
    if log_path.exists() and (args.start or args.only):
        done = [r for r in csv.DictReader(open(log_path)) if r["step"] not in {s.name for s in steps}]
    started = time.time()
    for s in steps:
        t0 = time.time()
        print(f"{time.strftime('%H:%M:%S')} {s.name} ...", flush=True)
        with open(results / "logs" / f"{s.name}.log", "w") as log:
            code = subprocess.run([sys.executable, *s.args], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        done.append({"step": s.name, "exit_code": code, "seconds": round(time.time() - t0, 1),
                     "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["step", "exit_code", "seconds", "finished"])
            w.writeheader()
            w.writerows(done)
        manifest.write(results, {**base, "steps": done, "complete": False})
        print(f"         {s.name}: exit {code}, {time.time() - t0:.0f} s", flush=True)
        if code != 0:
            raise SystemExit(f"STOPPED at {s.name} (exit {code}); see {results / 'logs' / (s.name + '.log')}")
    manifest.write(results, {**base, "steps": done, "complete": True})
    print(f"all {len(steps)} step(s) done in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
