"""analysis/run_all.py: the one script that reruns every stage of the recovery
analysis in order into the rerun's results folder (plan brief v13, Phase 5).
Written before the code.

Hand-worked:
  Order: censoring weights before stage 1; stage 1 before its checks, stage 2
    and the Holm table; H4 before Holm; Holm before the management checks; the
    hazard models before the sensor-switch check; the robustness table after
    stage 1's checks and H4; LandTrendr before the robustness plots; every
    plot after the files it draws; the old-against-new table last.
  Selecting steps: from "km" keeps km and everything after it; only
    ["stage1", "holm"] keeps those two in the run's order; skipping "robustness"
    removes it; an unknown name stops.
  Stale builds: a warehouse whose SHA-256 differs from the builds manifest, or
    that is missing, is listed; an unchanged one is not.
  The results folder may not be the archive (data/results).
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import run_all  # noqa: E402

NAMES = [s.name for s in run_all.STEPS]


def before(a, b):
    return NAMES.index(a) < NAMES.index(b)


def test_order_by_hand():
    for a, b in [("ipcw", "stage1"), ("stage1", "stage1_checks"), ("stage1", "stage2"), ("stage1", "holm"), ("stage2", "holm"),
                 ("h4", "holm"), ("holm", "management"), ("km", "management"), ("hazard", "sensor_switch"),
                 ("stage1_checks", "robustness"), ("h4", "robustness"), ("ipcw", "pretrend"), ("ipcw", "km"), ("ipcw", "curves"),
                 ("curves", "curves_equalmix"), ("stage1_checks", "day4b_summary"), ("stage2", "day4b_summary"),
                 ("landtrendr_corrected_inputs", "landtrendr_summaries"), ("landtrendr_corrected_inputs", "robustness_plots"),
                 ("robustness", "robustness_plots"), ("management", "day4c_plots"), ("pretrend", "pretrend_plots"),
                 ("curves_equalmix", "curves_plots")]:
        assert before(a, b), (a, b)
    assert NAMES[-1] == "compare_versions" and len(set(NAMES)) == len(NAMES)
    for step in run_all.STEPS:
        assert (ROOT / step.args[0]).exists(), step.args[0]


def test_select_steps_by_hand():
    names = lambda steps: [s.name for s in steps]  # noqa: E731
    assert names(run_all.select_steps(run_all.STEPS, start="km"))[0] == "km"
    assert names(run_all.select_steps(run_all.STEPS, start="km")) == NAMES[NAMES.index("km"):]
    assert names(run_all.select_steps(run_all.STEPS, only=["holm", "stage1"])) == ["stage1", "holm"]
    assert "robustness" not in names(run_all.select_steps(run_all.STEPS, skip=["robustness"]))
    with pytest.raises(SystemExit):
        run_all.select_steps(run_all.STEPS, only=["no_such_step"])


def test_stale_warehouses(tmp_path):
    a, b = tmp_path / "a.duckdb", tmp_path / "b.duckdb"
    a.write_bytes(b"abc"); b.write_bytes(b"xyz")
    manifest = {"warehouses": {"a": {"path": str(a), "sha256": hashlib.sha256(b"abc").hexdigest()},
                               "b": {"path": str(b), "sha256": hashlib.sha256(b"old").hexdigest()},
                               "c": {"path": str(tmp_path / "c.duckdb"), "sha256": "00"}}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert run_all.stale_warehouses(path) == ["b", "c"]
    b.write_bytes(b"old")
    assert run_all.stale_warehouses(path, names=["a", "b"]) == []


def test_results_folder_may_not_be_the_archive():
    with pytest.raises(SystemExit):
        run_all.check_results_dir(ROOT / "data" / "results")
    run_all.check_results_dir(ROOT / "data" / "results_v2")
