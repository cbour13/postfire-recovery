"""analysis/run_all.py: the one script that reruns every stage of the recovery
analysis in order into the rerun's results folder (the full rerun of the
written plan for the second round of analysis, kept outside the repository).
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
                 ("curves", "curves_equalmix"), ("stage1_checks", "stage_summary"), ("stage2", "stage_summary"),
                 ("landtrendr_corrected_inputs", "landtrendr_summaries"), ("landtrendr_corrected_inputs", "robustness_plots"),
                 ("robustness", "robustness_plots"), ("management", "survival_plots"), ("pretrend", "pretrend_plots"),
                 ("curves_equalmix", "curves_plots")]:
        assert before(a, b), (a, b)
    assert NAMES[-1] == "compare_versions" and len(set(NAMES)) == len(NAMES)
    for step in run_all.STEPS:
        assert (ROOT / step.args[0]).exists(), step.args[0]


def test_order_of_the_steps_added_to_the_single_run():
    """In the reproducibility clean-up, the steps run separately since the full
    rerun join the one run.
    Each pair is (writer, reader), read from the scripts' inputs:
      ndvi_change_check writes the points robustness leaves out of its NDVI row;
      rain_measures writes the water-year tables rain_model and the model's
        features read; rain_model reads stage 1 and stage 2;
      followup_checks reads h4, hazard, pretrend and robustness files, and
        followup_checks_2 reads followup's;
      the model: regions and features before the fold packs, the first batch
        before the soil step, the soil step before its batch, the report after
        both batches, the split checks, explanation and their report after the
        packs, the final fit after the validation, its comparison after it;
        the soil columns built after the first batch, as in the validation run;
      without_seven reads the model's tables, robustness, rain and Holm;
      the comparison with the registered-screens folder
      (data/results_v2_registered_screens_2026-11-17) comes before the last
      step."""
    pairs = [("ndvi_change_check", "robustness"),
             ("rain_measures", "rain_model"), ("stage2", "rain_model"), ("stage1", "rain_model"),
             ("rain_measures", "model_build_features"),
             ("h4", "followup_checks"), ("hazard", "followup_checks"), ("pretrend", "followup_checks"),
             ("robustness", "followup_checks"), ("followup_checks", "followup_checks_2"),
             ("ipcw", "model_prepare"), ("model_regions", "model_prepare"), ("model_build_features", "model_prepare"),
             ("model_prepare", "model_run"), ("model_build_features", "model_build_soil"), ("model_run", "model_build_soil"),
             ("model_build_soil", "model_add_soil"), ("model_run", "model_add_soil"), ("model_add_soil", "model_run_soil"),
             ("model_run_soil", "model_report"), ("model_prepare", "model_checks_splits"),
             ("model_report", "model_checks_explain"), ("model_checks_splits", "model_checks_report"),
             ("model_checks_explain", "model_checks_report"), ("model_report", "model_final_fit"),
             ("model_final_fit", "model_final_fit_comparison"),
             ("model_checks_report", "without_seven"), ("model_final_fit", "without_seven"),
             ("robustness", "without_seven"), ("rain_model", "without_seven"), ("holm", "without_seven"),
             ("without_seven", "compare_registered_screens"), ("bar_scale", "compare_versions"),
             ("compare_registered_screens", "compare_versions")]
    for a, b in pairs:
        assert before(a, b), (a, b)
    assert NAMES[-1] == "compare_versions"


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
