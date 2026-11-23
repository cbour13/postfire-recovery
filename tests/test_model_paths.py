"""The model reads the new results only (Christian, Nov 17, 2026; Phase 8).
Written before the code.

By construction:
  model/paths.py names the results of the Nov 17 rerun, data/results_v2, as
  the only results folder the model reads; its own tables go to
  data/results_v2/model and its figures to docs/figures; neither is the
  archive (data/results, data/archive_v1, docs/archive/figures_v1).
  (Folder paths changed on Nov 23, Phase 9, with Christian's approval, when
  docs/figures_v2 became docs/figures and docs/figures became
  docs/archive/figures_v1; nothing else in this test changed.)
  No file in model/ other than paths.py names a results or figures folder
  itself: no "data/results" that is not data/results_v2, no "archive_v1", no
  bare "results" or "figures" path part.
  The label engine's censoring weights are the file under paths.RESULTS.
  The registered fold assignment is a tracked file with 180 rows: 36 fires in
  each of 5 repeats, every fire in exactly one of 6 folds per repeat.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import paths  # noqa: E402


def test_paths_are_the_new_results():
    assert paths.RESULTS == ROOT / "data" / "results_v2"
    assert paths.MODEL_OUT == ROOT / "data" / "results_v2" / "model"
    assert paths.FIGURES == ROOT / "docs" / "figures"
    assert paths.IPCW_WEIGHTS == ROOT / "data" / "results_v2" / "ipcw_weights.parquet"
    for p in (paths.RESULTS, paths.MODEL_OUT, paths.FIGURES):
        assert ROOT / "data" / "results" not in (p, *p.parents[:1]) or p.name != "results"
        assert "archive" not in str(p) and p != ROOT / "docs" / "archive" / "figures_v1"


def test_no_other_model_file_names_a_results_folder():
    bad = re.compile(r"data/results(?!_v2)|archive_v1|[\"']results[\"']|[\"']figures[\"']|docs/figures(?!_v2)")
    offenders = {}
    for f in sorted((ROOT / "model").glob("*.py")):
        if f.name == "paths.py":
            continue
        hits = [i for i, line in enumerate(f.read_text().splitlines(), 1) if bad.search(line)]
        if hits:
            offenders[f.name] = hits
    assert offenders == {}


def test_label_engine_reads_the_new_weights():
    import label_engine as le
    assert le.IPCW_WEIGHTS == paths.IPCW_WEIGHTS


def test_registered_folds_file():
    f = pd.read_csv(paths.REGISTERED_FOLDS)
    assert len(f) == 180 and f["event_id"].nunique() == 36 and sorted(f["repeat"].unique()) == [0, 1, 2, 3, 4]
    assert (f.groupby("repeat")["event_id"].nunique() == 36).all()
    assert set(f["fold"]) == set(range(6)) and sorted(f["seed"].unique()) == [42, 43, 44, 45, 46]
    assert (f.groupby(["repeat", "cluster_id"])["fold"].nunique() == 1).all()
    assert f["cluster_id"].nunique() == 33
