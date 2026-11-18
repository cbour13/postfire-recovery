"""The soil batch of the Phase 8 validation (docs/model_spec.md, section 11,
Nov 18, 2026): relabelling the fits already made for C without soil, adding
the soil columns to the design, and the extra tasks. Written before the code.

By construction, on a made-up output folder:
  Relabelling. A saved fit of set C becomes a fit of set "C0": its file name,
    key and set field change and nothing else; a fit of set A is untouched; a
    second call changes nothing, so a fit of the new set C is never
    relabelled.
  Design. Columns a, forest and a|x|forest for three points with forest 1,
    0, 1; soil values 4.0, none, 2.5. Four columns are added at the end:
    soil_awc 4.0, 0.0, 2.5; soil_awc_missing 0, 1, 0; soil_awc|x|forest 4.0,
    0.0, 2.5; soil_awc_missing|x|forest 0, 0, 0. The first three columns keep
    their places and values. Set C0 is the old C; set C is the old C plus the
    two soil columns. A second call changes nothing.
  Tasks. Before the soil step a fold has 28 tasks; after it 33: the five
    models other than severity on the new set C are added, and the 28 keep
    their keys except that set C is now called C0.
  It refuses to run while a fit of the first batch is missing.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "analysis"))
import validate_v2 as v2  # noqa: E402


def make(tmp_path, complete=True):
    out = tmp_path / "model"
    (out / "tasks").mkdir(parents=True)
    (out / "packs").mkdir()
    (out / "packs" / "fold_0_0.pkl").write_bytes(pickle.dumps({}))
    np.save(out / "design.npy", np.array([[1.0, 1.0, 1.0], [2.0, 0.0, 0.0], [3.0, 1.0, 3.0]]))
    sets = {"A": ["a", "forest"], "B": ["a", "forest"], "C": ["a", "forest"]}
    (out / "design_columns.json").write_text(json.dumps({"columns": ["a", "forest", "a|x|forest"], "sets": sets}))
    with open(out / "common.pkl", "wb") as f:
        pickle.dump({"point_id": np.array(["p1", "p2", "p3"])}, f)
    tasks = v2.task_list(out)
    for t in tasks if complete else tasks[:-1]:
        with open(out / "tasks" / f"{t['key']}.pkl", "wb") as f:
            pickle.dump({"key": t["key"], "set": t["set"], "model": t["model"], "value": 7}, f)
    soil = pd.DataFrame({"point_id": ["p1", "p2", "p3"], "soil_awc": [4.0, 0.0, 2.5], "soil_awc_missing": [0.0, 1.0, 0.0]})
    return out, tasks, soil


def test_soil_step_by_construction(tmp_path):
    out, before, soil = make(tmp_path)
    assert len(before) == 28
    v2.add_soil(out, soil)
    names = sorted(p.name for p in (out / "tasks").glob("*.pkl"))
    assert not any("__C__" in n for n in names) and sum("__C0__" in n for n in names) == 5
    res = pickle.load(open(out / "tasks" / "main__corrected__hgb__C0__0_0.pkl", "rb"))
    assert res == {"key": "main__corrected__hgb__C0__0_0", "set": "C0", "model": "hgb", "value": 7}
    kept = pickle.load(open(out / "tasks" / "main__corrected__hgb__A__0_0.pkl", "rb"))
    assert kept["set"] == "A" and kept["key"] == "main__corrected__hgb__A__0_0"
    meta = json.loads((out / "design_columns.json").read_text())
    assert meta["columns"] == ["a", "forest", "a|x|forest", "soil_awc", "soil_awc_missing", "soil_awc|x|forest",
                               "soil_awc_missing|x|forest"]
    design = np.load(out / "design.npy")
    assert design[:, :3].tolist() == [[1.0, 1.0, 1.0], [2.0, 0.0, 0.0], [3.0, 1.0, 3.0]]
    assert design[:, 3:].tolist() == [[4.0, 0.0, 4.0, 0.0], [0.0, 1.0, 0.0, 0.0], [2.5, 0.0, 2.5, 0.0]]
    assert meta["sets"]["C0"] == ["a", "forest"] and meta["sets"]["C"] == ["a", "forest", "soil_awc", "soil_awc_missing"]
    after = v2.task_list(out)
    assert len(after) == 33
    new = [t["key"] for t in after if not (out / "tasks" / f"{t['key']}.pkl").exists()]
    assert sorted(new) == sorted(f"main__corrected__{m}__C__0_0" for m in ("logistic", "logistic_l2", "logistic_x", "hgb_mono", "hgb"))
    # a second call changes nothing, even with a fit of the new set C saved
    with open(out / "tasks" / "main__corrected__hgb__C__0_0.pkl", "wb") as f:
        pickle.dump({"key": "main__corrected__hgb__C__0_0", "set": "C", "model": "hgb", "value": 9}, f)
    v2.add_soil(out, soil)
    assert pickle.load(open(out / "tasks" / "main__corrected__hgb__C__0_0.pkl", "rb"))["set"] == "C"
    assert np.load(out / "design.npy").shape == (3, 7)


def test_soil_step_waits_for_the_first_batch(tmp_path):
    out, _, soil = make(tmp_path, complete=False)
    with pytest.raises(SystemExit):
        v2.add_soil(out, soil)
    wrong_order = soil.iloc[::-1].reset_index(drop=True)
    out2, _, _ = make(tmp_path / "second")
    with pytest.raises(SystemExit):
        v2.add_soil(out2, wrong_order)
