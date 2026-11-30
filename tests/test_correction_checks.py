"""extract/correction_checks.py (the amendment to the written plan for the
second round of analysis, kept outside the repository, sections 5.3 and 5.4):
the checks of the NBR correction, the MODIS tests and the diagnostics that
followed them, rerun on a band candidate's corrected values, and the
candidate judged against the committed list of cells the current correction
passed. Written before the code.

Hand-worked:
  Landsat means per fire and summer from a candidate's point-summer medians:
    three kept controls, natural and valid, with corrected NBR 0.2, 0.4 and
    0.5, the third reburned in 2015: the registered mean is 0.366667 over 3
    controls, the never-disturbed mean 0.3 over 2; a control that is not valid
    that summer is left out of both.
  Freshly burned land: of a 2017 fire's burned point in 2018 (year 1), a 2018
    fire's burned point in 2019 (year 1), a 2016 fire's point in 2018 (year 2)
    and a control, only the first two qualify.
  Check (a) cells: mapped gaps 2017 forest -0.001 (raw -0.012) and shrubland
    +0.006 give excesses 0 and 0.001 against the 0.005 limit; 2018 forest
    +0.002 gives 0.
  A MODIS cell whose 90% interval is -0.0105 to +0.004 misses the 0.01 limit
    by 0.0005; Test 2 flagged with a scaled coefficient of -0.0052 misses by
    0.0002; unflagged misses by 0.
  Check (d) on toy pairs: Landsat 8 minus 9 NBR gaps of +0.001 and -0.003 in
    forest average -0.001.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "analysis"))
import correction_checks as cc  # noqa: E402


def test_landsat_means_from_medians_by_hand():
    medians = pd.DataFrame({"point_id": ["a", "b", "c", "d"], "summer": [2010] * 4,
                            "nbr_bandmap": [0.2, 0.4, 0.5, 0.9], "ndvi_bandmap": [0.5, 0.6, 0.7, 0.8]})
    summers = pd.DataFrame({"point_id": ["a", "b", "c", "d"], "summer": [2010] * 4, "valid": [True, True, True, False],
                            "is_natural": [True] * 4, "nbr_raw": [0.21, 0.41, 0.51, 0.91], "ndvi_stored": [0.5, 0.6, 0.7, 0.8],
                            "n_l5": [3, 0, 6, 6], "clear_scenes": [6, 6, 6, 6]})
    controls = pd.DataFrame({"point_id": ["a", "b", "c", "d"], "event_id": ["F"] * 4, "is_control": [True] * 4,
                             "keep": [True] * 4, "reburn_year": [np.nan, np.nan, 2015.0, np.nan], "mgmt_year": [np.nan] * 4})
    reg = cc.landsat_means_from_medians(medians, summers, controls, never_disturbed=False)
    assert reg["landsat_nbr_corrected"].item() == pytest.approx((0.2 + 0.4 + 0.5) / 3) and reg["n_controls"].item() == 3
    assert reg["landsat_nbr_raw"].item() == pytest.approx((0.21 + 0.41 + 0.51) / 3)
    assert reg["l5_share"].item() == pytest.approx(9 / 18)
    fixed = cc.landsat_means_from_medians(medians, summers, controls, never_disturbed=True)
    assert fixed["landsat_nbr_corrected"].item() == pytest.approx(0.3) and fixed["n_controls"].item() == 2


def test_freshly_burned_selection_by_hand():
    pairs = pd.DataFrame({"point_id": ["p1", "p2", "p3", "c1"], "summer": [2018, 2019, 2018, 2018],
                          "is_control": [False, False, False, True], "ignition_year": [2017, 2018, 2016, 2017]})
    rel = pd.DataFrame({"point_id": ["p1", "p2", "p3", "c1"], "summer": [2018, 2019, 2018, 2018], "rel_year": [1, 1, 2, 1]})
    assert cc.freshly_burned(pairs, rel)["point_id"].tolist() == ["p1", "p2"]


def test_cell_excesses_by_hand():
    cells = pd.DataFrame({"test": ["a", "a", "a", "modis1", "modis2"],
                          "cell": ["a|2017|forest", "a|2017|shrubland", "a|2018|forest", "modis1|forest|trend=True", "modis2|corrected"],
                          "limit_kind": ["abs_le_and_le_raw"] * 3 + ["interval90_within", "not_flagged"],
                          "limit": [0.005, 0.005, 0.005, 0.01, 0.005]})
    statistics = {"a|2017|forest": {"value": -0.001, "raw_abs": 0.012}, "a|2017|shrubland": {"value": 0.006, "raw_abs": 0.021},
                  "a|2018|forest": {"value": 0.002, "raw_abs": 0.009},
                  "modis1|forest|trend=True": {"value": -0.003, "ci90": (-0.0105, 0.004)},
                  "modis2|corrected": {"value": -0.0052, "scaled": -0.0052, "flagged": True}}
    judged = cc.judge(cells, statistics)
    assert judged.set_index("cell")["excess"].tolist() == pytest.approx([0.0, 0.001, 0.0, 0.0005, 0.0002])
    passes, misses = cc.list_result(judged)
    assert passes is False and set(misses) == {"a|2017|shrubland", "modis1|forest|trend=True", "modis2|corrected"}
    statistics["modis2|corrected"]["flagged"] = False
    statistics["a|2017|shrubland"]["value"] = 0.004
    statistics["modis1|forest|trend=True"]["ci90"] = (-0.009, 0.004)
    passes, misses = cc.list_result(cc.judge(cells, statistics))
    assert passes is True and misses == {}


def test_missing_cell_counts_as_a_failure():
    cells = pd.DataFrame({"test": ["T3"], "cell": ["T3|forest|4-10"], "limit_kind": ["abs_le_and_le_raw"], "limit": [0.005]})
    judged = cc.judge(cells, {})
    assert judged["excess"].isna().all()
    assert cc.list_result(judged)[0] is False


def test_check_d_tables_by_hand():
    pairs = pd.DataFrame({"point_id": ["p1", "p2", "p3", "p4"], "summer": [2022] * 4, "veg_group": ["forest", "forest", "shrubland", "shrubland"],
                          "cluster_id": ["A", "B", "C", "D"], "is_control": [True] * 4,
                          "nbr_older": [0.301, 0.397, 0.2, 0.3], "nbr_newer": [0.3, 0.4, 0.2, 0.3],
                          "ndvi_older": [0.5, 0.5, 0.5, 0.5], "ndvi_newer": [0.5, 0.5, 0.5, 0.5]})
    groups, fifths = cc.check_d_tables(pairs)
    assert groups.set_index("veg_group").loc["forest", "gap_nbr_mean"] == pytest.approx(-0.001)
    assert groups.set_index("veg_group").loc["shrubland", "gap_nbr_mean"] == pytest.approx(0.0)
    assert set(fifths["fifth"]) <= {1, 2, 3, 4, 5} and "gap_ndvi_mean" in fifths
