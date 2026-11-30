"""analysis/passed_cells.py (the amendment to the written plan for the second
round of analysis, kept outside the repository, section 5.4): the list of
every test and diagnostic cell of the NBR correction checks that the current
index-level NBR correction passed, read from the saved tables and committed
before any band fit. A band candidate must pass every listed cell, missing at
most one by no more than 0.001 beyond its limit (a rule set before any band
fit). Written before the code.

Hand-worked on toy tables:
  check (a): 2017 forest mapped mean -0.001 (raw -0.012) passes; 2017
    shrubland +0.0053 fails; 2018 forest +0.002 passes; 2019 is never
    listed even when within 0.005; 2020 is reported only. Listed: 2.
  T3: a cell with 994 pairs is not listed whatever its mean; forest 4-10 with
    25,656 pairs and a held-out mean of 0.0024 (raw -0.0116) is listed; a cell
    whose held-out mean is smaller than 0.005 but larger than the raw gap is
    not listed (the "never larger than the raw gap" clause).
  MODIS Test 1: only d_corrected cells whose verdict is pass are listed (the
    raw series passing a cell does not count for the correction); the cell
    keeps its 90% interval limit of 0.01.
  Diagnostics: d_corrected cells reading pass are listed with their control
    set, sample and trend; diagnostic 3 has no rule and is never listed.
  The excess of a candidate's statistic beyond a cell's limit: an absolute
    mean of 0.0056 against 0.005 is 0.0006; 0.004 is 0.0; a 90% interval
    -0.012 to 0.004 against 0.01 is 0.002; a flagged Test 2 with a scaled
    coefficient of -0.0061 against 0.005 is 0.0011.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import passed_cells as pc  # noqa: E402


def test_check_a_cells_by_hand():
    table = pd.DataFrame({"summer": [2017, 2017, 2018, 2019, 2020], "veg_group": ["forest", "shrubland", "forest", "forest", "forest"],
                          "n": [100] * 5, "d_mean": [-0.012, -0.021, -0.009, -0.006, 0.02],
                          "mapped_mean": [-0.001, 0.0053, 0.002, 0.0067, 0.0201]})
    cells = pc.check_a_cells(table)
    assert cells["cell"].tolist() == ["a|2017|forest", "a|2018|forest"]
    assert cells["limit"].tolist() == [0.005, 0.005] and cells["limit_kind"].tolist() == ["abs_le_and_le_raw"] * 2
    assert cells["value_indexmap"].tolist() == [-0.001, 0.002] and cells["raw_abs"].tolist() == [0.012, 0.009]


def test_t3_cells_need_1000_pairs_and_beat_the_raw_gap():
    table = pd.DataFrame({"veg_group": ["forest", "forest", "shrubland"], "years_bin": ["1-3", "4-10", "11+"],
                          "n": [994, 25656, 3000], "d_mean": [-0.0084, -0.0116, -0.0010],
                          "held_pooled_mean": [0.0081, 0.0024, 0.0030]})
    cells = pc.t3_cells(table)
    assert cells["cell"].tolist() == ["T3|forest|4-10"]
    assert cells["value_indexmap"].tolist() == [0.0024]


def test_modis_and_diagnostic_cells_by_hand():
    modis = pd.DataFrame({"difference": ["d_raw", "d_corrected", "d_corrected", "d_corrected"],
                          "sample": ["shrubland", "forest", "all", "shrubland"], "trend": [False, True, True, True],
                          "step": [0.003, -0.00002, -0.0089, -0.0176], "ci90_lo": [-0.003, -0.0097, -0.0174, -0.032],
                          "ci90_hi": [0.009, 0.0086, -0.0004, -0.0033],
                          "verdict": ["pass", "pass", "inconclusive", "fail"]})
    cells = pc.modis_test1_cells(modis)
    assert cells["cell"].tolist() == ["modis1|forest|trend=True"]
    assert cells["limit_kind"].tolist() == ["interval90_within"] and cells["limit"].tolist() == [0.01]
    diag = pd.DataFrame({"controls": ["registered", "registered", "never_disturbed"], "diagnostic": ["rain_control"] * 3,
                         "difference": ["d_corrected", "d_raw", "d_corrected"], "sample": ["all", "all", "forest"],
                         "trend": [True, True, False], "step": [-0.0032, 0.0098, 0.0018],
                         "ci90_lo": [-0.0099, 0.0032, -0.008], "ci90_hi": [0.0035, 0.0164, 0.007],
                         "verdict": ["pass", "inconclusive", "pass"]})
    cells = pc.diagnostic_cells(diag, "diag2")
    assert cells["cell"].tolist() == ["diag2|registered|all|trend=True", "diag2|never_disturbed|forest|trend=False"]


@pytest.mark.parametrize("kind, value, limit, raw_abs, lo, hi, scaled, flagged, expected", [
    ("abs_le_and_le_raw", 0.0056, 0.005, 0.02, None, None, None, None, 0.0006),
    ("abs_le_and_le_raw", 0.004, 0.005, 0.02, None, None, None, None, 0.0),
    ("abs_le_and_le_raw", 0.004, 0.005, 0.003, None, None, None, None, 0.001),
    ("abs_lt", -0.0105, 0.01, None, None, None, None, None, 0.0005),
    ("interval90_within", -0.003, 0.01, None, -0.012, 0.004, None, None, 0.002),
    ("interval90_within", 0.001, 0.01, None, -0.009, 0.0095, None, None, 0.0),
    ("not_flagged", None, 0.005, None, None, None, -0.0061, True, 0.0011),
    ("not_flagged", None, 0.005, None, None, None, -0.0061, False, 0.0),
])
def test_excess_beyond_limit(kind, value, limit, raw_abs, lo, hi, scaled, flagged, expected):
    assert pc.excess(kind, value, limit, raw_abs=raw_abs, ci90=(lo, hi), scaled=scaled, flagged=flagged) == pytest.approx(expected)


def test_candidate_passes_with_at_most_one_small_miss():
    excesses = pd.Series({"c1": 0.0, "c2": 0.0008, "c3": 0.0})
    verdict, misses = pc.list_verdict(excesses)
    assert verdict is True and misses == {"c2": 0.0008}
    assert pc.list_verdict(pd.Series({"c1": 0.0011, "c2": 0.0}))[0] is False
    assert pc.list_verdict(pd.Series({"c1": 0.0005, "c2": 0.0005}))[0] is False
    assert pc.list_verdict(pd.Series({"c1": 0.0, "c2": 0.0}))[0] is True
