"""analysis/bar_scale.py: does shrubland's lower bar hold in NBR units?
(docs/bar_scale_spec.md, committed first). Written before the code.

Hand-worked:
  Weighted SD. Values 1 and 3 with weights 1 and 3: mean (1 + 9) / 4 = 2.5;
    variance (1 x 1.5^2 + 3 x 0.5^2) / 4 = 3 / 4; SD 0.8660254.
  Yearly changes. Control A in years 1, 2, 3 with NBR 0.5, 0.6, 0.4 and RI
    1.0, 1.2, 0.8: changes in year 2 of +0.1 and +0.2, in year 3 of -0.2 and
    -0.4. Control B in years 1 and 3 only: no consecutive pair, no change.
  The spread split. An RI ratio of 4 with an NBR ratio of 2 and a units
    ratio of 2: each part is log 2 / log 4 = 0.5 of it, remainder 0.
  The bar in NBR units. Shrubland bar 0.7 on baseline 0.27: bar x baseline
    0.189, shortfall 0.3 x 0.27 = 0.081. Forest bar 0.9 on baseline 0.5:
    0.45 and 0.05. Shortfall ratio in index units 0.3 / 0.1 = 3; in NBR
    units 0.081 / 0.05 = 1.62; baselines 0.5 / 0.27 = 1.8518519. ln 3 =
    1.0986123 = ln 1.62 (0.4824261) + ln 1.8518519 (0.6161861), so the
    baseline part is 0.6161861 / 1.0986123 = 0.560876 of it: more than
    half, "mainly from dividing by a low baseline"; and 0.081 > 0.05, so
    it also "holds in NBR units".
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import bar_scale as bsc  # noqa: E402


def test_weighted_sd_by_hand():
    assert bsc.weighted_sd([1.0, 3.0], [1.0, 3.0]) == pytest.approx(0.8660254, abs=1e-7)


def test_yearly_changes_by_hand():
    rows = pd.DataFrame({"point_id": ["A", "A", "A", "B", "B"], "rel_year": [1, 2, 3, 1, 3],
                         "nbr": [0.5, 0.6, 0.4, 0.3, 0.3], "ri": [1.0, 1.2, 0.8, 1.0, 1.0],
                         "weight": [2.0, 2.0, 2.0, 1.0, 1.0], "units": [2.0, 2.0, 2.0, 3.0, 3.0]})
    d = bsc.yearly_changes(rows)
    assert d["point_id"].tolist() == ["A", "A"] and d["rel_year"].tolist() == [2, 3]
    assert d["d_nbr"].tolist() == pytest.approx([0.1, -0.2]) and d["d_ri"].tolist() == pytest.approx([0.2, -0.4])
    assert d["weight"].tolist() == [2.0, 2.0]


def test_spread_split_by_hand():
    s = bsc.log_split(4.0, 2.0, 2.0)
    assert s["first_share"] == pytest.approx(0.5) and s["second_share"] == pytest.approx(0.5)
    assert s["remainder_share"] == pytest.approx(0.0, abs=1e-12)


def test_bar_in_nbr_units_and_the_reading_by_hand():
    b = bsc.bar_in_nbr(0.7, 0.27)
    assert b["bar_times_baseline"] == pytest.approx(0.189) and b["shortfall_nbr"] == pytest.approx(0.081)
    s = bsc.bars_split(shortfall_index_shrub=0.3, shortfall_index_forest=0.1, baseline_shrub=0.27, baseline_forest=0.5)
    assert s["index_ratio"] == pytest.approx(3.0)
    assert s["nbr_ratio"] == pytest.approx(1.62)
    assert s["baseline_share"] == pytest.approx(0.560876, abs=1e-6)
    assert s["nbr_share"] == pytest.approx(0.4824261 / 1.0986123, abs=1e-6)
    v = bsc.reading(s["baseline_share"], shortfall_nbr_shrub=0.081, shortfall_nbr_forest=0.05)
    assert v == {"mainly_from_dividing_by_a_low_baseline": True, "holds_in_nbr_units": True}
    assert bsc.reading(0.4, 0.04, 0.05) == {"mainly_from_dividing_by_a_low_baseline": False, "holds_in_nbr_units": False}
