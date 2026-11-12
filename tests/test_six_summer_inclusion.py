"""Robustness check j's six-summer baseline (analysis/robustness.py) is the
geometric mean of the corrected index over the valid pre-fire summers whose
original value is above 0: inclusion on the raw value, the value itself
corrected (plan brief v13, D8). Written before the code change.

Hand-worked: three valid summers with corrected NBR 0.5, 0.5 and 0.011 (raw
-0.01). On raw inclusion the third is left out and b6 = sqrt(0.5 x 0.5) = 0.5;
with inclusion on the corrected value it stays and
b6 = (0.5 x 0.5 x 0.011)^(1/3) = 0.00275^(1/3) = 0.140102 (0.140102^3 = 0.002750).
(The first draft of this file said 0.140058, a cube-root slip caught by the
test itself before anything was committed.)
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import robustness as rb  # noqa: E402


def pre():
    return pd.DataFrame({"point_id": ["p"] * 3, "rel_year": [-3, -2, -1], "valid": [True] * 3,
                         "nbr": [0.5, 0.5, 0.011], "nbr_raw": [0.4, 0.4, -0.01]})


def test_six_summer_baseline_includes_on_raw():
    b6 = rb.six_summer_baselines(pre(), "nbr").set_index("point_id")["b6"]
    assert b6["p"] == pytest.approx(0.5, abs=1e-12)


def test_six_summer_baseline_without_a_raw_column():
    b6 = rb.six_summer_baselines(pre().drop(columns="nbr_raw"), "nbr").set_index("point_id")["b6"]
    assert b6["p"] == pytest.approx(0.140102, abs=1e-6)
