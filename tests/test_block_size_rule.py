"""sql/intermediate_models.fit_block_size: the correlogram of kept controls'
mean post-fire NBR recovery index, with each fire's mean removed, in 250 m
bins, and the block size as the upper edge of the first bin whose correlation
is under 0.1 (the code audit at the start of the second round of analysis
found no known-answer test).

Hand-worked. Fire A: four controls on a line at x = 0, 100, 300, 400 m with
mean post-fire RI 1, 1, -1, -1 (mean 0, so demeaning changes nothing).
Fire B: two controls 100 m apart, both at RI 5 (demeaned to 0 and 0).
Pairs within a fire, counted in both orders:
  0 to 250 m: A (0,100) 1,1; A (100,300) 1,-1; A (300,400) -1,-1; B 0,0.
    demeaned: n = 4, sum of values 0, sum of squares 6, sum of products 1
      mean 0, variance 6/8 = 0.75, covariance 1/4, correlation 1/3
    not demeaned (B's pair is 5,5): sum 10, squares 56, products 26
      mean 10/8 = 1.25, variance 56/8 - 1.25^2 = 5.4375,
      covariance 26/4 - 1.5625 = 4.9375, correlation 0.908046
  250 to 500 m: A (0,300), (0,400), (100,400), each 1,-1: n = 3, sum 0,
    squares 6, products -3: correlation -1, demeaned or not.
So the first bin under 0.1 is 250 to 500 m and the block size is 500 m in
both versions; bins from 500 m up hold no pairs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sql"))
import intermediate_models as im  # noqa: E402


def test_fit_block_size_by_hand():
    ids = ["a1", "a2", "a3", "a4", "b1", "b2"]
    xy = pd.DataFrame({"point_id": ids, "event_id": ["A"] * 4 + ["B"] * 2,
                       "x": [0.0, 100.0, 300.0, 400.0, 10000.0, 10100.0], "y": [0.0] * 6})
    # Two post-fire summers per control, averaging to 1, 1, -1, -1, 5, 5.
    ri = pd.DataFrame({"point_id": ids * 2, "is_control": [True] * 12,
                       "period": ["post"] * 12,
                       "ri_nbr": [0.5, 1.5, -1.5, -0.5, 4.0, 6.0, 1.5, 0.5, -0.5, -1.5, 6.0, 4.0]})
    table, size = im.fit_block_size(ri, xy)
    assert size == 500.0
    assert table["block_size_m"].tolist() == [500.0] * len(table)
    assert table["block_size_not_demeaned_m"].tolist() == [500.0] * len(table)
    assert table["n_pairs"].tolist()[:3] == [4, 3, 0]
    assert table["corr"].iloc[0] == pytest.approx(1 / 3, abs=1e-12)
    assert table["corr"].iloc[1] == pytest.approx(-1.0, abs=1e-12)
    assert table["corr_not_demeaned"].iloc[0] == pytest.approx(0.908046, abs=1e-6)
    assert table["corr_not_demeaned"].iloc[1] == pytest.approx(-1.0, abs=1e-12)
    assert np.isnan(table["corr"].iloc[2])
    assert table["bin_lo_m"].iloc[1] == 250.0 and table["bin_hi_m"].iloc[1] == 500.0
    assert len(table) == 20


def test_block_size_from_correlogram_bounds():
    cg = pd.DataFrame({"bin_hi_m": [250.0, 500.0, 750.0], "corr": [0.5, 0.3, 0.2]})
    assert im.block_size_from_correlogram(cg) == 5000.0          # never below 0.1: the cap
    cg["corr"] = [0.05, 0.3, 0.2]
    assert im.block_size_from_correlogram(cg) == 250.0           # the floor is one bin
