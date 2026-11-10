"""Regions for the leave-one-region-out check (model/regions.py).

EPA Level III codes to regions (decided after the second model questions):
78, 4, 9, 1 -> north; 5 -> sierra; 6 -> central; 8, 85 -> socal.
Merge toy: north 4 fires, central 3, socal 5; central has fewer than 4, so it
joins its neighbour socal (8 fires); north stays.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import regions as rg  # noqa: E402


def test_region_of_l3():
    got = [rg.region_of_l3(c) for c in ("78", "4", "9", "1", "5", "6", "8", "85")]
    assert got == ["north"] * 4 + ["sierra", "central", "socal", "socal"]
    assert rg.region_of_l3(78) == "north"
    with pytest.raises(KeyError):
        rg.region_of_l3("13")


def test_merge_small():
    r = pd.Series(["north"] * 4 + ["central"] * 3 + ["socal"] * 5,
                  index=[f"f{i}" for i in range(12)])
    merged, log = rg.merge_small(r)
    assert merged.value_counts().to_dict() == {"socal": 8, "north": 4}
    assert log == [("central", "socal", 3)]
    big = pd.Series(["north"] * 4 + ["sierra"] * 4, index=[f"f{i}" for i in range(8)])
    same, log = rg.merge_small(big)
    pd.testing.assert_series_equal(same, big)
    assert log == []


def test_clusters_whole():
    r = pd.Series(["north", "north", "socal"], index=["a", "b", "c"])
    rg.check_clusters_whole(r, pd.Series(["k1", "k1", "k2"], index=["a", "b", "c"]))
    with pytest.raises(ValueError):
        rg.check_clusters_whole(r, pd.Series(["k1", "k2", "k2"], index=["a", "b", "c"]))
