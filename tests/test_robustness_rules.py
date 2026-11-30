"""Robustness-check rules added or made testable after the review of the first
analysis (analysis/robustness.py).

1. Check c keeps controls at least 2 km from their fire's perimeter:
   1999.9 m out, 2000 m kept, 3500 and 5000 m kept; a control at or inside
   the perimeter (0 m) is an error.
2. Check e drops points whose most recent earlier fire burned 10 to 15
   years before ignition, both ends included: gaps 9, 10, 12, 15, 16 and
   none -> dropped for 10, 12 and 15 only.
3. A screen warehouse that is missing keeps the rows of the previous
   robustness.csv for that variant, with a note, instead of dropping them;
   with no previous rows there is nothing to keep.
4. Threshold tables: a variant's group pools (one tau_pool per vegetation
   group and bin, shared by the group's fires) and the common threshold
   (one per bin, every fire the same).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import robustness as rb  # noqa: E402


def test_far_controls_at_least_2_km():
    keep = rb.far_controls(pd.Series([1999.9, 2000.0, 3500.0, 5000.0]))
    assert keep.tolist() == [False, True, True, True]
    with pytest.raises(ValueError):
        rb.far_controls(pd.Series([2500.0, 0.0]))


def test_prior_fire_window_inclusive():
    ignition = pd.Series([2010, 2010, 2010, 2010, 2010, 2010])
    prev = pd.Series([2001, 2000, 1998, 1995, 1994, np.nan])
    assert rb.prior_fire_10_15(ignition, prev).tolist() == [False, True, True, True, False, False]


def test_missing_warehouse_keeps_previous_rows():
    previous = pd.DataFrame({"check": ["main", "h", "h"],
                             "variant": ["main", "screen_nbr005", "screen_nbr015"],
                             "M3_h4": [-0.53, -0.557, -0.504], "note": [np.nan, np.nan, "x"]})
    kept = rb.kept_rows(previous, "screen_nbr005", "warehouse_nbr005.duckdb")
    assert kept["variant"].tolist() == ["screen_nbr005"]
    assert kept["M3_h4"].tolist() == [-0.557]
    assert "warehouse_nbr005.duckdb missing" in kept["note"].iloc[0]
    assert rb.kept_rows(previous, "screen_nbr010", "warehouse_nbr010.duckdb").empty
    assert rb.kept_rows(None, "screen_nbr005", "warehouse_nbr005.duckdb").empty


def test_threshold_tables():
    binned = pd.DataFrame({"event_id": ["F1", "F2", "S1", "F1", "F2", "S1"],
                           "veg_group": ["forest", "forest", "shrubland"] * 2, "idx": "nbr",
                           "bin": ["1-5"] * 3 + ["6-10"] * 3,
                           "tau_pool": [0.91, 0.91, 0.72, 0.90, 0.90, 0.67],
                           "tau_pooled": [0.92, 0.90, 0.72, 0.89, 0.91, 0.67]})
    t = rb.threshold_table(binned, "group_pool").set_index(["veg_group", "bin"])["tau"]
    assert t.to_dict() == pytest.approx({("forest", "1-5"): 0.91, ("shrubland", "1-5"): 0.72,
                                         ("forest", "6-10"): 0.90, ("shrubland", "6-10"): 0.67})
    bad = binned.assign(tau_pool=[0.91, 0.95, 0.72, 0.90, 0.90, 0.67])
    with pytest.raises(ValueError):
        rb.threshold_table(bad, "group_pool")
    common = pd.DataFrame({"event_id": ["F1", "S1", "F1", "S1"], "idx": "nbr",
                           "bin": ["1-5", "1-5", "6-10", "6-10"],
                           "tau_pooled": [0.85, 0.85, 0.83, 0.83]})
    c = rb.threshold_table(common, "common")
    assert c["veg_group"].tolist() == ["all", "all"]
    assert c.set_index("bin")["tau"].to_dict() == pytest.approx({"1-5": 0.85, "6-10": 0.83})
