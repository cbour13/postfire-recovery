"""LandTrendr comparison redone from the saved LandTrendr output, without Earth
Engine (analysis/landtrendr.refresh_ours; Part 2 rerun, Nov 11).

LandTrendr's columns (pre_fitted, defined, lt_year) come from the saved
points file; ours (ours_year, ours_status15) from the current warehouse. The
comparison set is the current one, as a fresh run would draw it.

Hand-worked, fire F, run main. Saved: p1 (LT 4), p2 (LT never), p3 (LT 6).
Current: p1 recovered in 5, by 15; p2 recovered in 2, by 15; p4 not recovered
(new to the set, so LandTrendr never saw it). Result, by point: p1 ours 5 /
LT 4; p2 ours 2 / LT none; p4 ours none / LT none and undefined, as a fresh
run treats a point LandTrendr returned nothing for. p3 is no longer in the set:
1 dropped.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import landtrendr  # noqa: E402


def test_refresh_ours_by_hand():
    saved = pd.DataFrame({
        "fire_name": ["FIRE"] * 3, "event_id": ["F"] * 3, "veg_group": ["forest"] * 3,
        "run": ["main"] * 3, "point_id": ["p1", "p2", "p3"], "ours_year": [3.0, np.nan, 6.0],
        "ours_status15": ["recovered_by_15", "not_recovered_by_15", "recovered_by_15"],
        "pre_fitted": [0.5, 0.4, 0.6], "defined": [True, True, True], "lt_year": [4.0, np.nan, 6.0]})
    ours = pd.DataFrame({"point_id": ["p1", "p2", "p4"], "event_id": ["F"] * 3,
                         "recovered_nbr": [True, True, False], "recovery_upper_nbr": [5.0, 2.0, np.nan],
                         "year15_status_nbr": ["recovered_by_15", "recovered_by_15", "not_recovered_by_15"]})
    points, dropped = landtrendr.refresh_ours(saved, ours)
    assert list(points.columns) == list(saved.columns)
    assert points["point_id"].tolist() == ["p1", "p2", "p4"]
    assert points["ours_year"].tolist()[:2] == [5.0, 2.0] and np.isnan(points["ours_year"].iloc[2])
    assert points["lt_year"].tolist()[0] == 4.0 and points["lt_year"].iloc[1:].isna().all()
    assert points["pre_fitted"].tolist()[:2] == [0.5, 0.4] and np.isnan(points["pre_fitted"].iloc[2])
    assert (points["fire_name"] == "FIRE").all() and (points["run"] == "main").all()
    assert points["ours_status15"].tolist() == ["recovered_by_15", "recovered_by_15", "not_recovered_by_15"]
    assert dropped == {("F", "main"): 1}
