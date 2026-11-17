"""analysis/ndvi_change_check.py: which summers decide a point's NDVI
baseline, year-3 status or year-15 status, and which kept points have a
corrected-minus-stored NDVI change over 0.10 in such a summer (the check
Christian asked for on Nov 16 after the build, and the list behind the
robustness row that leaves those points out). Written before the code.

Hand-worked (abs change over 0.10 is "large"):
  A burned: baseline summers (years -3 to -1) changes 0.12, 0.02, 0.02: a
    large change in a baseline summer, listed.
  B burned, recovered at year 4, confirmed by its next observed summer, year
    5: changes 0.11 in year 3 and 0.11 in year 7. Year 3 is the year-3 summer
    and is read by the recovery rule (it comes before the confirming summer);
    year 7 comes after the status is settled. Listed, for year 3.
  C burned, recovered at year 4, confirmed in year 5: its only large change is
    in year 7: not listed.
  D control: a large change in a post-fire summer does not decide a point's
    status (not listed for it); a large change in a baseline summer does
    (listed).
  E burned: a large change eight years before the fire (no year since fire,
    period other_pre): not listed.
  F burned, never recovered: a large change in year 9 is read by the rule
    (listed); G's only large change is in year 17, after year 16: not listed.
  H burned: a large change in year 3, but the summer has fewer than 3 clear
    scenes (not observed): not listed.
  A change of exactly 0.10 is not over 0.10.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import ndvi_change_check as nc  # noqa: E402


def row(point, control, period, rel, diff, recovered=False, r=np.nan, confirm=np.nan, valid=True):
    return {"point_id": point, "is_control": control, "period": period, "rel_year": rel, "diff": diff, "valid": valid,
            "is_natural": True, "recovered_ndvi": recovered, "r_year": r, "confirm_year": confirm}


def frame():
    rows = [row("A", False, "baseline", -3, 0.12), row("A", False, "baseline", -2, 0.02), row("A", False, "baseline", -1, 0.02),
            row("B", False, "post", 3, 0.11, True, 4, 5), row("B", False, "post", 7, 0.11, True, 4, 5),
            row("C", False, "post", 3, 0.01, True, 4, 5), row("C", False, "post", 7, 0.11, True, 4, 5),
            row("D", True, "post", 2, 0.30), row("D", True, "baseline", -1, -0.11),
            row("D2", True, "post", 2, 0.30),
            row("E", False, "other_pre", pd.NA, 0.20),
            row("F", False, "post", 9, 0.13), row("G", False, "post", 17, 0.13),
            row("H", False, "post", 3, 0.20, valid=False),
            row("I", False, "baseline", -1, 0.10)]
    t = pd.DataFrame(rows)
    t["rel_year"] = t["rel_year"].astype("Int64")
    return t


def test_flags_by_hand():
    f = nc.flag_summers(frame()).set_index(["point_id", "rel_year"])
    assert bool(f.loc[("A", -3), "baseline"]) and not bool(f.loc[("A", -3), "year3"])
    assert bool(f.loc[("B", 3), "year3"]) and bool(f.loc[("B", 3), "read_by_rule"])
    assert not bool(f.loc[("B", 7), "read_by_rule"]) and not bool(f.loc[("B", 7), "deciding"])
    assert not bool(f.loc[("D", 2), "deciding"]) and bool(f.loc[("D", -1), "deciding"])
    assert bool(f.loc[("F", 9), "read_by_rule"]) and not bool(f.loc[("G", 17), "read_by_rule"])
    assert not bool(f.loc[("H", 3), "year3"]) and not bool(f.loc[("H", 3), "deciding"])
    other_pre = nc.flag_summers(frame()).query("point_id == 'E'")
    assert not other_pre["deciding"].any()


def test_first_passage_and_its_confirming_summer():
    t = pd.DataFrame([row("B", False, "post", y, 0.0, True, 4, 5) for y in (3, 4, 5, 6)])
    t["rel_year"] = t["rel_year"].astype("Int64")
    f = nc.flag_summers(t).set_index("rel_year")
    assert f["first_passage"].tolist() == [False, True, True, False]
    assert f["read_by_rule"].tolist() == [True, True, True, False]


def test_listed_points_by_hand():
    listed = nc.large_change_points(nc.flag_summers(frame()), 0.10)
    assert listed["point_id"].tolist() == ["A", "B", "D", "F"]
    b = listed.set_index("point_id").loc["B"]
    assert b["large_deciding_summers"] == 1 and bool(b["in_year3"]) and not bool(b["in_baseline"])
    assert abs(listed.set_index("point_id").loc["D", "largest_abs_change"] - 0.11) < 1e-12
    assert nc.large_change_points(nc.flag_summers(frame()), 0.15)["point_id"].tolist() == []
