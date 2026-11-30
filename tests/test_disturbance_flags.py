"""Disturbance flags (robustness input only), run as the real SQL in
sql/rules/disturbance.sql on small made-up tables.

After year 2, a point is flagged when its NBR recovery index drops by at least
0.2 from the previous observed summer, the next observed summer is still at
least 0.2 below the level before the drop, and the fire's NBR control trend
moves less than 0.05 between the same two summers (decided before any
analysis result).
Observed means valid and natural; gaps are skipped. Changes are measured
before and after the fire separately, never across it (decided before any
analysis result). The
flag year is the summer of the drop; a point keeps its first flag year.
Boundaries compare with a 1e-9 tolerance (added after the review of the
built data), so float rounding
can't flip them: 1.0 - 0.8 is 0.19999999999999996 and 0.85 - 0.80 is
0.04999999999999993 in floating point.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from recovery_models import run_rule  # noqa: E402

STAYS_DOWN = {1: 0.9, 2: 0.9, 3: 0.9, 4: 0.65, 5: 0.62, 6: 0.6}

# point_id: (summers {rel_year: RI, or ("gap", RI) / ("unnatural", RI)},
#            control trend {rel_year: trend}, missing years 1.0), expected flag year
CASES = {
    "stays_down": (STAYS_DOWN, {}, 4),
    "bounces_back": ({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.65, 5: 0.88, 6: 0.9}, {}, None),
    "control_trend_moves": (STAYS_DOWN, {4: 0.94, 5: 0.94, 6: 0.94}, None),
    "drop_in_year_2": ({1: 0.9, 2: 0.65, 3: 0.62, 4: 0.6, 5: 0.6}, {}, None),
    "drop_across_gap": ({1: 0.9, 2: 0.9, 3: 0.9, 4: ("gap", 0.7), 5: 0.65, 6: 0.6},
                        {4: 1.2}, 5),
    "stays_down_across_gap": ({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.65, 5: ("gap", 0.9), 6: 0.62},
                              {}, 4),
    "drop_in_last_summer": ({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9, 5: 0.65}, {}, None),
    "unnatural_summers_skipped": ({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9, 5: ("unnatural", 0.3),
                                   6: ("unnatural", 0.3)}, {}, None),
    "not_across_the_fire": ({-3: 1.0, -2: 1.0, -1: 1.0, 1: ("gap", 0.5), 2: ("gap", 0.5),
                             3: 0.5, 4: 0.5, 5: 0.5}, {}, None),
    "first_flag_kept": ({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.65, 5: 0.6, 6: 0.6, 7: 0.35, 8: 0.3},
                        {}, 4),
    # Boundaries (after the review of the built data). A drop of exactly 0.2
    # is flagged.
    "drop_exactly_02": ({1: 1.0, 2: 1.0, 3: 1.0, 4: 0.8, 5: 0.8}, {}, 4),
    "drop_just_under_02": ({1: 1.0, 2: 1.0, 3: 1.0, 4: 0.81, 5: 0.8}, {}, None),
    # A stay-down of exactly 0.2 (next summer 0.8, against 1.0 before the drop) counts.
    "stays_down_exactly_02": ({1: 1.0, 2: 1.0, 3: 1.0, 4: 0.7, 5: 0.8}, {}, 4),
    # A control-trend change of exactly 0.05 (0.85 to 0.80) is not less than 0.05.
    "trend_change_exactly_005": ({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.6, 5: 0.6},
                                 {1: 0.85, 2: 0.85, 3: 0.85, 4: 0.80, 5: 0.80}, None),
    "trend_change_004": ({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.6, 5: 0.6},
                         {1: 0.85, 2: 0.85, 3: 0.85, 4: 0.81, 5: 0.81}, 4),
}


def run(cases):
    summers, trends = [], []
    for pid, (by_year, trend, _) in cases.items():
        event_id = f"fire_{pid}"  # one fire per case, so each has its own trend
        for rel_year, value in by_year.items():
            valid, natural, ri = True, True, value
            if isinstance(value, tuple):
                kind, ri = value
                valid, natural = kind != "gap", kind != "unnatural"
            summers.append({"point_id": pid, "event_id": event_id, "rel_year": rel_year,
                            "valid": valid, "is_natural": natural, "ri": ri})
            trends.append({"event_id": event_id, "rel_year": rel_year,
                           "trend": trend.get(rel_year, 1.0)})
    con = duckdb.connect()
    con.register("dist_summers", pd.DataFrame(summers))
    con.register("dist_trend", pd.DataFrame(trends))
    run_rule(con, "disturbance")
    change = con.execute("SELECT * FROM dist_change ORDER BY point_id, rel_year").df()
    result = con.execute("SELECT * FROM dist_result").df().set_index("point_id")
    return change, result


@pytest.fixture(scope="module")
def ran():
    return run(CASES)


@pytest.mark.parametrize("point_id", list(CASES))
def test_disturbance_flag(ran, point_id):
    _, result = ran
    got = result.loc[point_id, "first_disturbance_year"]
    want = CASES[point_id][2]
    if want is None:
        assert pd.isna(got), f"expected no flag, got {got}"
    else:
        assert got == want


def test_change_skips_gaps_and_restarts_after_the_fire(ran):
    change, _ = ran
    gap = change[change["point_id"] == "drop_across_gap"].set_index("rel_year")
    assert 4 not in gap.index                       # the gap summer has no change
    assert gap.loc[5, "ri_change"] == pytest.approx(0.65 - 0.9)
    assert gap.loc[5, "trend_change"] == pytest.approx(0.0)
    fire = change[change["point_id"] == "not_across_the_fire"].set_index("rel_year")
    assert pd.isna(fire.loc[-3, "ri_change"])       # first pre-fire summer
    assert fire.loc[-2, "ri_change"] == pytest.approx(0.0)
    assert pd.isna(fire.loc[3, "ri_change"])        # first observed post-fire summer
    assert fire.loc[4, "ri_change"] == pytest.approx(0.0)
