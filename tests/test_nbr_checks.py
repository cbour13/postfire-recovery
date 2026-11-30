"""extract/nbr_checks.py: the remaining tests of the applied NBR map (tests
T2 and T3 of section 5.1 and checks a, b and d of section 5.2 of the written
plan for the second round of analysis, kept outside the repository), written
before the code.

T2, leave one year out. Hand-worked: 2013 pairs (L7, L8) = (0.5, 0.48),
(0.3, 0.28), (0.7, 0.68): D = 0.02 at every level, so the line fitted on 2013
alone is a = 0.02, b = 0 and the map is L8 = L7 - 0.02. 2014 pairs (0.4, 0.37),
(0.6, 0.57): D = 0.03, line a = 0.03, b = 0, map L8 = L7 - 0.03. Held out:
2014 mapped with 2013's line gives 0.38 - 0.37 = +0.01 and 0.58 - 0.57 = +0.01;
2013 mapped with 2014's line gives 0.47 - 0.48 = -0.01 three times.

T3 bins of years since fire: 1 to 3, 4 to 10, 11 and over.

Rules, each on hand-built tables: a cell or group passes at an absolute mean
of 0.005 or less (T2, T3 with at least 1,000 pairs, check a for 2017 to 2019,
check b with at least 1,000 pairs, check d), fifths pass under 0.01 (check b's
lowest fifth, check d's fifths), and a held-out mean may never exceed the raw
one (T2, T3).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import nbr_checks as nk  # noqa: E402


def two_years():
    return pd.DataFrame({"summer": [2013, 2013, 2013, 2014, 2014],
                         "l7": [0.5, 0.3, 0.7, 0.4, 0.6], "l8": [0.48, 0.28, 0.68, 0.37, 0.57],
                         "veg_group": ["forest"] * 5, "cluster_id": ["c1", "c2", "c3", "c1", "c2"]})


def test_leave_one_year_out_by_hand():
    gaps = nk.loyo_gaps(two_years())
    assert gaps == pytest.approx([-0.01, -0.01, -0.01, 0.01, 0.01], abs=1e-12)


def test_years_bin():
    assert nk.years_bin([1, 3, 4, 10, 11, 20]).tolist() == ["1-3", "1-3", "4-10", "4-10", "11+", "11+"]


def test_t3_cells_use_burned_post_fire_pairs_only():
    pairs = pd.DataFrame({
        "point_id": ["p1", "p1", "p2", "p3", "p4"], "summer": [2013, 2014, 2013, 2013, 2013],
        "is_control": [False, False, False, True, False], "veg_group": ["forest"] * 5,
        "cluster_id": ["c1", "c1", "c2", "c3", "c4"], "d": [0.02, 0.04, 0.02, 0.09, 0.00],
        "held_pooled": [0.01, 0.03, -0.01, 0.09, 0.0]})
    rel = pd.DataFrame({"point_id": ["p1", "p1", "p2", "p3", "p4"], "summer": [2013, 2014, 2013, 2013, 2013],
                        "rel_year": [2, 3, 5, 4, -1]})
    cells = nk.t3_cells(pairs, rel)
    cells = cells.set_index(["veg_group", "years_bin"])
    assert list(cells.index) == [("forest", "1-3"), ("forest", "4-10")]
    assert cells.loc[("forest", "1-3"), "n"] == 2
    assert cells.loc[("forest", "1-3"), "held_pooled_mean"] == pytest.approx(0.02)
    assert cells.loc[("forest", "1-3"), "d_mean"] == pytest.approx(0.03)
    assert cells.loc[("forest", "4-10"), "n"] == 1
    assert cells.loc[("forest", "4-10"), "held_pooled_mean"] == pytest.approx(-0.01)


def test_t2_rule():
    groups = pd.DataFrame({"veg_group": ["forest", "shrubland"], "held_mean": [0.004, -0.005],
                           "d_mean": [-0.0108, -0.0201]})
    ok, why = nk.group_rule(groups, "held_mean", "d_mean", limit=0.005)
    assert ok and why == []
    groups.loc[0, "held_mean"] = 0.0051
    ok, why = nk.group_rule(groups, "held_mean", "d_mean", limit=0.005)
    assert not ok and why == ["forest: |mean| 0.0051 over 0.005"]
    groups.loc[0, "held_mean"] = -0.011
    ok, why = nk.group_rule(groups, "held_mean", "d_mean", limit=0.005)
    assert why == ["forest: |mean| 0.0110 over 0.005", "forest: |mean| 0.0110 larger than |raw| 0.0108"]


def test_t3_rule_needs_1000_pairs():
    cells = pd.DataFrame({"veg_group": ["forest", "forest", "shrubland"], "years_bin": ["1-3", "4-10", "1-3"],
                          "n": [999, 1000, 2000], "held_pooled_mean": [0.02, 0.005, -0.006],
                          "d_mean": [-0.01, -0.01, -0.02]})
    ok, why = nk.t3_rule(cells)
    assert not ok and why == ["shrubland 1-3: |mean| 0.0060 over 0.005"]
    assert nk.t3_rule(cells.iloc[:2])[0]


def test_check_a_rule_counts_2017_to_2019_only():
    table = pd.DataFrame({"summer": [2017, 2017, 2018, 2018, 2019, 2019, 2020, 2021],
                          "veg_group": ["forest", "shrubland"] * 4,
                          "mapped_mean": [0.001, -0.002, 0.003, 0.004, 0.005, -0.005, 0.03, 0.05]})
    ok, why = nk.check_a_rule(table)
    assert ok and why == []
    table.loc[4, "mapped_mean"] = 0.0082
    ok, why = nk.check_a_rule(table)
    assert not ok and why == ["2019 forest: |mapped mean| 0.0082 over 0.005"]


def test_check_b_rule():
    groups = pd.DataFrame({"veg_group": ["forest", "shrubland"], "n": [1200, 800],
                           "mapped_mean": [0.004, 0.02]})
    ok, why = nk.check_b_rule(groups, lowest_fifth_mean=0.009)
    assert ok and why == []           # shrubland has fewer than 1,000 pairs, so it is reported only
    ok, why = nk.check_b_rule(groups, lowest_fifth_mean=-0.01)
    assert not ok and why == ["lowest fifth: |mapped mean| 0.0100 not under 0.01"]


def test_check_d_rule():
    groups = pd.DataFrame({"veg_group": ["forest", "shrubland"], "d_mean": [0.002, -0.005]})
    fifths = [0.001, -0.009, 0.0, 0.004, 0.0099]
    ok, why = nk.check_d_rule(groups, fifths)
    assert ok and why == []
    ok, why = nk.check_d_rule(groups, [0.01] + fifths[1:])
    assert not ok and why == ["fifth 1: |mean| 0.0100 not under 0.01"]


def test_table_by_two_keys():
    frame = pd.DataFrame({"summer": [2017, 2017, 2018], "veg_group": ["forest", "forest", "forest"],
                          "cluster_id": ["a", "b", "a"], "x": [0.1, 0.3, 0.5]})
    t = nk.table_by(frame, ["summer", "veg_group"], ["x"])
    assert t["summer"].tolist() == [2017, 2018] and t["n"].tolist() == [2, 1]
    assert t["x_mean"].tolist() == pytest.approx([0.2, 0.5])
    assert t["clusters"].tolist() == [2, 1]
    assert np.isnan(t.loc[1, "x_low"])     # one cluster: no interval
