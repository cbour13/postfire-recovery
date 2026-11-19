"""analysis/followup_checks.py: four exploratory checks added after the
results were seen (docs/followup_checks_spec.md). Written before the code.

Hand-worked:
  Falling back. Point A recovered, confirming summer year 4, observed later
    summers 5 to 9 with at-or-above flags yes, no, yes, no, no: 5 later
    summers, one below (year 6), and two in a row below (years 8 and 9).
    Point B, confirming summer 4, later summers 5, 6, 7 with yes, no, yes: a
    later summer below, never two in a row. Point C, confirming summer 6, the
    last observed: no later summer, so it cannot show a fall-back. Point D,
    confirming summer 3, later observed summers 6 and 8 (7 is a gap), both
    below: successive observed summers, so two in a row. Summers up to the
    confirming one never count, even when below (point B's year 2).
    A window of calendar years: point A's summers 5 to 9 are 2011 to 2015.
    Inside 2013 to 2016 it has years 7, 8, 9 (yes, no, no): a summer below
    and two in a row. Outside it has years 5 and 6 (yes, no): a summer below,
    not two in a row.
  Shares. Three recovered points of one cell with area weights 1, 3 and 4.
    The first two have later summers, with "a later summer below" yes and
    no; the third has none. Among points with a later summer: 1 / (1 + 3) =
    0.25. Among all recovered: 1 / 8 = 0.125.
  State at year t. Fire F: weights 1 and 3, the first at or above its bar.
    Fire G: weights 2 and 2, both at or above. One cell: share (1 + 4) / 8 =
    0.625. With F drawn twice and G not at all: 2 / 8 = 0.25.
  Share of the drop regained. RI 0.2 in year 1 and 0.6 in year 3: (0.6 -
    0.2) / (1 - 0.2) = 0.5. RI -0.2 and 0.4: 0.6 / 1.2 = 0.5. Back to 1.0
    from 0.4: 1. No change: 0. Lower than in year 1 (0.5 then 0.25): -0.5.
    The rule: with a bar of 0.90, a year-1 index of 0.95 has no drop to
    regain (not defined), 0.90 itself is at the bar (not defined), 0.85 is
    defined. The fixed rule of the sensitivity row: 1 - RI_1 at least 0.10,
    so 0.85 and 0.90 are defined and 0.95 is not.
  Kaplan-Meier beyond year 16. Four points, weight 1 in every year, risk
    ends 1, 2, 20 and 20, the first two recovering: S(1) = 1 - 1/4 = 0.75,
    S(2) = 0.75 x (1 - 1/3) = 0.5, and nothing happens after, so the share
    not recovered is 0.5 at years 15 and 20. At risk at year 15 and at year
    20: 2 points. A point whose risk ends at 17 is at risk at 15, not at 20.
  Baseline years. Summers 2012 to 2017: one falls in 2012 or earlier, four
    in 2013 to 2016. Summers 2015 to 2017: none and two.
  Rambachan-Roth scale (row e, added later the same evening). Five pre-fire
    coefficients, years -6 to -2, relative to year -1. HonestDiD's index s
    names a consecutive change: s = -4 is -6 to -5, -3 is -5 to -4, -2 is -4
    to -3, -1 is -3 to -2, 0 is -2 to -1. With the window -3 to -1, the
    changes with both summers outside it are s = -4 and -3; the reading that
    also allows a change ending in the window adds s = -2.
    Coefficients 0.10, 0.07, 0.05, 0.04, 0.09 (then 0 at year -1): changes
    -0.03, -0.02, -0.01, +0.05, -0.09. Largest of all: 0.09 (s = 0); outside
    the window: 0.03 (s = -4); with s = -2 as well: still 0.03.
    A toy case with tiny variance (0.000001 on every coefficient), post-fire
    coefficients -1.0 and -0.8, target year 1, Mbar 1: the interval is the
    identified set, -1.0 plus or minus 1 x the scale: -1.03 to -0.97 with
    the outside scale, -1.09 to -0.91 with every change allowed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import followup_checks as fc  # noqa: E402


def _observed():
    rows = []
    for year, above in zip(range(1, 10), [False, False, True, True, True, False, True, False, False]):
        rows.append(("A", year, above, 2006 + year))                 # recovery year 3, confirming 4
    for year, above in zip(range(1, 8), [False, False, True, True, True, False, True]):
        rows.append(("B", year, above, 2000 + year))
    for year, above in zip(range(1, 7), [False, False, False, False, True, True]):
        rows.append(("C", year, above, 2000 + year))
    for year, above in ((1, False), (2, True), (3, True), (6, False), (8, False)):
        rows.append(("D", year, above, 2000 + year))
    obs = pd.DataFrame(rows, columns=["point_id", "rel_year", "above", "summer_year"])
    confirm = pd.Series({"A": 4, "B": 4, "C": 6, "D": 3})
    return obs, confirm


def test_falling_back_by_hand():
    obs, confirm = _observed()
    t = fc.fall_back_flags(obs, confirm).set_index("point_id")
    assert t.loc["A", ["n_later", "any_below", "n_pairs", "two_in_a_row"]].tolist() == [5, True, 4, True]
    assert t.loc["B", ["n_later", "any_below", "n_pairs", "two_in_a_row"]].tolist() == [3, True, 2, False]
    assert t.loc["C", ["n_later", "any_below", "n_pairs", "two_in_a_row"]].tolist() == [0, False, 0, False]
    assert t.loc["D", ["n_later", "any_below", "n_pairs", "two_in_a_row"]].tolist() == [2, True, 1, True]


def test_falling_back_inside_and_outside_a_window_of_years():
    obs, confirm = _observed()
    inside = fc.fall_back_flags(obs, confirm, years=(2013, 2016)).set_index("point_id")
    assert inside.loc["A", ["n_later", "any_below", "n_pairs", "two_in_a_row"]].tolist() == [3, True, 2, True]
    assert inside.loc["B", "n_later"] == 0 and not inside.loc["B", "any_below"]
    outside = fc.fall_back_flags(obs, confirm, years=(2013, 2016), outside=True).set_index("point_id")
    assert outside.loc["A", ["n_later", "any_below", "n_pairs", "two_in_a_row"]].tolist() == [2, True, 1, False]
    assert outside.loc["B", ["n_later", "any_below"]].tolist() == [3, True]


def test_a_point_that_never_recovered_is_refused():
    obs, confirm = _observed()
    with pytest.raises(ValueError):
        fc.fall_back_flags(obs, pd.Series({"A": 4, "Z": 2}))        # Z has no observed summer


def test_fall_back_shares_by_hand():
    flags = pd.DataFrame({"point_id": ["p", "q", "r"], "n_later": [2, 1, 0], "any_below": [True, False, False],
                          "n_pairs": [1, 0, 0], "two_in_a_row": [True, False, False]})
    points = pd.DataFrame({"point_id": ["p", "q", "r"], "event_id": ["F", "F", "G"], "veg_group": ["forest"] * 3,
                           "severity_class": [4, 4, 4], "area_weight": [1.0, 3.0, 4.0]})
    t = fc.fall_back_table(flags, points)
    row = t[(t["veg_group"] == "forest") & (t["severity"] == "4")].iloc[0]
    assert (row["recovered_points"], row["points_with_a_later_summer"], row["fires"]) == (3, 2, 2)
    assert row["fires_with_a_later_summer"] == 1          # p and q are in fire F; r, in G, has no later summer
    assert row["share_any_below"] == pytest.approx(0.25) and row["share_any_below_of_all_recovered"] == pytest.approx(0.125)
    assert row["points_with_two_later_in_a_row"] == 1 and row["share_two_in_a_row"] == pytest.approx(1.0)
    assert row["share_two_in_a_row_of_all_recovered"] == pytest.approx(0.125)
    assert row["median_later_summers"] == pytest.approx(1.5)
    assert set(t["severity"]) == {"4", "all"}


def test_state_share_by_hand_and_under_a_draw():
    d = pd.DataFrame({"event_id": ["F", "F", "G", "G"], "veg_group": ["forest"] * 4, "severity_class": [3, 3, 3, 3],
                      "w": [1.0, 3.0, 2.0, 2.0], "above": [True, False, True, True]})
    sums = fc.state_sums(d)
    once = fc.state_shares(sums, pd.Series({"F": 1, "G": 1}))
    assert once["forest|3"] == pytest.approx(0.625) and once["forest|all"] == pytest.approx(0.625)
    drawn = fc.state_shares(sums, pd.Series({"F": 2}))
    assert drawn["forest|3"] == pytest.approx(0.25)


def test_share_of_the_drop_regained_by_hand():
    g = fc.share_regained([0.6, 0.4, 1.0, 0.3, 0.25], [0.2, -0.2, 0.4, 0.3, 0.5])
    assert g.tolist() == pytest.approx([0.5, 0.5, 1.0, 0.0, -0.5])


def test_the_rule_for_a_year_one_index_near_one():
    ri1, bar = np.array([0.95, 0.90, 0.85, np.nan]), np.array([0.90, 0.90, 0.90, 0.90])
    assert fc.defined_by_bar(ri1, bar).tolist() == [False, False, True, False]
    assert fc.defined_by_floor(ri1).tolist() == [False, True, True, False]
    assert fc.FLOOR == 0.10


def test_kaplan_meier_at_years_15_and_20_by_hand():
    end = np.array([1, 2, 20, 20, 17])
    event = np.array([True, True, False, False, False])
    W = np.ones((5, 24))
    group = np.array([0, 0, 0, 0, 1])
    t = fc.km_at_years(end, event, W, group, 2, np.ones(5), fire=np.array(["F", "F", "G", "H", "H"]))
    assert t["S"][0, 0] == pytest.approx(0.5) and t["S"][0, 1] == pytest.approx(0.5)     # years 15 and 20
    assert t["points_at_risk"][0].tolist() == [2, 2] and t["fires_at_risk"][0].tolist() == [2, 2]
    assert t["points_at_risk"][1].tolist() == [1, 0] and t["fires_at_risk"][1].tolist() == [1, 0]
    assert np.isnan(t["S"][1, 1]) and t["S"][1, 0] == pytest.approx(1.0)                  # nobody at risk at 20


def test_counts_of_baseline_years():
    assert fc.count_years([2012, 2013, 2014, 2015, 2016, 2017]) == {"through_2012": 1, "in_2013_2016": 4}
    assert fc.count_years([2015, 2016, 2017]) == {"through_2012": 0, "in_2013_2016": 2}


def test_state_h4_inputs():
    d = fc.state_h4_inputs(older=np.array([True, True, True, False, True]), severity=np.array([3, 4, 2, 4, 4]),
                           forest=np.array([1.0, 0.0, 1.0, 1.0, 0.0]), fire=np.array(["F", "G", "F", "H", "G"]),
                           above=np.array([True, False, True, True, True]), observed=np.array([True, True, True, True, False]),
                           weight=np.array([2.0, 3.0, 1.0, 1.0, 5.0]))
    assert d["y"].tolist() == [1.0, 0.0] and d["w"].tolist() == [2.0, 3.0]             # older, class 3 or 4, observed at 15
    assert d["forest"].tolist() == [1.0, 0.0] and d["fire"].tolist() == ["F", "G"]
    with pytest.raises(ValueError):
        fc.state_h4_inputs(older=np.array([True]), severity=np.array([4]), forest=np.array([1.0]), fire=np.array(["F"]),
                           above=np.array([True]), observed=np.array([True]), weight=np.array([0.0]))


def test_the_archived_results_folder_is_refused():
    import result_paths
    with pytest.raises(SystemExit):
        fc.refuse_archive(result_paths.ARCHIVE)
    fc.refuse_archive(result_paths.ROOT / "data" / "results_v2")


def test_which_change_each_index_names():
    assert fc.change_of_s(5) == {-4: (-6, -5), -3: (-5, -4), -2: (-4, -3), -1: (-3, -2), 0: (-2, -1)}
    assert fc.allowed_s(5, "outside") == [-4, -3]
    assert fc.allowed_s(5, "touching") == [-4, -3, -2]
    assert fc.allowed_s(5, "all") == [-4, -3, -2, -1, 0]


def test_scale_from_toy_pre_fire_coefficients():
    pre = [0.10, 0.07, 0.05, 0.04, 0.09]
    assert fc.pre_changes(pre) == pytest.approx([-0.03, -0.02, -0.01, 0.05, -0.09])
    assert fc.scale(pre, fc.allowed_s(5, "all")) == pytest.approx(0.09)
    assert fc.scale(pre, fc.allowed_s(5, "outside")) == pytest.approx(0.03)
    assert fc.scale(pre, fc.allowed_s(5, "touching")) == pytest.approx(0.03)


def test_toy_interval_is_the_identified_set(tmp_path):
    import json
    import subprocess
    case = {"group": "toy", "panel_group": "toy", "idx": "nbr", "weighting": "ipcw", "year": 1, "target": 1,
            "num_pre": 5, "num_post": 2, "betahat": [0.10, 0.07, 0.05, 0.04, 0.09, -1.0, -0.8],
            "sigma": (np.eye(7) * 1e-6).tolist(), "m_grid": [0.0], "largest_second_difference": 0.0}
    (tmp_path / "cases.json").write_text(json.dumps([case]))
    out = {}
    for rule in ("outside", "all"):          # "all" also checks the union against HonestDiD's own function
        b, k = tmp_path / f"bounds_{rule}.csv", tmp_path / f"breakdown_{rule}.csv"
        subprocess.run(["Rscript", str(ROOT / "analysis" / "honestdid_scale.R"), str(tmp_path / "cases.json"), rule,
                        str(b), str(k), "nobreakdown"], check=True, capture_output=True)
        t = pd.read_csv(b)
        out[rule] = t[t["M"] == 1].iloc[0]
    assert out["outside"]["scale"] == pytest.approx(0.03) and out["all"]["scale"] == pytest.approx(0.09)
    assert out["outside"]["lb"] == pytest.approx(-1.03, abs=0.006) and out["outside"]["ub"] == pytest.approx(-0.97, abs=0.006)
    assert out["all"]["lb"] == pytest.approx(-1.09, abs=0.006) and out["all"]["ub"] == pytest.approx(-0.91, abs=0.006)
