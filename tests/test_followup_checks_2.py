"""analysis/followup_checks_2.py: five more exploratory checks added after the
results were seen (docs/followup_checks_2_spec.md, committed first). Written
before the code.

Hand-worked:
  a. The state over a window of summers. Fire F's bars: 0.70 for years 1 to
    5, 0.75 for 6 to 10, 0.80 for 11 to 15, 0.86 for 16 and later. Years 14,
    15 and 16 take 0.80, 0.80 and 0.86, mean 0.82. A point with indexes
    0.70, 0.90, 0.95 has mean 0.85: at or above. One with 0.80, 0.80, 0.85
    has mean 0.8167: below, though its first two summers are at their bars.
    One missing year 15 is not judged. A mean exactly at the mean bar counts
    as at or above (indexes 0.5, 0.75, 1.0 against bars 0.75 three times).
    With one summer the rule is the plain one: 0.8 against 0.8 is at the bar.
  a, equal weight per fire (added later the same morning). Bin 1 to 5:
    fire F has control-summers 0.2 and 0.9 with control weights 1 and 1,
    fire G eighteen of 0.5 with weight 1 each. With control weights (the
    common bar) 0.2 holds 1/20 of the weight, under 0.10, so the 10th
    percentile is 0.5. With equal weight per fire F's two summers hold half
    the weight, 0.25 each, so 0.2 reaches 0.10 and the bar is 0.2. Bin 6 to
    10: F has 0.2 and 0.9 with control weights 1 and 9, G the same eighteen.
    Keeping control weights within a fire, 0.2 holds 0.1 of F's half, 0.05
    in all, and the bar is 0.5; with every control-summer of a fire equal it
    holds 0.25 and the bar is 0.2. When every fire has the same total
    control weight in a bin, equal weight per fire is the common bar.
  b. Later summers. The first round's four points. A: confirming summer 4,
    later summers 5 to 9 with at-or-above yes, no, yes, no, no: 5 later
    summers, 3 below, 4 successive pairs, 1 pair below twice (8 and 9).
    B: confirming 4, later 5, 6, 7 with yes, no, yes: 3 later, 1 below, 2
    pairs, none below twice. C: no later summer. D: confirming 3, later
    observed summers 6 and 8, both below: 2 later, 2 below, 1 pair, below
    twice. With point weights 1 (A), 3 (B), 4 (C), 2 (D): the rate per later
    summer is (1x3 + 3x1 + 2x2) / (1x5 + 3x3 + 2x2) = 10/18, and the rate of
    pairs below twice (1x1 + 3x0 + 2x1) / (1x4 + 3x2 + 2x1) = 3/12.
    A's later summers 5 to 9 are 2011 to 2015. Inside 2013 to 2016: years 7,
    8, 9 (yes, no, no): 3 later, 2 below, 2 pairs, 1 below twice. B and D's
    summers are before 2013. So inside the window the rates are 2/3 and 1/2.
    By the bin of the later summer: years 1 to 5 hold A's and B's year 5,
    both above: rate 0. Years 6 to 10: below 1x3 + 3x1 + 2x2 = 10 of
    1x4 + 3x2 + 2x2 = 14.
    Fire sums: A and B in fire F, D in fire G. F: 6 below of 14; G: 4 of 4.
    Each fire once: 10/18. F twice and G not drawn: 12/28.
    The rule on controls. Bar 0.8 in every bin. Control X, summers 1 to 5,
    indexes 0.5, 0.9, 0.95, 0.6, 0.9: recovery year 2 (year 3 confirms), then
    year 4 below and year 5 above. Control Y: 0.9, 0.5, 0.9, 0.5: never two
    in a row, not recovered. Control Z: 0.9, a gap, 0.9: the next observed
    summer after year 1 is year 3, so it recovers in year 1 and year 3
    confirms.
    Shares: three recovered points with weights 1, 3, 4; the first two have
    later summers, the first with one below and a pair below twice. Weighted
    share with a later summer below, among those with later summers: 1/4;
    among all recovered: 1/8. Unweighted: 1/2 and 1/3.
  c. Fits by group. Forest points follow G = fire effect + 0.1 sev2 + 0.2
    sev3 + 0.3 sev4 exactly, shrubland points G = fire effect - 0.1 sev4
    exactly, the other covariates having no effect. Fitted separately, the
    severity-4 coefficients are 0.3 and -0.1; fitted together they are not.
  d. Distribution. Values 0.1, 0.2, 0.3, 0.4 with weights 1, 1, 2, 4: mean
    2.5 / 8 = 0.3125; cumulative weight shares 0.125, 0.25, 0.5, 1, so the
    10th percentile is 0.1, the 25th 0.2, the median 0.3, the 75th 0.4 (the
    project's rule: the smallest value whose cumulative share reaches q).
    Against bars 0.25, 0.25, 0.25, 0.45 the share below the bar is
    (1 + 1 + 4) / 8 = 0.75.
    Cutoff for a size. Values 0.5, 0.1, 0.3, missing, 0.2, 0.4 and size 3:
    the third smallest is 0.3, and three points are at or below it. Values
    0.1, 0.2, 0.2, 0.2, 0.5 and size 2: the second smallest is 0.2, and four
    points are at or below it (ties are all in). A size above the number of
    values is an error.
    Bins. Four equally weighted values 0.1 to 0.4 in two bins: the edge is
    the weighted median, 0.2, and a value at the edge is in the lower bin.
    Matching. Forest: weight 3 in bin 0 and 1 in bin 1. Shrubland: 1 and 1.
    Pooled shares: 4/6 and 2/6. Forest's factors are (2/3)/(3/4) = 8/9 and
    (1/3)/(1/4) = 4/3: weights 8/3 and 4/3 (sum still 4). Shrubland's are
    4/3 and 2/3: weights 4/3 and 2/3 (sum still 2). Both groups now have 2/3
    of their weight in bin 0. With value 0.2 in bin 0 and 0.6 in bin 1, the
    weighted means were 0.3 and 0.4 and are now both 0.3333. A third bin
    with a forest point only has no counterpart: the point is dropped and
    the factors above do not change. Effective number of points for weights
    8/3 and 4/3: 16 / (80/9) = 1.8.
  e. A gap of 0.01 in NBR at a point with baseline 0.2 and trend 0.8 is
    0.01 / 0.16 = 0.0625 on the index scale. Corrected Landsat 7 minus 8 =
    +0.0625 on the index scale makes a step of -0.0625 at the switch: against
    a drop of -0.25 it explains 0.25 of it; a gap of -0.0625 works against
    the drop (-0.25). Baselines 0.2 and 0.5 with trends 1.0 and 0.5 give 5
    and 4 index units per NBR unit; weighted 1 and 3, k = 17/4 = 4.25. A
    MODIS step of -0.02 with k = 5 moves the index by -0.10: 0.4 of a -0.25
    drop; the gap needed for the whole drop is 0.25 / 5 = 0.05. The gap
    after correction with the line 0.02 + 0.98 x Landsat 7: 0.30 against
    0.31 gives 0.314 - 0.31 = 0.004.
    Refit pairs. Landsat 7 and 8 summers 2016 to 2019 at one control point:
    the pairs through 2018 are three; 2017 has 0.30 and 0.32, so D = -0.02
    and M = 0.31. Pairs lying exactly on D = 0.01 + 0.05 M give the map
    c = -0.01 / 1.025 = -0.0097561 and d = 0.975 / 1.025 = 0.9512195.
    The build option. A line file calibration/nbr_l7_to_l8_2013_2018.csv
    builds into data/warehouse_nbrline-2013-2018.duckdb and can never
    replace the main warehouse.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
sys.path.insert(0, str(ROOT / "extract"))
import followup_checks as fc  # noqa: E402
import followup_checks_2 as f2  # noqa: E402
import run_sql  # noqa: E402


# ------------------------------------------------------------------------ a

def _bars():
    rows = []
    for fire, taus in (("F", (0.70, 0.75, 0.80, 0.86)), ("G", (0.60, 0.65, 0.70, 0.76))):
        for b, tau in zip(("1-5", "6-10", "11-15", "16+"), taus):
            rows.append({"event_id": fire, "idx": "nbr", "bin": b, "tau_pooled": tau})
    return pd.DataFrame(rows)


def test_each_summer_takes_the_bar_of_its_own_bin():
    bars = f2.bars_for_years(_bars(), np.array(["F", "G", "F"]), (14, 15, 16))
    assert bars.tolist() == [[0.80, 0.80, 0.86], [0.70, 0.70, 0.76], [0.80, 0.80, 0.86]]
    assert f2.bars_for_years(_bars(), np.array(["F"]), (15,)).tolist() == [[0.80]]
    assert f2.bars_for_years(_bars(), np.array(["G"]), (5, 6)).tolist() == [[0.60, 0.65]]


def test_state_over_three_summers_by_hand():
    ri = np.array([[0.70, 0.90, 0.95], [0.80, 0.80, 0.85], [0.90, np.nan, 0.90]])
    bars = np.tile([0.80, 0.80, 0.86], (3, 1))
    judged, above = f2.window_state(ri, bars)
    assert judged.tolist() == [True, True, False]
    assert above.tolist() == [True, False, False]


def test_a_mean_exactly_at_the_mean_bar_counts_and_one_summer_is_the_plain_rule():
    judged, above = f2.window_state(np.array([[0.5, 0.75, 1.0]]), np.array([[0.75, 0.75, 0.75]]))
    assert judged.tolist() == [True] and above.tolist() == [True]
    judged, above = f2.window_state(np.array([[0.8], [0.79], [np.nan]]), np.array([[0.8], [0.8], [0.8]]))
    assert judged.tolist() == [True, True, False] and above.tolist() == [True, False, False]


def _two_fires(f_weights_6_10):
    rows = []
    for b, fw in (("1-5", (1.0, 1.0)), ("6-10", f_weights_6_10)):
        lo = 1 if b == "1-5" else 6
        rows += [{"event_id": "F", "point_id": f"F{i}", "rel_year": lo, "ri_nbr": v, "weight": w}
                 for i, (v, w) in enumerate(zip((0.2, 0.9), fw))]
        rows += [{"event_id": "G", "point_id": f"G{i}", "rel_year": lo, "ri_nbr": 0.5, "weight": 1.0} for i in range(18)]
    return pd.DataFrame(rows)


def test_equal_weight_per_fire_by_hand():
    c = _two_fires((1.0, 9.0))
    within = f2.equal_fire_thresholds(c, "nbr", ["F", "G"], within="control weights").drop_duplicates("bin").set_index("bin")
    equal = f2.equal_fire_thresholds(c, "nbr", ["F", "G"], within="equal").drop_duplicates("bin").set_index("bin")
    import robustness as rb
    common = rb.common_thresholds(c, "nbr", ["F", "G"]).drop_duplicates("bin").set_index("bin")
    assert common.loc["1-5", "tau_pooled"] == 0.5 and common.loc["6-10", "tau_pooled"] == 0.5
    assert within.loc["1-5", "tau_pooled"] == 0.2 and within.loc["6-10", "tau_pooled"] == 0.5
    assert equal.loc["1-5", "tau_pooled"] == 0.2 and equal.loc["6-10", "tau_pooled"] == 0.2
    full = f2.equal_fire_thresholds(c, "nbr", ["F", "G"])
    assert set(full["event_id"]) == {"F", "G"} and len(full) == 4 and set(full["idx"]) == {"nbr"}


def test_equal_weight_per_fire_is_the_common_bar_when_fires_weigh_the_same():
    c = pd.DataFrame({"event_id": ["F", "F", "G", "G"], "point_id": ["a", "b", "c", "d"], "rel_year": [2] * 4,
                      "ri_nbr": [0.2, 0.9, 0.5, 0.6], "weight": [1.0, 1.0, 1.0, 1.0]})
    import robustness as rb
    common = rb.common_thresholds(c, "nbr", ["F", "G"])
    for how in ("control weights", "equal"):
        assert f2.equal_fire_thresholds(c, "nbr", ["F", "G"], within=how)["tau_pooled"].tolist() == common["tau_pooled"].tolist()
    with pytest.raises(ValueError):
        f2.equal_fire_thresholds(c, "nbr", ["F", "G"], within="other")


# ------------------------------------------------------------------------ b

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


WEIGHT = pd.Series({"A": 1.0, "B": 3.0, "C": 4.0, "D": 2.0})
FIRE = pd.Series({"A": "F", "B": "F", "C": "F", "D": "G"})


def test_later_summers_counted_by_hand():
    obs, confirm = _observed()
    later = f2.later_summers(obs, confirm)
    c = f2.later_counts(later, confirm.index).set_index("point_id")
    assert c.loc["A", ["n_later", "n_below", "n_pairs", "n_pairs_below"]].tolist() == [5, 3, 4, 1]
    assert c.loc["B", ["n_later", "n_below", "n_pairs", "n_pairs_below"]].tolist() == [3, 1, 2, 0]
    assert c.loc["C", ["n_later", "n_below", "n_pairs", "n_pairs_below"]].tolist() == [0, 0, 0, 0]
    assert c.loc["D", ["n_later", "n_below", "n_pairs", "n_pairs_below"]].tolist() == [2, 2, 1, 1]


def test_the_counts_agree_with_the_first_rounds_flags():
    obs, confirm = _observed()
    c = f2.later_counts(f2.later_summers(obs, confirm), confirm.index).set_index("point_id")
    flags = fc.fall_back_flags(obs, confirm).set_index("point_id")
    assert (c["n_later"] == flags["n_later"]).all() and (c["n_pairs"] == flags["n_pairs"]).all()
    assert ((c["n_below"] > 0) == flags["any_below"]).all()
    assert ((c["n_pairs_below"] > 0) == flags["two_in_a_row"]).all()


def test_rate_per_later_summer_by_hand():
    obs, confirm = _observed()
    later = f2.later_summers(obs, confirm)
    r = f2.rates(later, WEIGHT)
    assert r["rate_below"] == pytest.approx(10 / 18) and r["rate_two_in_a_row"] == pytest.approx(3 / 12)
    assert (r["later_summers"], r["pairs"]) == (10, 7)


def test_rates_inside_and_outside_a_window_of_years():
    obs, confirm = _observed()
    later = f2.later_summers(obs, confirm)
    single, pair = f2.window_masks(later, (2013, 2016))
    r = f2.rates(later, WEIGHT, single, pair)
    assert r["rate_below"] == pytest.approx(2 / 3) and r["rate_two_in_a_row"] == pytest.approx(1 / 2)
    assert (r["later_summers"], r["pairs"]) == (3, 2)
    single, pair = f2.window_masks(later, (2013, 2016), outside=True)
    r = f2.rates(later, WEIGHT, single, pair)
    # outside: A's years 5 and 6 (one below, one pair, not below twice), all of B and D
    assert r["rate_below"] == pytest.approx((1 * 1 + 3 * 1 + 2 * 2) / (1 * 2 + 3 * 3 + 2 * 2))
    assert r["rate_two_in_a_row"] == pytest.approx((2 * 1) / (1 * 1 + 3 * 2 + 2 * 1))


def test_rate_by_the_bin_of_the_later_summer():
    obs, confirm = _observed()
    later = f2.later_summers(obs, confirm)
    by_bin = f2.rates_by_bin(later, WEIGHT).set_index("bin")
    assert by_bin.loc["1-5", "rate_below"] == pytest.approx(0.0) and by_bin.loc["1-5", "later_summers"] == 2
    assert by_bin.loc["6-10", "rate_below"] == pytest.approx(10 / 14) and by_bin.loc["6-10", "later_summers"] == 8


def test_rates_from_fire_sums_and_under_a_draw():
    obs, confirm = _observed()
    later = f2.later_summers(obs, confirm)
    sums = f2.rate_sums(later, WEIGHT, FIRE)
    once = f2.rates_from_sums(sums, pd.Series({"F": 1, "G": 1}))
    assert once["rate_below"] == pytest.approx(10 / 18) and once["rate_two_in_a_row"] == pytest.approx(3 / 12)
    drawn = f2.rates_from_sums(sums, pd.Series({"F": 2}))
    assert drawn["rate_below"] == pytest.approx(12 / 28)


def _controls():
    points = pd.DataFrame({"point_id": ["X", "Y", "Z"], "event_id": ["F"] * 3, "fire_group": ["older"] * 3,
                           "natural_end_reason": [None] * 3})
    rows = []
    for year, ri in enumerate([0.5, 0.9, 0.95, 0.6, 0.9], start=1):
        rows.append(("X", "F", year, True, True, ri))
    for year, ri in enumerate([0.9, 0.5, 0.9, 0.5], start=1):
        rows.append(("Y", "F", year, True, True, ri))
    rows += [("Z", "F", 1, True, True, 0.9), ("Z", "F", 2, False, True, np.nan), ("Z", "F", 3, True, True, 0.9)]
    summers = pd.DataFrame(rows, columns=["point_id", "event_id", "rel_year", "valid", "is_natural", "ri_nbr"])
    thresholds = pd.DataFrame({"event_id": ["F"] * 4, "idx": ["nbr"] * 4, "bin": ["1-5", "6-10", "11-15", "16+"],
                               "tau_pooled": [0.8] * 4})
    return points, summers, thresholds


def test_the_registered_rule_run_on_control_points():
    points, summers, thresholds = _controls()
    rec = f2.rule_on_points(points, summers, thresholds).set_index("point_id")
    assert rec.loc["X", "recovered"] and rec.loc["X", "recovery_upper"] == 2
    assert not rec.loc["Y", "recovered"]
    assert rec.loc["Z", "recovered"] and rec.loc["Z", "recovery_upper"] == 1
    obs = f2.observed_summers(summers, thresholds)
    assert obs[obs["point_id"] == "Z"]["rel_year"].tolist() == [1, 3]          # the gap is not an observed summer
    assert obs[obs["point_id"] == "X"]["above"].tolist() == [False, True, True, False, True]
    confirm = f2.confirming_summers(obs, rec["recovery_upper"][rec["recovered"]])
    assert confirm.to_dict() == {"X": 3, "Z": 3}
    c = f2.later_counts(f2.later_summers(obs, confirm), confirm.index).set_index("point_id")
    assert c.loc["X", ["n_later", "n_below", "n_pairs", "n_pairs_below"]].tolist() == [2, 1, 1, 0]
    assert c.loc["Z", "n_later"] == 0


def test_fall_back_shares_weighted_and_unweighted():
    counts = pd.DataFrame({"point_id": ["p", "q", "r"], "n_later": [2, 1, 0], "n_below": [1, 0, 0],
                           "n_pairs": [1, 0, 0], "n_pairs_below": [1, 0, 0]})
    row = f2.share_row(counts, pd.Series({"p": 1.0, "q": 3.0, "r": 4.0}), pd.Series({"p": "F", "q": "F", "r": "G"}))
    assert (row["recovered_points"], row["points_with_a_later_summer"], row["fires"]) == (3, 2, 2)
    assert row["share_any_below"] == pytest.approx(0.25) and row["share_any_below_of_all_recovered"] == pytest.approx(0.125)
    assert row["share_any_below_unweighted"] == pytest.approx(0.5)
    assert row["share_any_below_of_all_recovered_unweighted"] == pytest.approx(1 / 3)
    assert row["points_with_two_later_in_a_row"] == 1 and row["share_two_in_a_row"] == pytest.approx(1.0)
    assert row["share_two_in_a_row_of_all_recovered"] == pytest.approx(0.125)
    assert row["median_later_summers"] == pytest.approx(1.5)


# ------------------------------------------------------------------------ c

def _stage1_frame():
    rng = np.random.default_rng(0)                       # covariate values only; the outcome is exact
    rows = []
    for veg, fires, sev_effect in (("forest", ("F1", "F2"), {1: 0.0, 2: 0.1, 3: 0.2, 4: 0.3}),
                                   ("shrubland", ("S1", "S2"), {1: 0.0, 2: 0.0, 3: 0.0, 4: -0.1})):
        for k, fire in enumerate(fires):
            for i in range(16):
                sev = 1 + i % 4
                rows.append({"point_id": f"{fire}_{i}", "event_id": fire, "veg_group": veg, "cluster_id": fire,
                             "severity_class": sev, "slope_deg": rng.uniform(0, 30), "northness": rng.uniform(-1, 1),
                             "elevation_m": rng.uniform(200, 2000), "dist_to_edge_m": rng.uniform(0, 3000),
                             "baseline_ndvi": rng.uniform(0.2, 0.8), "weight": 1.0 + (i % 3),
                             "g": 0.4 + 0.05 * k + sev_effect[sev]})
    return pd.DataFrame(rows)


def test_fits_by_group_recover_each_groups_own_coefficients():
    df = _stage1_frame()
    by = {veg: f2.group_fit(sub, "g") for veg, sub in f2.group_frames(df)}
    assert set(by) == {"forest", "shrubland"}
    assert by["forest"]["sev4"] == pytest.approx(0.3, abs=1e-9) and by["forest"]["sev2"] == pytest.approx(0.1, abs=1e-9)
    assert by["forest"]["sev3"] == pytest.approx(0.2, abs=1e-9)
    assert by["shrubland"]["sev4"] == pytest.approx(-0.1, abs=1e-9)
    assert by["shrubland"]["slope"] == pytest.approx(0.0, abs=1e-9)
    together = f2.group_fit(df, "g")
    assert abs(together["sev4"] - 0.3) > 0.05 and abs(together["sev4"] + 0.1) > 0.05


def test_a_groups_frame_holds_only_its_own_fires():
    df = _stage1_frame()
    frames = dict(f2.group_frames(df))
    assert set(frames["forest"]["event_id"]) == {"F1", "F2"} and set(frames["shrubland"]["event_id"]) == {"S1", "S2"}
    assert frames["forest"].index.tolist() == list(range(32))


# ------------------------------------------------------------------------ d

def test_distribution_row_by_hand():
    row = f2.distribution_row([0.1, 0.2, 0.3, 0.4], [1, 1, 2, 4], bar=[0.25, 0.25, 0.25, 0.45])
    assert row["mean"] == pytest.approx(0.3125)
    assert (row["p10"], row["p25"], row["p50"], row["p75"]) == (0.1, 0.2, 0.3, 0.4)
    assert row["share_below_bar"] == pytest.approx(0.75) and row["points"] == 4


def test_cutoff_for_a_sample_size():
    cutoff, mask = f2.cutoff_for_size([0.5, 0.1, 0.3, np.nan, 0.2, 0.4], 3)
    assert cutoff == 0.3 and mask.tolist() == [False, True, True, False, True, False]
    cutoff, mask = f2.cutoff_for_size([0.1, 0.2, 0.2, 0.2, 0.5], 2)
    assert cutoff == 0.2 and mask.sum() == 4
    with pytest.raises(ValueError):
        f2.cutoff_for_size([0.1, np.nan], 2)


def test_bins_from_weighted_quantiles():
    edges = f2.bin_edges([0.1, 0.2, 0.3, 0.4], [1, 1, 1, 1], 2)
    assert edges.tolist() == [0.2]
    assert f2.bin_index([0.1, 0.2, 0.3, 0.4], edges).tolist() == [0, 0, 1, 1]


def test_matching_weights_by_hand():
    w = np.array([3.0, 1.0, 1.0, 1.0])
    forest = np.array([1, 1, 0, 0])
    bins = np.array([0, 1, 0, 1])
    new, kept = f2.match_weights(w, forest, bins)
    assert kept.all()
    assert new.tolist() == pytest.approx([8 / 3, 4 / 3, 4 / 3, 2 / 3])
    assert new[forest == 1].sum() == pytest.approx(4.0) and new[forest == 0].sum() == pytest.approx(2.0)
    x = np.array([0.2, 0.6, 0.2, 0.6])
    before = [np.average(x[forest == g], weights=w[forest == g]) for g in (1, 0)]
    after = [np.average(x[forest == g], weights=new[forest == g]) for g in (1, 0)]
    assert before == pytest.approx([0.3, 0.4]) and after == pytest.approx([1 / 3, 1 / 3])
    assert f2.effective_points(new[forest == 1]) == pytest.approx(1.8)


def test_a_bin_with_one_group_only_is_dropped():
    w = np.array([3.0, 1.0, 1.0, 1.0, 2.0])
    forest = np.array([1, 1, 0, 0, 1])
    bins = np.array([0, 1, 0, 1, 2])
    new, kept = f2.match_weights(w, forest, bins)
    assert kept.tolist() == [True, True, True, True, False]
    assert new[:4].tolist() == pytest.approx([8 / 3, 4 / 3, 4 / 3, 2 / 3]) and new[4] == 0.0


# ------------------------------------------------------------------------ e

def test_a_gap_on_the_index_scale_and_its_share_of_the_drop():
    assert f2.ri_gap(0.01, 0.2, 0.8) == pytest.approx(0.0625)
    assert f2.share_of_drop(0.0625, -0.25) == pytest.approx(0.25)
    assert f2.share_of_drop(-0.0625, -0.25) == pytest.approx(-0.25)
    assert f2.corrected_gap(0.30, 0.31, 0.02, 0.98) == pytest.approx(0.004)


def test_index_units_per_nbr_unit_and_the_modis_step():
    k = f2.ri_per_nbr([0.2, 0.5], [1.0, 0.5], [1.0, 3.0])
    assert k == pytest.approx(4.25)
    assert f2.step_share(-0.02, 5.0, -0.25) == pytest.approx(0.4)
    assert f2.step_share(0.02, 5.0, -0.25) == pytest.approx(-0.4)
    assert f2.needed_gap(-0.25, 5.0) == pytest.approx(0.05)


def _pair_inputs():
    points = pd.DataFrame({"point_id": ["p"], "event_id": ["F"], "is_control": [True], "reburn_year": [np.nan],
                           "mgmt_year": [np.nan], "prev_fire_year": [np.nan]})
    fires = pd.DataFrame({"event_id": ["F"], "veg_group": ["forest"], "cluster_id": [1], "ignition_year": [2005]})

    def values(summers, l7, l8):
        rows = []
        for s, a, b in zip(summers, l7, l8):
            rows.append({"point_id": "p", "sensor": "L7", "summer": s, "clear": 4, "nbr_raw": a, "ndvi_raw": 0.5, "ndvi_ols": 0.5})
            rows.append({"point_id": "p", "sensor": "L8", "summer": s, "clear": 4, "nbr_raw": b, "ndvi_raw": 0.5, "ndvi_ols": 0.5})
        return pd.DataFrame(rows)
    return points, fires, values


def test_refit_pairs_run_through_2018_only():
    points, fires, values = _pair_inputs()
    first = values([2016], [0.40], [0.41])
    window = values([2017, 2018, 2019], [0.30, 0.20, 0.10], [0.32, 0.21, 0.12])
    pairs = f2.refit_pairs(first, window, points, fires)
    assert sorted(pairs["summer"]) == [2016, 2017, 2018]
    row = pairs[pairs["summer"] == 2017].iloc[0]
    assert row["d"] == pytest.approx(-0.02) and row["m"] == pytest.approx(0.31)


def test_the_refitted_line_and_its_map_by_hand():
    m = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    d = 0.01 + 0.05 * m
    pairs = pd.DataFrame({"l7": m + d / 2, "l8": m - d / 2, "d": d, "m": m, "summer": [2013, 2014, 2016, 2017, 2018]})
    row = f2.line_row(pairs)
    assert row["line_a"] == pytest.approx(0.01) and row["line_b"] == pytest.approx(0.05)
    assert row["intercept"] == pytest.approx(-0.01 / 1.025) and row["slope"] == pytest.approx(0.975 / 1.025)
    assert (row["last_summer"], row["n_pairs"], row["summers"]) == (2012, 5, "2013-2018")


def test_a_line_file_builds_elsewhere_and_never_replaces_the_main_warehouse():
    line = ROOT / "calibration" / "nbr_l7_to_l8_2013_2018.csv"
    assert run_sql.output_path(0.10, None, nbr_line=line) == ROOT / "data" / "warehouse_nbrline-2013-2018.duckdb"
    assert run_sql.output_path(0.10, None, nbr_line=ROOT / "calibration" / "other.csv") == ROOT / "data" / "warehouse_nbrline-other.duckdb"
    assert run_sql.output_path(0.10, None) == run_sql.WAREHOUSE
    with pytest.raises(SystemExit):
        run_sql.output_path(0.10, run_sql.WAREHOUSE, nbr_line=line)


def test_the_build_loads_the_named_line(tmp_path):
    path = tmp_path / "line.csv"
    pd.DataFrame([{"intercept": 0.01, "slope": 0.95, "last_summer": 2012, "line_a": 0.0, "line_b": 0.0, "n_pairs": 5,
                   "summers": "2013-2018"}]).to_csv(path, index=False)
    assert run_sql.read_calibration(path) == (0.01, 0.95)
    con = duckdb.connect()
    run_sql.load_nbr_calibration(con, path=path)
    assert con.execute("SELECT intercept, slope, last_summer, switch_on FROM raw_nbr_calibration").fetchall() == [(0.01, 0.95, 2012, True)]
