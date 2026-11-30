"""Thresholds by years-since-fire bin (decided before any analysis result),
each fire shrunk toward its own vegetation group's pool (decided after the
methods check of the warehouse rules).

For each fire and bin (1-5, 6-10, 11-15, 16+): tau_f = weighted 10th
percentile of the fire's control RI in that bin; SE_f from the block
bootstrap (seed 42); tau_pool[g] = weighted 10th percentile of the control RI
of the listed fires of vegetation group g (forest or shrubland) in the bin;
sigma2_between = sum of (tau_f - its group's mean tau_f)^2 / (n - 2) minus
mean SE_f^2, floored at 0, one value per bin shared by both groups (n - 1
when the bin has one group); tau_pooled = w tau_f + (1 - w) tau_pool[g] with
w = sigma2_between / (sigma2_between + SE_f^2).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
import recovery_models  # noqa: E402
from recovery_models import binned_thresholds, year_bin  # noqa: E402


# Each made-up fire's vegetation group.
VEG = {"A": "forest", "B": "forest", "E": "forest", "F1": "forest", "F2": "forest",
       "C": "shrubland", "D": "shrubland", "S1": "shrubland", "S2": "shrubland"}


def controls(event_id, rel_year, values, weights=None, first=0):
    """One control-summer per value. Control i is point '<fire>_c<i>', alone in
    its own block; listing the same controls at another rel_year adds their
    summers there. ri_ndvi copies ri_nbr; veg_group comes from VEG."""
    weights = weights if weights is not None else [1.0] * len(values)
    ids = [f"{event_id}_c{i}" for i in range(first, first + len(values))]
    return pd.DataFrame({"event_id": event_id, "veg_group": VEG[event_id], "point_id": ids,
                         "rel_year": rel_year, "ri_nbr": values, "ri_ndvi": values,
                         "weight": weights, "block": ids})


def table(*parts):
    return pd.concat(parts, ignore_index=True)


def row(out, event_id, bin_, idx="nbr"):
    hit = out[(out["event_id"] == event_id) & (out["bin"] == bin_) & (out["idx"] == idx)]
    assert len(hit) == 1, f"expected one row for {event_id} {bin_} {idx}, got {len(hit)}"
    return hit.iloc[0]


def test_year_bin_assignment():
    got = list(year_bin([1, 5, 6, 10, 11, 15, 16, 24, 0, -1, -6]))
    assert got == ["1-5", "1-5", "6-10", "6-10", "11-15", "11-15", "16+", "16+", None, None, None]


# Fire A's 4 controls carry weights 1, 0.8, 10 and 8.2 (shares 0.05, 0.04, 0.50, 0.41).
A_WEIGHTS = [1.0, 0.8, 10.0, 8.2]
ONLY_BIN = table(
    controls("A", 2, [0.5, 0.6, 0.7, 0.8], A_WEIGHTS),   # bin 1-5
    controls("A", 7, [0.2, 0.3, 0.4, 0.9], A_WEIGHTS),   # bin 6-10
    controls("A", -1, [0.1, 0.1, 0.1, 0.1], A_WEIGHTS),  # pre-fire: in no bin
    controls("B", 2, [0.9] * 4),
    controls("B", 7, [0.9] * 4),
)


def test_weighted_10th_percentile_uses_only_that_bins_control_years():
    out = binned_thresholds(ONLY_BIN, ["A", "B"])
    # Bin 1-5: cumulative shares 0.05, 0.09, 0.59, 1 -> first to reach 0.10 is 0.7.
    # (Unweighted it would be 0.5; mixing in bin 6-10's summers would give 0.4.)
    a15 = row(out, "A", "1-5")
    assert a15["tau_f"] == pytest.approx(0.7)
    assert (a15["n_controls"], a15["n_control_years"]) == (4, 4)
    # Bin 6-10: shares 0.05, 0.09, 0.59 -> 0.4. The pre-fire 0.1s count nowhere.
    assert row(out, "A", "6-10")["tau_f"] == pytest.approx(0.4)
    assert set(out["idx"]) == {"nbr", "ndvi"}
    assert list(out.columns) == ["event_id", "veg_group", "idx", "bin", "n_controls",
                                 "n_control_years", "tau_f", "se_f", "w_f", "tau_pool",
                                 "sigma2_between", "tau_pooled"]


def test_se_is_sd_of_the_bins_bootstrap_draws(monkeypatch):
    # A stand-in bootstrap records what it is given and returns the draws
    # -0.1, 0, 0.1, whose SD with n - 1 is exactly 0.1 (with n: 0.0816).
    calls = []

    def fake_bootstrap(values, weights, blocks, q, n_draws, seed):
        calls.append({"values": list(values), "weights": list(weights),
                      "blocks": list(blocks), "q": q, "n_draws": n_draws, "seed": seed})
        return np.array([-0.1, 0.0, 0.1])

    monkeypatch.setattr(recovery_models, "block_bootstrap_quantile", fake_bootstrap)
    out = binned_thresholds(ONLY_BIN, ["A", "B"])
    assert row(out, "A", "1-5")["se_f"] == pytest.approx(0.1, abs=1e-15)
    # One call per index, bin and fire (2 x 2 x 2); the first is NBR, bin 1-5,
    # fire A: exactly that bin's 4 control-summers with their weights and
    # blocks (not the pre-fire 0.1s or bin 6-10), 1,000 draws, seed 42.
    assert len(calls) == 8
    assert calls[0] == {"values": [0.5, 0.6, 0.7, 0.8], "weights": A_WEIGHTS,
                        "blocks": ["A_c0", "A_c1", "A_c2", "A_c3"], "q": 0.10,
                        "n_draws": 1000, "seed": 42}


# A and B are forest, C shrubland. Bin 1-5: own thresholds 0.60, 0.62 (forest)
# and 0.61 (shrub) with wide bootstrap SEs, so sigma2_between floors at 0.
# Bin 6-10: every control of a fire has the same RI, so SE_f = 0, w_f = 1 and
# each fire keeps its own threshold. Bin 11-15: fires A and B only. E (forest,
# bin 6-10) is never listed except where a test says so.
SPREAD = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]
POOLING = table(
    controls("A", 2, [0.60] + SPREAD), controls("B", 2, [0.62] + SPREAD),
    controls("C", 2, [0.61] + SPREAD),
    controls("A", 7, [0.5] * 10), controls("B", 7, [0.7] * 10), controls("C", 7, [0.9] * 10),
    controls("E", 7, [1.1] * 10),
    controls("A", 12, [0.8] * 10), controls("B", 12, [0.9] * 10),
)


def test_floor_at_zero_gives_each_fire_its_groups_pool():
    out = binned_thresholds(POOLING, ["A", "B", "C"])
    rows = out[(out["bin"] == "1-5") & (out["idx"] == "nbr")].sort_values("event_id")
    np.testing.assert_allclose(rows["tau_f"], [0.60, 0.62, 0.61], rtol=0, atol=1e-12)
    assert (rows["se_f"] > 0.05).all()
    # (0.01^2 + 0.01^2 + 0) / (3 - 2) = 0.0002, below mean SE^2 (> 0.0025): 0.
    assert rows["sigma2_between"].tolist() == [0.0] * 3
    assert rows["w_f"].tolist() == [0.0] * 3
    # Forest pool: 20 equal summers 0.60, 0.62, 1.0, ... -> the second reaches a
    # share of 0.10, so 0.62. Shrub pool: C alone, 0.61.
    np.testing.assert_allclose(rows["tau_pool"], [0.62, 0.62, 0.61], rtol=0, atol=1e-15)
    np.testing.assert_allclose(rows["tau_pooled"], [0.62, 0.62, 0.61], rtol=0, atol=1e-15)


def test_zero_se_keeps_own_threshold_and_pooling_is_per_bin():
    out = binned_thresholds(POOLING, ["A", "B", "C"])
    rows = out[(out["bin"] == "6-10") & (out["idx"] == "nbr")].sort_values("event_id")
    np.testing.assert_allclose(rows["tau_f"], [0.5, 0.7, 0.9], rtol=0, atol=1e-15)
    # SD of 1,000 identical draws: 0 up to rounding in the mean (about 1e-16).
    np.testing.assert_allclose(rows["se_f"], [0.0, 0.0, 0.0], rtol=0, atol=1e-15)
    # Forest mean 0.6: ((0.5 - 0.6)^2 + (0.7 - 0.6)^2 + C alone 0) / (3 - 2) = 0.02;
    # mean SE^2 = 0.
    np.testing.assert_allclose(rows["sigma2_between"], 0.02, rtol=0, atol=1e-15)
    np.testing.assert_allclose(rows["w_f"], 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(rows["tau_pooled"], [0.5, 0.7, 0.9], rtol=0, atol=1e-15)
    # Forest pool (A and B: 10 of 20 summers at 0.5) 0.5; shrub pool (C) 0.9.
    np.testing.assert_allclose(rows["tau_pool"], [0.5, 0.5, 0.9], rtol=0, atol=1e-15)


# Bin 6-10, equal weights, 10 controls per fire:
#   forest F1: 0.90, 0.92 and eight 1.0 -> tau_f 0.90;  F2: 0.94 and nine 1.0 -> 0.94
#   shrub  S1: 0.60, 0.65 and eight 1.0 -> tau_f 0.60;  S2: 0.70 and nine 1.0 -> 0.70
# Pools: forest 0.90, 0.92, 0.94, 1.0, ... -> the second of 20 reaches 0.10: 0.92;
# shrub 0.60, 0.65, 0.70, 1.0, ... -> 0.65.
# Bin 11-15, forest only: F1 all 0.80, F2 all 0.90.
GROUPS_BY_HAND = table(
    controls("F1", 7, [0.90, 0.92] + [1.0] * 8), controls("F2", 7, [0.94] + [1.0] * 9),
    controls("S1", 7, [0.60, 0.65] + [1.0] * 8), controls("S2", 7, [0.70] + [1.0] * 9),
    controls("F1", 12, [0.80] * 10), controls("F2", 12, [0.90] * 10),
)


def se_003(monkeypatch):
    """A stand-in bootstrap whose draws -0.03, 0, 0.03 give every fire SE_f = 0.03."""
    monkeypatch.setattr(recovery_models, "block_bootstrap_quantile",
                        lambda *_: np.array([-0.03, 0.0, 0.03]))


def test_pooling_by_hand_two_groups(monkeypatch):
    se_003(monkeypatch)
    out = binned_thresholds(GROUPS_BY_HAND, ["F1", "F2", "S1", "S2"])
    b6 = out[(out["bin"] == "6-10") & (out["idx"] == "nbr")].set_index("event_id")
    b6 = b6.loc[["F1", "F2", "S1", "S2"]]
    np.testing.assert_allclose(b6["tau_f"], [0.90, 0.94, 0.60, 0.70], rtol=0, atol=1e-12)
    np.testing.assert_allclose(b6["tau_pool"], [0.92, 0.92, 0.65, 0.65], rtol=0, atol=1e-12)
    # (0.02^2 + 0.02^2 + 0.05^2 + 0.05^2) / (4 - 2) - 0.03^2 = 0.0029 - 0.0009 = 0.0020;
    # w = 0.0020 / 0.0029 = 0.68966; F1: 0.68966 x 0.90 + 0.31034 x 0.92 = 0.90621,
    # F2 0.93379; S1: 0.68966 x 0.60 + 0.31034 x 0.65 = 0.61552, S2 0.68448.
    np.testing.assert_allclose(b6["sigma2_between"], 0.0020, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b6["w_f"], 0.68965517, rtol=0, atol=1e-8)
    np.testing.assert_allclose(b6["tau_pooled"], [0.90620690, 0.93379310, 0.61551724, 0.68448276],
                               rtol=0, atol=1e-8)


def test_one_group_bin_uses_n_minus_1(monkeypatch):
    se_003(monkeypatch)
    out = binned_thresholds(GROUPS_BY_HAND, ["F1", "F2", "S1", "S2"])
    b11 = out[(out["bin"] == "11-15") & (out["idx"] == "nbr")].sort_values("event_id")
    assert b11["event_id"].tolist() == ["F1", "F2"]
    # variance(0.80, 0.90; n - 1) = 0.005, minus 0.0009 -> 0.0041;
    # w = 0.0041 / 0.0050 = 0.82; forest pool 0.80 (10 of 20 summers);
    # F1 0.80, F2 0.82 x 0.90 + 0.18 x 0.80 = 0.882.
    np.testing.assert_allclose(b11["sigma2_between"], 0.0041, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b11["w_f"], 0.82, rtol=0, atol=1e-8)
    np.testing.assert_allclose(b11["tau_pool"], 0.80, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b11["tau_pooled"], [0.80, 0.882], rtol=0, atol=1e-8)


def test_fire_with_no_control_years_in_a_bin_gets_no_row():
    out = binned_thresholds(POOLING, ["A", "B", "C"])
    in_11_15 = out[(out["bin"] == "11-15") & (out["idx"] == "nbr")]
    assert sorted(in_11_15["event_id"]) == ["A", "B"]
    assert not (out["bin"] == "16+").any()
    # variance(0.8, 0.9; n - 1) = 0.005, SEs 0: each keeps its own value.
    np.testing.assert_allclose(in_11_15["sigma2_between"], 0.005, rtol=0, atol=1e-15)


def test_only_listed_fires_count():
    out = binned_thresholds(POOLING, ["A", "B"])
    assert set(out["event_id"]) == {"A", "B"}
    rows = out[(out["bin"] == "6-10") & (out["idx"] == "nbr")]
    # Forest only: variance(0.5, 0.7; n - 1) = 0.02. Had the unlisted forest
    # fire E (1.1) counted, it would be variance(0.5, 0.7, 1.1) = 0.0933.
    np.testing.assert_allclose(rows["sigma2_between"], 0.02, rtol=0, atol=1e-15)


def test_a_fire_listed_twice_counts_twice():
    # Bootstrap samples of clusters can draw a fire twice. D has 1 control at
    # 0.3, C has 10 at 0.9, all weight 1, all in bin 6-10, both shrubland.
    data = table(controls("D", 7, [0.3]), controls("C", 7, [0.9] * 10))
    once = binned_thresholds(data, ["D", "C"])
    twice = binned_thresholds(data, ["D", "D", "C"])
    once, twice = once[once["idx"] == "nbr"], twice[twice["idx"] == "nbr"]
    # Listed once: D's summer is 1/11 of the pool (< 0.10), so tau_pool = 0.9;
    # variance(0.3, 0.9) = 0.18.
    assert once["tau_pool"].iloc[0] == pytest.approx(0.9)
    np.testing.assert_allclose(once["sigma2_between"], 0.18, rtol=0, atol=1e-15)
    # Listed twice: D is 2/12 of the pool, so tau_pool = 0.3;
    # variance(0.3, 0.3, 0.9) = 0.12. Still one row per fire.
    assert sorted(twice["event_id"]) == ["C", "D"]
    assert twice["tau_pool"].iloc[0] == pytest.approx(0.3)
    np.testing.assert_allclose(twice["sigma2_between"], 0.12, rtol=0, atol=1e-15)
