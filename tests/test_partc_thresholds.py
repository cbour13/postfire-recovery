"""Thresholds by years-since-fire bin (decided Nov 8).

For each fire and bin (1-5, 6-10, 11-15, 16+): tau_f = weighted 10th
percentile of the fire's control RI in that bin; SE_f from the block
bootstrap (seed 42); tau_pool = weighted 10th percentile of all listed fires'
control RI in the bin; sigma2_between = variance of the bin's tau_f (n - 1)
minus mean SE_f^2, floored at 0; tau_pooled = w tau_f + (1 - w) tau_pool with
w = sigma2_between / (sigma2_between + SE_f^2).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from intermediate_models import block_bootstrap_quantile  # noqa: E402
from recovery_models import binned_thresholds, year_bin  # noqa: E402


def controls(event_id, rel_year, values, weights=None, first=0):
    """One control-summer per value. Control i is point '<fire>_c<i>', alone in
    its own block; listing the same controls at another rel_year adds their
    summers there. ri_ndvi copies ri_nbr."""
    weights = weights if weights is not None else [1.0] * len(values)
    ids = [f"{event_id}_c{i}" for i in range(first, first + len(values))]
    return pd.DataFrame({"event_id": event_id, "point_id": ids, "rel_year": rel_year,
                         "ri_nbr": values, "ri_ndvi": values, "weight": weights, "block": ids})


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
    # The SE comes from bootstrapping that bin's rows only, seed 42.
    b = ONLY_BIN[(ONLY_BIN["event_id"] == "A") & (ONLY_BIN["rel_year"] == 2)]
    draws = block_bootstrap_quantile(b["ri_nbr"], b["weight"], b["block"], 0.10, 1000, 42)
    assert a15["se_f"] == pytest.approx(draws.std(ddof=1), abs=1e-15)
    assert set(out["idx"]) == {"nbr", "ndvi"}
    assert list(out.columns) == ["event_id", "idx", "bin", "n_controls", "n_control_years",
                                 "tau_f", "se_f", "w_f", "tau_pool", "sigma2_between",
                                 "tau_pooled"]


# Bin 1-5: own thresholds 0.60, 0.62, 0.61 (variance 0.0001) with wide bootstrap
# SEs, so sigma2_between floors at 0. Bin 6-10: every control of a fire has the
# same RI, so SE_f = 0, w_f = 1 and each fire keeps its own threshold.
# Bin 11-15: fires A and B only.
SPREAD = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]
POOLING = table(
    controls("A", 2, [0.60] + SPREAD), controls("B", 2, [0.62] + SPREAD),
    controls("C", 2, [0.61] + SPREAD),
    controls("A", 7, [0.5] * 10), controls("B", 7, [0.7] * 10), controls("C", 7, [0.9] * 10),
    controls("A", 12, [0.8] * 10), controls("B", 12, [0.9] * 10),
)


def test_floor_at_zero_gives_every_fire_the_pooled_value():
    out = binned_thresholds(POOLING, ["A", "B", "C"])
    rows = out[(out["bin"] == "1-5") & (out["idx"] == "nbr")]
    assert sorted(rows["tau_f"].round(10)) == [0.60, 0.61, 0.62]
    assert (rows["se_f"] > 0.05).all()
    # Pool: 30 equally weighted summers 0.60, 0.61, 0.62, 1.0, ... -> the third
    # reaches a cumulative share of 3/30 = 0.10, so tau_pool = 0.62.
    assert rows["sigma2_between"].tolist() == [0.0] * 3
    assert rows["w_f"].tolist() == [0.0] * 3
    np.testing.assert_allclose(rows["tau_pool"], 0.62, rtol=0, atol=1e-15)
    np.testing.assert_allclose(rows["tau_pooled"], 0.62, rtol=0, atol=1e-15)


def test_zero_se_keeps_own_threshold_and_pooling_is_per_bin():
    out = binned_thresholds(POOLING, ["A", "B", "C"])
    rows = out[(out["bin"] == "6-10") & (out["idx"] == "nbr")].sort_values("event_id")
    np.testing.assert_allclose(rows["tau_f"], [0.5, 0.7, 0.9], rtol=0, atol=1e-15)
    # SD of 1,000 identical draws: 0 up to rounding in the mean (about 1e-16).
    np.testing.assert_allclose(rows["se_f"], [0.0, 0.0, 0.0], rtol=0, atol=1e-15)
    # variance(0.5, 0.7, 0.9; n - 1) = 0.04; mean SE^2 = 0
    np.testing.assert_allclose(rows["sigma2_between"], 0.04, rtol=0, atol=1e-15)
    np.testing.assert_allclose(rows["w_f"], 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(rows["tau_pooled"], [0.5, 0.7, 0.9], rtol=0, atol=1e-15)
    assert rows["tau_pool"].iloc[0] == pytest.approx(0.5)


def test_pooling_formula_holds_within_every_bin():
    out = binned_thresholds(POOLING, ["A", "B", "C"])
    for (_, _), g in out.groupby(["idx", "bin"]):
        sigma2 = max(np.var(g["tau_f"], ddof=1) - (g["se_f"] ** 2).mean(), 0.0)
        np.testing.assert_allclose(g["sigma2_between"], sigma2, rtol=0, atol=1e-15)
        w = sigma2 / (sigma2 + g["se_f"] ** 2) if sigma2 > 0 else 0.0 * g["se_f"]
        np.testing.assert_allclose(g["w_f"], w, rtol=0, atol=1e-15)
        np.testing.assert_allclose(g["tau_pooled"], w * g["tau_f"] + (1 - w) * g["tau_pool"],
                                   rtol=0, atol=1e-15)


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
    # variance(0.5, 0.7; n - 1) = 0.02, not the 0.04 that C's 0.9 would give.
    np.testing.assert_allclose(rows["sigma2_between"], 0.02, rtol=0, atol=1e-15)


def test_a_fire_listed_twice_counts_twice():
    # Bootstrap samples of clusters can draw a fire twice. D has 1 control at
    # 0.3, C has 10 at 0.9, all weight 1, all in bin 6-10.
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
