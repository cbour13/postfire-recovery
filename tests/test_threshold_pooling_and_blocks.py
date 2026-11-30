"""Partial pooling of thresholds, spatial blocks, the block bootstrap and the
correlogram that sets the block size.

Variances (sigma2_between and the bootstrap SE) use n - 1 (decided before any
analysis result). Each fire shrinks toward its own vegetation group's pool
(decided after the methods check of the warehouse rules): sigma2_between =
sum of (tau_f - its group's mean tau_f)^2 / (n - 2) - mean SE_f^2, floored at
0, one value shared by both groups; with only one group, n - 1 around its
mean.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
import intermediate_models  # noqa: E402
from intermediate_models import (  # noqa: E402
    block_bootstrap_counts, block_bootstrap_quantile, block_ids, block_size_from_correlogram,
    correlogram, fit_thresholds, partial_pool, weighted_quantile,
)

TWO_GROUPS = np.array(["forest", "forest", "shrubland", "shrubland"])


def test_partial_pool_two_groups_worked_example():
    # Forest 0.90, 0.94 (mean 0.92); shrub 0.60, 0.70 (mean 0.65); every SE 0.03.
    tau = np.array([0.90, 0.94, 0.60, 0.70])
    se = np.full(4, 0.03)
    sigma2, w, tau_hat = partial_pool(tau, se, TWO_GROUPS, {"forest": 0.92, "shrubland": 0.65})
    # (0.02^2 + 0.02^2 + 0.05^2 + 0.05^2) / (4 - 2) = 0.0058 / 2 = 0.0029;
    # minus mean SE^2 0.0009 -> 0.0020.
    assert sigma2 == pytest.approx(0.0020, abs=1e-12)
    # w = 0.0020 / (0.0020 + 0.0009) = 20/29 = 0.68966.
    np.testing.assert_allclose(w, np.full(4, 0.68965517), rtol=0, atol=1e-8)
    # Forest: 0.68966 x 0.90 + 0.31034 x 0.92 = 0.90621; 0.94 -> 0.93379.
    # Shrub: 0.68966 x 0.60 + 0.31034 x 0.65 = 0.61552; 0.70 -> 0.68448.
    np.testing.assert_allclose(tau_hat, [0.90620690, 0.93379310, 0.61551724, 0.68448276],
                               rtol=0, atol=1e-8)


def test_partial_pool_floor_gives_each_fire_its_groups_pool():
    # Forest 0.80, 0.81 and shrub 0.79, 0.80: (4 x 0.005^2) / 2 = 0.00005, far
    # below mean SE^2 = 0.04, so sigma2_between = 0 and every fire takes its
    # own group's pool.
    tau = np.array([0.80, 0.81, 0.79, 0.80])
    sigma2, w, tau_hat = partial_pool(tau, np.full(4, 0.2), TWO_GROUPS,
                                      {"forest": 0.85, "shrubland": 0.70})
    assert sigma2 == 0.0
    np.testing.assert_array_equal(w, np.zeros(4))
    np.testing.assert_allclose(tau_hat, [0.85, 0.85, 0.70, 0.70], rtol=0, atol=1e-15)


def test_partial_pool_one_group_uses_n_minus_1():
    # Only one group: the variance around its mean with n - 1.
    tau = np.array([0.70, 0.80, 0.90, 1.00])
    se = np.array([0.05, 0.05, 0.10, 0.10])
    tau_pool = 0.80
    sigma2, w, tau_hat = partial_pool(tau, se, np.full(4, "forest"), {"forest": tau_pool})
    # variance(tau, n - 1) = 0.05 / 3 = 1/60; mean(SE^2) = 0.00625 = 1/160
    # sigma2_between = 1/60 - 1/160 = 1/96
    assert sigma2 == pytest.approx(1 / 96, abs=1e-15)
    # w = (1/96) / (1/96 + SE^2): 400/496 = 25/31 for SE 0.05, 100/196 = 25/49 for SE 0.10
    np.testing.assert_allclose(w, [25 / 31, 25 / 31, 25 / 49, 25 / 49], rtol=0, atol=1e-15)
    # tau_hat = 0.80 + w (tau - 0.80): 0.80 - 0.10 x 25/31 = 22.3/31, 0.80,
    # 0.80 + 0.10 x 25/49 = 41.7/49 and 0.80 + 0.20 x 25/49 = 44.2/49.
    np.testing.assert_allclose(tau_hat, [0.71935484, 0.80, 0.85102041, 0.90204082],
                               rtol=0, atol=1e-8)
    assert np.all((w >= 0) & (w <= 1))
    lo, hi = np.minimum(tau, tau_pool), np.maximum(tau, tau_pool)
    assert np.all((tau_hat >= lo) & (tau_hat <= hi))


def test_partial_pool_needs_more_fires_than_groups():
    # One forest and one shrub fire: n - 2 = 0 leaves sigma2_between undefined.
    with pytest.raises(ValueError):
        partial_pool([0.9, 0.6], [0.03, 0.03], ["forest", "shrubland"],
                     {"forest": 0.9, "shrubland": 0.6})


def test_single_threshold_pools_by_group_over_all_post_fire_years(monkeypatch):
    # The earlier rule of one threshold per fire: the same rule over all
    # post-fire years.
    # 10 controls per fire, equal weights, half their post-fire summers in year
    # 2 and half in year 7; tau_f and the pools are those of the worked example:
    #   forest F1: 0.90, 0.92 and eight 1.0 -> 0.90;  F2: 0.94 and nine 1.0 -> 0.94
    #   shrub  S1: 0.60, 0.65 and eight 1.0 -> 0.60;  S2: 0.70 and nine 1.0 -> 0.70
    #   forest pool 0.92, shrub pool 0.65 (the second of 20 summers).
    # Pre-fire summers (0.1) and burned points (0.05) must not count.
    values = {"F1": [0.90, 0.92] + [1.0] * 8, "F2": [0.94] + [1.0] * 9,
              "S1": [0.60, 0.65] + [1.0] * 8, "S2": [0.70] + [1.0] * 9}
    rows, xy = [], []
    for event_id, vals in values.items():
        for i, v in enumerate(vals):
            pid = f"{event_id}_c{i}"
            rows += [{"point_id": pid, "event_id": event_id, "is_control": True,
                      "rel_year": 2 if i % 2 == 0 else 7, "ri_nbr": v, "ri_ndvi": v},
                     {"point_id": pid, "event_id": event_id, "is_control": True,
                      "rel_year": -2, "ri_nbr": 0.1, "ri_ndvi": 0.1}]
            xy.append({"point_id": pid, "x": 10_000.0 * len(xy), "y": 0.0})
        rows.append({"point_id": f"{event_id}_b", "event_id": event_id, "is_control": False,
                     "rel_year": 2, "ri_nbr": 0.05, "ri_ndvi": 0.05})
    ri = pd.DataFrame(rows)
    weights = pd.DataFrame({"point_id": [r["point_id"] for r in xy], "weight": 1.0})
    groups = pd.Series({"F1": "forest", "F2": "forest", "S1": "shrubland", "S2": "shrubland"})
    # A stand-in bootstrap: draws -0.03, 0, 0.03, so every SE_f = 0.03.
    monkeypatch.setattr(intermediate_models, "block_bootstrap_quantile",
                        lambda *_: np.array([-0.03, 0.0, 0.03]))
    table, _ = fit_thresholds(ri, weights, pd.DataFrame(xy), 1000.0, groups)
    nbr = table[table["idx"] == "nbr"].set_index("event_id").loc[["F1", "F2", "S1", "S2"]]
    assert nbr["veg_group"].tolist() == ["forest", "forest", "shrubland", "shrubland"]
    np.testing.assert_allclose(nbr["tau_f"], [0.90, 0.94, 0.60, 0.70], rtol=0, atol=1e-12)
    np.testing.assert_allclose(nbr["tau_pool"], [0.92, 0.92, 0.65, 0.65], rtol=0, atol=1e-12)
    np.testing.assert_allclose(nbr["sigma2_between"], 0.0020, rtol=0, atol=1e-12)
    np.testing.assert_allclose(nbr["w_f"], 0.68965517, rtol=0, atol=1e-8)
    np.testing.assert_allclose(nbr["tau_hat_f"], [0.90620690, 0.93379310, 0.61551724, 0.68448276],
                               rtol=0, atol=1e-8)


def test_block_ids_follow_a_square_grid():
    # 1,000 m squares with edges on multiples of 1,000 m.
    x = np.array([0.0, 999.9, 1000.0, -0.1, 0.0])
    y = np.array([0.0, 999.9, 0.0, 0.0, 1000.0])
    b = block_ids(x, y, 1000.0)
    assert b[0] == b[1]
    assert len({b[0], b[2], b[3], b[4]}) == 4


def bootstrap_case():
    rng = np.random.default_rng(7)
    values = rng.normal(1.0, 0.1, 300)
    weights = rng.uniform(0.5, 2.0, 300)
    blocks = rng.integers(0, 30, 300)
    return values, weights, blocks


def test_block_bootstrap_same_seed_same_results():
    values, weights, blocks = bootstrap_case()
    a = block_bootstrap_quantile(values, weights, blocks, q=0.10, n_draws=200, seed=42)
    b = block_bootstrap_quantile(values, weights, blocks, q=0.10, n_draws=200, seed=42)
    assert len(a) == 200
    np.testing.assert_array_equal(a, b)
    c = block_bootstrap_quantile(values, weights, blocks, q=0.10, n_draws=200, seed=43)
    assert not np.array_equal(a, c)


def test_block_bootstrap_single_block_returns_full_sample_quantile():
    values, weights, _ = bootstrap_case()
    draws = block_bootstrap_quantile(values, weights, np.zeros(300, dtype=int),
                                     q=0.10, n_draws=50, seed=42)
    np.testing.assert_array_equal(draws, np.full(50, weighted_quantile(values, weights, 0.10)))


# Three blocks of control-summers: block X holds controls x1 (2 summers) and
# x2 (3 summers), block Y holds y1 (2 summers), block Z holds z1 (1 summer).
WHOLE_BLOCKS = pd.DataFrame({
    "control": ["x1", "x1", "x2", "x2", "x2", "y1", "y1", "z1"],
    "block": ["X", "X", "X", "X", "X", "Y", "Y", "Z"],
})


def test_block_bootstrap_draws_whole_blocks():
    # In every draw each row comes as often as its block was picked, so a
    # picked block brings all its controls and all their summers, and the
    # draw picks 3 blocks in all.
    blocks = WHOLE_BLOCKS["block"].to_numpy()
    first_row = {"X": 0, "Y": 5, "Z": 7}
    for counts in block_bootstrap_counts(blocks, n_draws=200, seed=42):
        for b, rows in WHOLE_BLOCKS.groupby("block").groups.items():
            assert len(set(counts[rows])) == 1, f"block {b} was split"
        assert sum(counts[first_row[b]] for b in "XYZ") == 3


def test_block_bootstrap_quantiles_only_from_whole_blocks():
    # Block A: control a1 has RI 0.1 in both summers, a2 has 0.9 in both;
    # block B: b1 has 0.5 in both. Two blocks per draw, 10th percentile:
    # AA -> 0.1, AB -> 0.1 (two of six summers are 0.1), BB -> 0.5. A draw of
    # a2 without a1 (only possible if block A were split) would give 0.9.
    values = [0.1, 0.1, 0.9, 0.9, 0.5, 0.5]
    blocks = ["A", "A", "A", "A", "B", "B"]
    draws = block_bootstrap_quantile(values, np.ones(6), blocks, q=0.10, n_draws=1000, seed=42)
    assert set(np.round(draws, 10)) == {0.1, 0.5}
    # BB has probability 1/4.
    assert np.mean(draws == 0.5) == pytest.approx(0.25, abs=0.05)


def test_correlogram_uses_only_pairs_in_the_same_fire():
    # Fire G1: two pairs 100 m apart with matching values -> correlation 1 in bin 0.
    # Fire G2: two pairs 300 m apart with opposite values -> correlation -1 in bin 1.
    # G1 and G2 points share locations; those cross-fire pairs must be ignored.
    pts = pd.DataFrame([
        ("G1", 0, 1.0), ("G1", 100, 1.0), ("G1", 10000, -1.0), ("G1", 10100, -1.0),
        ("G2", 0, 1.0), ("G2", 300, -1.0), ("G2", 20000, 2.0), ("G2", 20300, -2.0),
    ], columns=["fire", "x", "value"])
    cg = correlogram(pts["x"].to_numpy(float), np.zeros(len(pts)), pts["value"].to_numpy(),
                     pts["fire"].to_numpy(), bin_width=250.0, max_dist=5000.0)
    assert list(cg["bin_lo_m"][:3]) == [0, 250, 500] and cg["bin_hi_m"].iloc[-1] == 5000
    assert len(cg) == 20
    assert cg["n_pairs"].iloc[0] == 2 and cg["corr"].iloc[0] == pytest.approx(1.0, abs=1e-12)
    assert cg["n_pairs"].iloc[1] == 2 and cg["corr"].iloc[1] == pytest.approx(-1.0, abs=1e-12)
    assert cg["n_pairs"].iloc[2:].sum() == 0


def make_cg(corrs):
    lo = 250 * np.arange(len(corrs))
    return pd.DataFrame({"bin_lo_m": lo, "bin_hi_m": lo + 250, "corr": corrs})


def test_block_size_is_upper_edge_of_first_bin_below_cutoff():
    assert block_size_from_correlogram(make_cg([0.5, 0.3, 0.05, 0.2] + [0.0] * 16)) == 750
    assert block_size_from_correlogram(make_cg([0.05] + [0.5] * 19)) == 250
    # Empty bins (no pairs, corr NaN) are skipped.
    assert block_size_from_correlogram(make_cg([0.5, np.nan, 0.09] + [0.0] * 17)) == 750


def test_block_size_capped_at_5000_when_correlation_never_fades():
    assert block_size_from_correlogram(make_cg([0.5] * 20)) == 5000
