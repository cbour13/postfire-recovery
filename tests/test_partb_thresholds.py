"""Partial pooling of thresholds, spatial blocks, the block bootstrap and the
correlogram that sets the block size.

Variances (sigma2_between and the bootstrap SE) use n - 1 (decided Nov 8).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from intermediate_models import (  # noqa: E402
    block_bootstrap_quantile, block_ids, block_size_from_correlogram, correlogram,
    partial_pool, weighted_quantile,
)


def test_partial_pool_worked_example():
    tau = np.array([0.70, 0.80, 0.90, 1.00])
    se = np.array([0.05, 0.05, 0.10, 0.10])
    tau_pool = 0.80
    sigma2, w, tau_hat = partial_pool(tau, se, tau_pool)
    # variance(tau, n - 1) = 0.05 / 3 = 1/60; mean(SE^2) = 0.00625 = 1/160
    # sigma2_between = 1/60 - 1/160 = 1/96
    assert sigma2 == pytest.approx(1 / 96, abs=1e-15)
    # w = (1/96) / (1/96 + SE^2): 400/496 = 25/31 for SE 0.05, 100/196 = 25/49 for SE 0.10
    np.testing.assert_allclose(w, [25 / 31, 25 / 31, 25 / 49, 25 / 49], rtol=0, atol=1e-15)
    np.testing.assert_allclose(tau_hat, w * tau + (1 - w) * tau_pool, rtol=0, atol=1e-15)
    assert tau_hat[0] == pytest.approx(0.80 - 0.10 * 25 / 31, abs=1e-15)
    assert np.all((w >= 0) & (w <= 1))
    lo, hi = np.minimum(tau, tau_pool), np.maximum(tau, tau_pool)
    assert np.all((tau_hat >= lo) & (tau_hat <= hi))


def test_partial_pool_floor_gives_every_fire_the_pool():
    # variance(tau) = 0.0002 / 3, far below mean(SE^2) = 0.04, so sigma2_between = 0.
    tau = np.array([0.80, 0.81, 0.79, 0.80])
    se = np.full(4, 0.2)
    sigma2, w, tau_hat = partial_pool(tau, se, 0.85)
    assert sigma2 == 0.0
    np.testing.assert_array_equal(w, np.zeros(4))
    np.testing.assert_allclose(tau_hat, np.full(4, 0.85), rtol=0, atol=1e-15)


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
