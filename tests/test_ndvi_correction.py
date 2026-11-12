"""Landsat 5 and 7 summer NDVI corrected to Landsat 8 (extract/ndvi_correction.py),
on hand-worked toys.

Chained maps. f57: L7 = 0.01 + 1.1 x L5; f78: L8 = -0.02 + 1.2 x L7.
  g7(x) = -0.02 + 1.2 x;  g5(x) = f78(f57(x)) = -0.02 + 1.2 (0.01 + 1.1 x)
        = -0.008 + 1.32 x.  g5(0.5) = 0.652, g7(0.5) = 0.58.

Corrected summer (stored 0.5):
  only Landsat 5 (n5 3, n7 0): g5(0.5) = 0.652
  only Landsat 7 (n5 0, n7 4): g7(0.5) = 0.58
  both (n5 3, n7 1; m5 0.48, m7 0.56): w5 = 0.75, w7 = 0.25;
    g5(0.48) - 0.48 = 0.6256 - 0.48 = 0.1456; g7(0.56) - 0.56 = 0.652 - 0.56 = 0.092;
    0.5 + 0.75 x 0.1456 + 0.25 x 0.092 = 0.5 + 0.1092 + 0.023 = 0.6322
  both, Landsat 7 median missing: 0.75 x 0.652 + 0.25 x 0.58 = 0.634
  no clear scene (stored missing): missing

Shift method against the exact median of mapped scenes. Landsat 5 scenes 0.40,
0.50, 0.60 and one Landsat 7 scene 0.45; g5(x) = 1.2 x, g7(x) = x.
  exact: mapped 0.48, 0.60, 0.72, 0.45 -> median (0.48 + 0.60) / 2 = 0.54
  shift: stored median of 0.40, 0.45, 0.50, 0.60 = 0.475; m5 0.50, m7 0.45;
    0.475 + 0.75 (0.60 - 0.50) + 0.25 x 0 = 0.55; error +0.01.
  One scene from each sensor: the median is their mean, so the shift method is
  exact. The same pure shift for both sensors (slope 1): exact too.

Real-NBR check (both sensors share one map, c 0.02, d 0.9). Stored 0.40, n5 2,
n7 2, m5 0.38, m7 0.44: shift 0.40 + 0.5 (0.02 - 0.038) + 0.5 (0.02 - 0.044)
= 0.379; exact 0.02 + 0.9 x 0.40 = 0.38; error -0.001, which is
(d - 1)(w5 m5 + w7 m7 - stored) = -0.1 x 0.01.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import nbr_calibration as nc  # noqa: E402
import ndvi_correction as cor  # noqa: E402

G5, G7 = cor.chain((0.01, 1.1), (-0.02, 1.2)), (-0.02, 1.2)


def test_chain():
    assert G5 == (pytest.approx(-0.008), pytest.approx(1.32))
    assert cor.apply(G5, 0.5) == pytest.approx(0.652) and cor.apply(G7, 0.5) == pytest.approx(0.58)


def test_corrected_summer():
    stored = np.array([0.5, 0.5, 0.5, 0.5, np.nan])
    n5, n7 = np.array([3, 0, 3, 3, 0]), np.array([0, 4, 1, 1, 0])
    m5 = np.array([np.nan, np.nan, 0.48, 0.48, np.nan])
    m7 = np.array([np.nan, np.nan, 0.56, np.nan, np.nan])
    value, method = cor.corrected(stored, n5, n7, m5, m7, G5, G7)
    np.testing.assert_allclose(value[:4], [0.652, 0.58, 0.6322, 0.634], atol=1e-12)
    assert np.isnan(value[4])
    assert list(method) == ["l5_only", "l7_only", "shift", "fallback", "none"]


def test_shift_against_exact_median():
    shift, exact = cor.shift_and_exact([0.40, 0.50, 0.60], [0.45], (0.0, 1.2), (0.0, 1.0))
    assert exact == pytest.approx(0.54) and shift == pytest.approx(0.55)


def test_one_scene_each_is_exact():
    shift, exact = cor.shift_and_exact([0.3], [0.7], (0.05, 1.3), (-0.02, 0.9))
    assert shift == pytest.approx(exact)


def test_shared_pure_shift_is_exact():
    shift, exact = cor.shift_and_exact([0.2, 0.5, 0.6, 0.9], [0.1, 0.4, 0.45], (0.03, 1.0), (0.03, 1.0))
    assert shift == pytest.approx(exact)


def test_simulation_errors_match_the_scene_level_function():
    # The vectorized simulation gives, draw by draw, what shift_and_exact gives.
    rng = np.random.default_rng(1)
    sims = cor.simulate(pd.DataFrame({"n5": [3, 2], "n7": [2, 4], "level": [0.6, 0.4]}),
                        (0.01, 1.15), (-0.02, 1.1), sigma=0.05, trend=-0.1, rng=rng, keep_scenes=True)
    for _, s in sims.iterrows():
        shift, exact = cor.shift_and_exact(s["x5"], s["x7"], (0.01, 1.15), (-0.02, 1.1))
        assert s["error"] == pytest.approx(shift - exact, abs=1e-12)


def test_real_nbr_check():
    err = cor.shared_map_error(np.array([0.40]), np.array([2]), np.array([2]), np.array([0.38]),
                               np.array([0.44]), (0.02, 0.9))
    assert err[0] == pytest.approx(-0.001, abs=1e-12)


def test_validation_rule_at_most_0005():
    groups = {"forest": (0.005, 0.01), "shrubland": (-0.001, -0.02)}
    assert nc.validation_pass(groups, [0.0], group_at_most=True)[0] is True
    assert nc.validation_pass(groups, [0.0])[0] is False     # the earlier rule: under 0.005
