"""Event study and pre-trend test (analysis/pretrend.py; decided before any
analysis result).

m(t) is the weighted mean RI of kept burned points observed in year t. Each
point weighs area weight x its fire's copies, times its censoring weight in
post-fire years (area only as the check). Pre-trend contrasts compare years
-6, -5 and -4 with the baseline mean (m(-3) + m(-2) + m(-1)) / 3; the
Rambachan-Roth coefficients are m(t) - m(-1).

Toy panel, two fires, one point each:
  F1 p1: area weight 2; RI -6: 1.10, -5: 1.00, -4: 1.00, -3: 1.02, -2: 0.98,
         -1: 1.00, 1: 0.50; censoring weight at year 1: 1.5
  F2 p2: area weight 1; RI -6: 0.90, -5 to -1: 1.00, 1: 0.80; censoring weight 1.0
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import pretrend  # noqa: E402

YEARS = [-6, -5, -4, -3, -2, -1, 1]


def toy_panel():
    ri = {"p1": [1.10, 1.00, 1.00, 1.02, 0.98, 1.00, 0.50],
          "p2": [0.90, 1.00, 1.00, 1.00, 1.00, 1.00, 0.80]}
    rows = []
    for pid, fire, area, w1 in [("p1", "F1", 2.0, 1.5), ("p2", "F2", 1.0, 1.0)]:
        for year, value in zip(YEARS, ri[pid]):
            rows.append({"point_id": pid, "event_id": fire, "idx": "nbr", "rel_year": year,
                         "ri": value, "area_weight": area,
                         "ipcw": w1 if year > 0 else 1.0, "veg_group": "forest"})
    return pd.DataFrame(rows)


def means_for(copies):
    groups = {"all": lambda p: np.ones(len(p), dtype=bool)}
    sums = pretrend.fire_sums(toy_panel(), groups)
    return pretrend.group_means(sums, pd.Series(copies))


def test_weighted_means_each_fire_once():
    """Year -6: (2 * 1.10 + 1 * 0.90) / 3 = 3.1 / 3.
    Year 1 with censoring weights: weights 2 * 1.5 = 3 and 1, so
      (3 * 0.50 + 1 * 0.80) / 4 = 0.575; area only: (2 * 0.50 + 0.80) / 3 = 0.6."""
    m = means_for({"F1": 1, "F2": 1})
    assert m["all|ipcw|nbr|-6"] == pytest.approx(3.1 / 3)
    assert m["all|area|nbr|-6"] == pytest.approx(3.1 / 3)
    assert m["all|ipcw|nbr|1"] == pytest.approx(0.575)
    assert m["all|area|nbr|1"] == pytest.approx(0.6)


def test_weighted_means_fire_drawn_twice():
    """F1 drawn twice: its point weighs 2 * 2 = 4 at year -6, so
    (4 * 1.10 + 1 * 0.90) / 5 = 1.06."""
    m = means_for({"F1": 2, "F2": 1})
    assert m["all|ipcw|nbr|-6"] == pytest.approx(1.06)


def test_pretrend_contrasts_by_hand():
    """Baseline: m(-3) = 3.04 / 3, m(-2) = 2.96 / 3, m(-1) = 1, mean 1.
    Contrasts: -6: 3.1 / 3 - 1 = 0.1 / 3; -5 and -4: 0."""
    m = means_for({"F1": 1, "F2": 1})
    d = pretrend.pretrend_contrasts(m, "all", "ipcw", "nbr")
    assert d.tolist() == pytest.approx([0.1 / 3, 0.0, 0.0])


def test_relative_to_year_minus1_by_hand():
    """m(t) - m(-1): -6: 0.1 / 3; -3: 0.04 / 3; -2: -0.04 / 3; year 1: 0.575 - 1."""
    m = means_for({"F1": 1, "F2": 1})
    b = pretrend.relative_to_minus1(m, "all", "ipcw", "nbr", post_years=[1])
    assert b.index.tolist() == [-6, -5, -4, -3, -2, 1]
    assert b.tolist() == pytest.approx([0.1 / 3, 0.0, 0.0, 0.04 / 3, -0.04 / 3, -0.425])


def test_wald_f_by_hand():
    """d = (0.03, 0, 0), covariance 0.0001 I: Wald = 0.03^2 / 0.0001 = 9, F = 9 / 3 = 3.
    The 5% critical value of F(3, 32) is about 2.90, so p is just under 0.05."""
    f, p = pretrend.wald_f(np.array([0.03, 0.0, 0.0]), np.eye(3) * 1e-4, df_denominator=32)
    assert f == pytest.approx(3.0)
    assert 0.04 < p < 0.05


def test_largest_second_difference_by_hand():
    """Pre-fire coefficients -6 to -2: 0.03, 0.01, 0.00, 0.02, -0.01, and 0 at -1.
    Second differences: 0.03 - 0.02 + 0 = 0.01; 0.01 - 0 + 0.02 = 0.03;
    0 - 0.04 - 0.01 = -0.05; 0.02 + 0.02 + 0 = 0.04. Largest absolute: 0.05."""
    pre = pd.Series([0.03, 0.01, 0.00, 0.02, -0.01], index=[-6, -5, -4, -3, -2])
    assert pretrend.largest_second_difference(pre) == pytest.approx(0.05)
