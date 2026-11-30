"""Recovery curves (analysis/curves.py; decided during the first analysis).

Weighted median: the project's rule, sql/intermediate_models.weighted_quantile
at 0.5 (the smallest value whose cumulative normalized weight reaches 0.5).
In a bootstrap draw each row's weight is multiplied by its fire's copies.

Severity-mix standardization (older vs recent, decided before any analysis
result): within a
vegetation panel, each point's weight is multiplied by
    (pooled share of its severity class) / (its fire group's share of that class),
both shares from area weights over the panel's year 1-6 point-years.
Hand-worked (area-weight sums over the panel's year 1-6 rows):
    O1 older:  severity 1: 1, severity 4: 3     older shares 1/4, 3/4
    R1 recent: severity 1: 3, severity 4: 1     recent shares 3/4, 1/4
    pooled 4/8, 4/8 -> factors older 2, 2/3; recent 2/3, 2
  add R2 recent (severity 4: 2) with copies 1:
    recent 3, 3 -> shares 1/2, 1/2; pooled 4/10, 6/10
    -> factors older 1.6, 0.8; recent 0.8, 1.2
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import curves  # noqa: E402
from intermediate_models import weighted_quantile  # noqa: E402

AREA = pd.DataFrame({1: [1.0, 3.0, 0.0], 4: [3.0, 1.0, 2.0]}, index=["O1", "R1", "R2"])
GROUP = pd.Series(["older", "recent", "recent"], index=AREA.index)


def test_mix_factors_hand_worked():
    f = curves.mix_factors(AREA, GROUP, pd.Series([1, 1, 0], index=AREA.index))
    assert f.loc["older", 1] == pytest.approx(2.0)
    assert f.loc["older", 4] == pytest.approx(2 / 3)
    assert f.loc["recent", 1] == pytest.approx(2 / 3)
    assert f.loc["recent", 4] == pytest.approx(2.0)
    g = curves.mix_factors(AREA, GROUP, pd.Series([1, 1, 1], index=AREA.index))
    np.testing.assert_allclose(g.loc["older", [1, 4]], [1.6, 0.8])
    np.testing.assert_allclose(g.loc["recent", [1, 4]], [0.8, 1.2])


def test_mix_factors_equalize_the_area_weighted_mix():
    rng = np.random.default_rng(1)
    area = pd.DataFrame(rng.uniform(0.5, 5, size=(6, 4)), columns=[1, 2, 3, 4],
                        index=[f"F{k}" for k in range(6)])
    group = pd.Series(["older"] * 3 + ["recent"] * 3, index=area.index)
    copies = pd.Series([2, 1, 0, 1, 3, 1], index=area.index)
    f = curves.mix_factors(area, group, copies)
    a = area.mul(copies, axis=0)
    pooled = a.sum() / a.to_numpy().sum()
    for g in ("older", "recent"):
        mixed = a[group == g].sum() * f.loc[g]
        np.testing.assert_allclose(mixed / mixed.sum(), pooled, rtol=1e-12)


def test_cell_median_matches_weighted_quantile_with_copies():
    rng = np.random.default_rng(2)
    n = 400
    values = rng.normal(size=n)
    base = rng.uniform(0.2, 3, n)
    fire = rng.integers(0, 6, n)
    cell = curves.Cell(values, base, fire)
    for copies in ([1, 1, 1, 1, 1, 1], [0, 2, 1, 0, 3, 1], [0, 0, 0, 0, 0, 1]):
        copies = np.array(copies, dtype=float)
        expected = weighted_quantile(values, base * copies[fire], 0.5)
        assert cell.median(copies) == expected


def test_cell_median_is_missing_when_no_fire_is_drawn():
    cell = curves.Cell(np.array([1.0, 2.0]), np.array([1.0, 1.0]), np.array([0, 1]))
    assert np.isnan(cell.median(np.array([0.0, 0.0])))


def test_weighted_median_hand_worked():
    # Sorted 0.2, 0.5, 0.9 with weights 1, 1, 2: cumulative 0.25, 0.5, 1 -> 0.5.
    cell = curves.Cell(np.array([0.9, 0.2, 0.5]), np.array([2.0, 1.0, 1.0]), np.zeros(3, int))
    assert cell.median(np.array([1.0])) == 0.5
    # Weights 1, 1, 3: cumulative 0.2, 0.4, 1 -> 0.9.
    cell = curves.Cell(np.array([0.9, 0.2, 0.5]), np.array([3.0, 1.0, 1.0]), np.zeros(3, int))
    assert cell.median(np.array([1.0])) == 0.9
