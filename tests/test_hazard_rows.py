"""Hazard model rows and design (analysis/hazard.py; fixes after the review of
the first analysis).

Rows (point_years): every point, years 1 .. its risk end, the event 1 in the
recovery year. The recovery year is recovery_upper in the main run and
recovery_lower in the lower-bound rerun. Weights follow the Kaplan-Meier rule
(survival.km_weight_matrix; changed by design after the review of the first
analysis, it was
the weight at t): row t carries the point's area x censoring weight at the
next observed summer after t; a recovery's row carries the weight at the
observed summer after recovery_upper, the summer that confirmed it, in both
runs.

Hand-worked toy (three points, W = area x censoring weight):
  P0 recovered, upper 4, lower 2 (2 and 3 gaps; observed 1, 4, 5, 6),
     W (1, 2, 3, 4, 5, 6); next observed after 1, 2, 3: 4; after 4: 5
     upper: rows 1-4, event in 4, weights W(4), W(4), W(4), W(5) = 4, 4, 4, 5
     lower: rows 1-2, event in 2, weights W(4) = 4, then W(5) = 5
  P1 not recovered, observed 1-4, censor year 5: risk end min(5, 4 - 1) = 3,
     rows 1-3, no event, weights W(2), W(3), W(4) = 0.6, 0.7, 0.8 (both runs)
  P2 nothing observed: no rows

Design: one dummy per year since fire for years 1 to 16, then one pooled
17+ dummy (was 1-10 and 11+); severity x period terms unchanged.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import hazard  # noqa: E402


def toy():
    W = np.array([[1, 2, 3, 4, 5, 6],
                  [0.5, 0.6, 0.7, 0.8, 0, 0],
                  [0, 0, 0, 0, 0, 0]], dtype=float)
    df = pd.DataFrame({"event_id": ["F1", "F1", "F2"], "cluster_id": ["C1", "C1", "C2"],
                       "veg_group": "forest", "fire_group": "older", "severity_class": [4, 1, 2]})
    pts = SimpleNamespace(n=3, W=W, last_observed=np.array([6, 4, 0]), df=df,
                          obs_code=np.array([0, 0, 0, 0, 1, 1, 1, 1]),
                          obs_year=np.array([1, 4, 5, 6, 1, 2, 3, 4]))
    out = {"recovered": np.array([True, False, False]),
           "recovery_upper": np.array([4, 0, 0]), "recovery_lower": np.array([2, 0, 0]),
           "censor_year": np.array([0, 5, 0])}
    return pts, out


def test_rows_upper_bound_by_hand():
    pts, out = toy()
    rows = hazard.point_years(pts, out)
    assert rows["code"].tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert rows["rel_year"].tolist() == [1, 2, 3, 4, 1, 2, 3]
    assert rows["event"].tolist() == [0, 0, 0, 1, 0, 0, 0]
    assert rows["w"].tolist() == pytest.approx([4, 4, 4, 5, 0.6, 0.7, 0.8])
    assert rows["severity_class"].tolist() == [4, 4, 4, 4, 1, 1, 1]
    assert rows["cluster_id"].tolist() == ["C1"] * 7


def test_rows_lower_bound_by_hand():
    pts, out = toy()
    rows = hazard.point_years(pts, out, bound="lower")
    assert rows["code"].tolist() == [0, 0, 1, 1, 1]
    assert rows["rel_year"].tolist() == [1, 2, 1, 2, 3]
    assert rows["event"].tolist() == [0, 1, 0, 0, 0]
    assert rows["w"].tolist() == pytest.approx([4, 5, 0.6, 0.7, 0.8])


def test_rows_reject_a_missing_weight():
    pts, out = toy()
    pts.W[1, 3] = 0.0             # P1 is at risk in year 3, weighted at summer 4
    with pytest.raises(ValueError):
        hazard.point_years(pts, out)


def test_year_dummies_1_to_16_then_17_plus():
    rows = pd.DataFrame({"rel_year": [1, 10, 11, 16, 17, 23],
                         "severity_class": [4, 4, 4, 2, 3, 1], "fire_group": "older"})
    X = hazard.design(rows)
    year_cols = [c for c in X.columns if c.startswith("year ")]
    assert year_cols == [f"year {t}" for t in range(1, 17)] + ["year 17+"]
    assert X.loc[2, "year 11"] == 1 and X.loc[2, year_cols].sum() == 1
    assert X.loc[3, "year 16"] == 1 and X.loc[3, year_cols].sum() == 1
    assert X.loc[4, "year 17+"] == 1 and X.loc[5, "year 17+"] == 1
    assert X.loc[[4, 5], year_cols].sum(axis=1).tolist() == [1, 1]
    # severity x period terms keep their periods: 11 and 23 are both in 11+
    assert X.loc[2, "sev4 x 11+"] == 1 and X.loc[1, "sev4 x 6-10"] == 1
    assert X.loc[5, ["sev2 x 11+", "sev3 x 11+", "sev4 x 11+"]].sum() == 0
