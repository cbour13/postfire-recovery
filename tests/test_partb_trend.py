"""Control trend (two-way fixed effects, weighted) and the recovery index.

Fire timing in the synthetic panel: pre-trend 2004 to 2006 (years -6 to -4),
baseline 2007 to 2009 (years -3 to -1), post 2011 to 2016 (years 1 to 6).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from intermediate_models import (control_trend, fit_control_trends, point_year_ri,  # noqa: E402
                                 recovery_index)

REL = {2004: -6, 2005: -5, 2006: -4, 2007: -3, 2008: -2, 2009: -1,
       2011: 1, 2012: 2, 2013: 3, 2014: 4, 2015: 5, 2016: 6}
YEAR_EFFECT = {2004: 0.10, 2005: -0.05, 2006: 0.02, 2007: 0.30, 2008: -0.20, 2009: 0.05,
               2011: 0.40, 2012: -0.10, 2013: 0.25, 2014: 0.00, 2015: -0.30, 2016: 0.15}
POINT_EFFECT = {f"C{i}": np.log(0.2 + 0.07 * i) for i in range(8)}
WEIGHT = dict(zip(POINT_EFFECT, [0.5, 1.5, 1.0, 2.0, 0.3, 1.2, 0.8, 0.7]))
# Controls leaving partway through: C0 and C1 burn after 2012, C2 after 2008;
# C3 has a gap summer in 2011.
LAST_YEAR = {"C0": 2012, "C1": 2012, "C2": 2008}
GAPS = {("C3", 2011)}


def panel(noise_sd=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p, a in POINT_EFFECT.items():
        for year, g in YEAR_EFFECT.items():
            if year > LAST_YEAR.get(p, 9999) or (p, year) in GAPS:
                continue
            rows.append({"point_id": p, "summer_year": year, "rel_year": REL[year],
                         "value": np.exp(a + g + rng.normal(0, noise_sd)), "weight": WEIGHT[p]})
    return pd.DataFrame(rows)


def test_trend_recovers_known_year_effects_with_controls_leaving():
    out = control_trend(panel()).set_index("summer_year")
    base = np.mean([YEAR_EFFECT[y] for y in (2007, 2008, 2009)])
    expected = {y: np.exp(g - base) for y, g in YEAR_EFFECT.items()}
    for year, trend in expected.items():
        assert out.loc[year, "trend"] == pytest.approx(trend, abs=1e-9)
        assert out.loc[year, "rel_year"] == REL[year]


def test_trend_counts_controls_in_each_year():
    out = control_trend(panel()).set_index("summer_year")["n_controls_in_year"]
    assert out[2008] == 8 and out[2009] == 7       # C2 has left
    assert out[2011] == 6 and out[2012] == 7       # C3 gap in 2011
    assert out[2013] == 5                          # C0, C1 have left


def test_trend_baseline_geometric_mean_is_1():
    out = control_trend(panel(noise_sd=0.1)).set_index("summer_year")
    assert np.exp(np.log(out.loc[[2007, 2008, 2009], "trend"]).mean()) == pytest.approx(1.0, abs=1e-12)


def test_trend_matches_full_dummy_wls():
    # With noise, the year effects must equal those of a weighted regression
    # with one dummy per control and per summer (the first summer is the reference).
    df = panel(noise_sd=0.1)
    years = sorted(df["summer_year"].unique())
    X = pd.concat([pd.get_dummies(df["point_id"], dtype=float),
                   pd.get_dummies(df["summer_year"], dtype=float)[years[1:]]], axis=1)
    fit = sm.WLS(np.log(df["value"]), X, weights=df["weight"]).fit()
    out = control_trend(df).set_index("summer_year")
    assert out.loc[years[0], "year_effect"] == pytest.approx(0.0, abs=1e-12)
    for year in years[1:]:
        assert out.loc[year, "year_effect"] == pytest.approx(fit.params[year], abs=1e-9)


def test_trend_rejects_values_at_or_below_0():
    df = panel()
    df.loc[0, "value"] = 0.0
    with pytest.raises(ValueError):
        control_trend(df)


def test_recovery_index_worked_example():
    # (0.3 / 0.4) / 1.25 = 0.75 / 1.25 = 0.6
    assert recovery_index(0.3, 0.4, 1.25) == pytest.approx(0.6, abs=1e-12)
    # A point that moves exactly with its fire's trend has RI = 1.
    assert recovery_index(0.4 * 0.8, 0.4, 0.8) == pytest.approx(1.0, abs=1e-12)


def test_point_year_ri_uses_own_fire_trend_for_each_index():
    trends = pd.DataFrame([
        ("F1", "nbr", 2011, 1.25), ("F1", "ndvi", 2011, 0.8),
        ("F2", "nbr", 2011, 0.5), ("F2", "ndvi", 2011, 2.0),
    ], columns=["event_id", "idx", "summer_year", "trend"])
    summers = pd.DataFrame([
        ("P1", "F1", False, 2011, 1, "post", 0.3, 0.4, 0.4, 0.5),
        ("P2", "F2", True, 2011, 1, "post", 0.3, 0.4, 0.4, 0.5),
        ("P3", "F2", True, 2012, 2, "post", 0.3, 0.4, 0.4, 0.5),   # no trend for 2012
    ], columns=["point_id", "event_id", "is_control", "summer_year", "rel_year", "period",
                "nbr", "baseline_nbr", "ndvi", "baseline_ndvi"])
    out = point_year_ri(summers, trends).set_index("point_id")
    assert out.loc["P1", "ri_nbr"] == pytest.approx(0.6, abs=1e-12)    # 0.75 / 1.25
    assert out.loc["P1", "ri_ndvi"] == pytest.approx(1.0, abs=1e-12)   # 0.8 / 0.8
    assert out.loc["P2", "ri_nbr"] == pytest.approx(1.5, abs=1e-12)    # 0.75 / 0.5
    assert out.loc["P2", "ri_ndvi"] == pytest.approx(0.4, abs=1e-12)   # 0.8 / 2.0
    assert np.isnan(out.loc["P3", "ri_nbr"]) and np.isnan(out.loc["P3", "ri_ndvi"])
    assert list(out.reset_index().columns) == ["point_id", "event_id", "is_control", "summer_year",
                                               "rel_year", "period", "ri_nbr", "ri_ndvi"]


def test_fit_drops_and_counts_control_summers_at_or_below_0():
    # Controls K1 and K2 follow the year effects exactly: value = a x g(year),
    # with g = 1 in the baseline (2007 to 2009), 0.8 in 2011 and 1.2 in 2012,
    # so the trend is 0.8 and 1.2. K3 does too, except NBR -0.05 in 2011 and 0
    # in 2012: those two can't be logged, so they are dropped and counted, and
    # K3's other summers still fit exactly. NDVI is positive everywhere.
    g = {2007: 1.0, 2008: 1.0, 2009: 1.0, 2011: 0.8, 2012: 1.2}
    rel = {2007: -3, 2008: -2, 2009: -1, 2011: 1, 2012: 2}
    rows = []
    for pid, a in [("K1", 0.5), ("K2", 0.3), ("K3", 0.4)]:
        for year, gy in g.items():
            nbr = {("K3", 2011): -0.05, ("K3", 2012): 0.0}.get((pid, year), a * gy)
            rows.append({"point_id": pid, "event_id": "F1", "is_control": True,
                         "summer_year": year, "rel_year": rel[year], "nbr": nbr, "ndvi": a * gy})
    # A burned point's summers are not part of the trend, even at or below 0.
    rows.append({"point_id": "B1", "event_id": "F1", "is_control": False, "summer_year": 2011,
                 "rel_year": 1, "nbr": -0.3, "ndvi": 0.5})
    weights = pd.DataFrame({"point_id": ["K1", "K2", "K3"], "weight": [1.0, 2.0, 1.0]})
    trends, dropped = fit_control_trends(pd.DataFrame(rows), weights)
    counts = dropped.set_index("idx")
    assert counts.loc["nbr", "n_control_summers"] == 15
    assert counts.loc["nbr", "n_dropped_at_or_below_0"] == 2
    assert counts.loc["ndvi", "n_dropped_at_or_below_0"] == 0
    nbr = trends[trends["idx"] == "nbr"].set_index("summer_year")
    assert nbr.loc[2011, "trend"] == pytest.approx(0.8, abs=1e-9)
    assert nbr.loc[2012, "trend"] == pytest.approx(1.2, abs=1e-9)
    assert nbr.loc[2011, "n_controls_in_year"] == 2 and nbr.loc[2009, "n_controls_in_year"] == 3
