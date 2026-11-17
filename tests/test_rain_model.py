"""analysis/rain_model.py: the rain model on yearly changes in the recovery
index (docs/rain_model_spec.md, sections 3 and 4). Written before the code.

Hand-worked:
  Point-years: a point with post-fire years 1 to 5, year 3 not valid, gives
    rows for t = 2 (years 1 and 2 observed) and t = 5 (4 and 5); its change in
    the index is the difference of the two years' values (0.5 - 0.3 = 0.2 for
    t = 2). A point no longer natural in year 4 gives no row for t = 4 or 5.
  Dependent columns: of a, b and a + b the third is dropped, in that order.
  Design: fire indicators; years since fire by vegetation group without year
    2; severity by group without severity 1; the measure per 10 points (85 ->
    8.5); the temperature anomaly; with calendar-year indicators the matrix
    keeps full column rank.
  A coefficient planted exactly is recovered: change = fire effect + 0.004 x
    rain per 10 points + 0.01 x temperature anomaly.
  Two-way clustered variance of a mean (one column of ones) for y = 1, 3, 2,
    6 with clusters (1, 1, 2, 2) and years (1, 2, 1, 2): residuals -2, 0, -1,
    3; clustered 8/16 = 0.5, by year 18/16 = 1.125, intersection 14/16 =
    0.875; two-way 0.75 without small-sample factors, and with them
    2 x 0.5 + 2 x 1.125 - (4/3) x 0.875 = 2.083333. When the second grouping
    equals the first the two-way variance is the one-way variance.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import rain_model as rmod  # noqa: E402


def test_point_years_by_hand():
    s = pd.DataFrame({"point_id": ["p"] * 5 + ["q"] * 5, "event_id": "F", "rel_year": [1, 2, 3, 4, 5] * 2,
                      "summer_year": [2011, 2012, 2013, 2014, 2015] * 2,
                      "valid": [True, True, False, True, True] + [True] * 5,
                      "is_natural": [True] * 5 + [True, True, True, False, False],
                      "ri_nbr": [0.3, 0.5, 0.6, 0.7, 0.9] + [0.2, 0.3, 0.5, 0.6, 0.7],
                      "raw_ratio": [0.4, 0.5, 0.6, 0.7, 0.8] * 2})
    py = rmod.point_years(s)
    assert list(zip(py["point_id"], py["rel_year"])) == [("p", 2), ("p", 5), ("q", 2), ("q", 3)]
    first = py.iloc[0]
    assert first["d_ri"] == pytest.approx(0.2) and first["d_raw"] == pytest.approx(0.1) and first["summer_year"] == 2012


def test_drop_dependent_by_hand():
    X = pd.DataFrame({"a": [1.0, 0.0, 1.0, 2.0], "b": [0.0, 1.0, 1.0, 1.0]})
    X["a_plus_b"] = X["a"] + X["b"]
    assert list(rmod.drop_dependent(X).columns) == ["a", "b"]


def frame(n_years=6):
    rows = []
    rng = np.random.default_rng(0)
    for fire, veg, ign in (("A", "forest", 2003), ("B", "forest", 2005), ("C", "shrubland", 2004), ("D", "shrubland", 2007)):
        for t in range(2, 2 + n_years):
            for sev in (1, 2, 3, 4):
                rows.append({"point_id": f"{fire}{sev}", "event_id": fire, "cluster_id": fire, "veg_group": veg,
                             "rel_year": t, "summer_year": ign + t, "severity_class": sev,
                             "pct": rng.uniform(40, 180), "temp_anomaly": rng.normal(), "w": 1.0})
    f = pd.DataFrame(rows)
    key = f[["event_id", "summer_year"]].drop_duplicates().assign(pct_fire=lambda d: rng.uniform(40, 180, len(d)),
                                                                  temp_fire=lambda d: rng.normal(size=len(d)))
    f = f.drop(columns=["pct", "temp_anomaly"]).merge(key, on=["event_id", "summer_year"])
    return f.rename(columns={"pct_fire": "pct", "temp_fire": "temp_anomaly"})


def test_design_by_hand():
    f = frame()
    X = rmod.design(f, ["pct"])
    cols = list(X.columns)
    assert cols[:4] == ["fire|A", "fire|B", "fire|C", "fire|D"]
    assert "ysf|forest|3" in cols and "ysf|forest|2" not in cols and "sev|shrubland|4" in cols and "sev|forest|1" not in cols
    assert cols[-2:] == ["pct_per10", "temp_anomaly"]
    assert X["pct_per10"].to_numpy() == pytest.approx(f["pct"].to_numpy() / 10)
    Xb = rmod.design(f, ["pct"], calendar=True)
    assert any(c.startswith("cal|") for c in Xb.columns)
    assert np.linalg.matrix_rank(Xb.to_numpy()) == Xb.shape[1]
    assert np.linalg.matrix_rank(X.to_numpy()) == X.shape[1]


def test_planted_coefficient_is_recovered():
    f = frame()
    f["y"] = f["event_id"].map({"A": 0.02, "B": -0.01, "C": 0.03, "D": 0.0}) + 0.004 * f["pct"] / 10 + 0.01 * f["temp_anomaly"]
    X = rmod.design(f, ["pct"])
    beta = rmod.wls(f["y"].to_numpy(), X.to_numpy(), f["w"].to_numpy())
    assert beta[list(X.columns).index("pct_per10")] == pytest.approx(0.004, abs=1e-10)
    assert beta[list(X.columns).index("temp_anomaly")] == pytest.approx(0.01, abs=1e-10)


def test_two_way_variance_by_hand():
    y, X, w = np.array([1.0, 3.0, 2.0, 6.0]), np.ones((4, 1)), np.ones(4)
    g, t = np.array([1, 1, 2, 2]), np.array([1, 2, 1, 2])
    assert rmod.twoway_variance(y, X, w, g, t, small_sample=False)[0, 0] == pytest.approx(0.75)
    assert rmod.twoway_variance(y, X, w, g, t, small_sample=True)[0, 0] == pytest.approx(2.083333, abs=1e-6)
    one_way = rmod.cluster_variance(y, X, w, g, small_sample=True)[0, 0]
    assert one_way == pytest.approx(1.0)
    assert rmod.twoway_variance(y, X, w, g, g, small_sample=True)[0, 0] == pytest.approx(one_way)


# ---- weights, weather and the bootstrap computed from cluster sums.
# Hand-worked or known by construction:
#   Weight: area weight 2.0 x censoring weight 0.9 at that year = 1.8; a
#     point-year without a censoring weight is an error.
#   Weather: a row for summer 2012 gets water year 2012's measures and, as
#     pct_prev, water year 2011's percent of normal (80 and 120 below).
#   The bootstrap from per-cluster sums is the registered bootstrap in a
#     different order of arithmetic, so on any data it must give the same t,
#     standard error and p as wild_bootstrap.wcr_test with the same Webb
#     draws, for a test of zero and of another value, and the same interval
#     ends as stage1.wcr_interval (to the bisection's own tolerance).
#   H3 rows: the "registered" row is stage 2's own fit; a rain measure twice
#     as large gives half the coefficient and the same p.

def test_weights_by_hand():
    py = pd.DataFrame({"point_id": ["p", "p"], "rel_year": [2, 3], "area_weight": [2.0, 2.0]})
    ipcw = pd.DataFrame({"point_id": ["p", "p", "p"], "idx": ["nbr", "nbr", "ndvi"], "rel_year": [2, 3, 2],
                         "weight": [0.9, 1.1, 5.0]})
    assert rmod.add_weights(py, ipcw)["w"].tolist() == pytest.approx([1.8, 2.2])
    with pytest.raises(ValueError):
        rmod.add_weights(py, ipcw[ipcw["rel_year"] != 3])


def test_weather_by_hand():
    py = pd.DataFrame({"point_id": ["p"], "event_id": ["F"], "summer_year": [2012]})
    wy = pd.DataFrame({"event_id": ["F", "F", "F"], "water_year": [2011, 2012, 2012], "source": ["firewide"] * 2 + ["centre"],
                       "pct": [120.0, 80.0, 70.0], "pct_octapr": [110.0, 90.0, 60.0],
                       "p_minus_et0_z": [0.5, -0.5, -1.0], "temp_anomaly": [0.2, 0.7, 0.9]})
    out = rmod.add_weather(py, wy, "firewide").iloc[0]
    assert (out["pct"], out["pct_octapr"], out["p_minus_et0_z"], out["temp_anomaly"], out["pct_prev"]) == (80.0, 90.0, -0.5, 0.7, 120.0)
    with pytest.raises(ValueError):
        rmod.add_weather(py, wy, "centre")          # no water year 2011 for the centre cell here


def toy_regression(seed=3):
    rng = np.random.default_rng(seed)
    n, cluster = 180, np.repeat(np.arange(9), 20)
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n) + 0.1 * cluster, rng.uniform(size=n)])
    y = X @ np.array([0.5, 0.3, -0.2, 0.1]) + rng.normal(size=n) + rng.normal(size=9)[cluster]
    return y, X, cluster, rng.uniform(0.5, 2.0, n)


def test_bootstrap_from_cluster_sums_matches_registered():
    import wild_bootstrap as wb
    y, X, cluster, w = toy_regression()
    v = wb.webb_weights(9, 499, np.random.default_rng(7))
    m = rmod.cluster_moments(y, X, cluster, w)
    for j in (1, 2):
        for b0 in (0.0, 0.25):
            ours = rmod.wcr_from_moments(m, j, v, b0)
            theirs = wb.wcr_test(y - b0 * X[:, j], X, cluster, j, weights=w, v=v)
            assert ours["t"] == pytest.approx(theirs["t"], rel=1e-9)
            assert ours["se"] == pytest.approx(theirs["se"], rel=1e-9)
            assert ours["p"] == theirs["p"]
            assert ours["beta"] == pytest.approx(theirs["beta"] + b0, rel=1e-9)


def test_interval_from_cluster_sums_matches_registered():
    sys.path.insert(0, str(ROOT / "sql"))
    import stage1
    y, X, cluster, w = toy_regression()
    ours = rmod.wcr_test_and_interval(y, X, cluster, 1, w, n_draws=499, seed=42)
    lo, hi = stage1.wcr_interval(y, X, cluster, 1, weights=w, n_draws=499, seed=42)
    assert ours["ci_lo"] == pytest.approx(lo, abs=1e-5 * ours["se"])
    assert ours["ci_hi"] == pytest.approx(hi, abs=1e-5 * ours["se"])
    assert ours["ci_lo"] < ours["beta"] < ours["ci_hi"]


def test_h3_rows_by_construction():
    import stage2
    rng = np.random.default_rng(5)
    fires = pd.DataFrame({"event_id": [f"F{i}" for i in range(12)], "cluster_id": [f"C{i // 2}" if i < 6 else f"S{i}" for i in range(12)],
                          "veg_group": ["forest", "shrubland"] * 6, "fire_group": ["older"] * 7 + ["recent"] * 5,
                          "rain_y12_pct": rng.uniform(60, 140, 12), "fire_effect": rng.normal(0.6, 0.2, 12)})
    measures = pd.DataFrame({"event_id": fires["event_id"], "rain_y12_pct": fires["rain_y12_pct"],
                             "rain_y12_firewide": 2 * fires["rain_y12_pct"], "rain_ignition_pct": fires["rain_y12_pct"] + 5,
                             "rain_24m_pct": fires["rain_y12_pct"],
                             "rain_y12_centroid_cell": fires["rain_y12_pct"]}).sample(frac=1, random_state=1)
    rows = rmod.h3_rows(fires, measures).set_index("row")
    own = stage2.fit("main", fires["fire_effect"].to_numpy(), stage2.design(fires), fires["cluster_id"].to_numpy())
    own = own[own["term"] == "rain_per10"].iloc[0]
    assert rows.loc["registered", "beta_per10"] == pytest.approx(own["beta"]) and rows.loc["registered", "p"] == pytest.approx(own["p"])
    assert rows.loc["fire_wide", "beta_per10"] == pytest.approx(own["beta"] / 2) and rows.loc["fire_wide", "p"] == pytest.approx(own["p"])
    assert rows.loc["from_ignition_24_months", "beta_per10"] == pytest.approx(own["beta"])
    assert rows.loc["from_ignition", "beta_per10"] == pytest.approx(own["beta"])      # a shift moves the intercept only
    assert rows.loc["centroid_cell", "beta_per10"] == pytest.approx(own["beta"])
