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


# ---- version (g): rain by vegetation group (docs/rain_model_spec.md, section
# 4, added Nov 17 after the results of (a) to (f) were seen). Written before
# the code.
# Hand-worked:
#   Columns. A forest row with 85% of normal and a shrubland row with 120%:
#     "difference" form: rain 8.5 and 12.0; rain x shrubland 0.0 and 12.0.
#     "slopes" form: forest rain 8.5 and 0.0; shrubland rain 0.0 and 12.0.
#   Planted slopes: change = fire effect + 0.002 x rain per 10 points in
#     forest fires, + 0.007 x rain per 10 points in shrubland fires, + 0.01 x
#     temperature anomaly. The fit returns forest 0.002, shrubland 0.007 and
#     their difference 0.007 - 0.002 = 0.005, in both forms.
#   Reported rows: the two slopes, the difference and the temperature
#     anomaly; shrubland slope - forest slope = the difference, because the
#     two forms are the same model.

def test_interaction_columns_by_hand():
    f = pd.DataFrame({"point_id": ["p", "q"], "event_id": ["F", "S"], "cluster_id": ["F", "S"],
                      "veg_group": ["forest", "shrubland"], "rel_year": [2, 2], "summer_year": [2010, 2010],
                      "severity_class": [1, 1], "pct": [85.0, 120.0], "temp_anomaly": [0.3, -0.2], "w": [1.0, 1.0]})
    D = rmod.design(f, ["pct"], by_group="difference")
    assert list(D.columns) == ["fire|F", "fire|S", "pct_per10", "pct_per10|shrubland_minus_forest", "temp_anomaly"]
    assert D["pct_per10"].tolist() == pytest.approx([8.5, 12.0])
    assert D["pct_per10|shrubland_minus_forest"].tolist() == pytest.approx([0.0, 12.0])
    S = rmod.design(f, ["pct"], by_group="slopes")
    assert list(S.columns) == ["fire|F", "fire|S", "pct_per10|forest", "pct_per10|shrubland", "temp_anomaly"]
    assert S["pct_per10|forest"].tolist() == pytest.approx([8.5, 0.0])
    assert S["pct_per10|shrubland"].tolist() == pytest.approx([0.0, 12.0])
    assert list(rmod.design(f, ["pct"]).columns) == ["fire|F", "fire|S", "pct_per10", "temp_anomaly"]   # (a) unchanged


def planted_by_group(f):
    slope = f["veg_group"].map({"forest": 0.002, "shrubland": 0.007})
    return (f["event_id"].map({"A": 0.02, "B": -0.01, "C": 0.03, "D": 0.0}) + slope * f["pct"] / 10
            + 0.01 * f["temp_anomaly"])


def test_planted_slopes_by_group_are_recovered():
    f = frame()
    y = planted_by_group(f).to_numpy()
    D = rmod.design(f, ["pct"], by_group="difference")
    S = rmod.design(f, ["pct"], by_group="slopes")
    assert np.linalg.matrix_rank(D.to_numpy()) == D.shape[1] and np.linalg.matrix_rank(S.to_numpy()) == S.shape[1]
    d = dict(zip(D.columns, rmod.wls(y, D.to_numpy(), f["w"].to_numpy())))
    s = dict(zip(S.columns, rmod.wls(y, S.to_numpy(), f["w"].to_numpy())))
    assert d["pct_per10"] == pytest.approx(0.002, abs=1e-10)
    assert d["pct_per10|shrubland_minus_forest"] == pytest.approx(0.005, abs=1e-10)
    assert s["pct_per10|forest"] == pytest.approx(0.002, abs=1e-10)
    assert s["pct_per10|shrubland"] == pytest.approx(0.007, abs=1e-10)
    assert d["temp_anomaly"] == pytest.approx(0.01, abs=1e-10) and s["temp_anomaly"] == pytest.approx(0.01, abs=1e-10)


def test_version_g_rows():
    parts = []
    for k in range(3):                      # 12 fires, each its own cluster: 6 forest, 6 shrubland
        part = frame()
        part["y0"] = planted_by_group(part)
        for col in ("event_id", "cluster_id", "point_id"):
            part[col] = part[col] + str(k)
        part["pct"] = part["pct"] + 7.0 * k * (part["rel_year"] % 3)
        parts.append(part)
    f = pd.concat(parts, ignore_index=True)
    slope = f["veg_group"].map({"forest": 0.002, "shrubland": 0.007})
    f["d_ri"] = f["y0"] + slope * 7.0 * (f["event_id"].str[-1].astype(int)) * (f["rel_year"] % 3) / 10 \
        + np.random.default_rng(11).normal(0, 0.0005, len(f))
    rows = pd.DataFrame(rmod.fit_version(f, "g", "rain by vegetation group", ["pct"], by_group=True)).set_index("term")
    assert list(rows.index) == ["pct_per10|forest", "pct_per10|shrubland", "pct_per10|shrubland_minus_forest",
                                "temp_anomaly"]
    est = rows["estimate"]
    assert est["pct_per10|shrubland"] - est["pct_per10|forest"] == pytest.approx(est["pct_per10|shrubland_minus_forest"], abs=1e-10)
    assert est["pct_per10|forest"] == pytest.approx(0.002, abs=5e-4)
    assert est["pct_per10|shrubland"] == pytest.approx(0.007, abs=5e-4)
    assert est["pct_per10|shrubland_minus_forest"] == pytest.approx(0.005, abs=5e-4)
    assert ((rows["ci_lo"] < rows["estimate"]) & (rows["estimate"] < rows["ci_hi"])).all()
    assert rows["p_wcr"].between(0, 1).all() and (rows["point_years"] == len(f)).all() and (rows["clusters"] == 12).all()
    assert rows.loc["pct_per10|shrubland_minus_forest", "unit"] == "per 10 points of normal, shrubland minus forest"
