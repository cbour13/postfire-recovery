"""Robustness harness (analysis/robustness.py).

Known answers, worked by hand:
1. Six-summer baseline (check j). RI6 = RI x (B3 / B6) x exp(m6 - m3) equals
   the index built directly on six summers, (x / B6) / exp(e_t - m6).
   Toy fire: year effects e(-6..-1) = 0.10, 0.00, -0.20, 0.05, 0.15, -0.10, so
   m6 = 0 and m3 = 0.1 / 3; e_t = 0.30. Toy point: NBR 0.4, 0.5, (invalid),
   0.45, 0.5, 0.55 before the fire, 0.3 in year t, plus a valid summer at
   -4 of a second point with NBR -0.05 (left out: a log needs NBR > 0).
   B3 = exp(mean(ln 0.45, ln 0.5, ln 0.55)), B6 = exp(mean of the five logs).
2. Common threshold (check k): the weighted 10th percentile of every fire's
   control-summers in the bin. Bin 1-5: RI 0.5 (w 0.3), 0.9, 1.0 (w 1) from
   fire A and 0.7 (w 2), 1.1 (w 1) from B; total 5.3, cumulative
   0.3 / 5.3 = 0.057 < 0.1, then 2.3 / 5.3 >= 0.1 -> 0.7. Bin 6-10: only
   A's 0.8 and 0.95 (w 1 each) -> 0.8, given to B too.
3. Disturbance flags (check i): a burned point flagged in year 3 has summers
   3 onward made unnatural and its natural record ends by "disturbance"; a
   control flagged in year 4 loses its summers 4 and 5 from the thresholds.
4. Distance to the perimeter (check c): square perimeter [0, 1000] x
   [0, 1000] m; (2500, 500) -> 1500; (500, 3500) -> 2500; (-3000, -4000) ->
   5000 (to the corner); a point of another fire is measured to its own.
5. Reburn groups (check d), mirroring management.targeting: treated = record
   ended by reburn with years 1 and 2 natural; never = natural to the end of
   the data with no reburn record; check = no reburn record at all.
6. The main specification reproduces the first analysis (stage 1,
   Kaplan-Meier, H4, stage 2) exactly, with 9,999 draws where it used them.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import robustness as rb  # noqa: E402

RESULTS = ROOT / "data" / "results"


def test_six_summer_identity():
    effects = dict(zip((-6, -5, -4, -3, -2, -1), (0.10, 0.00, -0.20, 0.05, 0.15, -0.10)))
    trends = pd.DataFrame({"event_id": "F", "idx": "nbr", "rel_year": list(effects),
                           "year_effect": list(effects.values())})
    m = rb.trend_means(trends).set_index(["event_id", "idx"])
    assert m.loc[("F", "nbr"), "m6"] == pytest.approx(0.0)
    assert m.loc[("F", "nbr"), "m3"] == pytest.approx(0.1 / 3)

    pre = pd.DataFrame({
        "point_id": ["p"] * 6 + ["q"],
        "rel_year": [-6, -5, -4, -3, -2, -1, -4],
        "valid": [True, True, False, True, True, True, True],
        "nbr": [0.4, 0.5, 0.9, 0.45, 0.5, 0.55, -0.05],
    })
    b6 = rb.six_summer_baselines(pre, "nbr").set_index("point_id")["b6"]
    expect = np.exp(np.mean(np.log([0.4, 0.5, 0.45, 0.5, 0.55])))
    assert b6.loc["p"] == pytest.approx(expect)
    assert "q" not in b6.index

    b3 = np.exp(np.mean(np.log([0.45, 0.5, 0.55])))
    e_t, m3, m6 = 0.30, 0.1 / 3, 0.0
    ri = (0.3 / b3) / np.exp(e_t - m3)
    direct = (0.3 / expect) / np.exp(e_t - m6)
    assert rb.ri6(ri, b3, expect, m6, m3) == pytest.approx(direct, rel=1e-12)


def test_common_threshold():
    control = pd.DataFrame({
        "event_id": ["A", "A", "A", "B", "B", "A", "A"],
        "rel_year": [1, 2, 3, 1, 4, 6, 7],
        "ri": [0.5, 0.9, 1.0, 0.7, 1.1, 0.8, 0.95],
        "weight": [0.3, 1, 1, 2, 1, 1, 1],
    }).assign(ri_nbr=lambda d: d["ri"], ri_ndvi=np.nan)
    t = rb.common_thresholds(control, "nbr", ["A", "B"]).set_index(["event_id", "bin"])
    assert t.loc[("A", "1-5"), "tau_pooled"] == pytest.approx(0.7)
    assert t.loc[("B", "1-5"), "tau_pooled"] == pytest.approx(0.7)
    assert t.loc[("A", "6-10"), "tau_pooled"] == pytest.approx(0.8)
    assert t.loc[("B", "6-10"), "tau_pooled"] == pytest.approx(0.8)
    assert (t.reset_index()["idx"] == "nbr").all()
    assert ("A", "11-15") not in t.index


def test_disturbance_truncation():
    summers = pd.DataFrame({"point_id": ["p"] * 5 + ["r"] * 3, "rel_year": [1, 2, 3, 4, 5, 1, 2, 3],
                            "valid": True, "is_natural": True})
    points = pd.DataFrame({"point_id": ["p", "r"], "natural_end_reason": ["none", "reburn"]})
    flags = pd.Series({"p": 3})
    s, p = rb.censor_at_flags(summers, points, flags)
    assert s.loc[s["point_id"] == "p", "is_natural"].tolist() == [True, True, False, False, False]
    assert s.loc[s["point_id"] == "r", "is_natural"].all()
    assert p.set_index("point_id")["natural_end_reason"].to_dict() == {"p": "disturbance",
                                                                       "r": "reburn"}
    control = pd.DataFrame({"point_id": ["c"] * 5 + ["d"] * 2, "rel_year": [1, 2, 3, 4, 5, 1, 2]})
    kept = rb.drop_flagged_control_summers(control, pd.Series({"c": 4}))
    assert kept.loc[kept["point_id"] == "c", "rel_year"].tolist() == [1, 2, 3]
    assert kept.loc[kept["point_id"] == "d", "rel_year"].tolist() == [1, 2]


def test_distance_to_perimeter():
    perims = gpd.GeoDataFrame({"event_id": ["F", "G"]},
                              geometry=[shapely.box(0, 0, 1000, 1000),
                                        shapely.box(10000, 10000, 11000, 11000)],
                              crs="EPSG:3310")
    pts = pd.DataFrame({"event_id": ["F", "F", "F", "G"], "x": [2500, 500, -3000, 12000],
                        "y": [500, 3500, -4000, 10500]})
    d = rb.distance_to_perimeter(pts, perims)
    assert d.tolist() == pytest.approx([1500, 2500, 5000, 1000])


def test_reburn_groups():
    natural_end = np.array(["reburn", "reburn", "none", "none", "management"], dtype=object)
    last_natural = np.array([5, 1, 10, 10, 4])
    reburn_year = np.array([2010, 2008, np.nan, 2030, np.nan])
    treated, never, check = rb.reburn_groups(natural_end, last_natural, reburn_year)
    assert treated.tolist() == [True, False, False, False, False]
    assert never.tolist() == [False, False, True, False, False]
    assert check.tolist() == [False, False, True, False, True]


@pytest.fixture(scope="module")
def main_set():
    return rb.run_variant(rb.MAIN, n_draws=9999, family_draws=9999, intervals=True)


def test_main_reproduces_stage1(main_set):
    s1 = pd.read_csv(RESULTS / "stage1_coefficients.csv", float_precision="round_trip").set_index("term")
    for term, key in (("sev4", "sev4"), ("dist_km", "dist")):
        assert main_set[f"M1_{key}"] == s1.loc[term, "beta"]
        assert main_set[f"M1_{key}_p"] == s1.loc[term, "p_wcr"]
    assert main_set["M1_sev4_lo"] == pytest.approx(s1.loc["sev4", "ci_lo"], abs=1e-12)
    assert main_set["M1_sev4_hi"] == pytest.approx(s1.loc["sev4", "ci_hi"], abs=1e-12)
    assert main_set["n_points_stage1"] == 27935


def test_main_reproduces_km(main_set):
    km = pd.read_csv(RESULTS / "km_summary.csv", float_precision="round_trip")
    km = km[(km["spec"] == "older") & (km["bound"] == "upper")].set_index(["veg_group", "severity"])
    for veg in ("forest", "shrubland"):
        for sev in ("4", "all"):
            assert main_set[f"M2_{veg}_{sev}"] == km.loc[(veg, sev), "share_by_15"]


def test_main_reproduces_h4(main_set):
    h4 = pd.read_csv(RESULTS / "h4_results.csv", float_precision="round_trip")
    h4 = h4[(h4["version"] == "main") & (h4["bound"] == "upper")].iloc[0]
    assert main_set["M3_h4"] == h4["estimate"]
    assert main_set["M3_h4_p"] == h4["p"]
    assert main_set["M3_h4_lo"] == pytest.approx(h4["ci_lo"], abs=1e-12)
    assert main_set["M3_h4_hi"] == pytest.approx(h4["ci_hi"], abs=1e-12)


def test_main_reproduces_stage2(main_set):
    s2 = pd.read_csv(RESULTS / "stage2_coefficients.csv", float_precision="round_trip")
    s2 = s2[s2["model"] == "main"].set_index("term")
    for term, key in (("rain_per10", "rain"), ("recent", "recent")):
        assert main_set[f"M4_{key}"] == pytest.approx(s2.loc[term, "beta"], abs=1e-12)
        assert main_set[f"M4_{key}_p"] == pytest.approx(s2.loc[term, "p"], abs=1e-12)
