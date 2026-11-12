"""Landsat 7 to Landsat 8 NBR calibration (extract/nbr_calibration.py), on
hand-worked toys.

Line to map. D = L7 - L8 and M = (L7 + L8) / 2, fitted as D = a + b M:
  L7 - L8 = a + (b / 2) L7 + (b / 2) L8
  L8 (1 + b / 2) = L7 (1 - b / 2) - a
  L8 = c + d L7 with c = -a / (1 + b / 2) and d = (1 - b / 2) / (1 + b / 2).
  a = -0.02, b = 0.2: c = 0.02 / 1.1 = 1/55 = 0.0181818, d = 0.9 / 1.1 = 9/11 =
  0.8181818; L7 = 0.5 -> L8 = 1/55 + 4.5/11 = 0.4272727. Check: D = 0.0727273,
  M = 0.4636364, a + b M = -0.02 + 0.0927273 = 0.0727273.

Leave one cluster out. Three clusters, each with M = 0.2 and 0.4 and a
constant D: A 0.02, B 0.04, C 0.06 (L7 = M + D/2, L8 = M - D/2). Without A
the fit is a = 0.05, b = 0 (D doesn't move with M), so c = -0.05, d = 1 and
A's held-out gap is mapped L7 - L8 = D - 0.05 = -0.03. Likewise B: fit on A
and C gives a = 0.04, gap 0; C: fit on A and B gives a = 0.03, gap +0.03.

CR2 for a line: the intercept-only case equals the closed form (fire A 1, 3;
B 2; C 6: SE 1.1547005, see test_harmonize_check.py), and the line's
standard errors equal analysis/cr2.py's on a small data set.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "analysis"))
import nbr_calibration as nc  # noqa: E402
from cr2 import cr2  # noqa: E402


def test_fit_line():
    m = np.array([0.1, 0.3, 0.5, 0.7])
    a, b = nc.fit_line(-0.02 + 0.03 * m, m)
    assert a == pytest.approx(-0.02) and b == pytest.approx(0.03)


def test_line_to_map():
    c, d = nc.line_to_map(-0.02, 0.2)
    assert c == pytest.approx(1 / 55, abs=1e-12)
    assert d == pytest.approx(9 / 11, abs=1e-12)
    assert nc.apply_map(0.5, c, d) == pytest.approx(0.4272727, abs=1e-7)
    l7, l8 = 0.5, nc.apply_map(0.5, c, d)
    assert l7 - l8 == pytest.approx(-0.02 + 0.2 * (l7 + l8) / 2, abs=1e-12)


def test_flat_line_is_a_shift():
    c, d = nc.line_to_map(0.03, 0.0)
    assert (c, d) == (pytest.approx(-0.03), pytest.approx(1.0))


def toy_pairs():
    rows = []
    for cluster, gap in (("A", 0.02), ("B", 0.04), ("C", 0.06)):
        for m in (0.2, 0.4):
            rows.append({"cluster_id": cluster, "veg_group": "forest",
                         "l7": m + gap / 2, "l8": m - gap / 2})
    return pd.DataFrame(rows)


def test_leave_one_cluster_out():
    gaps = nc.loco_gaps(toy_pairs())
    np.testing.assert_allclose(gaps, [-0.03, -0.03, 0.0, 0.0, 0.03, 0.03], atol=1e-12)


def test_leave_one_cluster_out_by_group_with_one_group_matches_pooled():
    p = toy_pairs()
    np.testing.assert_allclose(nc.loco_gaps(p, by_group=True), nc.loco_gaps(p), atol=1e-12)


def test_leave_one_cluster_out_by_group_fits_each_group_alone():
    # Shrubland copy of the toy shifted by +0.10 in D: its own lines give the same
    # held-out gaps; the forest rows are unaffected by the shrubland rows.
    f = toy_pairs()
    s = toy_pairs().assign(veg_group="shrubland", cluster_id=lambda x: x["cluster_id"] + "s",
                           l7=lambda x: x["l7"] + 0.05, l8=lambda x: x["l8"] - 0.05)
    gaps = nc.loco_gaps(pd.concat([f, s], ignore_index=True), by_group=True)
    np.testing.assert_allclose(gaps, [-0.03, -0.03, 0, 0, 0.03, 0.03] * 2, atol=1e-12)


def test_cr2_intercept_only_matches_closed_form():
    r = nc.cr2_ols(np.array([1.0, 3.0, 2.0, 6.0]), np.ones((4, 1)), np.array(["A", "A", "B", "C"]))
    assert r["se"][0] == pytest.approx(1.1547005, abs=1e-7)
    assert r["df"] == 2


def test_cr2_line_matches_the_projects_cr2():
    rng = np.random.default_rng(0)
    cluster = np.repeat(list("ABCDEF"), [5, 7, 4, 6, 8, 5])
    x = rng.uniform(0, 1, len(cluster))
    y = 0.1 + 0.5 * x + rng.normal(0, 0.1, len(cluster)) + np.repeat(rng.normal(0, 0.1, 6),
                                                                      [5, 7, 4, 6, 8, 5])
    X = np.column_stack([np.ones(len(x)), x])
    ours, ref = nc.cr2_ols(y, X, cluster), cr2(y, X, cluster)
    np.testing.assert_allclose(ours["beta"], ref["beta"], rtol=1e-10)
    np.testing.assert_allclose(ours["se"], ref["se"], rtol=1e-8)


def test_keep_for_calibration():
    t = pd.DataFrame({
        "summer":        [2014, 2014, 2014, 2015, 2014, 2016],
        "is_control":    [True, True, True, True, False, False],
        "ignition_year": [2008, 2008, 2008, 2008, 2014, 2018],
        "reburn_year":   [np.nan, 2014, 2016, np.nan, np.nan, np.nan],
        "mgmt_year":     [np.nan, np.nan, np.nan, 2013, np.nan, np.nan],
        "prev_fire_year": [np.nan, np.nan, np.nan, np.nan, np.nan, 2016],
    })
    # kept; reburn that year; reburn later; after management; burned point's own
    # fire year; a year the point burned in an earlier fire
    np.testing.assert_array_equal(nc.keep_for_calibration(t), [True, False, True, False, False, False])


def test_calibration_pairs():
    """p1 pairs (L7 NBR 0.40 vs L8 0.42: D -0.02, M 0.41); p2's Landsat 7 summer has 2
    clear scenes; p3 reburned in 2014; p4 is a control managed in 2016, so 2015 counts."""
    def row(p, s, y, clear, nbr, ndvi, ndvi_ols):
        return {"point_id": p, "sensor": s, "summer": y, "clear": clear, "nbr_raw": nbr,
                "ndvi_raw": ndvi, "ndvi_ols": ndvi_ols}
    values = pd.DataFrame([
        row("p1", "L7", 2014, 3, 0.40, 0.60, 0.61), row("p1", "L8", 2014, 4, 0.42, 0.62, 0.62),
        row("p2", "L7", 2014, 2, 0.30, 0.50, 0.51), row("p2", "L8", 2014, 5, 0.31, 0.52, 0.52),
        row("p3", "L7", 2014, 5, 0.30, 0.50, 0.51), row("p3", "L8", 2014, 5, 0.31, 0.52, 0.52),
        row("p4", "L7", 2015, 5, 0.20, 0.40, 0.41), row("p4", "L8", 2015, 5, 0.25, 0.45, 0.45)])
    points = pd.DataFrame({"point_id": ["p1", "p2", "p3", "p4"], "event_id": ["F"] * 4,
                           "is_control": [False, False, False, True],
                           "reburn_year": [np.nan, np.nan, 2014, np.nan],
                           "mgmt_year": [np.nan, np.nan, np.nan, 2016],
                           "prev_fire_year": [np.nan] * 4})
    fires = pd.DataFrame({"event_id": ["F"], "veg_group": ["forest"], "cluster_id": ["F"],
                          "ignition_year": [2008]})
    pairs, counts = nc.calibration_pairs(values, points, fires)
    assert pairs["point_id"].tolist() == ["p1", "p4"]
    p1 = pairs.iloc[0]
    assert (p1["l7"], p1["l8"], p1["ndvi_l7"], p1["ndvi_l7_adj"], p1["ndvi_l8"]) == (0.40, 0.42, 0.60, 0.61, 0.62)
    assert p1["d"] == pytest.approx(-0.02) and p1["m"] == pytest.approx(0.41)
    # usable: every row but p2's Landsat 7 (7); dropped by the rule: p3's two rows
    assert counts == {"sampled": 8, "usable": 7, "dropped_by_rule": 2}


@pytest.mark.parametrize("gaps, ok", [
    ({"forest": -0.0015, "shrubland": -0.0015}, True),
    ({"forest": -0.0050, "shrubland": 0.0}, True),       # 0.005 doesn't exceed 0.005
    ({"forest": -0.0220, "shrubland": -0.0062}, False),
])
def test_landsat_5_gate(gaps, ok):
    assert nc.landsat5_gate(gaps)[0] is ok


@pytest.mark.parametrize("groups, fifths, ok", [
    ({"forest": (0.004, 0.007), "shrubland": (-0.004, -0.019)}, [0.009, -0.009], True),
    ({"forest": (0.005, 0.007), "shrubland": (-0.004, -0.019)}, [0.0], False),     # 0.005 not under
    ({"forest": (0.004, 0.003), "shrubland": (-0.004, -0.019)}, [0.0], False),     # larger than raw
    ({"forest": (0.004, 0.007), "shrubland": (-0.004, -0.019)}, [0.0, 0.01], False),  # a fifth at 0.01
])
def test_validation_rule(groups, fifths, ok):
    assert nc.validation_pass(groups, fifths)[0] is ok
