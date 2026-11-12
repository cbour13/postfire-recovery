"""The sensor harmonization check (extract/harmonization_check.py): the
statistics, pairing and selection rules, on hand-worked toys.

Cluster interval for a mean (CR2, df = fires - 1). Toy: fire A values 1, 3;
fire B 2; fire C 6. N = 4, mean 3. Residuals summed by fire: A -2, B -1,
C 3. For an intercept-only fit the CR2 adjustment of fire g is
(1 - n_g / N)^-1/2, so
  V = (1 / N^2) sum_g (sum of g's residuals)^2 / (1 - n_g / N)
    = (1 / 16) (4 / 0.5 + 1 / 0.75 + 9 / 0.75) = 21.333333 / 16 = 1.333333
  SE = 1.1547005, df = 2, t(0.975, 2) = 4.3026527
  interval 3 -+ 4.9682752 = -1.9682752 to 7.9682752.

Median interval, resampling fires: with one fire every draw is that fire, so
the interval is the median itself. Fires A (0, 0) and B (10, 10): a draw is
AA (median 0), BB (10) or AB (5); AA and BB each come up a quarter of the
time, so the 2.5th and 97.5th percentiles are 0 and 10; the median is 5.

Pass rule: the harmonized mean NBR gap must be at most half the raw one in
absolute value and under 0.01.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "analysis"))
import harmonization_check as hc  # noqa: E402
from cr2 import cr2  # noqa: E402


def toy_values():
    return np.array([1.0, 3.0, 2.0, 6.0]), np.array(["A", "A", "B", "C"])


def test_cluster_mean_interval():
    v, fire = toy_values()
    r = hc.cluster_mean_ci(v, fire)
    assert r["mean"] == pytest.approx(3.0)
    assert r["se"] == pytest.approx(1.1547005, abs=1e-7)
    assert r["df"] == 2 and r["n"] == 4 and r["fires"] == 3
    assert r["low"] == pytest.approx(-1.9682752, abs=1e-6)
    assert r["high"] == pytest.approx(7.9682752, abs=1e-6)


def test_cluster_se_matches_the_projects_cr2():
    v, fire = toy_values()
    full = cr2(v, np.ones((4, 1)), fire)
    assert hc.cluster_mean_ci(v, fire)["se"] == pytest.approx(full["se"][0], rel=1e-10)


def test_cluster_interval_needs_two_fires():
    r = hc.cluster_mean_ci(np.array([1.0, 2.0]), np.array(["A", "A"]))
    assert r["mean"] == pytest.approx(1.5)
    assert np.isnan(r["se"]) and np.isnan(r["low"]) and np.isnan(r["high"])


def test_median_interval():
    r = hc.median_ci(np.array([1.0, 2.0, 3.0]), np.array(["A"] * 3))
    assert (r["median"], r["low"], r["high"]) == (2.0, 2.0, 2.0)
    r = hc.median_ci(np.array([0.0, 0.0, 10.0, 10.0]), np.array(["A", "A", "B", "B"]))
    assert (r["median"], r["low"], r["high"]) == (5.0, 0.0, 10.0)


def test_level_bins():
    np.testing.assert_array_equal(
        hc.level_bins(np.array([5.0, 1, 4, 2, 6, 3]), np.array(["f"] * 6), 3), [2, 0, 1, 0, 2, 1])
    np.testing.assert_array_equal(
        hc.level_bins(np.array([1.0, 2, 3, 10, 20, 30]), np.array(list("aaabbb")), 3),
        [0, 1, 2, 0, 1, 2])


@pytest.mark.parametrize("raw, harmonized, ok", [
    (-0.015, -0.006, True),     # cut by more than half, under 0.01
    (-0.015, 0.0075, True),     # exactly half is enough
    (-0.015, -0.008, False),    # cut by less than half
    (-0.030, -0.012, False),    # cut by more than half but not under 0.01
    (0.020, 0.010, False),      # 0.01 is not under 0.01
])
def test_pass_rule(raw, harmonized, ok):
    assert hc.pass_rule(raw, harmonized) is ok


def test_before_events():
    summer = np.array([2014, 2014, 2014, 2014])
    reburn = np.array([np.nan, 2014, 2015, np.nan])
    mgmt = np.array([np.nan, np.nan, np.nan, 2013])
    np.testing.assert_array_equal(hc.before_events(summer, reburn, mgmt), [True, False, True, False])


def test_pair_up():
    cols = {f"{i}_{v}": np.nan for i in hc.INDICES for v in hc.VERSIONS}
    rows = [  # point, sensor, summer, clear, nbr (all versions), ndvi (all versions)
        ("p1", "L7", 2014, 3, 0.40, 0.60), ("p1", "L8", 2014, 4, 0.42, 0.62),
        ("p2", "L7", 2014, 2, 0.30, 0.50), ("p2", "L8", 2014, 6, 0.31, 0.51),   # L7 too few scenes
        ("p3", "L7", 2014, 5, 0.20, 0.40),                                       # no L8 row
        ("p4", "L7", 2015, 3, np.nan, np.nan), ("p4", "L8", 2015, 3, 0.1, 0.2),  # no L7 value
    ]
    frame = pd.DataFrame([{**cols, "point_id": p, "sensor": s, "summer": y, "clear": c,
                           **{f"nbr_{v}": n for v in hc.VERSIONS},
                           **{f"ndvi_{v}": d for v in hc.VERSIONS}} for p, s, y, c, n, d in rows])
    pairs = hc.pair_up(frame, "L7", "L8")
    assert pairs["point_id"].tolist() == ["p1"]
    for v in hc.VERSIONS:
        assert pairs[f"nbr_diff_{v}"].iloc[0] == pytest.approx(-0.02)
        assert pairs[f"nbr_ratio_{v}"].iloc[0] == pytest.approx(0.40 / 0.42)
        assert pairs[f"ndvi_diff_{v}"].iloc[0] == pytest.approx(-0.02)
    assert pairs["nbr_level"].iloc[0] == pytest.approx(0.41)


def test_summarize_groups():
    pairs = pd.DataFrame({"veg_group": ["forest"] * 3 + ["shrubland"] * 2,
                          "event_id": ["A", "A", "B", "C", "D"],
                          **{f"nbr_diff_{v}": [1.0, 3.0, 2.0, -1.0, 1.0] for v in hc.VERSIONS},
                          **{f"ndvi_diff_{v}": [0.0] * 5 for v in hc.VERSIONS}})
    t = hc.summarize(pairs, ["veg_group"], "nbr").set_index("veg_group")
    assert t.loc["forest", "n"] == 3 and t.loc["forest", "fires"] == 2
    assert t.loc["forest", "mean_raw"] == pytest.approx(2.0)
    assert t.loc["forest", "median_raw"] == pytest.approx(2.0)
    assert t.loc["shrubland", "mean_ols"] == pytest.approx(0.0)


def test_level_table():
    # Ten pairs, two per fifth. Fifth 0 holds the two lowest levels: L7 0.08 and 0.12
    # against L8 0.10 and 0.10 -> differences -0.02, 0.02 (mean 0); ratios 0.8, 1.2
    # (mean 1.0); ratio of means 0.10 / 0.10 = 1.0.
    l7 = np.array([0.08, 0.12, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    l8 = np.array([0.10, 0.10, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    pairs = pd.DataFrame({"nbr_level": (l7 + l8) / 2,
                          **{f"nbr_older_{v}": l7 for v in hc.VERSIONS},
                          **{f"nbr_newer_{v}": l8 for v in hc.VERSIONS},
                          **{f"nbr_diff_{v}": l7 - l8 for v in hc.VERSIONS},
                          **{f"nbr_ratio_{v}": l7 / l8 for v in hc.VERSIONS}})
    t = hc.level_table(pairs, 5)
    first = t.iloc[0]
    assert first["n"] == 2
    assert first["mean_diff_raw"] == pytest.approx(0.0, abs=1e-12)
    assert first["mean_ratio_raw"] == pytest.approx(1.0)
    assert first["ratio_of_means_raw"] == pytest.approx(1.0)
    assert first["newer_at_or_below_0"] == 0
    assert (t["mean_diff_raw"].iloc[1:] == 0).all()


def test_level_fit():
    # difference = 0.01 + 0.1 x level exactly -> intercept 0.01, slope 0.1
    level = np.array([0.1, 0.3, 0.5, 0.7])
    pairs = pd.DataFrame({"nbr_level": level,
                          **{f"nbr_diff_{v}": 0.01 + 0.1 * level for v in hc.VERSIONS}})
    fit = hc.level_fit(pairs).set_index("version")
    assert fit.loc["raw", "intercept"] == pytest.approx(0.01)
    assert fit.loc["raw", "slope"] == pytest.approx(0.1)


def test_fire_draw():
    """The draw approved before the check: default_rng(42), 3 fires per group from
    the fires sorted by event_id."""
    import duckdb
    con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
    fires = con.sql("SELECT event_id, fire_name, fire_group, veg_group FROM stg_fires").df()
    con.close()
    d = hc.draw_fires(fires)
    assert sorted(d.loc[d["veg_group"] == "forest", "fire_name"]) == [
        "CARR", "CASTLE", "LIME COMPLEX (LIME)"]
    assert sorted(d.loc[d["veg_group"] == "shrubland", "fire_name"]) == ["ALAMO", "BULL", "COYOTE"]
