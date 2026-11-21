"""external_test/evaluate.py and external_test/sensor_gaps.py: the external
test's evaluation (docs/external_test_spec.md, rules j to p with their
readings, amendments 1 and 2). Written before the code.

Hand-worked:
  Rule j's reading. With the benchmark +0.061: an interval 0.01 to 0.05 is
    entirely above zero and below the benchmark: "a gain confirmed, smaller
    than"; 0.02 to 0.09 holds the benchmark: "a gain confirmed, consistent
    with"; 0.07 to 0.12: "a gain confirmed, larger than". -0.01 to 0.08
    holds zero and the benchmark: consistent with validation, no gain can't
    be ruled out. -0.02 to 0.05 holds zero but not the benchmark: weaker
    than validation, no detectable gain. -0.08 to -0.01: contradicts
    validation. Against +0.034 the interval 0.01 to 0.05 is "consistent
    with".
  The lead and its interval. Four fires: A +0.10 and B +0.30 in cluster 1,
    C -0.10 in cluster 2, D undefined in cluster 3. The lead is the mean
    over fires with a score: (0.10 + 0.30 - 0.10) / 3 = 0.10. A draw takes 3
    clusters with replacement and every fire of each: clusters 1, 1, 2 give
    (0.10 + 0.30 + 0.10 + 0.30 - 0.10) / 5 = 0.14; clusters 3, 3, 3 give no
    score and the draw is left out.
    Two one-fire clusters with leads +0.1 and -0.1: a draw is 0.1, 0 or -0.1
    with chances 1/4, 1/2, 1/4, so the 2.5th and 97.5th percentiles are -0.1
    and 0.1, and the one-sided p, (1 + draws at or below 0) / (draws + 1),
    is near 0.75.
  The one-sided p of a wild bootstrap: observed t = -2 and bootstrap t of
    -3, -1, 0, 2: one of four is at or below -2, p = 0.25.
  Inside (amendment 2). A forest fire in ecoregion 5 is inside and in 6
    outside; a shrubland fire in 6 is inside and in 5 outside; 8 is inside
    for both.
  Clusters in a subset. Fires A, B (cluster A) and C (cluster C): with only
    B and C kept, B stays in cluster A's group alone and C in its own: two
    clusters.
  Sensor gaps. The NBR line 0.0216 + 0.978 x maps 0.5 to 0.5106. Pairs with
    corrected gaps 0.002, 0.004 (forest) and -0.008, -0.004 (shrubland):
    forest mean 0.003 is within 0.005; shrubland mean -0.006 is not. Ten
    pairs with levels 0.0 to 0.9 fall two to a fifth in order; with gaps
    0.001, 0.003, ... the first fifth's mean gap is 0.002.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_test"))
import evaluate as ev  # noqa: E402
import sensor_gaps as sg  # noqa: E402


def test_rule_j_reading_by_hand():
    assert ev.reading(0.01, 0.05, 0.061) == "a gain confirmed, smaller than +0.061"
    assert ev.reading(0.02, 0.09, 0.061) == "a gain confirmed, consistent with +0.061"
    assert ev.reading(0.07, 0.12, 0.061) == "a gain confirmed, larger than +0.061"
    assert ev.reading(-0.01, 0.08, 0.061) == "consistent with validation (+0.061), but no gain can't be ruled out"
    assert ev.reading(-0.02, 0.05, 0.061) == "weaker than validation (+0.061), no detectable gain"
    assert ev.reading(-0.08, -0.01, 0.061) == "contradicts validation"
    assert ev.reading(0.01, 0.05, 0.034) == "a gain confirmed, consistent with +0.034"
    assert ev.BENCHMARKS == (0.061, 0.034)


def test_lead_by_hand():
    diff = pd.Series({"A": 0.10, "B": 0.30, "C": -0.10, "D": np.nan})
    cluster = {"A": 1, "B": 1, "C": 2, "D": 3}
    assert ev.lead(diff) == pytest.approx(0.10)
    sums, counts, ids = ev.cluster_sums(diff, cluster)
    assert ids == [1, 2, 3] and sums.tolist() == pytest.approx([0.40, -0.10, 0.0]) and counts.tolist() == [2, 1, 0]
    assert ev.draw_lead(sums, counts, np.array([0, 0, 1])) == pytest.approx(0.14)
    assert np.isnan(ev.draw_lead(sums, counts, np.array([2, 2, 2])))


def test_lead_interval_on_two_clusters():
    r = ev.lead_interval(pd.Series({"A": 0.1, "B": -0.1}), {"A": "a", "B": "b"}, n_draws=9999, seed=42)
    assert r["lead"] == pytest.approx(0.0)
    assert r["ci_lo"] == pytest.approx(-0.1) and r["ci_hi"] == pytest.approx(0.1)
    assert abs(r["p_one_sided"] - 0.75) < 0.02
    assert r["clusters"] == 2 and r["fires"] == 2 and r["draws_without_a_score"] == 0
    again = ev.lead_interval(pd.Series({"A": 0.1, "B": -0.1}), {"A": "a", "B": "b"}, n_draws=9999, seed=42)
    assert again == r


def test_one_sided_p_by_hand():
    assert ev.one_sided_p(-2.0, np.array([-3.0, -1.0, 0.0, 2.0])) == 0.25
    assert ev.one_sided_p(-2.0, np.array([-2.0, -1.0, 0.0, 2.0])) == 0.25
    assert ev.replicates(-0.3, 0.01) and not ev.replicates(-0.3, 0.05) and not ev.replicates(0.3, 0.01)


def test_inside_by_hand():
    eco36 = {"forest": {"1", "4", "5", "8", "9", "78"}, "shrubland": {"6", "8", "85"}}
    assert ev.is_inside("forest", "5", eco36) and not ev.is_inside("forest", "6", eco36)
    assert ev.is_inside("shrubland", "6", eco36) and not ev.is_inside("shrubland", "5", eco36)
    assert ev.is_inside("forest", "8", eco36) and ev.is_inside("shrubland", "8", eco36)
    assert ev.ECO36 == eco36


def test_clusters_in_a_subset():
    cluster = {"A": "A", "B": "A", "C": "C"}
    assert ev.subset_clusters(cluster, ["B", "C"]) == {"B": "A", "C": "C"}
    assert len(set(ev.subset_clusters(cluster, ["A", "B"]).values())) == 1


def test_nbr_line_and_gap_tables_by_hand():
    assert sg.nbr_line(np.array([0.5]), 0.0216, 0.978)[0] == pytest.approx(0.5106)
    p = pd.DataFrame({"veg_group": ["forest", "forest", "shrubland", "shrubland"], "event_id": ["a", "a", "b", "c"],
                      "raw": [0.01, 0.02, -0.02, -0.01], "gap": [0.002, 0.004, -0.008, -0.004]})
    t = sg.group_table(p).set_index("veg_group")
    assert t.loc["forest", "gap_mean"] == pytest.approx(0.003) and bool(t.loc["forest", "within_0.005"])
    assert t.loc["shrubland", "gap_mean"] == pytest.approx(-0.006) and not bool(t.loc["shrubland", "within_0.005"])
    assert t.loc["shrubland", "pairs"] == 2 and t.loc["shrubland", "fires"] == 2
    q = pd.DataFrame({"level": np.arange(10) / 10, "raw": 0.0, "gap": 0.001 + 0.002 * np.arange(10), "event_id": "a"})
    f = sg.fifth_table(q).set_index("fifth")
    assert f["pairs"].tolist() == [2] * 5
    assert f.loc[1, "gap_mean"] == pytest.approx(0.002) and bool(f.loc[1, "within_0.01"])
    assert f.loc[5, "gap_mean"] == pytest.approx(0.018) and not bool(f.loc[5, "within_0.01"])


def test_subsets_by_hand():
    """Amendment 3b. Five fires: a forest fire in ecoregion 5 (inside), a
    forest fire in 6 (outside), CLOVER (shrubland, ecoregion 5, outside),
    SESNON (shrubland, 85, inside) and ISLAND (forest, 78, inside). The full
    set has 5; the ecoregion breakdown the 3 inside; the breakdown without
    CLOVER, SESNON and ISLAND the 2 others, whatever their ecoregion."""
    fires = pd.DataFrame({"event_id": ["a", "b", "c", "s", "i"], "fire_name": ["A", "B", "CLOVER", "SESNON", "ISLAND"],
                          "veg_group": ["forest", "forest", "shrubland", "shrubland", "forest"]})
    eco = {"a": "5", "b": "6", "c": "5", "s": "85", "i": "78"}
    s = ev.subsets_for(fires, eco)
    assert list(s) == ["all test fires", "inside the 36's ecoregions (amendment 2)",
                       "without CLOVER, SESNON and ISLAND (amendment 3)"]
    assert s["all test fires"] == {"a", "b", "c", "s", "i"}
    assert s["inside the 36's ecoregions (amendment 2)"] == {"a", "s", "i"}
    assert s["without CLOVER, SESNON and ISLAND (amendment 3)"] == {"a", "b"}
    assert ev.WITHOUT_THREE == ("CLOVER", "SESNON", "ISLAND")


def test_labeled_points_per_fire():
    """Amendment 3c. A fire with 40 labeled points, severity 0.30 and the
    model 0.45: its row carries the lead 0.15 and the 40 points."""
    by_fire = pd.DataFrame({"event_id": ["a", "a", "a", "a"], "model": ["severity", "logistic", "logistic_x", "hgb_mono"],
                            "recall_20": [0.30, 0.45, 0.40, 0.35], "n": [40, 40, 40, 40], "slow_share": [0.5] * 4})
    fires = pd.DataFrame({"event_id": ["a"], "fire_name": ["A"], "veg_group": ["forest"], "fire_group": ["older"]})
    _, _, rows = ev.score_rows(by_fire, fires, {"a": "a"}, {"a"}, "all test fires")
    main = [r for r in rows if r["model"] == "logistic"][0]
    assert main["lead"] == pytest.approx(0.15) and main["labeled_points"] == 40 and main["slow_share"] == 0.5
