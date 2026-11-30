"""H4 pieces (analysis/h4.py; docs/hypotheses.md, H4).

1. Outcome "recovered by year 15": recovered_by_15 -> 1, not_recovered_by_15
   -> 0, spans_15 -> 0 at the upper bound (main) and 1 at the lower bound;
   censored_before_15 and too_recent are left out (the censoring weights
   stand in for them).
2. The linear probability model of y on an intercept and a forest indicator,
   weighted, has slope = forest's weighted share - shrubland's. Toy:
   y = (1, 0 | 1, 1), forest = (1, 1 | 0, 0), w = (1, 3 | 2, 2):
   forest 1/4, shrubland 1, slope -3/4.
3. Pipeline p-value: 2 x min(share of draws <= 0, share >= 0), at most 1.
   Draws (-1, 0, 2, 3, 5): shares 2/5 and 4/5 -> p = 4/5.
4. The censoring-model refit in a bootstrap draw: a fire drawn twice counts
   twice. Independent answer: analysis/ipcw.weights_for on the same data
   with that fire's points written out twice under new point ids.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import h4  # noqa: E402
import ipcw  # noqa: E402
import wild_bootstrap as wb  # noqa: E402


def test_outcome_coding():
    status = np.array(["recovered_by_15", "not_recovered_by_15", "spans_15",
                       "censored_before_15", "too_recent"], dtype=object)
    y_up, keep_up = h4.outcome(status, "upper")
    y_lo, keep_lo = h4.outcome(status, "lower")
    assert keep_up.tolist() == [True, True, True, False, False]
    assert keep_lo.tolist() == keep_up.tolist()
    assert y_up[keep_up].tolist() == [1, 0, 0]
    assert y_lo[keep_lo].tolist() == [1, 0, 1]


def test_lpm_slope_is_the_weighted_share_difference():
    y = np.array([1.0, 0.0, 1.0, 1.0])
    forest = np.array([1.0, 1.0, 0.0, 0.0])
    w = np.array([1.0, 3.0, 2.0, 2.0])
    assert h4.share_difference(y, w, forest) == pytest.approx(-0.75)
    X = np.column_stack([np.ones(4), forest])
    out = wb.wcr_test(y, X, np.array([0, 1, 2, 3]), 1, weights=w, n_draws=9)
    assert out["beta"] == pytest.approx(-0.75)


def test_pipeline_p_value():
    assert h4.pipeline_p(np.array([-1.0, 0.0, 2.0, 3.0, 5.0])) == pytest.approx(0.8)
    assert h4.pipeline_p(np.array([1.0, 2.0, 3.0])) == pytest.approx(0.0)
    assert h4.pipeline_p(np.array([0.0, 0.0])) == pytest.approx(1.0)


def synthetic(seed=1, fires=("A", "B", "C", "D"), per_fire=40):
    rng = np.random.default_rng(seed)
    pts, obs = [], []
    for f in fires:
        for i in range(per_fire):
            last_year = 18                      # every years-since-fire bin has rows
            reason = rng.choice(["none", "management", "reburn"], p=[0.6, 0.25, 0.15])
            last_natural = last_year if reason == "none" else int(rng.integers(0, last_year))
            pid = f"{f}_{i:03d}"
            pts.append({"point_id": pid, "event_id": f, "fire_name": f,
                        "veg_group": "forest" if f in "AB" else "shrubland",
                        "severity_class": int(rng.integers(1, 5)),
                        "slope_deg": int(rng.integers(0, 40)),
                        "dist_to_edge_m": float(rng.uniform(0, 3000)),
                        "owner_group": rng.choice(["forest_service", "other_federal",
                                                   "state_local", "private"]),
                        "censor_reason": reason, "last_natural": last_natural,
                        "last_year": last_year})
            for t in range(1, last_natural + 1):
                if rng.random() < 0.9:
                    obs.append({"point_id": pid, "rel_year": t, "ri_nbr": rng.uniform(-0.2, 1.1),
                                "ri_ndvi": np.nan})
    return pd.DataFrame(pts), pd.DataFrame(obs)


def test_refit_with_all_fires_once_matches_ipcw():
    points, observed = synthetic()
    expected, _, _ = ipcw.weights_for(points, observed, "nbr", ipcw.LAMBDA)
    refit = h4.IPCWRefit(points, observed)
    got = refit.weights(pd.Series(1, index=["A", "B", "C", "D"]))
    merged = expected.merge(got, on=["point_id", "rel_year"], suffixes=("_ipcw", "_refit"),
                            validate="one_to_one")
    assert len(merged) == len(expected) == len(got)
    np.testing.assert_allclose(merged["weight_refit"], merged["weight_ipcw"], rtol=1e-9)


def test_refit_counts_a_fire_drawn_twice_twice():
    points, observed = synthetic()
    copies = pd.Series({"A": 2, "B": 1, "D": 1})          # C not drawn, A twice
    refit = h4.IPCWRefit(points, observed)
    got = refit.weights(copies)

    keep = points[points["event_id"].isin(["A", "B", "D"])]
    twin = points[points["event_id"] == "A"].assign(point_id=lambda d: d["point_id"] + "#2")
    obs_keep = observed[observed["point_id"].isin(keep["point_id"])]
    obs_twin = (observed[observed["point_id"].isin(twin["point_id"].str[:-2])]
                .assign(point_id=lambda d: d["point_id"] + "#2"))
    expected, _, _ = ipcw.weights_for(pd.concat([keep, twin], ignore_index=True),
                                      pd.concat([obs_keep, obs_twin], ignore_index=True),
                                      "nbr", ipcw.LAMBDA)
    expected = expected[~expected["point_id"].str.endswith("#2")]
    merged = expected.merge(got, on=["point_id", "rel_year"], suffixes=("_ipcw", "_refit"),
                            validate="one_to_one")
    assert len(merged) == len(expected) == len(got)
    np.testing.assert_allclose(merged["weight_refit"], merged["weight_ipcw"], rtol=1e-8)
