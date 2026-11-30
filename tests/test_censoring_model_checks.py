"""Censoring model checks added after the review of the first analysis
(analysis/ipcw.py).

1. The L2 penalty (lambda) falls on the fire indicators only: every other
   column (year bins, severity, owner, vegetation, slope, distance, prev_ri,
   none_yet) gets 0.
2. Fit to trim, end to end, against an independent route on a toy:
     design   built column by column in this test
     full     penalized log-likelihood maximized by scipy (BFGS)
     numerator  the year-bin model is saturated, so each bin's fitted hazard
                is its share of rows with an event (by hand)
     weight   running product within the point of (1 - h_num) / (1 - h_full)
     trim     caps at numpy's 1st and 99th percentiles of the natural
              point-years only (event rows are not natural and don't count)
3. The weight summary saved to data/results/ipcw_summary.csv, by hand:
   raw weights 1, 2, ..., 100 alternating years 1 and 2 (odd values year 1):
   caps 1.99 and 99.01, 2% trimmed, median 50.5; trimmed means by year
   (2500 - 1 + 1.99) / 50 = 50.0198 and (2550 - 100 + 99.01) / 50 = 50.9802.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import ipcw  # noqa: E402


def synthetic(seed=3, fires=("A", "B", "C"), per_fire=60):
    rng = np.random.default_rng(seed)
    pts, obs = [], []
    for f in fires:
        for i in range(per_fire):
            last_year = 17
            reason = rng.choice(["none", "management", "reburn"], p=[0.7, 0.2, 0.1])
            last_natural = last_year if reason == "none" else int(rng.integers(0, last_year))
            pid = f"{f}_{i:03d}"
            pts.append({"point_id": pid, "event_id": f, "fire_name": f,
                        "veg_group": "forest" if f == "A" else "shrubland",
                        "severity_class": int(rng.integers(1, 5)),
                        "slope_deg": float(rng.uniform(0, 35)),
                        "dist_to_edge_m": float(rng.uniform(0, 3000)),
                        "owner_group": rng.choice(["forest_service", "other_federal",
                                                   "state_local", "private"]),
                        "censor_reason": reason, "last_natural": last_natural,
                        "last_year": last_year})
            for t in range(1, last_natural + 1):
                if rng.random() < 0.85:
                    obs.append({"point_id": pid, "rel_year": t, "ri_nbr": rng.uniform(-0.2, 1.1),
                                "ri_ndvi": np.nan})
    return pd.DataFrame(pts), pd.DataFrame(obs)


def test_penalty_only_on_fire_indicators():
    points, observed = synthetic()
    rows = ipcw.build_rows(points, observed.rename(columns={"ri_nbr": "ri"})
                           [["point_id", "rel_year", "ri"]])
    rows["bin"] = ipcw.year_bin(rows["rel_year"])
    X, penalty = ipcw.full_design(rows, ["A", "B", "C"], 0.01)
    fire_cols = [c.startswith("fire_") for c in X.columns]
    assert sum(fire_cols) == 3
    assert penalty.tolist() == [0.01 if f else 0.0 for f in fire_cols]
    assert {c for c, f in zip(X.columns, fire_cols) if not f} == {
        "bin_1-2", "bin_3-5", "bin_6-10", "bin_11-15", "bin_16+", "severity_2", "severity_3",
        "severity_4", "owner_other_federal", "owner_state_local", "owner_private", "shrubland",
        "slope_deg", "dist_to_edge_km", "prev_ri", "none_yet"}


def independent_weights(points, observed, lam):
    rows = ipcw.build_rows(points, observed.rename(columns={"ri_nbr": "ri"})
                           [["point_id", "rel_year", "ri"]])
    t = rows["rel_year"].to_numpy()
    bins = np.select([t <= 2, t <= 5, t <= 10, t <= 15], ["1-2", "3-5", "6-10", "11-15"], "16+")
    cols = [bins == b for b in ("1-2", "3-5", "6-10", "11-15", "16+")]
    cols += [rows["severity_class"].to_numpy() == k for k in (2, 3, 4)]
    cols += [rows["owner_group"].to_numpy() == g for g in ("other_federal", "state_local", "private")]
    cols += [rows["veg_group"].to_numpy() == "shrubland", rows["slope_deg"].to_numpy(),
             rows["dist_to_edge_m"].to_numpy() / 1000, rows["prev_ri"].to_numpy(),
             rows["none_yet"].to_numpy()]
    n_free = len(cols)
    cols += [rows["event_id"].to_numpy() == f for f in ("A", "B", "C")]
    X = np.column_stack(cols).astype(float)
    y = rows["event"].to_numpy(dtype=float)
    pen = np.r_[np.zeros(n_free), np.full(3, lam)]

    def negative(b):
        eta = X @ b
        return -(y * eta - np.logaddexp(0, eta)).sum() + 0.5 * (pen * b ** 2).sum()

    def gradient(b):
        return -(X.T @ (y - expit(X @ b))) + pen * b

    fit = minimize(negative, np.zeros(X.shape[1]), jac=gradient, method="BFGS",
                   options={"gtol": 1e-10, "maxiter": 10000})
    h_full = expit(X @ fit.x)
    share = pd.Series(y).groupby(bins).mean()
    h_num = share.reindex(bins).to_numpy()
    ratio = pd.Series((1 - h_num) / (1 - h_full))
    raw = ratio.groupby(rows["point_id"].to_numpy()).cumprod().to_numpy()
    natural = rows["natural"].to_numpy()
    lo, hi = np.percentile(raw[natural], [1, 99])
    return pd.DataFrame({"point_id": rows["point_id"][natural].to_numpy(),
                         "rel_year": t[natural], "weight_raw": raw[natural],
                         "weight": np.clip(raw[natural], lo, hi)})


def test_fit_to_trim_end_to_end():
    points, observed = synthetic()
    natural, _, info = ipcw.weights_for(points, observed, "nbr", ipcw.LAMBDA)
    expected = independent_weights(points, observed, ipcw.LAMBDA)
    merged = natural.merge(expected, on=["point_id", "rel_year"], suffixes=("", "_ind"),
                           validate="one_to_one")
    assert len(merged) == len(natural) == len(expected)
    np.testing.assert_allclose(merged["weight_raw"], merged["weight_raw_ind"], rtol=1e-6)
    np.testing.assert_allclose(merged["weight"], merged["weight_ind"], rtol=1e-6)
    assert info["events"] == int(points["censor_reason"].isin(ipcw.EVENTS).sum())
    assert (merged["weight"] != merged["weight_raw"]).mean() == pytest.approx(0.02, abs=0.005)


def test_weight_summary_by_hand():
    raw = np.arange(1, 101, dtype=float)
    trimmed, lo, hi = ipcw.trim(raw)
    natural = pd.DataFrame({"rel_year": np.where(raw % 2 == 1, 1, 2), "weight_raw": raw,
                            "weight": trimmed})
    s = ipcw.weight_summary(natural, {"rows": 120, "events": 5, "trim_lo": lo, "trim_hi": hi},
                            "nbr", 1.0)
    assert (s["idx"], s["lam"], s["rows_at_risk"], s["events"]) == ("nbr", 1.0, 120, 5)
    assert s["natural_point_years"] == 100
    assert (s["raw_min"], s["raw_max"]) == (1.0, 100.0)
    assert (s["cap_lo"], s["cap_hi"]) == pytest.approx((1.99, 99.01))
    assert (s["trimmed_min"], s["trimmed_max"]) == pytest.approx((1.99, 99.01))
    assert s["trimmed_median"] == pytest.approx(50.5)
    assert s["share_trimmed"] == pytest.approx(0.02)
    assert s["trimmed_mean_by_year_min"] == pytest.approx(2500.99 / 50)
    assert s["trimmed_mean_by_year_max"] == pytest.approx(2549.01 / 50)
