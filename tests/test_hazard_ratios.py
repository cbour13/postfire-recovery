"""analysis/hazard.hazard_ratios: severity k vs 1 in each period (main effect
plus the period interaction) and recent vs older, with t(df) intervals. No
known-answer test existed (a finding of the code audit at the start of the
second round of analysis).

Hand-worked, df = 10, t(0.975, 10) = 2.228139, every variance 0.01 (SE 0.1)
and one covariance of 0.005 between sev4 and sev4 x 11+. The exponentials,
checked two ways (power series, and against ln 1.25 = 0.223144,
ln 1.37 = 0.314811, ln 1.47 = 0.385262):
  exp(0.2228139) = 1.25 x exp(-0.000330) = 1.249588, 1 / 1.249588 = 0.800264
  exp(0.315106)  = 1.37 x exp( 0.000295) = 1.370404
  exp(0.385925)  = 1.47 x exp( 0.000663) = 1.470975, 1 / 1.470975 = 0.679822
  sev2, 1-5:   log HR = ln 0.5, HR 0.5, SE 0.1
      lower 0.5 x 0.800264 = 0.400132; upper 0.5 x 1.249588 = 0.624794
  sev4, 6-10:  log HR = ln 0.25 + ln 2 = ln 0.5, SE sqrt(0.02) = 0.141421
      lower 0.5 / 1.370404 = 0.364856; upper 0.5 x 1.370404 = 0.685202
      t = 0.693147 / 0.141421 = 4.9013; two-sided p on t(10) lies between
      0.0005 (t = 5.049) and 0.001 (t = 4.587) by the t table
  sev4, 11+:   log HR = ln 0.25 + ln 3 = ln 0.75, var 0.01 + 0.01 + 2 x 0.005 = 0.03,
      SE 0.173205; lower 0.75 x 0.679822 = 0.509866; upper 0.75 x 1.470975 = 1.103231
  recent vs older: HR 1.2, SE 0.1, lower 1.2 x 0.800264 = 0.960317,
      upper 1.2 x 1.249588 = 1.499506
(The first draft of this file had exp(0.2228139) as 1.249571, an addition
slip in the series, caught by the test itself before anything was committed.)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import hazard  # noqa: E402

COLUMNS = ["sev2", "sev2 x 6-10", "sev2 x 11+", "sev3", "sev3 x 6-10", "sev3 x 11+",
           "sev4", "sev4 x 6-10", "sev4 x 11+", "recent"]
BETA = np.log([0.5, 1.5, 2.0, 1.0, 1.0, 1.0, 0.25, 2.0, 3.0, 1.2])


def vcov():
    V = np.eye(len(COLUMNS)) * 0.01
    i, j = COLUMNS.index("sev4"), COLUMNS.index("sev4 x 11+")
    V[i, j] = V[j, i] = 0.005
    return V


def row(table, contrast, period):
    r = table[(table["contrast"] == contrast) & (table["period"] == period)]
    assert len(r) == 1
    return r.iloc[0]


def test_hazard_ratios_by_hand():
    table = hazard.hazard_ratios(BETA, vcov(), COLUMNS, 10)
    assert len(table) == 10 and set(table["contrast"]) == {"severity 2 vs 1", "severity 3 vs 1",
                                                           "severity 4 vs 1", "recent vs older"}
    r = row(table, "severity 2 vs 1", "1-5")
    assert (r["hr"], r["se"]) == pytest.approx((0.5, 0.1), abs=1e-12)
    assert (r["lower"], r["upper"]) == pytest.approx((0.400132, 0.624794), abs=5e-6)
    r = row(table, "severity 4 vs 1", "6-10")
    assert r["hr"] == pytest.approx(0.5, abs=1e-12)
    assert r["se"] == pytest.approx(0.141421, abs=1e-6)
    assert (r["lower"], r["upper"]) == pytest.approx((0.364856, 0.685202), abs=5e-6)
    assert r["log_hr"] / r["se"] == pytest.approx(-4.9013, abs=1e-4)
    assert 0.0005 < r["p"] < 0.001
    r = row(table, "severity 4 vs 1", "11+")
    assert r["hr"] == pytest.approx(0.75, abs=1e-12)
    assert r["se"] == pytest.approx(0.173205, abs=1e-6)
    assert (r["lower"], r["upper"]) == pytest.approx((0.509866, 1.103231), abs=5e-6)
    r = row(table, "recent vs older", "all")
    assert r["hr"] == pytest.approx(1.2, abs=1e-12)
    assert (r["lower"], r["upper"]) == pytest.approx((0.960317, 1.499506), abs=5e-6)
    r = row(table, "severity 3 vs 1", "11+")
    assert (r["hr"], r["p"]) == pytest.approx((1.0, 1.0), abs=1e-12)
