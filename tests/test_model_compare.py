"""Model comparison (model/compare.py): the corrected resampled t-test and the
one-standard-error rule.

Corrected t-test toy (Nadeau and Bengio 2003; repeated-CV form, Bouckaert
and Frank 2004): fold differences 0.1, 0.2, 0.3, 0.4 (J = 4), test/train
ratio 0.25.
  mean 0.25; deviations -0.15, -0.05, 0.05, 0.15; sum of squares 0.05;
  sample variance 0.05 / 3 = 0.0166667; SD 0.1290994
  corrected variance of the mean (1/4 + 0.25) x 0.0166667 = 0.0083333
  corrected SE 0.0912871; t = 0.25 / 0.0912871 = 2.738613, df 3
  naive SE (no correction) 0.1290994 / 2 = 0.0645497
  t(0.975, 3) = 3.182446 (table), half-width 0.290516 -> CI -0.040516 to 0.540516
  t(0.95, 3) = 2.353 < 2.7386 < t(0.975, 3) -> two-sided p between 0.05 and 0.10

One-SE rule toys, 30 folds, ratio 0.2: sqrt(1/30 + 0.2) = 0.4830459.
  means severity 0.30, logistic 0.36, logistic_l2 0.37, hgb 0.40 (best)
  SD of hgb's fold scores 0.06 -> SE 0.0289828, bar 0.3710172 -> nothing
       simpler reaches it -> hgb
  SD 0.08 -> SE 0.0386437, bar 0.3613563 -> logistic 0.36 is below,
       logistic_l2 0.37 is above -> logistic_l2

Paired version toy, 4 folds, ratio 0.25 (corrected variance factor 0.5):
  B (best) 0.5 0.6 0.7 0.8
  A 0.4 0.6 0.6 0.8: B - A = 0.1 0 0.1 0, mean 0.05, var 0.01/3,
       SE sqrt(0.5 x 0.0033333) = 0.0408248 < 0.05 -> not within
  D 0.3 0.7 0.5 0.9: B - D = 0.2 -0.1 0.2 -0.1, mean 0.05, var 0.09/3 = 0.03,
       SE sqrt(0.015) = 0.1224745 >= 0.05 -> within
  order A, D, B -> D
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import compare as cp  # noqa: E402


def test_corrected_ttest_toy():
    r = cp.corrected_ttest(np.array([0.1, 0.2, 0.3, 0.4]), 0.25)
    assert r["mean"] == pytest.approx(0.25)
    assert r["sd"] == pytest.approx(0.1290994, abs=1e-7)
    assert r["se"] == pytest.approx(0.0912871, abs=1e-7)
    assert r["se_naive"] == pytest.approx(0.0645497, abs=1e-7)
    assert r["t"] == pytest.approx(2.738613, abs=1e-6)
    assert r["df"] == 3
    assert r["ci_low"] == pytest.approx(-0.040516, abs=1e-6)
    assert r["ci_high"] == pytest.approx(0.540516, abs=1e-6)
    assert 0.05 < r["p"] < 0.10
    assert r["p"] == pytest.approx(2 * stats.t.sf(2.738613, 3), abs=1e-6)


def test_corrected_ttest_sign_and_zero_variance():
    r = cp.corrected_ttest(-np.array([0.1, 0.2, 0.3, 0.4]), 0.25)
    assert r["t"] == pytest.approx(-2.738613, abs=1e-6)
    z = cp.corrected_ttest(np.zeros(5), 0.2)
    assert z["mean"] == 0 and np.isnan(z["t"])


def test_one_se_best_mean():
    means = {"severity": 0.30, "logistic": 0.36, "logistic_l2": 0.37, "hgb": 0.40}
    order = ["severity", "logistic", "logistic_l2", "hgb"]
    r = cp.one_se_best_mean(means, 0.06, order, 30, 0.2)
    assert r["best"] == "hgb" and r["chosen"] == "hgb"
    assert r["se"] == pytest.approx(0.0289828, abs=1e-7)
    assert r["bar"] == pytest.approx(0.3710172, abs=1e-7)
    r = cp.one_se_best_mean(means, 0.08, order, 30, 0.2)
    assert r["se"] == pytest.approx(0.0386437, abs=1e-7)
    assert r["chosen"] == "logistic_l2"


def test_one_se_paired():
    scores = pd.DataFrame({"A": [0.4, 0.6, 0.6, 0.8], "D": [0.3, 0.7, 0.5, 0.9],
                           "B": [0.5, 0.6, 0.7, 0.8]})
    r = cp.one_se_paired(scores, ["A", "D", "B"], 0.25)
    assert r["best"] == "B" and r["chosen"] == "D"
    assert r["se"]["A"] == pytest.approx(0.0408248, abs=1e-7)
    assert r["se"]["D"] == pytest.approx(0.1224745, abs=1e-7)
    assert not r["within"]["A"] and r["within"]["D"] and r["within"]["B"]


def test_cluster_ratio():
    # 15 folds of 5 test clusters and 15 of 6, out of 33: 5.5 / 27.5 = 0.2
    n_test = np.array([5] * 15 + [6] * 15)
    assert cp.cluster_ratio(n_test, 33) == pytest.approx(0.2)
