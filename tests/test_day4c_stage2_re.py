"""Random-effects stage 2 (analysis/stage2_re.py; Part 4C step 0a).

Given tau^2, the random-effects coefficients are weighted least squares with
weights w_i = 1 / (SE_i^2 + tau^2). Knapp-Hartung variance:
s^2 (X'WX)^-1, s^2 = sum w_i e_i^2 / (k - p), compared with t(k - p).

Hand-worked: intercept only, y = (1, 2, 4), SE = (1, 1, 2), tau^2 = 1:
  w = (1/2, 1/2, 1/5), beta = (0.5 + 1 + 0.8) / 1.2 = 23/12
  e = (-11/12, 1/12, 25/12); s^2 = (0.5 x 121 + 0.5 x 1 + 0.2 x 625) / 144 / 2
      = 186 / 288 = 31/48; Var = s^2 / 1.2 = 155/288
Independent answers: R's metafor (rma, REML, test = "knha") for the
coefficients and Knapp-Hartung SEs; R's clubSandwich on the rma object
against analysis/cr2.py with weights 1 / (SE^2 + tau^2) and working variance
1/w.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import cr2  # noqa: E402
import stage2_re  # noqa: E402


def test_re_wls_hand_answer():
    out = stage2_re.re_wls(np.array([1.0, 2.0, 4.0]), np.ones((3, 1)),
                           np.array([1.0, 1.0, 2.0]), tau2=1.0)
    assert out["beta"][0] == pytest.approx(23 / 12, rel=1e-12)
    assert out["vcov_kh"][0, 0] == pytest.approx(155 / 288, rel=1e-12)
    assert out["df"] == 2


def test_tau2_zero_is_inverse_variance_wls():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(10), rng.normal(size=10)])
    y, se = rng.normal(size=10), rng.uniform(0.1, 1, 10)
    out = stage2_re.re_wls(y, X, se, tau2=0.0)
    w = 1 / se ** 2
    expected = np.linalg.solve((X.T * w) @ X, (X.T * w) @ y)
    assert out["beta"] == pytest.approx(expected, rel=1e-12)


def _r_ready():
    if shutil.which("Rscript") is None:
        return False
    check = subprocess.run(["Rscript", "-e", "library(metafor); library(clubSandwich)"],
                           capture_output=True)
    return check.returncode == 0


@pytest.mark.skipif(not _r_ready(), reason="Rscript with metafor and clubSandwich not available")
def test_matches_metafor_and_clubsandwich(tmp_path):
    rng = np.random.default_rng(8)
    sizes = [3, 2] + [1] * 31                              # 36 rows, 33 clusters, like stage 2
    cl = np.repeat(np.arange(33), sizes)
    n = len(cl)
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.integers(0, 2, n).astype(float),
                      "cl": cl, "sei": rng.uniform(0.01, 0.1, n)})
    d["yi"] = 0.5 + 0.02 * d["x1"] - 0.1 * d["x2"] + rng.normal(scale=0.08, size=n) \
        + rng.normal(size=n) * d["sei"]
    r = stage2_re.metafor(d, ["x1", "x2"], tmp_path)
    X = np.column_stack([np.ones(n), d[["x1", "x2"]].to_numpy()])
    mine = stage2_re.re_wls(d["yi"].to_numpy(), X, d["sei"].to_numpy(), r["tau2"])
    kh = r["coefficients"]
    np.testing.assert_allclose(mine["beta"], kh["beta"], atol=1e-8)
    np.testing.assert_allclose(mine["se_kh"], kh["se"], atol=1e-8)
    np.testing.assert_allclose(mine["p_kh"], kh["p"], atol=1e-8)
    ours = cr2.cr2(d["yi"].to_numpy(), X, cl, weights=mine["w"], inverse_var=True)
    cs = r["cr2"]
    np.testing.assert_allclose(ours["se"], cs["se"], atol=1e-8)
    np.testing.assert_allclose(ours["df"], cs["df"], atol=1e-6)
    np.testing.assert_allclose(ours["p"], cs["p"], atol=1e-8)
