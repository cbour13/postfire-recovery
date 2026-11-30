"""analysis/stage1.fit_main: the stage 1 design (covariates centred at their
weighted means, one dummy per fire) and its weighted least-squares fit. No
known-answer test existed for the assembled fit (a finding of the code audit
at the start of the second round of analysis).

Hand-worked: 12 points in two fires, equal weights, with year-3 RI exactly
  y = a_f - 0.6 x [severity 4],  a_F1 = 0.5, a_F2 = 0.4,
and the other covariates varied but with no effect. Severity classes F1:
1, 1, 2, 3, 4, 4 and F2: 1, 2, 3, 4, 4, 4, so the share of severity 4 is
5/12. With the covariates centred, each fire's dummy picks up
a_f - 0.6 x 5/12 = a_f - 0.25: F1 0.25, F2 0.15. Every other coefficient
is 0, severity 4's is -0.6, and the fit is exact.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import stage1  # noqa: E402


def sample():
    sev = [1, 1, 2, 3, 4, 4, 1, 2, 3, 4, 4, 4]
    fire = ["F1"] * 6 + ["F2"] * 6
    a = np.where(np.array(fire) == "F1", 0.5, 0.4)
    df = pd.DataFrame({
        "event_id": fire, "severity_class": sev,
        "slope_deg": [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
        "northness": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -0.1, 0.2, -0.3],
        "elevation_m": [300, 100, 800, 200, 900, 400, 1200, 600, 500, 1100, 700, 1000],
        "dist_to_edge_m": [500, 1500, 200, 2000, 1100, 700, 3000, 900, 1300, 2500, 400, 1800],
        "baseline_ndvi": [0.3, 0.5, 0.4, 0.6, 0.2, 0.7, 0.35, 0.45, 0.55, 0.65, 0.25, 0.5],
        "weight": np.ones(12)})
    df["ri_y3"] = a - 0.6 * (df["severity_class"] == 4)
    return df


def test_fit_main_recovers_the_exact_model():
    df = sample()
    X, means, beta = stage1.fit_main(df)
    assert list(X.columns) == ["sev2", "sev3", "sev4", "slope", "northness", "elev100", "dist_km",
                               "ndvi01", "fire|F1", "fire|F2"]
    assert means["sev4"] == pytest.approx(5 / 12)
    assert means["slope"] == pytest.approx(32.5)
    assert beta["sev4"] == pytest.approx(-0.6, abs=1e-10)
    for term in ["sev2", "sev3", "slope", "northness", "elev100", "dist_km", "ndvi01"]:
        assert beta[term] == pytest.approx(0.0, abs=1e-10)
    assert beta["fire|F1"] == pytest.approx(0.25, abs=1e-10)
    assert beta["fire|F2"] == pytest.approx(0.15, abs=1e-10)
    fitted = X.to_numpy() @ beta.to_numpy()
    assert fitted == pytest.approx(df["ri_y3"].to_numpy(), abs=1e-10)
