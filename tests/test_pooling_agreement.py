"""The partial-pooling step exists three times (a finding of the code audit at
the start of the second round of analysis):
sql/intermediate_models.partial_pool (the build), analysis/bootstrap.repool
(the cluster bootstrap, which repeats drawn fires by their copies) and
model/labels.shrink_to_pool (a held-out fire against a pool fitted elsewhere).
They must agree on one hand-worked case.

Three forest fires, tau_f = 0.90, 0.80, 0.70 and SE_f = 0.05, 0.05, 0.10,
pool 0.80 (every control-summer's RI is 0.80, so any weighted quantile is 0.80).
  group mean 0.80; squared deviations 0.01 + 0 + 0.01 = 0.02; dof = 3 - 1 = 2;
  variance 0.01; mean SE^2 = (0.0025 + 0.0025 + 0.01) / 3 = 0.005;
  sigma2_between = 0.01 - 0.005 = 0.005
  w = 0.005 / (0.005 + SE^2): 2/3, 2/3, 1/3
  tau_hat: 2/3 x 0.90 + 1/3 x 0.80 = 0.866667; 0.80; 1/3 x 0.70 + 2/3 x 0.80 = 0.766667

Fire A drawn twice (copies 2, 1, 1): values 0.9, 0.9, 0.8, 0.7, mean 0.825;
  squared deviations 0.005625 x 2 + 0.000625 + 0.015625 = 0.0275; dof 3;
  mean SE^2 = (0.0025 x 3 + 0.01) / 4 = 0.004375;
  sigma2 = 0.0275 / 3 - 0.004375 = 0.00479167
  w_A = 0.00479167 / 0.00729167 = 0.657143 -> tau_A = 0.657143 x 0.9 + 0.342857 x 0.8 = 0.865714
  w_C = 0.00479167 / 0.01479167 = 0.323944 -> tau_C = 0.323944 x 0.7 + 0.676056 x 0.8 = 0.767606

One fire in one group: the between-fire variance is undefined; repool records
it as missing and gives the pool (the registered rule for such draws);
partial_pool raises; shrink_to_pool with a missing sigma2 gives the pool.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "sql", "model"):
    sys.path.insert(0, str(ROOT / sub))
import bootstrap as bs  # noqa: E402
import labels  # noqa: E402
from intermediate_models import partial_pool  # noqa: E402

FIRES = pd.DataFrame({"event_id": ["A", "B", "C"], "veg_group": ["forest"] * 3, "idx": ["nbr"] * 3,
                      "bin": ["1-5"] * 3, "tau_f": [0.90, 0.80, 0.70], "se_f": [0.05, 0.05, 0.10]})
CONTROLS = pd.DataFrame({"event_id": ["A", "B", "C"], "veg_group": ["forest"] * 3, "idx": ["nbr"] * 3,
                         "bin": ["1-5"] * 3, "ri": [0.80] * 3, "weight": [1.0] * 3})
POOL = {"forest": 0.80}


def test_build_pooling_by_hand():
    sigma2, w, tau = partial_pool(FIRES["tau_f"], FIRES["se_f"], FIRES["veg_group"], POOL)
    assert sigma2 == pytest.approx(0.005, abs=1e-12)
    assert w == pytest.approx([2 / 3, 2 / 3, 1 / 3], abs=1e-12)
    assert tau == pytest.approx([0.866667, 0.80, 0.766667], abs=1e-6)


def test_bootstrap_repool_agrees():
    out, undefined = bs.repool(FIRES, CONTROLS, {"A": 1, "B": 1, "C": 1})
    assert undefined == []
    out = out.set_index("event_id")
    assert out["tau_pool"].tolist() == [0.80] * 3
    assert out["sigma2_between"].to_numpy() == pytest.approx(0.005, abs=1e-12)
    assert out.loc[["A", "B", "C"], "w_f"].to_numpy() == pytest.approx([2 / 3, 2 / 3, 1 / 3], abs=1e-12)
    assert out.loc[["A", "B", "C"], "tau_pooled"].to_numpy() == pytest.approx(
        [0.866667, 0.80, 0.766667], abs=1e-6)


def test_bootstrap_repool_with_a_fire_drawn_twice():
    out, undefined = bs.repool(FIRES, CONTROLS, {"A": 2, "B": 1, "C": 1})
    assert undefined == []
    out = out.set_index("event_id")
    assert out["sigma2_between"].iloc[0] == pytest.approx(0.00479167, abs=1e-8)
    assert out.loc["A", "w_f"] == pytest.approx(0.657143, abs=1e-6)
    assert out.loc["A", "tau_pooled"] == pytest.approx(0.865714, abs=1e-6)
    assert out.loc["C", "tau_pooled"] == pytest.approx(0.767606, abs=1e-6)


def test_model_shrinkage_agrees():
    tau = labels.shrink_to_pool(FIRES["tau_f"], FIRES["se_f"], FIRES["veg_group"], POOL, 0.005)
    assert tau == pytest.approx([0.866667, 0.80, 0.766667], abs=1e-6)
    assert labels.shrink_to_pool([0.9], [0.05], ["forest"], POOL, np.nan) == pytest.approx([0.80])
    assert labels.shrink_to_pool([0.9], [0.05], ["forest"], POOL, 0.0) == pytest.approx([0.80])


def test_one_fire_in_one_group():
    one = FIRES.iloc[:1]
    out, undefined = bs.repool(one, CONTROLS.iloc[:1], {"A": 1})
    assert undefined == [("nbr", "1-5")]
    assert np.isnan(out["sigma2_between"].iloc[0]) and np.isnan(out["w_f"].iloc[0])
    assert out["tau_pooled"].iloc[0] == 0.80
    with pytest.raises(ValueError, match="more fires than groups"):
        partial_pool(one["tau_f"], one["se_f"], one["veg_group"], POOL)
