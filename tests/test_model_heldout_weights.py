"""Censoring weights for held-out fires from a model fitted on the training
fires only (docs/model_spec.md, section 6, fix 1). Written before the code.

Hand-worked (ipcw.weights_from_coefficients): one point with two rows.
  Full model, free columns only (a held-out fire has no fire effect): the
  coefficients give hazards 0.2 in row 1 and 0.05 in row 2
  (columns [1, 0] and [1, 1] with coefficients logit(0.2) and
  logit(0.05) - logit(0.2)). Numerator model: hazard 0.1 in both rows.
  W(1) = 0.9 / 0.8 = 1.125; W(2) = 1.125 x 0.9 / 0.95 = 1.0657895.
  Capped at 0.5 and 1.1: 1.1 and 1.0657895.

On the warehouse (h4.IPCWRefit.weights_with_heldout):
  the training fires' weights are exactly those of weights(), the registered
  refit; every natural point-year of a held-out fire gets a weight between
  the training caps; and the held-out weights do not move when the held-out
  fires' own censoring events are changed, because the model was not fitted
  on them (a change to a training fire's events does move them).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "model"))
import h4  # noqa: E402
import ipcw  # noqa: E402
import paths  # noqa: E402

needs_warehouse = pytest.mark.skipif(not paths.WAREHOUSE.exists(), reason="warehouse not built")


def test_weights_from_coefficients_by_hand():
    X = np.array([[1.0, 0.0], [1.0, 1.0]])
    beta = np.array([logit(0.2), logit(0.05) - logit(0.2)])
    Xn, beta_n = np.array([[1.0], [1.0]]), np.array([logit(0.1)])
    w = ipcw.weights_from_coefficients(X, beta, Xn, beta_n, np.array(["p", "p"]), 0.5, 1.1)
    assert w == pytest.approx([1.1, 1.0657895], abs=1e-7)
    raw = ipcw.weights_from_coefficients(X, beta, Xn, beta_n, np.array(["p", "p"]), 0.0, 10.0)
    assert raw == pytest.approx([1.125, 1.0657895], abs=1e-7)


@needs_warehouse
def test_heldout_weights_on_the_warehouse():
    import duckdb
    con = duckdb.connect(str(paths.WAREHOUSE), read_only=True)
    points, observed = ipcw.load_points(con), ipcw.load_observed_ri(con)
    con.close()
    refit = h4.IPCWRefit(points, observed, idx="nbr")
    held = refit.fires[:5]
    copies = pd.Series(1, index=[f for f in refit.fires if f not in held])
    train, out = refit.weights_with_heldout(copies)
    pd.testing.assert_frame_equal(train, refit.weights(copies))
    fire_of = points.set_index("point_id")["event_id"]
    assert set(fire_of.loc[out["point_id"].unique()]) == set(held)
    assert set(fire_of.loc[train["point_id"].unique()]) == set(copies.index)
    assert out["weight"].between(train["weight"].min(), train["weight"].max()).all() and (out["weight"] > 0).all()
    natural = int((refit.natural & np.isin(refit.fire, held)).sum())
    assert len(out) == natural and not out.duplicated(["point_id", "rel_year"]).any()

    # the held-out fires' own events are not used
    changed = h4.IPCWRefit(points, observed, idx="nbr")
    flip = np.isin(changed.fire, held)
    changed.y = np.where(flip, 1 - changed.y, changed.y)
    _, out2 = changed.weights_with_heldout(copies)
    pd.testing.assert_frame_equal(out, out2)
    # positive control: a training fire's events are used
    control = h4.IPCWRefit(points, observed, idx="nbr")
    flip = control.fire == copies.index[0]
    control.y = np.where(flip, 1 - control.y, control.y)
    _, out3 = control.weights_with_heldout(copies)
    assert not np.allclose(out["weight"].to_numpy(), out3["weight"].to_numpy())
