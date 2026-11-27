"""In-sample check of the risk maps (docs/in_sample_check_spec.md, Nov 26;
new work added after the results). Written before analysis/in_sample_check.py.

Christian's rulings of Nov 26:
  held-out    the frozen fit's code, labels, weights and cutoffs, refitted
              without one cross-validation fold's fires
  repeats     all five, each judged on its own
  top 20%     by area weight, crossing point or tie group out; overlap is
              area-weighted
  rule        "essentially unchanged" if every fire, in every repeat, has
              Spearman at least 0.99 and top-20% overlap at least 95%

Hand-worked:
  top_set     risks 0.9, 0.8, 0.7, 0.6, 0.5, weights 1, 1, 2, 3, 3 (total
              10, 20% = 2): the first two use exactly 2: True, True, False,
              False, False. Ties: risks 0.6, 0.5, 0.5, 0.1, weights 0.5, 1,
              1, 7.5 (budget 2): 0.6 uses 0.5; the tied pair (weight 2)
              crosses the line, so both are out: True, False, False, False.
  overlap     weights 2, 1, 1, 1, 3, 12 (total 20, budget 4). Frozen risks
              0.9, 0.8, 0.7, 0.6, 0.5, 0.1: top set points 0, 1, 2 (2 + 1 +
              1 = 4). Held-out 0.9, 0.6, 0.8, 0.7, 0.5, 0.1: top set 0, 2, 3.
              Shared 0 and 2, weight 3; overlap 3 / 4 = 0.75.
  spearman    0.1, 0.2, 0.3, 0.4 against 0.1, 0.3, 0.2, 0.4: ranks differ
              by 0, 1, 1, 0; 1 - 6 x 2 / (4 x 15) = 0.8. With a tie: 0.1,
              0.2, 0.2, 0.4 (ranks 1, 2.5, 2.5, 4) against 0.1, 0.2, 0.3,
              0.4: covariance sum 4.5, sums of squares 4.5 and 5, so 4.5 /
              sqrt(22.5) = sqrt(0.9) = 0.9486832980505138.
  differences frozen 0.5, 0.2, 0.9; held-out 0.4, 0.25, 0.9: absolute
              differences 0.1, 0.05, 0: largest 0.1, median 0.05.
  fold rows   fires A, A, B, B, C, labeled T, F, T, T, F, held-out fold
              {B}: fitted on row 0 only (labeled, outside the fold);
              predicted at rows 2 and 3 (every point of B).
  verdict     A: (0.995, 0.97), (0.99, 0.95), at the limits, so it passes.
              B: (0.9899, 0.96) is 0.0001 short on rank correlation; (0.999,
              0.94) is 0.01 short on overlap. So the result is not
              "essentially unchanged", with two shortfalls, both in B.
  per fire    Spearman over five repeats 0.99, 0.995, 0.98, 0.999, 0.997:
              worst 0.98, median 0.995.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "model"))
import in_sample_check as isc  # noqa: E402


def test_top_set():
    got = isc.top_set([0.9, 0.8, 0.7, 0.6, 0.5], [1, 1, 2, 3, 3])
    assert got.tolist() == [True, True, False, False, False]
    got = isc.top_set([0.6, 0.5, 0.5, 0.1], [0.5, 1, 1, 7.5])
    assert got.tolist() == [True, False, False, False]


def test_top_set_is_the_tableau_rule():
    import export_tableau as ex
    rng = np.random.default_rng(3)
    risk, w = rng.random(200).round(2), rng.random(200) * 5     # rounded so ties occur
    assert np.array_equal(isc.top_set(risk, w), ex.budget_shares(risk, w, 0.20) == 1)


def test_overlap():
    w = [2, 1, 1, 1, 3, 12]
    assert isc.overlap([0.9, 0.8, 0.7, 0.6, 0.5, 0.1], [0.9, 0.6, 0.8, 0.7, 0.5, 0.1], w) == 0.75
    assert isc.overlap([0.9, 0.8, 0.7, 0.6, 0.5, 0.1], [0.9, 0.8, 0.7, 0.6, 0.5, 0.1], w) == 1.0


def test_spearman():
    assert isc.spearman([0.1, 0.2, 0.3, 0.4], [0.1, 0.3, 0.2, 0.4]) == pytest.approx(0.8, abs=1e-15)
    assert isc.spearman([0.1, 0.2, 0.2, 0.4], [0.1, 0.2, 0.3, 0.4]) == pytest.approx(0.9486832980505138, abs=1e-15)


def test_differences():
    largest, median = isc.abs_diff([0.5, 0.2, 0.9], [0.4, 0.25, 0.9])
    assert largest == pytest.approx(0.1, abs=1e-15)
    assert median == pytest.approx(0.05, abs=1e-15)


def test_fold_rows():
    train, predict = isc.fold_rows(np.array(["A", "A", "B", "B", "C"]), np.array([True, False, True, True, False]), {"B"})
    assert train.tolist() == [0]
    assert predict.tolist() == [2, 3]


def test_verdict():
    t = pd.DataFrame({"fire_name": ["A", "A", "B", "B"], "repeat": [0, 1, 0, 1],
                      "spearman": [0.995, 0.99, 0.9899, 0.999], "top20_overlap": [0.97, 0.95, 0.96, 0.94]})
    ok, short = isc.verdict(t)
    assert not ok
    assert short[["fire_name", "repeat", "measure"]].values.tolist() == [["B", 0, "spearman"], ["B", 1, "top20_overlap"]]
    assert short["short_by"].tolist() == pytest.approx([0.0001, 0.01], abs=1e-12)
    ok, short = isc.verdict(t[t["fire_name"] == "A"])
    assert ok and short.empty


def test_per_fire():
    t = pd.DataFrame({"event_id": ["e"] * 5, "fire_name": ["A"] * 5, "repeat": range(5), "points": [10] * 5,
                      "spearman": [0.99, 0.995, 0.98, 0.999, 0.997], "top20_overlap": [1, 1, 0.9, 1, 1],
                      "largest_abs_diff": [0.1, 0.2, 0.3, 0.1, 0.1], "median_abs_diff": [0.01] * 5})
    row = isc.per_fire(t).iloc[0]
    assert row["spearman_worst"] == 0.98 and row["spearman_median"] == 0.995
    assert row["top20_overlap_worst"] == 0.9 and row["top20_overlap_median"] == 1
    assert row["largest_abs_diff_worst"] == 0.3 and row["largest_abs_diff_median"] == 0.1


def test_check_folds():
    good = pd.DataFrame({"repeat": [0, 0, 1, 1], "fold": [0, 1, 0, 1], "event_id": ["a", "b", "b", "a"]})
    isc.check_folds(good, ["a", "b"])
    with pytest.raises(SystemExit):
        isc.check_folds(good[good.index != 3], ["a", "b"])                     # a missing in repeat 1
    with pytest.raises(SystemExit):
        isc.check_folds(pd.concat([good, good.iloc[[0]].assign(fold=1)]), ["a", "b"])   # a held out twice


def test_heldout_uses_the_frozen_code_on_the_other_folds():
    import final_fit as ff
    rng = np.random.default_rng(7)
    n = 300
    fire = np.repeat(["A", "B", "C"], 100)
    X = rng.normal(size=(n, len(ff.COLUMNS)))
    y = (X[:, 0] + rng.normal(size=n) > 0).astype(float)
    w = rng.random(n) + 0.5
    labeled = rng.random(n) > 0.1
    got = isc.heldout(X, y, w, fire, labeled, {"A": 0, "B": 1, "C": 1})
    for test in ({"A"}, {"B", "C"}):
        tr = labeled & ~np.isin(fire, list(test))
        want = ff.fit_final(X[tr], y[tr], w[tr]).predict_proba(X)[:, 1]
        rows = np.isin(fire, list(test))
        assert np.array_equal(got[rows], want[rows])
