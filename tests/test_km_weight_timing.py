"""Kaplan-Meier weight timing, the share not recovered by 2026 and the
lower-bound curves (analysis/survival.py, analysis/km.py; fixes after the
review of the first analysis).

Rule (changed by design): a point at risk at year t is weighted at the next
observed summer after t, the summer that settles its status at t. A
recovery is weighted at the observed summer after its recovery year
(recovery_upper), the summer that confirmed it, in both the upper- and the
lower-bound runs; in the lower-bound run that weight sits in the column of
the lower bound, the year the point leaves the risk set.

1. km_weight_matrix, five years. P0 observed 1, 2, 4, 5 (3 a gap),
   W = (1, 2, 3, 4, 5), recovered with upper 4 and lower 3; P1 observed 1-3,
   W = (2, 2, 1, 0, 0), not recovered; P2 never observed.
     next observed after t:  P0 2, 4, 4, 5, none;  P1 2, 3, none, none, none
     upper:  P0 (2, 4, 4, 5, 0)  P1 (2, 1, 0, 0, 0)  P2 zeros
     lower:  P0's column 3 holds W at the summer after 4, i.e. W(5) = 5:
             P0 (2, 4, 5, 5, 0)
2. KMStatistic, four older forest severity-4 points, observed every year
   1-18 unless noted, W = 1 unless noted:
     A recovered, upper 3, lower 2 (2 a gap, observed 1, 3-18), W(4) = 2
     B not recovered, record to the end (last natural 18), status known (1)
     C management-censored: observed 1-5, censor year 5, W(t) = t for
       t <= 5 and 0 after; status unknown
     D recovered at 6 (lower = upper), W(7) = 3
   Upper run, weights at the next observed summer:
     t1: A 1 + B 1 + C 2 + D 1 = 5, no event
     t2: A 1 + B 1 + C 3 + D 1 = 6, no event
     t3: A 2 + B 1 + C 4 + D 1 = 8, A recovers (2): S = 3/4
     t4: B 1 + C 5 + D 1 = 7;  t5: B 1 + D 1 = 2
     t6: B 1 + D 3 = 4, D recovers (3): S = 3/4 x 1/4 = 3/16
     share recovered: by 3, 1/4; by 6 and by 15, 13/16; median year 6
   Lower run: A leaves at 2 weighted W(4) = 2:
     t1: 5; t2: A 2 + B 1 + C 3 + D 1 = 7, event 2: S = 5/7;
     t6: B 1 + D 3 = 4, event 3: S = 5/28; share by 2: 2/7, by 15: 23/28
   Share not recovered by 2026 (A, B, D known; C unknown): weights A W(4) = 2,
   D W(7) = 3, B W(18) = 1: 1 / 6 in both runs.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import km  # noqa: E402
import survival as sv  # noqa: E402


def matrix_toy():
    W = np.array([[1, 2, 3, 4, 5], [2, 2, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=float)
    obs_code = np.array([0, 0, 0, 0, 1, 1, 1])
    obs_year = np.array([1, 2, 4, 5, 1, 2, 3])
    return W, obs_code, obs_year


def test_next_observed_matrix():
    W, obs_code, obs_year = matrix_toy()
    nxt = sv.next_observed_matrix(obs_code, obs_year, 3, 5)
    assert nxt.tolist() == [[2, 4, 4, 5, -1], [2, 3, -1, -1, -1], [-1] * 5]


@pytest.mark.parametrize("event_year,expected_p0", [(4, [2, 4, 4, 5, 0]), (3, [2, 4, 5, 5, 0])])
def test_km_weight_matrix_by_hand(event_year, expected_p0):
    W, obs_code, obs_year = matrix_toy()
    nxt = sv.next_observed_matrix(obs_code, obs_year, 3, 5)
    out = sv.km_weight_matrix(W, nxt, recovered=np.array([True, False, False]),
                              event_year=np.array([event_year, 0, 0]),
                              recovery_year=np.array([4, 0, 0]))
    assert out[0].tolist() == pytest.approx(expected_p0)
    assert out[1].tolist() == pytest.approx([2, 1, 0, 0, 0])
    assert out[2].tolist() == pytest.approx([0] * 5)


def test_km_weight_matrix_rejects_an_unconfirmed_recovery():
    W, obs_code, obs_year = matrix_toy()
    nxt = sv.next_observed_matrix(obs_code, obs_year, 3, 5)
    with pytest.raises(ValueError):          # P0 "recovering" in 5 has no later summer
        sv.km_weight_matrix(W, nxt, np.array([True, False, False]), np.array([5, 0, 0]),
                            np.array([5, 0, 0]))


def km_toy():
    T = 18
    years = np.arange(1, T + 1)
    obs = {0: [1] + list(range(3, T + 1)), 1: list(years), 2: [1, 2, 3, 4, 5], 3: list(years)}
    W = np.ones((4, T))
    W[0, 3] = 2.0                         # A: W(4) = 2
    W[2, :] = 0.0
    W[2, :5] = [1, 2, 3, 4, 5]            # C: W(t) = t to 5, not natural after
    W[3, 6] = 3.0                         # D: W(7) = 3
    obs_code = np.concatenate([[k] * len(v) for k, v in obs.items()])
    obs_year = np.concatenate([v for v in obs.values()])
    pts = SimpleNamespace(n=4, W=W, obs_code=obs_code, obs_year=obs_year,
                          veg=np.zeros(4, dtype=int), severity=np.full(4, 4),
                          older=np.ones(4, dtype=bool), park=np.zeros(4, dtype=bool),
                          last_observed=np.array([18, 18, 5, 18]),
                          last_natural=np.array([18, 18, 5, 18]))
    out = {"recovered": np.array([True, False, False, True]),
           "recovery_upper": np.array([3, 0, 0, 6]), "recovery_lower": np.array([2, 0, 0, 6]),
           "censor_year": np.array([0, 18, 5, 0]),
           "still_not_recovered": np.array([0, 1, -1, 0]), "copies": np.ones(4)}
    return pts, out


@pytest.fixture(scope="module")
def km_stat():
    pts, out = km_toy()
    return km.KMStatistic(pts)(out)


def test_upper_curve_by_hand(km_stat):
    F = lambda t: km_stat[f"F|older|upper|forest|4|{t}"]  # noqa: E731
    assert [F(1), F(2), F(3)] == pytest.approx([0, 0, 1 / 4])
    assert [F(5), F(6), F(15)] == pytest.approx([1 / 4, 13 / 16, 13 / 16])
    assert km_stat["median|older|upper|forest|4"] == 6
    # pooled over severity: the same four points
    assert km_stat["F|older|upper|forest|all|15"] == pytest.approx(13 / 16)


def test_lower_curve_by_hand(km_stat):
    F = lambda t: km_stat[f"F|older|lower|forest|4|{t}"]  # noqa: E731
    assert [F(1), F(2), F(5)] == pytest.approx([0, 2 / 7, 2 / 7])
    assert [F(6), F(15)] == pytest.approx([23 / 28, 23 / 28])


def test_share_not_recovered_by_2026_by_hand(km_stat):
    assert km_stat["notrec2026|older|upper|forest|4"] == pytest.approx(1 / 6)
    assert km_stat["notrec2026|older|lower|forest|4"] == pytest.approx(1 / 6)
    assert km_stat["notrec2026|older|upper|forest|all"] == pytest.approx(1 / 6)


def test_all_fires_curve_stops_at_year_6(km_stat):
    assert km_stat["F|all|upper|forest|4|6"] == pytest.approx(13 / 16)
    assert "F|all|upper|forest|4|7" not in km_stat
