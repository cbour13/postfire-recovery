"""Weighted Kaplan-Meier with time-varying weights and the settling-summer
rules (analysis/survival.py; decided during the first analysis).

Kaplan-Meier, years t = 1, 2, ...:
  h(t) = sum of w_i(t) over points recovering at t / sum of w_i(t) over points at risk at t
  S(t) = product over s <= t of (1 - h(s))
A point is at risk at t while t <= its risk end. Risk end (decided before the
time-to-recovery analysis was run): the recovery year for a recovery; otherwise
min(censor_year, last observed natural summer - 1), because no recovery can
be confirmed in a point's last observed summer.

Hand-worked toy with weights that change over time (five points):
  A: recovers at 2, w(1) = 1, w(2) = 2
  B: censored at 1, w(1) = 1
  C: recovers at 1, w(1) = 2
  D: censored at 3, w(1) = 1, w(2) = 1, w(3) = 4
  E: recovers at 3, w(1) = 1, w(2) = 3, w(3) = 1
  t = 1: at risk 1+1+2+1+1 = 6, recovering 2 (C)  -> h = 1/3, S = 2/3
  t = 2: at risk A, D, E: 2+1+3 = 6, recovering 2 (A) -> h = 1/3, S = 4/9
  t = 3: at risk D, E: 4+1 = 5, recovering 1 (E)  -> h = 1/5, S = 16/45
  median (first t with S <= 0.5): 2
Independent answer: lifelines' weighted Kaplan-Meier when each point's weight
is the same in every year.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import survival as sv  # noqa: E402


def toy():
    end = np.array([2, 1, 1, 3, 3])
    event = np.array([True, False, True, False, True])
    W = np.array([[1, 2, 0],
                  [1, 0, 0],
                  [2, 0, 0],
                  [1, 1, 4],
                  [1, 3, 1]], dtype=float)
    return end, event, W


# ------------------------------------------------------------- Kaplan-Meier

def test_time_varying_toy_matches_hand_answer():
    end, event, W = toy()
    S = sv.weighted_km(end, event, W)
    assert S == pytest.approx([2 / 3, 4 / 9, 16 / 45], rel=1e-12)


def test_weights_after_the_risk_end_are_ignored():
    end, event, W = toy()
    W2 = W.copy()
    W2[1, 1:] = 50.0         # B is censored at 1: its later weights must not count
    W2[2, 1:] = 50.0         # C recovered at 1
    assert sv.weighted_km(end, event, W2) == pytest.approx(sv.weighted_km(end, event, W))


def test_toy_median():
    end, event, W = toy()
    assert sv.km_median(sv.weighted_km(end, event, W)) == 2


def test_median_not_reached_is_infinite():
    assert sv.km_median(np.array([0.9, 0.7, 0.51])) == np.inf


def test_median_counts_exactly_one_half():
    assert sv.km_median(np.array([0.8, 0.5, 0.2])) == 2


def test_risk_sums_by_group_and_copies():
    end, event, W = toy()
    group = np.array([0, 0, 1, 1, 1])
    copies = np.array([1, 1, 2, 2, 2])
    at_risk, events = sv.risk_sums(end, event, W, group, 2, copies)
    # group 0 (A, B): t1 at risk 2, events 0; t2 at risk 2 (A), events 2
    assert at_risk[0] == pytest.approx([2, 2, 0])
    assert events[0] == pytest.approx([0, 2, 0])
    # group 1 (C, D, E) doubled: t1 at risk 2*(2+1+1), events 2*2; t2 2*(1+3); t3 2*(4+1), events 2*1
    assert at_risk[1] == pytest.approx([8, 8, 10])
    assert events[1] == pytest.approx([4, 0, 2])


def test_survival_is_missing_once_nobody_is_at_risk():
    S = sv.km_survival(np.array([[4.0, 2.0, 0.0]]), np.array([[1.0, 1.0, 0.0]]))[0]
    assert S[:2] == pytest.approx([0.75, 0.375])
    assert np.isnan(S[2])


@pytest.mark.filterwarnings("ignore::lifelines.exceptions.StatisticalWarning")
def test_constant_weights_match_lifelines():
    from lifelines import KaplanMeierFitter
    rng = np.random.default_rng(3)
    n, T = 400, 12
    end = rng.integers(1, T + 1, n)
    event = rng.random(n) < 0.6
    w = rng.uniform(0.2, 5.0, n)
    W = np.repeat(w[:, None], T, axis=1)
    ours = sv.weighted_km(end, event, W)
    kmf = KaplanMeierFitter().fit(end, event_observed=event, weights=w)
    theirs = kmf.survival_function_at_times(np.arange(1, T + 1)).to_numpy()
    assert ours == pytest.approx(theirs, rel=1e-10)


# ---------------------------------------------------------------- risk ends

def test_risk_end_rule():
    recovered = np.array([True, False, False, False, False])
    event_year = np.array([7, 0, 0, 0, 0])
    censor_year = np.array([0, 16, 10, 4, 0])
    last_observed = np.array([12, 16, 15, 3, 0])
    # recovered: its event year; record to 16 with summer 16 observed: 15;
    # censor 10 < 15 - 1: 10; censor 4 but last observed 3: 2; nothing observed: 0
    assert sv.risk_end(recovered, event_year, censor_year, last_observed).tolist() == [7, 15, 10, 2, 0]


def test_risk_end_rejects_a_recovery_in_the_last_observed_summer():
    with pytest.raises(ValueError):
        sv.risk_end(np.array([True]), np.array([9]), np.array([0]), np.array([9]))


# ----------------------------------------------------------- settling summer

def test_next_observed():
    # point 0 observed in 1, 2, 5, 9; point 1 in 3, 4
    obs_code = np.array([0, 0, 0, 0, 1, 1])
    obs_year = np.array([1, 2, 5, 9, 3, 4])
    code = np.array([0, 0, 0, 1, 1, 2])
    after = np.array([2, 5, 9, 0, 4, 1])
    assert sv.next_observed(obs_code, obs_year, code, after).tolist() == [5, 9, -1, 3, -1, -1]


def test_settling_summer_rule():
    counted_recovered = np.array([True, False, False, False, True])
    recovery_year = np.array([10, 0, 0, 0, 13])
    below_15 = np.array([False, True, False, False, False])     # year 15 observed and below
    next_after_recovery = np.array([12, -1, -1, -1, 14])
    next_after_15 = np.array([16, 16, 16, 17, 16])
    out = sv.settling_summer(counted_recovered, recovery_year, below_15,
                             next_after_recovery, next_after_15, 15)
    # a recovery: the observed summer after it; not recovered: 15 if 15 was below,
    # else the next observed summer after 15
    assert out.tolist() == [12, 15, 16, 17, 14]
