"""Survival building blocks for the time-to-recovery analysis (decided before it
was run, with its design questions).

Weighted Kaplan-Meier with weights that change over time, years t = 1, 2, ...:
  h(t) = sum of w_i(t) over points recovering at t
         / sum of w_i(t) over points at risk at t
  S(t) = product over s <= t of (1 - h(s)); the share recovered by t is 1 - S(t).
w_i(t) is the area weight x the censoring weight (analysis/ipcw.py) at the
next observed summer after t, the summer that settles the point's status at
t; a recovery is weighted at the observed summer after its recovery year
(recovery_upper), the summer that confirmed it, in both the upper- and the
lower-bound runs (km_weight_matrix; added after the review of the first
analysis). A point is at risk at t while t <= its risk end:
  a recovery:    the recovery year (recovery_upper; recovery_lower in the check)
  no recovery:   min(censor_year, last observed natural summer - 1)
No recovery can be confirmed in a point's last observed summer (it needs the
next one), so that summer never counts as time at risk, whatever ended the
record (decided with the design questions of the time-to-recovery analysis,
before it was run).

Settling summer (docs/hypotheses.md, H4): the summer whose observation settled
a point's status, where its censoring weight is read:
  counted recovered:      the next observed summer after the recovery year
                          (recovery_upper, in both runs)
  counted not recovered:  year 15 if it was observed and below its
                          threshold, else the next observed summer after 15
Observed means valid (at least 3 clear scenes) and natural.

References (docs/references_checked.md):
  Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations.
    Journal of the American Statistical Association, 53(282), 457–481.
    https://doi.org/10.1080/01621459.1958.10501452
"""
import numpy as np


def risk_end(recovered, event_year, censor_year, last_observed):
    """Each point's last year at risk (see the module docstring); 0 if none."""
    recovered = np.asarray(recovered, dtype=bool)
    event_year = np.asarray(event_year)
    last_observed = np.asarray(last_observed)
    if np.any(recovered & (event_year > last_observed - 1)):
        raise ValueError("a recovery year falls in or after the point's last observed summer")
    open_end = np.minimum(np.asarray(censor_year), last_observed - 1)
    return np.where(recovered, event_year, np.maximum(open_end, 0)).astype(int)


def risk_sums(end, event, W, group, n_groups, copies=None):
    """Weighted at-risk and recovery sums per group and year.

    W: one row per point, column t - 1 for year t. group: each point's group
    code (0 .. n_groups - 1; -1 leaves the point out). copies multiplies each
    point's weights (a bootstrap draw). Returns (at_risk, events), each
    n_groups x T."""
    W = np.asarray(W, dtype=float)
    end = np.asarray(end)
    years = np.arange(1, W.shape[1] + 1)
    w = W if copies is None else W * np.asarray(copies, dtype=float)[:, None]
    risk = w * (years[None, :] <= end[:, None])
    hit = w * ((years[None, :] == end[:, None]) & np.asarray(event, dtype=bool)[:, None])
    group = np.asarray(group)
    keep = group >= 0
    at_risk = np.zeros((n_groups, W.shape[1]))
    events = np.zeros((n_groups, W.shape[1]))
    np.add.at(at_risk, group[keep], risk[keep])
    np.add.at(events, group[keep], hit[keep])
    return at_risk, events


def km_survival(at_risk, events):
    """S(t) per row of the sums; missing from the first year nobody is at risk."""
    at_risk = np.asarray(at_risk, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.where(at_risk > 0, np.asarray(events, dtype=float) / at_risk, np.nan)
    return np.cumprod(1 - h, axis=-1)


def weighted_km(end, event, W):
    """S(t), t = 1 .. W.shape[1], for one group of points."""
    n = len(np.asarray(end))
    at_risk, events = risk_sums(end, event, W, np.zeros(n, dtype=int), 1)
    return km_survival(at_risk, events)[0]


def km_median(S):
    """The first year t (1-based) with S(t) <= 0.5; infinite if never."""
    hit = np.flatnonzero(np.asarray(S, dtype=float) <= 0.5 + 1e-12)
    return float(hit[0] + 1) if len(hit) else np.inf


def next_observed(obs_code, obs_year, code, after):
    """For each query (point code, year), the point's first observed summer
    after that year; -1 if none. obs_code, obs_year: every observed summer."""
    obs_code = np.asarray(obs_code, dtype=np.int64)
    obs_year = np.asarray(obs_year, dtype=np.int64)
    span = int(max(obs_year.max(), np.max(after))) + 2
    keys = np.sort(obs_code * span + obs_year)
    query = np.asarray(code, dtype=np.int64) * span + np.asarray(after, dtype=np.int64)
    pos = np.searchsorted(keys, query, side="right")
    found = pos < len(keys)
    nxt = keys[np.minimum(pos, len(keys) - 1)]
    ok = found & (nxt // span == np.asarray(code))
    return np.where(ok, nxt % span, -1)


def next_observed_matrix(obs_code, obs_year, n, T):
    """n x T: point i's first observed summer after year t in column t - 1;
    -1 if none."""
    code = np.repeat(np.arange(n), T)
    after = np.tile(np.arange(1, T + 1), n)
    return next_observed(obs_code, obs_year, code, after).reshape(n, T)


def km_weight_matrix(W, next_obs, recovered, event_year, recovery_year):
    """The Kaplan-Meier weights (module docstring), n x T like W: column
    t - 1 holds W at the next observed summer after t (0 if none), except a
    recovery's event-year column, which holds W at the observed summer after
    recovery_year (its upper bound), the summer that confirmed it.
    next_obs: next_observed_matrix for the same points and T."""
    W = np.asarray(W, dtype=float)
    nxt = np.asarray(next_obs)
    rows = np.arange(W.shape[0])[:, None]
    out = np.where(nxt > 0, W[rows, np.maximum(nxt, 1) - 1], 0.0)
    rec = np.flatnonzero(np.asarray(recovered, dtype=bool))
    if len(rec):
        R = np.asarray(recovery_year)[rec]
        conf = nxt[rec, R - 1]
        if np.any(conf < 1):
            raise ValueError("a recovery has no observed summer after its recovery year")
        out[rec, np.asarray(event_year)[rec] - 1] = W[rec, conf - 1]
    return out


def settling_summer(counted_recovered, recovery_year, below_at_horizon,
                    next_after_recovery, next_after_horizon, horizon=15):
    """The summer that settled each point's status by the horizon (module docstring).
    below_at_horizon: the horizon summer was observed and below its threshold."""
    return np.where(np.asarray(counted_recovered, dtype=bool),
                    np.asarray(next_after_recovery),
                    np.where(np.asarray(below_at_horizon, dtype=bool), horizon,
                             np.asarray(next_after_horizon))).astype(int)
