"""Conversions between satellites for an index (section 5.1 of my written plan
for the second round of analysis, kept outside the repository): the candidate
forms, the map each implies, the held-out tests and the selection rule. Used
for NDVI (Landsat 5 to 7 and 7 to 8) and, if the applied NBR map fails a test,
for NBR.

Pairs: the same point and summer with at least 3 clear scenes from each
satellite, after the calibration's drop rules (nbr_calibration.sensor_pairs),
equal weight per pair. D = older - reference, M = (older + reference) / 2.

Candidates, simplest first (CANDIDATES):
  pooled_line    D = a + b M
  pooled_curve   D = natural cubic spline in M, knots at the 5th, 35th, 65th
                 and 95th percentiles of M
  group_lines    one line per vegetation group (the fire's label)
  group_curves   one curve per vegetation group

Map: the reference value y that solves older - y = h((older + y) / 2): in
closed form for a line (c = -a / (1 + b/2), d = (1 - b/2) / (1 + b/2)),
numerically for a curve (bisection, 60 halvings of a 2-wide bracket, far
below 1e-9). A candidate whose map is not strictly increasing over the
observed range is disqualified.

Held-out tests: the gap is the mapped older value minus the reference.
  T1 leave one inference cluster out; T2 leave one year out; T3 T1's gaps
  on burned points in post-fire summers by years since fire (1 to 3, 4 to
  10, 11 and over); T4 T1's gaps by fifth of M (pooled fifths).
Tolerance: |mean| 0.005 or less in each vegetation group for T1, T2 and
every T3 cell with at least 1,000 pairs; under 0.01 in every fifth; and
never larger than the raw gap. Selection: the first candidate meeting the
tolerance on every test.

References (docs/references_checked.md):
  Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between
    two methods of clinical measurement. The Lancet, 327(8476), 307–310.
    https://doi.org/10.1016/S0140-6736(86)90837-8
"""
import numpy as np
import pandas as pd

CANDIDATES = ("pooled_line", "pooled_curve", "group_lines", "group_curves")
KNOT_PERCENTILES = (5, 35, 65, 95)
GROUP_LIMIT = 0.005
FIFTH_LIMIT = 0.01
MIN_PAIRS = 1000
YEARS_BINS = [("1-3", 1, 3), ("4-10", 4, 10), ("11+", 11, None)]
HALVINGS = 60


# ------------------------------------------------------------------ the forms
class Line:
    def __init__(self, a, b):
        self.a, self.b = float(a), float(b)
        self.c, self.d = -self.a / (1 + self.b / 2), (1 - self.b / 2) / (1 + self.b / 2)

    def __call__(self, m):
        return self.a + self.b * np.asarray(m, dtype=float)


def fit_line(d, m):
    b, a = np.polyfit(np.asarray(m, dtype=float), np.asarray(d, dtype=float), 1)
    return Line(a, b)


def natural_spline_basis(x, knots):
    """Natural cubic spline basis with K knots (Hastie, Tibshirani and
    Friedman, The Elements of Statistical Learning, eq. 5.4 and 5.5):
    1, x, and d_k(x) - d_{K-1}(x) for k = 1..K-2, where
    d_k(x) = [(x - knot_k)+^3 - (x - knot_K)+^3] / (knot_K - knot_k).
    Linear beyond the boundary knots."""
    x, knots = np.asarray(x, dtype=float), np.asarray(knots, dtype=float)
    K = len(knots)

    def d(k):
        return ((np.clip(x - knots[k], 0, None) ** 3 - np.clip(x - knots[K - 1], 0, None) ** 3)
                / (knots[K - 1] - knots[k]))
    last = d(K - 2)
    cols = [np.ones_like(x), x] + [d(k) - last for k in range(K - 2)]
    return np.column_stack(cols)


class Spline:
    def __init__(self, knots, coef):
        self.knots, self.coef = np.asarray(knots, dtype=float), np.asarray(coef, dtype=float)

    def __call__(self, m):
        return natural_spline_basis(m, self.knots) @ self.coef


def fit_spline(d, m):
    m, d = np.asarray(m, dtype=float), np.asarray(d, dtype=float)
    knots = np.percentile(m, KNOT_PERCENTILES)
    coef, *_ = np.linalg.lstsq(natural_spline_basis(m, knots), d, rcond=None)
    return Spline(knots, coef)


# ------------------------------------------------------------------ the maps
def invert(h, older):
    """y with older - y = h((older + y) / 2), by bisection on [older - 1,
    older + 1]: the residual is decreasing in y wherever h' > -2."""
    older = np.asarray(older, dtype=float)
    lo, hi = older - 1.0, older + 1.0
    residual = lambda y: older - y - h((older + y) / 2)  # noqa: E731
    if np.any(residual(lo) <= 0) or np.any(residual(hi) >= 0):
        raise ValueError("the map's bracket does not hold: the curve is too steep")
    for _ in range(HALVINGS):
        mid = (lo + hi) / 2
        positive = residual(mid) > 0
        lo, hi = np.where(positive, mid, lo), np.where(positive, hi, mid)
    return (lo + hi) / 2


def map_values(h, older):
    """The reference-scale value of each older value under the fitted form."""
    if isinstance(h, Line):
        return h.c + h.d * np.asarray(older, dtype=float)
    return invert(h, older)


def strictly_increasing(map_fn, lo, hi, n=2001):
    grid = np.linspace(lo, hi, n)
    return bool(np.all(np.diff(np.asarray(map_fn(grid), dtype=float)) > 0))


def chain(first, second):
    """Older -> middle -> reference: second(first(x))."""
    return lambda x: second(first(x))


# ------------------------------------------------------------------ medians
def median_by(values, convention):
    """Median of per-scene values; for an even count the lower middle, the
    upper middle, or their mean (which of these Earth Engine used is settled
    on the scene export by extract/scene_integrity.py)."""
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    if n % 2 == 1:
        return float(v[n // 2])
    lower, upper = v[n // 2 - 1], v[n // 2]
    return float({"lower": lower, "upper": upper, "mean": (lower + upper) / 2}[convention])


def corrected_summer(values, sensors, maps, convention, min_clear=3):
    """Each clear scene converted by its own satellite's map, then the summer
    median over all of them; NaN with fewer than min_clear scenes. Returns
    (value, clear count)."""
    values, sensors = np.asarray(values, dtype=float), np.asarray(sensors)
    if len(values) < min_clear:
        return np.nan, int(len(values))
    converted = np.empty(len(values))
    for s in np.unique(sensors):
        here = sensors == s
        converted[here] = maps[s](values[here])
    return median_by(converted, convention), int(len(values))


# ------------------------------------------------------------------ fitting and testing
def fit_candidate(pairs, candidate):
    """A map function older -> reference for one candidate, fitted on pairs
    (older, newer, veg_group). Per-group candidates return a function that
    takes (older, veg_group)."""
    d, m = pairs["older"].to_numpy(float) - pairs["newer"].to_numpy(float), \
        (pairs["older"].to_numpy(float) + pairs["newer"].to_numpy(float)) / 2
    fit = fit_line if candidate.endswith("line") or candidate.endswith("lines") else fit_spline
    if candidate.startswith("pooled"):
        h = fit(d, m)
        return lambda older, veg=None: map_values(h, older), {"pooled": h}
    forms = {g: fit(d[pairs["veg_group"].to_numpy() == g], m[pairs["veg_group"].to_numpy() == g])
             for g in np.unique(pairs["veg_group"])}

    def apply(older, veg):
        older, veg = np.asarray(older, dtype=float), np.asarray(veg)
        out = np.full(len(older), np.nan)
        for g, h in forms.items():
            here = veg == g
            if here.any():
                out[here] = map_values(h, older[here])
        return out
    return apply, forms


def held_out_gaps(pairs, candidate, by):
    """Mapped older minus reference, each group of `by` (cluster_id or summer)
    mapped with the candidate fitted on every other group."""
    keys = pairs[by].to_numpy()
    gaps = np.full(len(pairs), np.nan)
    for k in np.unique(keys):
        held = keys == k
        apply, _ = fit_candidate(pairs[~held], candidate)
        gaps[held] = apply(pairs.loc[held, "older"].to_numpy(float), pairs.loc[held, "veg_group"].to_numpy()) \
            - pairs.loc[held, "newer"].to_numpy(float)
    return gaps


def years_bin(rel_year):
    r = pd.Series(np.asarray(rel_year, dtype=float))
    out = pd.Series([None] * len(r), dtype=object)
    for label, lo, hi in YEARS_BINS:
        out[(r >= lo) & ((r <= hi) if hi is not None else True)] = label
    return out.to_numpy()


def select(results):
    """The first candidate, in CANDIDATES order, whose tests all passed; None
    if none did (then nothing is selected and all four are reported; section
    5.1 of the same written plan)."""
    passed = results.set_index("candidate")["passed"]
    for c in CANDIDATES:
        if bool(passed.get(c, False)):
            return c
    return None
