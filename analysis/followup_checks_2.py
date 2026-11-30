"""Five more exploratory checks added after the results were seen, a second
round (docs/followup_checks_2_spec.md, committed before any of them was coded
or run). No pass rule, no adjustment for multiple tests.
The registered definitions, hypotheses and verdicts are not changed, and
nothing here replaces a registered number.

  a  The common bar with the year-15 state. H4's test on H4's sample with the
     outcome "at or above the bar" judged on the year-15 summer and on the
     mean of years 14 to 16, under the common bar (robustness check k) and,
     for comparison, each fire's own bar. a2 (added after check a's results
     were seen): the same with the common bar pooled with equal weight per
     fire, and the first passage under that bar.
  b  Fall-back benchmark. The registered recovery rule run on the control
     points with their own fire's bars; the first round's fall-back shares
     for controls beside burned points, and the rate per later summer.
  c  Share of the year-1 drop regained by year 3: stage 1's model fitted
     separately on forest and shrubland fires, under both rules; the year-15
     medians by severity and group copied from the first round.
  d  MTBS comparability. The year-1 index by MTBS class and vegetation group;
     H4 on a sample defined by the year-1 index, sized like H4's; H4 with the
     points reweighted so the year-1 index matches between the groups.
  e  Measurement bounds on the drop at the sensor switch. The same-summer
     Landsat 7 minus 8 gap after correction, and the MODIS shrubland step,
     each converted to the index scale; the NBR line refitted on 2013 to
     2018, with H1 and H4 rerun on a build that uses it.

NBR, the main warehouse, the registered thresholds and recovery outcome, the
censoring weights of the second-round rerun. Writes into the results folder
under followup2/. Check e also writes calibration/nbr_l7_to_l8_2013_2018.csv and
builds data/warehouse_nbrline-2013-2018.duckdb (run_sql.py --nbr-line).

Usage: RESULTS_DIR=data/results_v2 FIGURES_DIR=docs/figures_v2 \\
       .venv/bin/python analysis/followup_checks_2.py [--only a|a2|b|c|d|e]
The script stops if RESULTS_DIR is not set (it would point at the archive).
"""
import argparse
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
sys.path.insert(0, str(ROOT / "extract"))
import bootstrap as bs  # noqa: E402
import config  # noqa: E402
import followup_checks as fc  # noqa: E402
import intermediate_models as im  # noqa: E402
import recovery_models as rm  # noqa: E402
import result_paths  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
RESULTS = result_paths.RESULTS
OUT = RESULTS / "followup2"
FIRST_ROUND = RESULTS / "followup"
VEG_GROUPS = ("forest", "shrubland")
SEVERITIES = (1, 2, 3, 4)
DROUGHT_YEARS = (2013, 2016)
WINDOW_YEARS = (14, 15, 16)
PERCENTILES = (5, 10, 25, 50, 75, 90, 95)
MATCH_BINS = 10                        # this project's own setting for check d (iii)
OTHER_BINS = (5, 20)
SWITCH_YEARS = (2012, 2013)            # the last Landsat 7 summer and the first Landsat 8 summer
REFIT_SUMMERS = (2013, 2018)
POINTS_CSV = ROOT / "data" / "raw" / "points.csv"
CALIBRATION_VALUES = ROOT / "data" / "interim" / "nbr_calibration_values.csv"
WINDOW_VALUES = ROOT / "data" / "interim" / "nbr_checks" / "l7_l8_2017_2021"
MAP_CSV = ROOT / "calibration" / "nbr_l7_to_l8.csv"
REFIT_CSV = ROOT / "calibration" / "nbr_l7_to_l8_2013_2018.csv"
REFIT_WAREHOUSE = ROOT / "data" / "warehouse_nbrline-2013-2018.duckdb"
SEED = config.SEED


# ----------------------------------------- a. the state over a window of summers

def bars_for_years(thresholds, fire, years):
    """Each point's fire's bar for each of the given years since fire, one
    column per year: every summer takes the bar of its own bin. thresholds:
    event_id, bin, tau_pooled for one index."""
    t = thresholds.pivot(index="event_id", columns="bin", values="tau_pooled")
    fire = pd.Series(np.asarray(fire))
    return np.column_stack([fire.map(t[b]).to_numpy(dtype=float) for b in rm.year_bin(list(years))])


def equal_fire_thresholds(control_ri, idx, fires, within="control weights"):
    """The common bar pooled with equal weight per fire: for each bin, the
    weighted 10th percentile of all fires' control-summers in the bin, each
    fire's control-summers together carrying the same total weight. within:
    "control weights" keeps the control weights' relative sizes inside a fire
    (each divided by the fire's total control weight in the bin); "equal"
    gives every control-summer of a fire the same weight (1 over the fire's
    number of control-summers in the bin). One row per listed fire and bin,
    as robustness.common_thresholds."""
    if within not in ("control weights", "equal"):
        raise ValueError(f"within must be 'control weights' or 'equal', not {within!r}")
    c = control_ri.assign(bin=rm.year_bin(control_ri["rel_year"]))
    c = c[c[f"ri_{idx}"].notna() & c["bin"].notna()]
    rows = []
    for label, g in c.groupby("bin", sort=True):
        by_fire = g.groupby("event_id")["weight"]
        w = g["weight"] / by_fire.transform("sum") if within == "control weights" else 1.0 / by_fire.transform("size")
        tau = im.weighted_quantile(g[f"ri_{idx}"], w, im.QUANTILE)
        rows += [{"event_id": f, "idx": idx, "bin": label, "tau_pooled": tau} for f in fires]
    return pd.DataFrame(rows)


def window_state(ri, bars):
    """ri, bars: one row per point, one column per summer of the window (NaN:
    the summer was not observed). judged: every summer of the window was
    observed. above: the mean index is at or above the mean bar (compared as
    sums, so a mean exactly at the mean bar counts). With one column this is
    the plain rule, the summer's index at or above its bar."""
    ri, bars = np.asarray(ri, dtype=float), np.asarray(bars, dtype=float)
    judged = ~np.isnan(ri).any(axis=1)
    with np.errstate(invalid="ignore"):
        above = judged & (np.where(judged[:, None], ri, 0.0).sum(axis=1) >= bars.sum(axis=1))
    return judged, above


# --------------------------------------------- b. later summers and their rates

def observed_summers(summers, thresholds):
    """The observed post-fire summers (valid and natural) with their bar and
    whether the index is at or above it. summers: point_id, event_id,
    rel_year, valid, is_natural, ri_nbr (and summer_year, kept when there)."""
    s = summers[(summers["rel_year"] >= 1) & summers["valid"] & summers["is_natural"]].copy()
    if s["ri_nbr"].isna().any():
        raise ValueError("an observed summer has no index")
    t = thresholds[thresholds["idx"] == "nbr"] if "idx" in thresholds else thresholds
    s["bin"] = rm.year_bin(s["rel_year"])
    s = s.merge(t[["event_id", "bin", "tau_pooled"]].rename(columns={"tau_pooled": "tau"}), on=["event_id", "bin"],
                how="left", validate="many_to_one")
    if s["tau"].isna().any():
        raise ValueError("an observed summer has no bar")
    s["above"] = s["ri_nbr"] >= s["tau"]
    cols = ["point_id", "event_id", "rel_year"] + (["summer_year"] if "summer_year" in s else []) + ["ri_nbr", "tau", "above"]
    return s[cols].sort_values(["point_id", "rel_year"]).reset_index(drop=True)


def rule_on_points(points, summers, thresholds):
    """sql/rules/recovery.sql, unchanged, on any set of points (the control
    points here). points: point_id, event_id, fire_group, natural_end_reason;
    summers: their post-fire summers with ri_nbr; thresholds: event_id, idx,
    bin, tau_pooled."""
    import robustness as rb
    return rb.recovery(SimpleNamespace(points=points, summers=summers), thresholds, "nbr")


def confirming_summers(obs, recovery_year):
    """point_id -> the first observed summer after the point's recovery year."""
    r = pd.Series(recovery_year).astype(int)
    o = obs[obs["point_id"].isin(r.index)]
    o = o[o["rel_year"].to_numpy() > o["point_id"].map(r).to_numpy()]
    c = o.groupby("point_id")["rel_year"].min()
    if set(r.index) - set(c.index):
        raise ValueError("a recovery has no confirming summer")
    return c.reindex(r.index).astype(int)


def later_summers(obs, confirm):
    """One row per observed summer after a recovered point's confirming
    summer: below (the index is below its bar), has_next (another later
    summer follows; the two are a successive pair, gaps stepped over),
    next_below, and next_summer_year when obs carries summer_year."""
    confirm = pd.Series(confirm)
    o = obs[obs["point_id"].isin(confirm.index)].sort_values(["point_id", "rel_year"])
    if set(confirm.index) - set(o["point_id"]):
        raise ValueError("a recovered point has no observed summer")
    later = o[o["rel_year"].to_numpy() > o["point_id"].map(confirm).to_numpy()].copy()
    later["below"] = ~later["above"].astype(bool)
    g = later.groupby("point_id", sort=False)
    nxt = g["below"].shift(-1)
    later["has_next"] = nxt.notna().to_numpy()
    later["next_below"] = nxt.eq(True).to_numpy()
    if "summer_year" in later:
        later["next_summer_year"] = g["summer_year"].shift(-1)
    return later.reset_index(drop=True)


def window_masks(later, years=None, outside=False):
    """(single, pair): which later summers count, and which successive pairs
    (both summers must count). years (lo, hi): calendar years inside the
    window, or outside it with outside=True; None: every later summer."""
    if years is None:
        single = np.ones(len(later), dtype=bool)
        nxt = single
    else:
        single = later["summer_year"].between(*years).to_numpy()
        nxt = later["next_summer_year"].between(*years).to_numpy()
        if outside:
            single, nxt = ~single, ~nxt
    return single, later["has_next"].to_numpy() & single & nxt


def _masks(later, single, pair):
    if single is None:
        single, pair = window_masks(later)
    return np.asarray(single, dtype=bool), np.asarray(pair, dtype=bool)


def later_counts(later, ids, single=None, pair=None):
    """Per recovered point (ids): later summers, later summers below, the
    successive pairs of later summers and the pairs below twice."""
    single, pair = _masks(later, single, pair)
    d = pd.DataFrame({"point_id": later["point_id"].to_numpy(), "n_later": single.astype(int),
                      "n_below": (single & later["below"].to_numpy()).astype(int), "n_pairs": pair.astype(int),
                      "n_pairs_below": (pair & later["below"].to_numpy() & later["next_below"].to_numpy()).astype(int)})
    t = d.groupby("point_id").sum().reindex(pd.Index(ids, name="point_id"), fill_value=0)
    return t.astype(int).reset_index()


def _rate_parts(later, weight, single, pair):
    single, pair = _masks(later, single, pair)
    w = later["point_id"].map(pd.Series(weight)).to_numpy(dtype=float)
    below, twice = later["below"].to_numpy(), later["below"].to_numpy() & later["next_below"].to_numpy()
    return w, single, pair, below, twice


def rates(later, weight, single=None, pair=None):
    """The rate per later summer: the weighted number of later summers below
    their bar over the weighted number of later summers, each summer carrying
    its point's weight; and the same for successive pairs below twice."""
    w, single, pair, below, twice = _rate_parts(later, weight, single, pair)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"rate_below": float((w * below)[single].sum() / w[single].sum()) if single.any() else np.nan,
                "rate_two_in_a_row": float((w * twice)[pair].sum() / w[pair].sum()) if pair.any() else np.nan,
                "later_summers": int(single.sum()), "pairs": int(pair.sum())}


def rates_by_bin(later, weight):
    """rates() by the years-since-fire bin of the later summer (single summers only)."""
    bins = rm.year_bin(later["rel_year"])
    rows = []
    for label, _, _ in im.YEAR_BINS:
        m = bins == label
        if m.any():
            r = rates(later, weight, m, np.zeros(len(later), dtype=bool))
            rows.append({"bin": label, "rate_below": r["rate_below"], "later_summers": r["later_summers"]})
    return pd.DataFrame(rows)


def rate_sums(later, weight, fire, single=None, pair=None):
    """Per fire: the weighted later summers below (num1) and in all (den1),
    the weighted pairs below twice (num2) and in all (den2)."""
    w, single, pair, below, twice = _rate_parts(later, weight, single, pair)
    d = pd.DataFrame({"fire": later["point_id"].map(pd.Series(fire)).to_numpy(), "num1": w * (single & below),
                      "den1": w * single, "num2": w * (pair & twice), "den2": w * pair})
    return d.groupby("fire").sum()


def rates_from_sums(sums, copies):
    """Both rates for these fire copies (a fire drawn twice counts twice)."""
    c = pd.Series(copies).reindex(sums.index, fill_value=0).to_numpy(dtype=float)
    t = c @ sums.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"rate_below": t[0] / t[1] if t[1] > 0 else np.nan, "rate_two_in_a_row": t[2] / t[3] if t[3] > 0 else np.nan}


def share_row(counts, weight, fire):
    """The first round's fall-back shares for one set of recovered points:
    among those with a later summer, the weighted share with one below its
    bar; among those with two later summers in a row, the share with two
    below in a row; both among all recovered points; and the unweighted
    shares. counts: later_counts' table."""
    w = counts["point_id"].map(pd.Series(weight)).to_numpy(dtype=float)
    f = counts["point_id"].map(pd.Series(fire))
    seen, pairs = (counts["n_later"] > 0).to_numpy(), (counts["n_pairs"] > 0).to_numpy()
    anyb, two = (counts["n_below"] > 0).to_numpy(), (counts["n_pairs_below"] > 0).to_numpy()
    everyone = np.ones(len(counts), dtype=bool)
    one = np.ones(len(counts))

    def share(flag, among, wt):
        return float((wt * flag)[among].sum() / wt[among].sum()) if among.any() else np.nan
    return {"fires": int(f.nunique()), "recovered_points": len(counts), "points_with_a_later_summer": int(seen.sum()),
            "fires_with_a_later_summer": int(f[seen].nunique()),
            "median_later_summers": float(np.median(counts["n_later"][seen])) if seen.any() else np.nan,
            "share_any_below": share(anyb, seen, w), "share_any_below_of_all_recovered": share(anyb, everyone, w),
            "share_any_below_unweighted": share(anyb, seen, one),
            "share_any_below_of_all_recovered_unweighted": share(anyb, everyone, one),
            "points_with_two_later_in_a_row": int(pairs.sum()), "share_two_in_a_row": share(two, pairs, w),
            "share_two_in_a_row_of_all_recovered": share(two, everyone, w),
            "share_two_in_a_row_unweighted": share(two, pairs, one),
            "share_two_in_a_row_of_all_recovered_unweighted": share(two, everyone, one)}


# ------------------------------------------------------- c. fits by group

def group_frames(df):
    """(vegetation group, that group's rows with a fresh index)."""
    for veg in VEG_GROUPS:
        yield veg, df[df["veg_group"] == veg].reset_index(drop=True)


def group_fit(frame, outcome):
    """Stage 1's coefficients (analysis/stage1.fit_main) with the named
    column as the outcome, on whatever rows it is given."""
    import stage1
    _, _, beta = stage1.fit_main(frame.assign(ri_y3=frame[outcome]))
    return beta


# ------------------------------------------------- d. MTBS comparability

def distribution_row(x, w, bar=None):
    """Weighted mean and percentiles (the project's weighted quantile) and,
    with bars, the weighted share below the bar."""
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    row = {"points": len(x), "mean": float(np.average(x, weights=w))}
    for q in PERCENTILES:
        row[f"p{q}"] = float(im.weighted_quantile(x, w, q / 100))
    if bar is not None:
        row["share_below_bar"] = float(w[x < np.asarray(bar, dtype=float)].sum() / w.sum())
    return row


def cutoff_for_size(values, n):
    """The n-th smallest value (missing values aside) and which points are at
    or below it; points tied at the cutoff are all in."""
    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    if n < 1 or n > ok.sum():
        raise ValueError(f"cannot take {n} points from {int(ok.sum())} values")
    cutoff = float(np.sort(v[ok])[n - 1])
    with np.errstate(invalid="ignore"):
        return cutoff, ok & (v <= cutoff)


def bin_edges(x, w, n_bins):
    """The inner edges of n_bins bins: the weighted quantiles at 1/n to (n-1)/n."""
    return np.array([im.weighted_quantile(x, w, k / n_bins) for k in range(1, n_bins)])


def bin_index(x, edges):
    """Each value's bin; a value at an edge is in the lower bin."""
    return np.searchsorted(np.asarray(edges, dtype=float), np.asarray(x, dtype=float), side="left")


def match_weights(w, forest, bins):
    """Post-stratification: within each bin, each group's weights are scaled
    by one factor so that the bin's share of the group's total weight equals
    its share in the two groups pooled. A bin with points of one group only
    is dropped (weight 0, kept False), and the shares are taken over the bins
    both groups have. Each group's total weight is unchanged."""
    w, bins = np.asarray(w, dtype=float), np.asarray(bins)
    f = np.asarray(forest) == 1
    both = [b for b in np.unique(bins) if w[f & (bins == b)].sum() > 0 and w[~f & (bins == b)].sum() > 0]
    kept = np.isin(bins, both)
    new = np.zeros(len(w))
    total = w[kept].sum()
    for g in (f, ~f):
        group_total = w[kept & g].sum()
        for b in both:
            m = kept & g & (bins == b)
            new[m] = w[m] * (w[kept & (bins == b)].sum() / total) / (w[m].sum() / group_total)
    return new, kept


def effective_points(w):
    """(sum w)^2 / sum w^2."""
    return float(im.effective_n(w))


# ------------------------------------------------- e. measurement bounds

def ri_gap(gap, baseline, trend):
    """A gap in NBR on the index scale: the index is NBR / (baseline x trend)."""
    return np.asarray(gap, dtype=float) / (np.asarray(baseline, dtype=float) * np.asarray(trend, dtype=float))


def corrected_gap(l7, l8, intercept, slope):
    """Corrected Landsat 7 minus Landsat 8."""
    return intercept + slope * np.asarray(l7, dtype=float) - np.asarray(l8, dtype=float)


def share_of_drop(gap_on_index_scale, drop):
    """A gap (corrected Landsat 7 minus 8) makes a step of minus the gap when
    Landsat 8 takes over; its share of the drop. Negative: it works against."""
    return -gap_on_index_scale / drop


def ri_per_nbr(baseline, trend, weight):
    """k: the weighted mean of 1 / (baseline x trend), index units per NBR unit."""
    return float(np.average(1.0 / (np.asarray(baseline, dtype=float) * np.asarray(trend, dtype=float)),
                            weights=np.asarray(weight, dtype=float)))


def step_share(step, k, drop):
    """A level step in NBR at the switch, on the index scale (step x k), as a share of the drop."""
    return step * k / drop


def needed_gap(drop, k):
    """The NBR gap that would explain the whole drop."""
    return abs(drop) / k


def refit_pairs(values_calibration, values_window, points, fires, summers=REFIT_SUMMERS):
    """The Landsat 7 and 8 pairs of the given summers from the two saved
    samples, under the calibration's own rules (nbr_calibration.sensor_pairs)."""
    import nbr_calibration as nc
    v = pd.concat([values_calibration, values_window], ignore_index=True)
    v = v[v["summer"].between(*summers)]
    return nc.calibration_pairs(v, points, fires)[0]


def line_row(pairs):
    """The pooled line D = a + b M and its map, in the tracked file's columns."""
    import nbr_calibration as nc
    a, b = nc.fit_line(pairs["d"], pairs["m"])
    c, d = nc.line_to_map(a, b)
    return {"intercept": c, "slope": d, "last_summer": nc.LAST_MAPPED_SUMMER, "line_a": a, "line_b": b,
            "n_pairs": int(len(pairs)), "summers": f"{int(pairs['summer'].min())}-{int(pairs['summer'].max())}"}


# ================================================================ pipelines

def _burned(con):
    """Burned points, their observed summers with flags, and each recovered
    point's confirming summer, as the first round's a1 builds them."""
    import survival as sv
    from points4c import Points, warehouse_outcomes
    pts = Points(con)
    out = pts.outcomes(warehouse_outcomes(con))
    obs = con.execute("""
        SELECT y.point_id, y.event_id, y.rel_year, y.summer_year, y.above_nbr AS above, y.ri_nbr AS ri, y.tau_nbr AS tau
        FROM mart_point_year AS y JOIN mart_point_recovery USING (point_id)
        WHERE NOT y.is_control AND y.rel_year >= 1 AND y.valid AND y.is_natural
        ORDER BY y.point_id, y.rel_year
    """).df()
    rec = np.flatnonzero(out["recovered"])
    confirm_year = sv.next_observed(pts.obs_code, pts.obs_year, rec, out["recovery_upper"][rec])
    if np.any(confirm_year < 1):
        raise SystemExit("a recovery has no confirming summer")
    confirm = pd.Series(confirm_year, index=pts.df["point_id"].to_numpy()[rec])
    return pts, out, obs, confirm


def run_a(con):
    import h4
    import robustness as rb
    from points4c import Points
    pts = Points(con)
    inp = rb.load_inputs(con)
    common = rb.common_thresholds(inp.control_ri, "nbr", inp.fires["event_id"].tolist())
    saved = pd.read_csv(RESULTS / "robustness_thresholds.csv")
    saved = saved[(saved["variant"] == "common_threshold") & (saved["idx"] == "nbr")].set_index("bin")["tau"]
    here = common.drop_duplicates("bin").set_index("bin")["tau_pooled"]
    if not np.allclose(here.reindex(saved.index), saved, rtol=0, atol=1e-12):
        raise SystemExit("the common bars differ from the saved ones")
    own = con.execute("SELECT event_id, idx, bin, tau_pooled FROM int_thresholds_binned WHERE idx = 'nbr'").df()
    forest = (pts.df["veg_group"] == "forest").to_numpy(float)
    fire = pts.df["event_id"].to_numpy()
    sample = pts.older & np.isin(pts.severity, (3, 4))
    rows = []
    for bar_name, thr in (("common bar (check k)", common), ("each fire's own bar", own)):
        for judged_on, years in (("the year-15 summer", (15,)), ("the mean of years 14 to 16", WINDOW_YEARS)):
            ri = np.column_stack([pts.ri_at(t) for t in years])
            judged, above = window_state(ri, bars_for_years(thr, fire, years))
            d = fc.state_h4_inputs(pts.older, pts.severity, forest, fire, above, judged, pts.W[:, years[-1] - 1])
            r = h4.test_h4(d)
            rows.append({"bar": bar_name, "judged_on": judged_on, "rule": "state", **r,
                         "points_in_h4_sample": int(sample.sum()), "points_judged": int((sample & judged).sum()),
                         "points_not_judged": int((sample & ~judged).sum()),
                         "weights": f"area x censoring weight at year {years[-1]}",
                         "bars_by_bin": "; ".join(f"{b} {t:.4f}" for b, t in here.items()) if thr is common else "fire-specific"})
    a3 = pd.read_csv(FIRST_ROUND / "a3_h4_on_year15_state.csv").iloc[0]
    mine = next(r for r in rows if r["bar"] == "each fire's own bar" and r["judged_on"] == "the year-15 summer")
    if abs(mine["estimate"] - a3["estimate"]) > 1e-12 or abs(mine["p"] - a3["p"]) > 1e-12:
        raise SystemExit("the first round's a3 is not reproduced")
    reg = pd.read_csv(RESULTS / "h4_results.csv")
    reg = reg[(reg["version"] == "main") & (reg["bound"] == "upper")].iloc[0]
    k = pd.read_csv(RESULTS / "robustness.csv")
    k = k[k["variant"] == "common_threshold"].iloc[0]
    beside = [{"bar": "each fire's own bar", "judged_on": "first passage, recovered by year 15", "rule": "registered H4",
               "estimate": reg["estimate"], "p": reg["p"], "ci_lo": reg["ci_lo"], "ci_hi": reg["ci_hi"],
               "forest_share": reg["forest_share"], "shrubland_share": reg["shrubland_share"],
               "n_points": reg["n_points"], "n_fires": reg["n_fires"], "n_draws": reg["n_draws"]},
              {"bar": "common bar (check k)", "judged_on": "first passage, recovered by year 15",
               "rule": "saved robustness row (check k)", "estimate": k["M3_h4"], "p": k["M3_h4_p"],
               "ci_lo": k["M3_h4_lo"], "ci_hi": k["M3_h4_hi"], "forest_share": k["M3_forest_share"],
               "shrubland_share": k["M3_shrubland_share"], "n_points": k["n_points_h4"], "n_draws": k["n_draws"]}]
    a = pd.DataFrame(beside + rows)
    a.to_csv(OUT / "a_h4_common_bar_state.csv", index=False)
    return a


def run_a_equal(con):
    """a2: H4's test with the common bar pooled with equal weight per fire,
    on the first passage and on the state around year 15, beside the common
    bar pooled with the control weights."""
    import h4
    import robustness as rb
    from points4c import Points
    pts = Points(con)
    inp = rb.load_inputs(con)
    fires = inp.fires["event_id"].tolist()
    bars = {"common bar (check k), control weights": rb.common_thresholds(inp.control_ri, "nbr", fires),
            "equal weight per fire, control weights within a fire": equal_fire_thresholds(inp.control_ri, "nbr", fires),
            "equal weight per fire, every control-summer of a fire equal (the other reading)":
                equal_fire_thresholds(inp.control_ri, "nbr", fires, within="equal")}
    forest = (pts.df["veg_group"] == "forest").to_numpy(float)
    fire = pts.df["event_id"].to_numpy()
    sample = pts.older & np.isin(pts.severity, (3, 4))
    rows = []
    for name, thr in bars.items():
        by_bin = thr.drop_duplicates("bin").set_index("bin")["tau_pooled"]
        tau = {f"bar_{b}": by_bin[b] for b in ("1-5", "6-10", "11-15", "16+")}
        out = pts.outcomes(rb.recovery(inp, thr, "nbr"))
        r = h4.test_h4(h4.H4Data(pts).build(out, thr, pts.ipcw, "upper"))
        rows.append({"bar": name, "judged_on": "first passage, recovered by year 15", **r, **tau,
                     "weights": "area x censoring weight at the settling summer (H4's)"})
        for judged_on, years in (("the year-15 summer", (15,)), ("the mean of years 14 to 16", WINDOW_YEARS)):
            ri = np.column_stack([pts.ri_at(t) for t in years])
            judged, above = window_state(ri, bars_for_years(thr, fire, years))
            d = fc.state_h4_inputs(pts.older, pts.severity, forest, fire, above, judged, pts.W[:, years[-1] - 1])
            rows.append({"bar": name, "judged_on": judged_on, **h4.test_h4(d), **tau,
                         "points_in_h4_sample": int(sample.sum()), "points_judged": int((sample & judged).sum()),
                         "weights": f"area x censoring weight at year {years[-1]}"})
    a = pd.DataFrame(rows)
    # the common bar's rows must equal check k's saved row and check a's
    k = pd.read_csv(RESULTS / "robustness.csv")
    k = k[k["variant"] == "common_threshold"].iloc[0]
    first = a[(a["bar"].str.startswith("common")) & (a["judged_on"].str.startswith("first"))].iloc[0]
    if abs(first["estimate"] - k["M3_h4"]) > 1e-12 or abs(first["p"] - k["M3_h4_p"]) > 1e-12:
        raise SystemExit("check k's saved row is not reproduced")
    saved = pd.read_csv(OUT / "a_h4_common_bar_state.csv")
    saved = saved[saved["bar"].str.startswith("common") & ~saved["judged_on"].str.startswith("first")].set_index("judged_on")
    for _, r in a[a["bar"].str.startswith("common") & ~a["judged_on"].str.startswith("first")].iterrows():
        if abs(r["estimate"] - saved.loc[r["judged_on"], "estimate"]) > 1e-12 or abs(r["p"] - saved.loc[r["judged_on"], "p"]) > 1e-12:
            raise SystemExit("check a's common-bar rows are not reproduced")
    a.to_csv(OUT / "a_h4_common_bar_equal_fire_weight.csv", index=False)
    return a


def _population_rows(population, later, counts_ids, weight, fire, veg, cluster):
    """Shares, rates with intervals and rates by bin for one population (burned or control)."""
    weight, fire, veg = pd.Series(weight), pd.Series(fire), pd.Series(veg)
    shares, rate_rows, bin_rows, sums = [], [], [], {}
    groups = [(g, veg.index[veg == g]) for g in VEG_GROUPS] + [("all", veg.index)]
    for window, kwargs in (("all later summers", {}), ("2013 to 2016", {"years": DROUGHT_YEARS}),
                           ("outside 2013 to 2016", {"years": DROUGHT_YEARS, "outside": True})):
        single, pair = window_masks(later, **kwargs)
        counts = later_counts(later, counts_ids, single, pair)
        for g, ids in groups:
            in_g = later["point_id"].isin(ids).to_numpy()
            c = counts[counts["point_id"].isin(ids)]
            shares.append({"population": population, "window": window, "veg_group": g, **share_row(c, weight, fire)})
            r = rates(later, weight, single & in_g, pair & in_g)
            rate_rows.append({"population": population, "window": window, "veg_group": g, **r})
            sums[(window, g)] = rate_sums(later, weight, fire, single & in_g, pair & in_g)
    for g, ids in groups:
        part = later[later["point_id"].isin(ids)].reset_index(drop=True)
        bin_rows.append(rates_by_bin(part, weight).assign(population=population, veg_group=g))
    return pd.DataFrame(shares), pd.DataFrame(rate_rows), pd.concat(bin_rows, ignore_index=True), sums


def run_b(con):
    pts, out, obs_b, confirm_b = _burned(con)
    later_b = later_summers(obs_b, confirm_b)
    info_b = pts.df.set_index("point_id")
    sh_b, rt_b, bin_b, sums_b = _population_rows("burned points", later_b, confirm_b.index, info_b["area_weight"],
                                                 info_b["event_id"], info_b["veg_group"].loc[confirm_b.index], None)

    points_c = con.execute("""
        SELECT p.point_id, p.event_id, f.fire_group, f.veg_group, f.cluster_id, p.censor_reason AS natural_end_reason,
               w.weight
        FROM stg_points AS p
        JOIN stg_point_screen AS k USING (point_id)
        JOIN stg_fires AS f USING (event_id)
        JOIN int_control_weights AS w USING (point_id)
        WHERE k.keep AND p.is_control
        ORDER BY p.point_id
    """).df()
    kept_controls = con.execute("SELECT count(*) FROM stg_points AS p JOIN stg_point_screen AS k USING (point_id) "
                                "WHERE k.keep AND p.is_control").fetchone()[0]
    if len(points_c) != kept_controls:
        raise SystemExit("a kept control point has no control weight")
    summers_c = con.execute("""
        SELECT s.point_id, p.event_id, s.rel_year, s.summer_year, s.valid, s.is_natural, r.ri_nbr
        FROM stg_point_summer AS s
        JOIN stg_points AS p USING (point_id)
        JOIN stg_point_screen AS k USING (point_id)
        LEFT JOIN int_point_year_ri AS r USING (point_id, summer_year)
        WHERE k.keep AND p.is_control AND s.period = 'post'
        ORDER BY s.point_id, s.rel_year
    """).df()
    thresholds = con.execute("SELECT event_id, idx, bin, tau_pooled FROM int_thresholds_binned WHERE idx = 'nbr'").df()
    obs_c = observed_summers(summers_c, thresholds)
    mart = con.execute("""
        SELECT point_id, rel_year, above_nbr FROM mart_point_year
        WHERE is_control AND rel_year >= 1 AND valid AND is_natural ORDER BY point_id, rel_year
    """).df()
    if len(mart) != len(obs_c) or not np.array_equal(mart["above_nbr"].to_numpy(bool), obs_c["above"].to_numpy(bool)):
        raise SystemExit("the controls' flags differ from the warehouse's")
    rec_c = rule_on_points(points_c[["point_id", "event_id", "fire_group", "natural_end_reason"]], summers_c, thresholds)
    rec_c = rec_c.set_index("point_id")
    confirm_c = confirming_summers(obs_c, rec_c["recovery_upper"][rec_c["recovered"].astype(bool)])
    later_c = later_summers(obs_c.rename(columns={"ri_nbr": "ri"}), confirm_c)
    info_c = points_c.set_index("point_id")
    sh_c, rt_c, bin_c, sums_c = _population_rows("control points", later_c, confirm_c.index, info_c["weight"],
                                                 info_c["event_id"], info_c["veg_group"].loc[confirm_c.index], None)

    shares = pd.concat([sh_b, sh_c], ignore_index=True)
    a1 = pd.read_csv(FIRST_ROUND / "a1_fall_back.csv")
    a1 = a1[a1["severity"] == "all"].set_index(["window", "veg_group"])
    mine = sh_b[sh_b["veg_group"] != "all"].set_index(["window", "veg_group"])
    for col in ("share_any_below", "share_two_in_a_row", "recovered_points", "points_with_a_later_summer"):
        if not np.allclose(mine[col].astype(float), a1[col].reindex(mine.index).astype(float), rtol=0, atol=1e-12, equal_nan=True):
            raise SystemExit(f"the first round's a1 is not reproduced ({col})")
    shares.to_csv(OUT / "b_fall_back_shares.csv", index=False)

    # rates per later summer with plain cluster-bootstrap intervals, and burned minus control
    cluster = con.execute("SELECT event_id, cluster_id FROM stg_fires ORDER BY event_id").df().set_index("event_id")["cluster_id"]
    keys = list(sums_b)

    def statistic(s):
        res = {}
        for window, g in keys:
            b, c = rates_from_sums(sums_b[(window, g)], s.copies), rates_from_sums(sums_c[(window, g)], s.copies)
            for name in ("rate_below", "rate_two_in_a_row"):
                res[f"burned|{window}|{g}|{name}"] = b[name]
                res[f"control|{window}|{g}|{name}"] = c[name]
                res[f"difference|{window}|{g}|{name}"] = b[name] - c[name]
        return res
    boot = bs.run_plain(statistic, cluster)
    rate_rows = []
    counts = {("burned", w, g): r for (w, g), r in zip(zip(rt_b["window"], rt_b["veg_group"]), rt_b.to_dict("records"))}
    counts.update({("control", w, g): r for (w, g), r in zip(zip(rt_c["window"], rt_c["veg_group"]), rt_c.to_dict("records"))})
    for window, g in keys:
        for who in ("burned", "control", "difference"):
            row = {"population": {"burned": "burned points", "control": "control points",
                                  "difference": "burned minus control"}[who], "window": window, "veg_group": g}
            for name in ("rate_below", "rate_two_in_a_row"):
                key = f"{who}|{window}|{g}|{name}"
                row[name] = boot.estimate[key]
                row[f"{name}_lower"], row[f"{name}_upper"] = boot.intervals.loc[key, "lower"], boot.intervals.loc[key, "upper"]
            if who != "difference":
                saved = counts[(who, window, g)]
                if abs(saved["rate_below"] - row["rate_below"]) > 1e-12:
                    raise SystemExit("the fire sums do not reproduce the rate")
                row["later_summers"], row["pairs"] = saved["later_summers"], saved["pairs"]
            rate_rows.append(row)
    rate_table = pd.DataFrame(rate_rows)
    rate_table.to_csv(OUT / "b_rates_per_later_summer.csv", index=False)
    by_bin = pd.concat([bin_b, bin_c], ignore_index=True)[["population", "veg_group", "bin", "rate_below", "later_summers"]]
    by_bin.to_csv(OUT / "b_rates_by_bin.csv", index=False)

    # how many recover, and when the confirming summer falls
    summary = []
    for population, ids, veg, weight, recovered, confirm, later in (
            ("burned points", pts.df["point_id"], pts.df["veg_group"], pts.df["area_weight"],
             pd.Series(out["recovered"], index=pts.df["point_id"]), confirm_b, later_b),
            ("control points", points_c["point_id"], points_c["veg_group"], points_c["weight"],
             rec_c["recovered"].astype(bool), confirm_c, later_c)):
        t = pd.DataFrame({"point_id": ids.to_numpy(), "veg": veg.to_numpy(), "w": weight.to_numpy(dtype=float)})
        t["recovered"] = t["point_id"].map(recovered).fillna(False).astype(bool)
        t["confirm"] = t["point_id"].map(confirm)
        n_later = later_counts(later, confirm.index).set_index("point_id")["n_later"]
        t["n_later"] = t["point_id"].map(n_later)
        for g in VEG_GROUPS + ("all",):
            part = t if g == "all" else t[t["veg"] == g]
            rec = part[part["recovered"]]
            summary.append({"population": population, "veg_group": g, "kept_points": len(part),
                            "recovered_points": len(rec), "share_recovered_weighted": float((part["w"] * part["recovered"]).sum() / part["w"].sum()),
                            "share_recovered_unweighted": float(part["recovered"].mean()),
                            "median_confirming_year": float(rec["confirm"].median()),
                            "median_later_summers_all_recovered": float(rec["n_later"].median())})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "b_summary.csv", index=False)
    return shares, rate_table, by_bin, summary


def run_c(con):
    import stage1
    import wild_bootstrap as wb
    from points4c import Points
    pts = Points(con)
    df = stage1.load(con)
    code = pts.code[df["point_id"]].to_numpy()
    ri1 = pts.ri_at(1)[code]
    bars = con.execute("SELECT event_id, tau_pooled FROM int_thresholds_binned WHERE idx = 'nbr' AND bin = '1-5'").df()
    bar = df["event_id"].map(bars.set_index("event_id")["tau_pooled"]).to_numpy(dtype=float)
    g3 = fc.share_regained(df["ri_y3"].to_numpy(), ri1)
    rules = {"below the fire's bar in year 1": fc.defined_by_bar(ri1, bar),
             f"year-1 drop of at least {fc.FLOOR:.2f}": fc.defined_by_floor(ri1)}
    saved = pd.read_csv(FIRST_ROUND / "b_h1_on_share_regained.csv")
    rows = []

    def refit(frame, outcome, rule, veg):
        X, _, _ = stage1.fit_main(frame)
        y, w, cl, cols = frame["ri_y3"].to_numpy(), frame["weight"].to_numpy(), frame["cluster_id"].to_numpy(), list(X.columns)
        for term, draws in (("sev2", config.N_DRAWS_WILD_OTHER), ("sev3", config.N_DRAWS_WILD_OTHER), ("sev4", config.N_DRAWS_WILD)):
            r = wb.wcr_test(y, X.to_numpy(), cl, cols.index(term), weights=w, n_draws=draws, seed=SEED)
            row = {"outcome": outcome, "rule": rule, "veg_group": veg, "term": term, "beta": r["beta"], "se_cr1": r["se"],
                   "p_wcr": r["p"], "n_draws": draws, "points": len(frame), "fires": frame["event_id"].nunique(),
                   "clusters": len(np.unique(cl)),
                   "points_by_severity": " ".join(f"{s}:{int((frame['severity_class'] == s).sum())}" for s in SEVERITIES)}
            if term == "sev4":
                row["ci_lo"], row["ci_hi"] = stage1.wcr_interval(y, X.to_numpy(), cl, cols.index(term), weights=w,
                                                                 n_draws=draws, seed=SEED)
            rows.append(row)

    for veg, sub in group_frames(df):
        refit(sub, "year-3 recovery index (the registered outcome, split by group; added for comparison)", "", veg)
    for rule, ok in rules.items():
        frame = df[ok].assign(ri_y3=g3[ok]).reset_index(drop=True)
        pooled = group_fit(frame, "ri_y3")["sev4"]
        was = saved[(saved["rule"] == rule) & (saved["term"] == "sev4")]["beta"].iloc[0]
        if abs(pooled - was) > 1e-9:
            raise SystemExit("the first round's refit on the share regained is not reproduced")
        for veg, sub in group_frames(frame):
            refit(sub, "share of the year-1 drop regained by year 3", rule, veg)
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "c_h1_on_share_regained_by_group.csv", index=False)
    y15 = pd.read_csv(FIRST_ROUND / "b_share_regained.csv")
    y15 = y15[y15["year"] == 15].assign(source="first round, b_share_regained.csv; not recomputed")
    y15.to_csv(OUT / "c_share_regained_year15.csv", index=False)
    return c, y15


def run_d(con):
    import h4
    from points4c import Points, warehouse_outcomes
    pts = Points(con)
    out = pts.outcomes(warehouse_outcomes(con))
    thresholds = con.execute("SELECT event_id, idx, bin, tau_pooled FROM int_thresholds_binned").df()
    ri1 = pts.ri_at(1)
    has1 = ~np.isnan(ri1)
    veg = pts.df["veg_group"].to_numpy()
    fire = pts.df["event_id"].to_numpy()
    bar = bars_for_years(thresholds[thresholds["idx"] == "nbr"], fire, (1,))[:, 0]
    w1 = pts.W[:, 0]
    if np.any(w1[has1] <= 0):
        raise SystemExit("a point observed in year 1 has no censoring weight there")

    # (i) the year-1 index by MTBS class and vegetation group
    rows = []
    for scope, in_scope in (("older fires", pts.older), ("all 36 fires", np.ones(pts.n, dtype=bool))):
        for g in VEG_GROUPS:
            for label, classes in [(str(s), (s,)) for s in SEVERITIES] + [("3 and 4", (3, 4)), ("all", SEVERITIES)]:
                m = in_scope & has1 & (veg == g) & np.isin(pts.severity, classes)
                everyone = in_scope & (veg == g) & np.isin(pts.severity, classes)
                rows.append({"scope": scope, "veg_group": g, "mtbs_class": label, "fires": len(np.unique(fire[m])),
                             "points_without_a_year_1_summer": int((everyone & ~has1).sum()),
                             **distribution_row(ri1[m], w1[m], bar[m])})
    d1 = pd.DataFrame(rows)
    d1.to_csv(OUT / "d1_year1_index_by_class.csv", index=False)

    # the registered H4, rebuilt as the reference
    h = h4.H4Data(pts)
    registered_sample = h.sample.copy()
    d0 = h.build(out, thresholds, pts.ipcw, "upper")
    r0 = h4.test_h4(d0)
    reg = pd.read_csv(RESULTS / "h4_results.csv")
    reg = reg[(reg["version"] == "main") & (reg["bound"] == "upper")].iloc[0]
    if abs(r0["estimate"] - reg["estimate"]) > 1e-12 or abs(r0["p"] - reg["p"]) > 1e-12:
        raise SystemExit("the registered H4 is not reproduced")

    def describe(mask, d):
        """Who is in a sample: counts by group and class, overlap with H4's, mean year-1 index."""
        info = {"points_in_sample": int(mask.sum()), "in_h4_sample_too": int((mask & registered_sample).sum())}
        for g in VEG_GROUPS:
            mg = mask & (veg == g)
            info[f"{g}_points"] = int(mg.sum())
            info[f"{g}_by_class"] = " ".join(f"{s}:{int((mg & (pts.severity == s)).sum())}" for s in SEVERITIES)
            inside = d["code"][d["forest"] == (1.0 if g == "forest" else 0.0)]
            ok = ~np.isnan(ri1[inside])
            wt = d["w"][d["forest"] == (1.0 if g == "forest" else 0.0)]
            info[f"{g}_mean_ri_1"] = float(np.average(ri1[inside][ok], weights=wt[ok])) if ok.any() else np.nan
        return info

    # (ii) a sample defined by the year-1 index
    population = pts.older & has1
    n_registered = int(registered_sample.sum())
    rows = [{"sample": "H4's sample (MTBS classes 3 and 4), registered", "cutoff": "", **r0, **describe(registered_sample, d0),
             "h4_points_without_a_year_1_summer": int((registered_sample & ~has1).sum())}]
    cutoff, mask = cutoff_for_size(np.where(population, ri1, np.nan), n_registered)
    h.sample = mask
    d = h.build(out, thresholds, pts.ipcw, "upper")
    rows.append({"sample": "year-1 index at or below one cutoff for both groups, sized like H4's sample",
                 "cutoff": f"{cutoff:.4f}", **h4.test_h4(d), **describe(mask, d)})
    mask_g, cuts = np.zeros(pts.n, dtype=bool), []
    for g in VEG_GROUPS:
        cg, mg = cutoff_for_size(np.where(population & (veg == g), ri1, np.nan), int((registered_sample & (veg == g)).sum()))
        mask_g |= mg
        cuts.append(f"{g} {cg:.4f}")
    h.sample = mask_g
    d = h.build(out, thresholds, pts.ipcw, "upper")
    rows.append({"sample": "year-1 index at or below a cutoff per group, each sized like its group in H4's sample "
                           "(the other reading)", "cutoff": "; ".join(cuts), **h4.test_h4(d), **describe(mask_g, d)})
    d2 = pd.DataFrame(rows)
    d2.to_csv(OUT / "d2_h4_on_year1_index_sample.csv", index=False)

    # (iii) H4 reweighted so the year-1 index matches between the groups
    x = ri1[d0["code"]]
    ok = ~np.isnan(x)
    base = {k: d0[k][ok] for k in ("y", "w", "fire", "forest")}
    x = x[ok]

    def balance(w):
        res = {}
        for g, flag in (("forest", 1.0), ("shrubland", 0.0)):
            m = (base["forest"] == flag) & (w > 0)
            res[f"{g}_mean_ri_1"] = float(np.average(x[m], weights=w[m]))
            for q in (25, 50, 75):
                res[f"{g}_p{q}_ri_1"] = float(im.weighted_quantile(x[m], w[m], q / 100))
            res[f"{g}_effective_points"] = effective_points(w[m])
            res[f"{g}_points"] = int(m.sum())
        return res
    rows = [{"weights": "H4's weights, registered (every point of the test)", "bins": "", **r0},
            {"weights": "H4's weights, points with a year-1 summer only", "bins": "", **h4.test_h4(base), **balance(base["w"]),
             "points_dropped_no_year_1_summer": int((~ok).sum())}]
    for n_bins in (MATCH_BINS,) + OTHER_BINS:
        bins = bin_index(x, bin_edges(x, base["w"], n_bins))
        new, kept = match_weights(base["w"], base["forest"], bins)
        dd = {k: v[kept] for k, v in base.items()}
        dd["w"] = new[kept]
        rows.append({"weights": "reweighted so the year-1 index matches between the groups", "bins": n_bins,
                     **h4.test_h4(dd), **balance(new), "points_dropped_no_counterpart": int((~kept).sum()),
                     "bins_dropped": int(len(np.unique(bins)) - len(np.unique(bins[kept])))})
    d3 = pd.DataFrame(rows)
    d3.to_csv(OUT / "d3_h4_reweighted_on_year1_index.csv", index=False)
    return d1, d2, d3


def _fire_ratio_interval(frame, num, den, cluster):
    """Plain cluster-bootstrap percentile interval of sum(num) / sum(den) over fires."""
    sums = frame.groupby("event_id")[[num, den]].sum()

    def statistic(s):
        c = s.copies.reindex(sums.index).fillna(0).to_numpy(dtype=float)
        t = c @ sums.to_numpy()
        return t[0] / t[1] if t[1] > 0 else np.nan
    res = bs.run_plain(statistic, cluster.loc[sums.index])
    return float(res.intervals.loc["value", "lower"]), float(res.intervals.loc["value", "upper"])


def run_e(con):
    import nbr_calibration as nc
    import robustness as rb
    import sensor_switch as ss
    jump = pd.read_csv(RESULTS / "sensor_switch.csv")
    jump = jump[(jump["part"] == "jump") & (jump["veg_group"] == "shrubland")].iloc[0]
    drop = float(jump["switch"])
    fires = con.execute("SELECT event_id, fire_name, fire_group, veg_group, cluster_id, ignition_year FROM stg_fires "
                        "ORDER BY event_id").df()
    points = pd.read_csv(POINTS_CSV)
    line = pd.read_csv(MAP_CSV).iloc[0]
    trend = con.execute("SELECT event_id, summer_year AS summer, trend FROM int_control_trend WHERE idx = 'nbr'").df()
    burned = con.execute("""
        SELECT m.point_id, m.event_id, m.area_weight, m.baseline_nbr
        FROM mart_point_recovery AS m
        WHERE m.fire_group = 'older' AND m.veg_group = 'shrubland'
    """).df()
    natural = con.execute("""
        SELECT point_id, summer_year AS summer, rel_year FROM stg_point_summer
        WHERE rel_year >= 1 AND is_natural
    """).df()

    # (i) the same-summer gap after correction, on the index scale
    values = pd.read_csv(CALIBRATION_VALUES)
    pairs, _ = nc.calibration_pairs(values, points, fires)
    pairs["gap"] = corrected_gap(pairs["l7"], pairs["l8"], float(line["intercept"]), float(line["slope"]))
    pairs["gap_held_out"] = nc.loco_gaps(pairs)
    p = pairs.merge(burned[["point_id", "area_weight", "baseline_nbr"]], on="point_id", validate="many_to_one")
    p = p.merge(natural, on=["point_id", "summer"], validate="one_to_one").merge(trend, on=["event_id", "summer"],
                                                                               validate="many_to_one")
    cluster = fires.set_index("event_id")["cluster_id"]
    rows = []
    for label, part in [(str(y), p[p["summer"] == y]) for y in sorted(p["summer"].unique())] + [("2013 to 2016", p)]:
        w = part["area_weight"].to_numpy(dtype=float)
        row = {"summer": label, "pairs": len(part), "points": part["point_id"].nunique(), "fires": part["event_id"].nunique(),
               "median_baseline_nbr": float(np.median(part["baseline_nbr"])), "mean_trend": float(np.average(part["trend"], weights=w))}
        for name, col in (("applied line", "gap"), ("held out by cluster", "gap_held_out")):
            g_ri = ri_gap(part[col], part["baseline_nbr"], part["trend"])
            g_b = part[col].to_numpy() / part["baseline_nbr"].to_numpy()
            f = part.assign(num=w * g_ri, den=w)
            lo, hi = _fire_ratio_interval(f, "num", "den", cluster)
            mean_ri = float(np.average(g_ri, weights=w))
            row.update({f"mean_gap_nbr ({name})": float(np.average(part[col], weights=w)),
                        f"mean_gap_on_index_scale ({name})": mean_ri, f"lower ({name})": lo, f"upper ({name})": hi,
                        f"median_gap_on_index_scale ({name})": float(im.weighted_quantile(g_ri, w, 0.5)),
                        f"share_of_drop ({name})": share_of_drop(mean_ri, drop),
                        f"share_of_drop_at_lower ({name})": share_of_drop(lo, drop),
                        f"share_of_drop_at_upper ({name})": share_of_drop(hi, drop),
                        f"mean_gap_over_baseline_only ({name})": float(np.average(g_b, weights=w))})
        rows.append(row)
    e1 = pd.DataFrame(rows)
    e1.insert(0, "drop_at_the_switch", drop)
    e1.to_csv(OUT / "e1_l7_l8_gap_on_index_scale.csv", index=False)

    # k: index units per NBR unit over the points behind the drop
    both = con.execute(f"""
        SELECT y.point_id FROM mart_point_year AS y JOIN mart_point_recovery AS m USING (point_id)
        WHERE m.fire_group = 'older' AND m.veg_group = 'shrubland' AND y.rel_year >= 1 AND y.valid AND y.is_natural
          AND y.summer_year IN {SWITCH_YEARS}
        GROUP BY y.point_id HAVING count(*) = 2
    """).df()
    kk = burned.merge(both, on="point_id").merge(trend[trend["summer"] == SWITCH_YEARS[1]], on="event_id")
    k = ri_per_nbr(kk["baseline_nbr"], kk["trend"], kk["area_weight"])
    inv = 1.0 / (kk["baseline_nbr"].to_numpy() * kk["trend"].to_numpy())
    k_table = pd.DataFrame([{
        "drop_at_the_switch": drop, "points_observed_in_2012_and_2013": len(kk), "fires": kk["event_id"].nunique(),
        "saved_switch_points": int(jump["n_switch_changes"]),
        "k_index_units_per_nbr_unit": k, "median_index_units_per_nbr_unit": float(im.weighted_quantile(inv, kk["area_weight"], 0.5)),
        "k_with_baseline_only": float(np.average(1.0 / kk["baseline_nbr"], weights=kk["area_weight"])),
        "nbr_gap_needed_for_the_whole_drop": needed_gap(drop, k),
        "nbr_gap_needed_at_the_median_point": needed_gap(drop, float(im.weighted_quantile(inv, kk["area_weight"], 0.5))),
        "smallest_baseline_nbr": float(kk["baseline_nbr"].min()), "median_baseline_nbr": float(kk["baseline_nbr"].median()),
        "share_of_points_with_baseline_below_0.10": float((kk["baseline_nbr"] < 0.10).mean())}])
    k_table.to_csv(OUT / "e1_index_units_per_nbr_unit.csv", index=False)

    # the same fires' control points, in NBR, for context
    controls = con.execute("""
        SELECT p.point_id, p.event_id, w.weight FROM stg_points AS p JOIN int_control_weights AS w USING (point_id)
        JOIN stg_fires AS f ON f.event_id = p.event_id WHERE f.fire_group = 'older' AND f.veg_group = 'shrubland'
    """).df()
    pc = pairs.merge(controls, on=["point_id", "event_id"], validate="many_to_one")
    ctx = pd.DataFrame([{"summer": y, "pairs": len(g), "fires": g["event_id"].nunique(),
                         "mean_gap_nbr_control_weighted": float(np.average(g["gap"], weights=g["weight"])),
                         "mean_gap_nbr_unweighted": float(g["gap"].mean())} for y, g in pc.groupby("summer")])
    ctx.to_csv(OUT / "e1_control_gap_nbr.csv", index=False)

    # (ii) the MODIS shrubland step
    steps = []
    t = pd.read_csv(RESULTS / "nbr_checks" / "modis_tests_nbr.csv")
    for _, r in t[(t["difference"] == "d_corrected") & (t["sample"] == "shrubland")].iterrows():
        steps.append({"years": "all years", "controls": "registered", "trend_term": bool(r["trend"]),
                      **r[["step", "ci95_lo", "ci95_hi", "p_wcr"]].to_dict()})
    t = pd.read_csv(RESULTS / "nbr_checks" / "post_phase2_diagnostics" / "diag1_without_drought_years.csv")
    for _, r in t[(t["difference"] == "d_corrected") & (t["sample"] == "shrubland")].iterrows():
        steps.append({"years": "without 2013 to 2016", "controls": r["controls"], "trend_term": bool(r["trend"]),
                      **r[["step", "ci95_lo", "ci95_hi", "p_wcr"]].to_dict()})
    e2 = pd.DataFrame(steps)
    e2["step_on_index_scale"] = e2["step"] * k
    e2["share_of_drop"] = step_share(e2["step"], k, drop)
    e2["share_of_drop_at_ci95_lo"] = step_share(e2["ci95_lo"], k, drop)
    e2["share_of_drop_at_ci95_hi"] = step_share(e2["ci95_hi"], k, drop)
    e2.insert(0, "k_index_units_per_nbr_unit", k)
    e2.insert(0, "drop_at_the_switch", drop)
    e2.to_csv(OUT / "e2_modis_step_on_index_scale.csv", index=False)

    # (iii) the line refitted on 2013 to 2018
    window = pd.concat([pd.read_csv(WINDOW_VALUES / f"{f}.csv") for f in fires["event_id"]], ignore_index=True)
    rp = refit_pairs(values, window, points, fires)
    lines = []
    for name, sub in (("2013 to 2016 pairs (refitted here as a check of the Nov 10 line)", pairs),
                      ("2013 to 2018 pairs (exploratory)", rp)):
        r = nc.cr2_ols(sub["d"].to_numpy(), np.column_stack([np.ones(len(sub)), sub["m"]]), sub["cluster_id"].to_numpy())
        a, b = r["beta"]
        c, d = nc.line_to_map(a, b)
        lines.append({"line": name, "pairs": len(sub), "clusters": sub["cluster_id"].nunique(), "a": a, "a_low": r["low"][0],
                      "a_high": r["high"][0], "b": b, "b_low": r["low"][1], "b_high": r["high"][1], "intercept": c, "slope": d,
                      "corrected_at_nbr_0.00": c, "corrected_at_nbr_0.20": c + d * 0.2, "corrected_at_nbr_0.60": c + d * 0.6,
                      **{f"pairs_{y}": int((sub["summer"] == y).sum()) for y in range(REFIT_SUMMERS[0], REFIT_SUMMERS[1] + 1)}})
    if abs(lines[0]["intercept"] - float(line["intercept"])) > 1e-9 or abs(lines[0]["slope"] - float(line["slope"])) > 1e-9:
        raise SystemExit("the Nov 10 line is not reproduced from its pairs")
    # The file is written from the same fit the index-level line's file came from
    # (nbr_calibration.cr2_ols);
    # line_row's least-squares fit must agree with it.
    new = {**line_row(rp), "intercept": lines[1]["intercept"], "slope": lines[1]["slope"], "line_a": lines[1]["a"],
           "line_b": lines[1]["b"]}
    check = line_row(rp)
    if abs(check["intercept"] - new["intercept"]) > 1e-9 or abs(check["slope"] - new["slope"]) > 1e-9:
        raise SystemExit("the refitted line differs between its two fits")
    pd.DataFrame([new]).to_csv(REFIT_CSV, index=False)
    e3_lines = pd.DataFrame(lines)
    e3_lines.to_csv(OUT / "e3_lines.csv", index=False)

    subprocess.run([sys.executable, str(ROOT / "run_sql.py"), "--nbr-line", str(REFIT_CSV)], check=True)
    other = duckdb.connect(str(REFIT_WAREHOUSE), read_only=True)
    kept_here = con.execute("SELECT point_id FROM stg_point_screen WHERE keep ORDER BY point_id").df()
    kept_there = other.execute("SELECT point_id FROM stg_point_screen WHERE keep ORDER BY point_id").df()
    if not kept_here.equals(kept_there):
        raise SystemExit("the build on the refitted line keeps a different sample")
    stored = other.execute("SELECT intercept, slope FROM raw_nbr_calibration").fetchone()
    if abs(stored[0] - new["intercept"]) > 1e-12 or abs(stored[1] - new["slope"]) > 1e-12:
        raise SystemExit("the build does not hold the refitted line")

    def jumps(c, build):
        obs = c.execute("""
            SELECT y.point_id, y.event_id, y.summer_year, y.rel_year, y.ri_nbr AS ri, m.cluster_id, m.veg_group, m.area_weight AS w
            FROM mart_point_year AS y JOIN mart_point_recovery AS m USING (point_id)
            WHERE NOT y.is_control AND y.rel_year >= 1 AND y.valid AND y.is_natural AND m.fire_group = 'older'
        """).df()
        extra = obs[["point_id", "cluster_id", "veg_group", "w"]].drop_duplicates("point_id")
        ch = ss.consecutive_changes(obs[["point_id", "event_id", "summer_year", "rel_year", "ri"]], ss.read_switch_summer(c))
        ch = ch.merge(extra, on="point_id", validate="many_to_one")
        return [{"build": build, "veg_group": g, **ss.jump_test(part.reset_index(drop=True))} for g, part in ch.groupby("veg_group")]
    j = pd.DataFrame(jumps(con, "main build") + jumps(other, "line refitted on 2013 to 2018"))
    other.close()
    was = j[(j["build"] == "main build") & (j["veg_group"] == "shrubland")]["switch"].iloc[0]
    if abs(was - drop) > 1e-12:
        raise SystemExit("the saved jump is not reproduced on the main build")
    j.to_csv(OUT / "e3_jump_at_the_switch.csv", index=False)

    rows = []
    s1 = pd.read_csv(RESULTS / "stage1_coefficients.csv").set_index("term").loc["sev4"]
    reg = pd.read_csv(RESULTS / "h4_results.csv")
    reg = reg[(reg["version"] == "main") & (reg["bound"] == "upper")].iloc[0]
    rows.append({"build": "registered results (saved)", "h1_sev4": s1["beta"], "h1_p": s1["p_wcr"], "h1_lo": s1["ci_lo"],
                 "h1_hi": s1["ci_hi"], "h4": reg["estimate"], "h4_p": reg["p"], "h4_lo": reg["ci_lo"], "h4_hi": reg["ci_hi"],
                 "h4_forest_share": reg["forest_share"], "h4_shrubland_share": reg["shrubland_share"], "n_draws": reg["n_draws"]})
    for name, warehouse in (("main build through the robustness path (censoring weights refitted)", WAREHOUSE),
                            ("line refitted on 2013 to 2018, same path", REFIT_WAREHOUSE)):
        v = replace(rb.MAIN, name=name, label=name, warehouse=warehouse, weights="refit", parts=("M1", "M3"))
        r = rb.run_variant(v, family_draws=config.N_DRAWS_WILD)
        rows.append({"build": name, "h1_sev4": r["M1_sev4"], "h1_p": r["M1_sev4_p"], "h1_lo": r["M1_sev4_lo"],
                     "h1_hi": r["M1_sev4_hi"], "h4": r["M3_h4"], "h4_p": r["M3_h4_p"], "h4_lo": r["M3_h4_lo"],
                     "h4_hi": r["M3_h4_hi"], "h4_forest_share": r["M3_forest_share"],
                     "h4_shrubland_share": r["M3_shrubland_share"], "n_draws": r["n_draws"],
                     "points_stage1": r["n_points_stage1"], "points_h4": r["n_points_h4"], "block_size_m": r["block_size_m"],
                     "kept_burned": r["n_kept_burned"], "kept_controls": r["n_kept_controls"]})
        print(f"e: {name}: {r['seconds']:.0f} s", flush=True)
    e3 = pd.DataFrame(rows)
    e3.to_csv(OUT / "e3_h1_h4_on_refitted_line.csv", index=False)
    return e1, k_table, ctx, e2, e3_lines, j, e3


def main(argv=None):
    import manifest
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["a", "a2", "b", "c", "d", "e"])
    args = parser.parse_args(argv)
    fc.refuse_archive(RESULTS)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    for name, fn in (("a", run_a), ("a2", run_a_equal), ("b", run_b), ("c", run_c), ("d", run_d), ("e", run_e)):
        if args.only and args.only != name:
            continue
        start = time.perf_counter()
        con = duckdb.connect(str(WAREHOUSE), read_only=True)
        fn(con)
        con.close()
        print(f"{name}: done in {time.perf_counter() - start:.0f} s", flush=True)
    warehouses = {"main": WAREHOUSE}
    if REFIT_WAREHOUSE.exists():
        warehouses["nbr_line_2013_2018"] = REFIT_WAREHOUSE
    manifest.write(OUT, manifest.build(warehouses, {"step": "follow-up checks, second round", "only": args.only or "all"},
                                       note="Exploratory checks added after the results were seen (docs/followup_checks_2_spec.md)."))


if __name__ == "__main__":
    main()
