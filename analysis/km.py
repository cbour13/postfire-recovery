"""Time to recovery (NBR), weighted Kaplan-Meier.

Hand-coded Kaplan-Meier with weights that change over time
(analysis/survival.py): w_i(t) = area weight x censoring weight at the next
observed summer after t, the summer that settles the point's status at t; a
recovery is weighted at the observed summer after its recovery year
(recovery_upper), the summer that confirmed it, in both runs (after the
review of the first analysis; it was the weight at t). The event is the
recovery year (recovery_upper; recovery_lower as a check); a point is at risk
through its risk end, which for a point that has not recovered is min(censor_year, last
observed natural summer - 1) (decided with the design questions of the
time-to-recovery analysis, before it was run).

Curves, by severity class and pooled over severity (area weights), for
forest and shrubland fires separately:
  older        older fires, years 1-16 (every older fire is observed to 16)
  all          all 36 fires, years 1-6
  park_older   older fires, national park and wilderness points only
               (management check c, analysis/management.py;
               approximate: 5 fires)
Reported: median time to recovery (first year with S(t) <= 0.5; "not
reached" if never), the share recovered by years 5, 10 and 15 (1 - S(t)),
and the share of older-fire points still not recovered by 2026: among points
whose status at the end of the data is known (recovered at any time, or not
recovered with the record running to the end), weighted by area x the
censoring weight at the summer that settled it (the observed summer after
the recovery year, recovery_upper in both runs; the last natural summer for
no recovery) (also one of the time-to-recovery design questions).

95% bands: the re-pooling cluster bootstrap (analysis/bootstrap.py; 33
clusters, 999 draws, seed 42), thresholds re-pooled and recovery.sql rerun
in every draw; censoring weights held fixed. Percentile intervals; a median
not reached in a draw counts as infinite.

Writes data/results/km_curves.csv, km_summary.csv, km_risk_windows.csv,
km_bootstrap_info.csv (draws, and draws with a bin whose between-fire
variance was undefined) and km_draws.parquet; the figure is drawn by
analysis/survival_plots.py.
Usage: .venv/bin/python analysis/km.py

References (docs/references_checked.md):
  Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations.
    Journal of the American Statistical Association, 53(282), 457–481.
    https://doi.org/10.1080/01621459.1958.10501452
  Robins, J. M., & Finkelstein, D. M. (2000). Correcting for noncompliance and dependent
    censoring in an AIDS clinical trial with inverse probability of censoring weighted (IPCW)
    log-rank tests. Biometrics, 56(3), 779–788. https://doi.org/10.1111/j.0006-341X.2000.00779.x
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import bootstrap as bs  # noqa: E402
import survival as sv  # noqa: E402
from points4c import Points, VEG_GROUPS, warehouse_outcomes  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
FIGURES = result_paths.FIGURES
SEVERITIES = (1, 2, 3, 4)
REPORT_YEARS = (5, 10, 15)
BOUNDS = ("upper", "lower")
NOT_REACHED = 1000.0          # stands in for an infinite median when taking percentiles


class KMStatistic:
    """Every curve, median and 2026 share for one recovery outcome."""

    def __init__(self, pts):
        self.pts = pts
        sev_code = pts.veg * len(SEVERITIES) + (pts.severity - 1)
        self.specs = {"older": (pts.older, 16), "all": (np.ones(pts.n, dtype=bool), 6),
                      "park_older": (pts.older & pts.park, 16)}
        self.groups = {spec: (np.where(mask, sev_code, -1), np.where(mask, pts.veg, -1), T)
                       for spec, (mask, T) in self.specs.items()}
        self.sev_labels = [(v, str(s)) for v in VEG_GROUPS for s in SEVERITIES]
        self.all_labels = [(v, "all") for v in VEG_GROUPS]
        self.next_obs = sv.next_observed_matrix(pts.obs_code, pts.obs_year, pts.n, pts.W.shape[1])

    def event_year(self, out, bound):
        return out["recovery_upper"] if bound == "upper" else out["recovery_lower"]

    def risk_end(self, out, bound):
        return sv.risk_end(out["recovered"], self.event_year(out, bound), out["censor_year"],
                           self.pts.last_observed)

    def weights(self, out, bound, end):
        """The Kaplan-Meier weights for this outcome and bound
        (survival.km_weight_matrix); every year at risk must have one."""
        W = sv.km_weight_matrix(self.pts.W, self.next_obs, out["recovered"],
                                self.event_year(out, bound), out["recovery_upper"])
        years = np.arange(1, W.shape[1] + 1)
        at_risk = (years[None, :] <= np.asarray(end)[:, None]) & (out["copies"] > 0)[:, None]
        if np.any(at_risk & (W <= 0)):
            raise ValueError("a year at risk has no censoring weight at its settling summer")
        return W

    def settling_weights(self, out):
        """Status at the end of the data: 1 not recovered, 0 recovered, -1
        unknown; and area x censoring weight at the summer that settled it
        (the same in both runs)."""
        p = self.pts
        status = out["still_not_recovered"]
        R = np.maximum(out["recovery_upper"], 1) - 1
        settle = np.where(out["recovered"], self.next_obs[np.arange(p.n), R], p.last_natural)
        known = (status >= 0) & (out["copies"] > 0)
        w = np.zeros(p.n)
        w[known] = p.W[known, settle[known] - 1]
        if np.any(w[known] <= 0):
            raise ValueError("a settling summer has no censoring weight")
        return status, w * out["copies"]

    def __call__(self, out):
        res = {}
        status, w_settle = self.settling_weights(out)
        for bound in BOUNDS:
            end = self.risk_end(out, bound)
            W = self.weights(out, bound, end)
            for spec, (g_sev, g_all, T) in self.groups.items():
                if spec == "park_older" and bound == "lower":
                    continue
                for g, labels in ((g_sev, self.sev_labels), (g_all, self.all_labels)):
                    at, ev = sv.risk_sums(end, out["recovered"], W[:, :T], g,
                                          len(labels), out["copies"])
                    S = sv.km_survival(at, ev)
                    for k, (veg, sev) in enumerate(labels):
                        key = f"{spec}|{bound}|{veg}|{sev}"
                        for t in range(T):
                            res[f"F|{key}|{t + 1}"] = 1 - S[k, t]
                        res[f"median|{key}"] = sv.km_median(S[k])
            w = w_settle
            for spec in ("older", "park_older"):
                if spec == "park_older" and bound == "lower":
                    continue
                g_sev, g_all, _ = self.groups[spec]
                for g, labels in ((g_sev, self.sev_labels), (g_all, self.all_labels)):
                    keep = (g >= 0) & (status >= 0)
                    num = np.bincount(g[keep], weights=(w * (status == 1))[keep],
                                      minlength=len(labels))
                    den = np.bincount(g[keep], weights=w[keep], minlength=len(labels))
                    with np.errstate(invalid="ignore", divide="ignore"):
                        share = num / den
                    for k, (veg, sev) in enumerate(labels):
                        res[f"notrec2026|{spec}|{bound}|{veg}|{sev}"] = share[k]
        return res


def interval_with_infinite(draws, level=bs.LEVEL, last_year=None):
    """Percentile interval when infinite values mean 'not reached': they
    sort last; an end beyond last_year is reported as infinite."""
    d = np.asarray(draws, dtype=float)
    d = d[~np.isnan(d)]
    d = np.where(np.isinf(d), NOT_REACHED, d)
    lo, hi = np.percentile(d, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    fix = (lambda v: np.inf if v > last_year else v)
    return fix(lo), fix(hi)


def risk_window_counts(pts, out):
    """How many points' risk windows the last-observed-summer rule shortens,
    by censor reason (main outcome, upper bound)."""
    not_rec = ~out["recovered"]
    end = sv.risk_end(out["recovered"], out["recovery_upper"], out["censor_year"],
                      pts.last_observed)
    removed = np.where(not_rec, out["censor_year"] - end, 0)
    df = pd.DataFrame({"censor_reason": out["censor_reason"], "fire_group": pts.df["fire_group"],
                       "not_recovered": not_rec, "shortened": removed > 0,
                       "years_removed": removed})
    df = df[df["not_recovered"]]
    return (df.groupby(["fire_group", "censor_reason"])
            .agg(points=("shortened", "size"), shortened=("shortened", "sum"),
                 years_removed=("years_removed", "sum")).reset_index())


def group_counts(pts, stat, out):
    """Points ever at risk and fires per curve (main outcome)."""
    end = stat.risk_end(out, "upper")
    rows = []
    for spec, (g_sev, g_all, _) in stat.groups.items():
        for g, labels in ((g_sev, stat.sev_labels), (g_all, stat.all_labels)):
            for k, (veg, sev) in enumerate(labels):
                m = (g == k) & (end >= 1)
                rows.append({"spec": spec, "veg_group": veg, "severity": sev,
                             "n_points": int(m.sum()),
                             "n_fires": int(pts.df.loc[m, "event_id"].nunique())})
    return pd.DataFrame(rows)


def tables(result, counts):
    est, iv = result.estimate, result.intervals
    curves, summary = [], {}
    for key in est.index:
        parts = key.split("|")
        kind, spec, bound, veg, sev = parts[:5]
        if kind == "F":
            curves.append({"spec": spec, "bound": bound, "veg_group": veg, "severity": sev,
                           "rel_year": int(parts[5]), "share_recovered": est[key],
                           "lower": iv.loc[key, "lower"], "upper": iv.loc[key, "upper"],
                           "n_missing_draws": iv.loc[key, "n_missing"]})
    curves = pd.DataFrame(curves)
    for key in est.index:
        kind, spec, bound, veg, sev = key.split("|")[:5]
        row = summary.setdefault((spec, bound, veg, sev), {})
        if kind == "median":
            T = 16 if spec != "all" else 6
            lo, hi = interval_with_infinite(result.draws[key], last_year=T)
            row.update(median=est[key], median_lower=lo, median_upper=hi)
        elif kind == "notrec2026":
            row.update(not_recovered_2026=est[key], not_recovered_2026_lower=iv.loc[key, "lower"],
                       not_recovered_2026_upper=iv.loc[key, "upper"])
    for (spec, bound, veg, sev), row in summary.items():
        c = curves[(curves["spec"] == spec) & (curves["bound"] == bound)
                   & (curves["veg_group"] == veg) & (curves["severity"] == sev)]
        for t in REPORT_YEARS:
            hit = c[c["rel_year"] == t]
            if len(hit):
                row.update({f"share_by_{t}": hit["share_recovered"].iloc[0],
                            f"share_by_{t}_lower": hit["lower"].iloc[0],
                            f"share_by_{t}_upper": hit["upper"].iloc[0]})
    summary = pd.DataFrame([{"spec": k[0], "bound": k[1], "veg_group": k[2], "severity": k[3], **v}
                            for k, v in summary.items()])
    summary = summary.merge(counts, on=["spec", "veg_group", "severity"], how="left")
    return curves, summary


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    pts = Points(con)
    stat = KMStatistic(pts)
    engine = bs.ClusterBootstrap(con)

    # Draw 0 reruns recovery.sql with the re-pooled original thresholds; it
    # must reproduce the warehouse outcome exactly.
    copies = engine.all_fires_once()
    thresholds, _ = engine.repool(copies)
    draw0 = engine.recovery(copies, thresholds)
    draw0 = draw0[draw0["idx"] == "nbr"].reset_index(drop=True)
    wh = warehouse_outcomes(con)
    cols = ["point_id", "recovered", "recovery_lower", "recovery_upper", "censor_year",
            "censor_reason", "still_not_recovered", "year15_status"]
    pd.testing.assert_frame_equal(draw0[cols].reset_index(drop=True),
                                  wh[cols].reset_index(drop=True), check_dtype=False)
    print("draw 0 reproduces int_recovery (NBR) exactly")

    main_out = pts.outcomes(wh)
    windows = risk_window_counts(pts, main_out)
    counts = group_counts(pts, stat, main_out)

    start = time.perf_counter()
    result = engine.run(lambda s: stat(pts.outcomes(s.recovery)))
    print(f"re-pooling bootstrap: {len(result.draws)} draws, {time.perf_counter() - start:.0f} s, "
          f"{result.undefined_draws} draws with an undefined bin")
    curves, summary = tables(result, counts)

    RESULTS.mkdir(parents=True, exist_ok=True)
    curves.to_csv(RESULTS / "km_curves.csv", index=False)
    summary.to_csv(RESULTS / "km_summary.csv", index=False)
    windows.to_csv(RESULTS / "km_risk_windows.csv", index=False)
    result.draws.to_parquet(RESULTS / "km_draws.parquet")
    pd.DataFrame([{"n_draws": len(result.draws), "undefined_draws": result.undefined_draws,
                   "seconds_per_draw": result.seconds_per_draw}]).to_csv(
        RESULTS / "km_bootstrap_info.csv", index=False)

    print(windows.to_string(index=False))
    show = summary[(summary["spec"] == "older") & (summary["bound"] == "upper")]
    print(show[["veg_group", "severity", "median", "median_lower", "median_upper", "share_by_5",
                "share_by_10", "share_by_15", "not_recovered_2026", "n_points", "n_fires"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))



if __name__ == "__main__":
    main()
