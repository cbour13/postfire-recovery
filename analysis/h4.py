"""H4, exactly as written in docs/hypotheses.md.

Among moderate- and high-severity points (MTBS classes 3 and 4) in older
fires, forest recovers more slowly than shrubland.
  Estimate: the share recovered by year 15 (NBR), weighted for censoring,
            forest minus shrubland: the slope of a weighted linear
            probability model of "recovered by year 15" on a forest
            indicator and an intercept.
  Outcome:  recovered_by_15 -> 1; not_recovered_by_15 -> 0; spans_15 -> 0 in
            the main result (the interval's upper bound), 1 in the rerun at
            the lower bound; points censored before 15 are left out and
            represented through the weights.
  Weights:  area weight x the censoring weight at the summer that settled the
            point's status (analysis/survival.settling_summer): for a
            recovery, the next observed summer after the recovery year
            (recovery_upper, the summer that confirmed it, in both the upper-
            and lower-bound runs; after the review of the first analysis);
            for no recovery by 15, year 15 if it was observed and below its
            threshold, otherwise the next observed summer after 15.
  Test:     wild cluster restricted bootstrap (analysis/wild_bootstrap.py),
            Webb weights, null imposed, 9,999 draws, seed 42, clustered by
            the 18 older fires, two-sided. 95% interval: every value whose
            test against the same draws has p > 0.05 (as for H1 and H2;
            decided with the design questions of the time-to-recovery
            analysis, before it was run).
  Secondary: the whole-pipeline cluster bootstrap (all 33 clusters, 999
            draws, seed 42): in every draw thresholds are re-pooled,
            recovery.sql is rerun and both censoring models are refitted on
            the drawn fires (a fire drawn twice counts twice; weights
            re-trimmed at the 1st and 99th percentiles of the draw).
            p = 2 x min(share of draws <= 0, share >= 0). The draws with a
            bin whose between-fire variance was undefined are counted
            (undefined_draws).

Exploratory, outside the family: H4 and the Kaplan-Meier shares by year 15
under vegetation-blind thresholds (each bin's pool is all fires' control-
summers, and every fire shrinks toward that single pool) and under one
threshold per fire (int_thresholds' tau_hat_f in every bin).

Writes data/results/h4_results.csv, h4_pipeline_draws.csv and
h4_threshold_versions.csv.
Usage: .venv/bin/python analysis/h4.py [--time-only]

References (docs/references_checked.md):
  Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for
    inference with clustered errors. The Review of Economics and Statistics, 90(3), 414–427.
    https://doi.org/10.1162/rest.90.3.414
  Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian
    Journal of Economics, 56(3), 839–858. (First circulated as Queen's Economics Department
    Working Paper 1315, 2014.)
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
import ipcw  # noqa: E402
import survival as sv  # noqa: E402
import wild_bootstrap as wb  # noqa: E402

import config  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
SEED = config.SEED
N_DRAWS = config.N_DRAWS_WILD
N_PIPELINE_DRAWS = config.N_DRAWS_PIPELINE
LEVEL = config.LEVEL
HORIZON = config.HORIZON
SEVERITIES = (3, 4)
STATUS_KEPT = ("recovered_by_15", "not_recovered_by_15", "spans_15")


# ----------------------------------------------------------- the estimate

def outcome(status, bound):
    """y (recovered by 15) and which points enter (module docstring)."""
    status = np.asarray(status, dtype=object)
    keep = np.isin(status, STATUS_KEPT)
    y = (status == "recovered_by_15") | ((status == "spans_15") & (bound == "lower"))
    return y.astype(float), keep


def share_difference(y, w, forest):
    """Forest's weighted share minus shrubland's."""
    y, w, forest = (np.asarray(a, dtype=float) for a in (y, w, forest))
    f, s = forest == 1, forest == 0
    return (w[f] * y[f]).sum() / w[f].sum() - (w[s] * y[s]).sum() / w[s].sum()


def pipeline_p(draws):
    """2 x min(share of draws <= 0, share >= 0), at most 1 (docs/hypotheses.md)."""
    d = np.asarray(draws, dtype=float)
    d = d[~np.isnan(d)]
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


class H4Data:
    """The H4 sample's outcome, weight, fire and forest indicator for one
    recovery outcome, threshold set and censoring-weight matrix."""

    def __init__(self, pts):
        self.pts = pts
        self.sample = pts.older & np.isin(pts.severity, SEVERITIES)
        self.ri15 = pts.ri_at(HORIZON)
        self.codes = np.arange(pts.n)
        self.next15 = sv.next_observed(pts.obs_code, pts.obs_year, self.codes,
                                       np.full(pts.n, HORIZON))
        self.forest = (pts.df["veg_group"] == "forest").to_numpy(dtype=float)
        self.fire = pts.df["event_id"].to_numpy()

    def tau15(self, thresholds):
        """Each point's fire's NBR threshold in the 11-15 bin (NaN if none)."""
        t = thresholds[(thresholds["idx"] == "nbr") & (thresholds["bin"] == "11-15")]
        return pd.Series(self.fire).map(t.set_index("event_id")["tau_pooled"]).to_numpy(float)

    def build(self, out, thresholds, C, bound):
        p = self.pts
        y, keep = outcome(out["year15_status"], bound)
        keep &= self.sample & (out["copies"] > 0)
        counted_rec = keep & (y == 1)
        # The summer that confirmed a recovery follows its recovery year
        # (recovery_upper) in both runs; the lower bound only moves the year.
        rec_year = out["recovery_upper"]
        below15 = ~np.isnan(self.ri15) & (self.ri15 < self.tau15(thresholds))
        next_rec = sv.next_observed(p.obs_code, p.obs_year, self.codes, rec_year)
        settle = sv.settling_summer(counted_rec, rec_year, below15, next_rec, self.next15, HORIZON)
        if np.any(settle[keep] < 1):
            raise ValueError("an H4 point has no settling summer")
        w = np.zeros(p.n)
        w[keep] = p.area[keep] * C[keep, settle[keep] - 1] * out["copies"][keep]
        if np.any(w[keep] <= 0):
            raise ValueError("an H4 settling summer has no censoring weight")
        return {"y": y[keep], "w": w[keep], "fire": self.fire[keep],
                "forest": self.forest[keep], "settle": settle[keep], "code": self.codes[keep]}


def test_h4(d, n_draws=N_DRAWS, seed=SEED, interval=True):
    """WCR test of the forest coefficient, and its test-inversion interval."""
    import stage1
    X = np.column_stack([np.ones(len(d["y"])), d["forest"]])
    out = wb.wcr_test(d["y"], X, d["fire"], 1, weights=d["w"], n_draws=n_draws, seed=seed)
    res = {"estimate": out["beta"], "se_cr1": out["se"], "t": out["t"], "p": out["p"],
           "n_draws": n_draws, "n_points": len(d["y"]), "n_fires": len(np.unique(d["fire"]))}
    f = d["forest"] == 1
    res["forest_share"] = (d["w"][f] * d["y"][f]).sum() / d["w"][f].sum()
    res["shrubland_share"] = (d["w"][~f] * d["y"][~f]).sum() / d["w"][~f].sum()
    if interval:
        res["ci_lo"], res["ci_hi"] = stage1.wcr_interval(d["y"], X, d["fire"], 1, weights=d["w"],
                                                         n_draws=n_draws, seed=seed, level=LEVEL)
    return res


# ---------------------------------------------- censoring model, refitted

class IPCWRefit:
    """analysis/ipcw.py's two censoring models (NBR), refitted on a bootstrap
    draw's fires. Rows and the full design are built once for every fire;
    a draw keeps its fires' rows and dummies, repeats each row as many times
    as its fire was drawn for the fits and the trimming percentiles, and
    computes each point's weights once (copies share them)."""

    def __init__(self, points, observed, idx="nbr", lam=ipcw.LAMBDA):
        obs = observed.rename(columns={f"ri_{idx}": "ri"})[["point_id", "rel_year", "ri"]].dropna()
        rows = ipcw.build_rows(points, obs)
        rows["bin"] = ipcw.year_bin(rows["rel_year"])
        self.fires = sorted(points["event_id"].unique())
        X, self.penalty = ipcw.full_design(rows, self.fires, lam)
        self.n_free = X.shape[1] - len(self.fires)
        self.X = X.to_numpy()
        self.Xn = ipcw.numerator_design(rows).to_numpy()
        self.y = rows["event"].to_numpy()
        self.fire = rows["event_id"].to_numpy()
        self.point_id = rows["point_id"].to_numpy()
        self.rel_year = rows["rel_year"].to_numpy()
        self.natural = rows["natural"].to_numpy(dtype=bool)

    def weights(self, copies):
        """point_id, rel_year, weight for the drawn fires' natural point-years."""
        copies = pd.Series(copies)
        drawn = sorted(copies.index)
        keep = np.isin(self.fire, drawn)
        k = copies.reindex(self.fire[keep]).to_numpy(dtype=int)
        cols = list(range(self.n_free)) + [self.n_free + self.fires.index(f) for f in drawn]
        X, pen = self.X[keep][:, cols], self.penalty[cols]
        Xn, y = self.Xn[keep], self.y[keep]
        # A column with no nonzero entry in the draw can't be estimated and
        # changes no prediction; leave it out (a numerical guard).
        nz, nzn = np.any(X != 0, axis=0), np.any(Xn != 0, axis=0)
        X, pen, Xn = X[:, nz], pen[nz], Xn[:, nzn]
        rep = (lambda a: a) if np.all(k == 1) else (lambda a: np.repeat(a, k, axis=0))
        beta = ipcw.fit_logistic(rep(X), rep(y), pen)
        beta_n = ipcw.fit_logistic(rep(Xn), rep(y), np.zeros(Xn.shape[1]))
        raw = ipcw.cumulative_weights(pd.DataFrame({"point_id": self.point_id[keep]}),
                                      h_full=ipcw.predict(X, beta), h_num=ipcw.predict(Xn, beta_n))
        nat = self.natural[keep]
        lo, hi = np.percentile(np.repeat(raw[nat], k[nat]), list(ipcw.TRIM))
        return pd.DataFrame({"point_id": self.point_id[keep][nat],
                             "rel_year": self.rel_year[keep][nat],
                             "weight": np.clip(raw[nat], lo, hi)})

    def weights_with_heldout(self, copies):
        """(training weights, held-out weights). The training weights are
        weights(copies), computed the same way. The held-out weights are for
        the natural point-years of every fire not in copies, from the two
        models fitted on copies' fires only: the full model's hazard uses the
        free coefficients and no fire effect (the fitted fire effects average
        zero, so this is the average training fire), and the weights are
        capped at the training weights' percentiles (docs/model_spec.md,
        section 6, fix 1; added after the first results were seen)."""
        copies = pd.Series(copies)
        drawn = sorted(copies.index)
        keep = np.isin(self.fire, drawn)
        k = copies.reindex(self.fire[keep]).to_numpy(dtype=int)
        cols = list(range(self.n_free)) + [self.n_free + self.fires.index(f) for f in drawn]
        X, pen = self.X[keep][:, cols], self.penalty[cols]
        Xn, y = self.Xn[keep], self.y[keep]
        nz, nzn = np.any(X != 0, axis=0), np.any(Xn != 0, axis=0)
        X, pen, Xn = X[:, nz], pen[nz], Xn[:, nzn]
        rep = (lambda a: a) if np.all(k == 1) else (lambda a: np.repeat(a, k, axis=0))
        beta = ipcw.fit_logistic(rep(X), rep(y), pen)
        beta_n = ipcw.fit_logistic(rep(Xn), rep(y), np.zeros(Xn.shape[1]))
        raw = ipcw.cumulative_weights(pd.DataFrame({"point_id": self.point_id[keep]}),
                                      h_full=ipcw.predict(X, beta), h_num=ipcw.predict(Xn, beta_n))
        nat = self.natural[keep]
        lo, hi = np.percentile(np.repeat(raw[nat], k[nat]), list(ipcw.TRIM))
        train = pd.DataFrame({"point_id": self.point_id[keep][nat], "rel_year": self.rel_year[keep][nat],
                              "weight": np.clip(raw[nat], lo, hi)})
        free = np.zeros(self.n_free)
        free[nz[:self.n_free]] = beta[:int(nz[:self.n_free].sum())]
        num = np.zeros(self.Xn.shape[1])
        num[nzn] = beta_n
        out = ~keep
        w = ipcw.weights_from_coefficients(self.X[out][:, :self.n_free], free, self.Xn[out], num,
                                           self.point_id[out], lo, hi)
        nat_out = self.natural[out]
        held = pd.DataFrame({"point_id": self.point_id[out][nat_out], "rel_year": self.rel_year[out][nat_out],
                             "weight": w[nat_out]})
        return train, held


# ------------------------------------------------------- threshold versions

def vegetation_blind_thresholds(engine):
    """Each bin's pool is the weighted 10th percentile of all fires' control-
    summers, and every fire shrinks toward that single pool (partial_pool
    with one group: sigma2_between around the one mean, n - 1)."""
    thresholds, undefined = bs.repool(engine.fire_thresholds.assign(veg_group="all"),
                                      engine.control_ri.assign(veg_group="all"),
                                      engine.all_fires_once())
    if undefined:
        raise ValueError(f"vegetation-blind pooling undefined in {undefined}")
    return thresholds


def single_thresholds(con):
    """int_thresholds' one partially pooled threshold per fire and index, in every bin."""
    t = con.execute("SELECT event_id, idx, tau_hat_f AS tau_pooled FROM int_thresholds").df()
    bins = con.execute("SELECT bin FROM int_year_bins").df()
    return t.merge(bins, how="cross")


def threshold_versions(con, engine, pts, h, km_stat):
    """H4 (upper bound) and the older-fire KM shares by year 15 under the
    main, vegetation-blind and single thresholds."""
    from points4c import warehouse_outcomes
    copies = engine.all_fires_once()
    versions = {"main": con.execute("SELECT event_id, idx, bin, tau_pooled "
                                    "FROM int_thresholds_binned").df(),
                "vegetation_blind": vegetation_blind_thresholds(engine),
                "single": single_thresholds(con)}
    rows, h4_rows = [], []
    for name, thr in versions.items():
        rec = (warehouse_outcomes(con) if name == "main"
               else engine.recovery(copies, thr).query("idx == 'nbr'"))
        if name == "single":
            single = con.execute("SELECT * FROM int_recovery_single WHERE idx = 'nbr' "
                                 "ORDER BY point_id").df()
            same = (rec.sort_values("point_id")["recovery_upper"].fillna(-1).to_numpy()
                    == single["recovery_upper"].fillna(-1).to_numpy()).all()
            print(f"single thresholds reproduce int_recovery_single: {bool(same)}")
        out = pts.outcomes(rec)
        r = test_h4(h.build(out, thr, pts.ipcw, "upper"), interval=False)
        h4_rows.append({"version": name, **r})
        stat = km_stat(out)
        for key, value in stat.items():
            parts = key.split("|")
            if parts[0] == "F" and parts[1] == "older" and parts[2] == "upper" and parts[5] == "15":
                rows.append({"version": name, "veg_group": parts[3], "severity": parts[4],
                             "km_share_by_15": value})
        t = thr[(thr["idx"] == "nbr")].merge(con.execute(
            "SELECT event_id, veg_group FROM mart_fire_summary").df(), on="event_id",
            suffixes=("_pool", ""))
        for (veg, b), g in t.groupby(["veg_group", "bin"]):
            rows.append({"version": name, "veg_group": veg, "severity": f"tau median {b}",
                         "km_share_by_15": g["tau_pooled"].median()})
    return pd.DataFrame(h4_rows), pd.DataFrame(rows)


# --------------------------------------------------------------------- main

def main(time_only=False):
    import km
    from points4c import Points, warehouse_outcomes
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    pts = Points(con)
    h = H4Data(pts)
    engine = bs.ClusterBootstrap(con)
    thresholds = con.execute("SELECT event_id, idx, bin, tau_pooled FROM int_thresholds_binned").df()
    out = pts.outcomes(warehouse_outcomes(con))

    refit = IPCWRefit(ipcw.load_points(con), ipcw.load_observed_ri(con))
    w0 = refit.weights(engine.all_fires_once())
    gap = np.abs(pts.ipcw_matrix(w0) - pts.ipcw).max()
    print(f"refit on all fires once vs ipcw_weights.parquet: largest gap {gap:.2e}")

    def statistic(sample):
        C = pts.ipcw_matrix(refit.weights(sample.copies))
        d = h.build(pts.outcomes(sample.recovery), sample.thresholds, C, "upper")
        f = d["forest"] == 1
        return {"h4": share_difference(d["y"], d["w"], d["forest"]),
                "forest_share": (d["w"][f] * d["y"][f]).sum() / d["w"][f].sum(),
                "shrubland_share": (d["w"][~f] * d["y"][~f]).sum() / d["w"][~f].sum()}

    if time_only:
        timing = engine.run(statistic, n_draws=5)
        print(f"pipeline: {timing.seconds_per_draw:.1f} s per draw over 5 draws; "
              f"{N_PIPELINE_DRAWS} draws would take "
              f"{N_PIPELINE_DRAWS * timing.seconds_per_draw / 3600:.2f} h")
        return
    n_pipe = N_PIPELINE_DRAWS

    rows = []
    for bound in ("upper", "lower"):
        r = test_h4(h.build(out, thresholds, pts.ipcw, bound))
        rows.append({"version": "main", "bound": bound, **r})
        print(f"H4 ({bound} bound): {r['estimate']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}], "
              f"p = {r['p']:.4f}; forest {r['forest_share']:.3f}, shrubland "
              f"{r['shrubland_share']:.3f}; {r['n_points']} points, {r['n_fires']} fires")
    again = test_h4(h.build(out, thresholds, pts.ipcw, "upper"), interval=False)
    print(f"rerun with seed 42: p = {again['p']} (identical: {again['p'] == rows[0]['p']}, "
          f"bootstrap t's identical: {again['t'] == rows[0]['t']})")

    start = time.perf_counter()
    pipe = engine.run(statistic, n_draws=n_pipe)
    print(f"pipeline bootstrap: {n_pipe} draws, {(time.perf_counter() - start) / 60:.1f} min, "
          f"{pipe.undefined_draws} draws with an undefined bin")
    rows.append({"version": "pipeline", "bound": "upper", "estimate": pipe.estimate["h4"],
                 "ci_lo": pipe.intervals.loc["h4", "lower"], "ci_hi": pipe.intervals.loc["h4", "upper"],
                 "p": pipeline_p(pipe.draws["h4"]), "n_draws": n_pipe,
                 "forest_share": pipe.estimate["forest_share"],
                 "shrubland_share": pipe.estimate["shrubland_share"],
                 "seconds_per_draw": pipe.seconds_per_draw,
                 "undefined_draws": pipe.undefined_draws})

    versions_h4, versions_km = threshold_versions(con, engine, pts, h, km.KMStatistic(pts))
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "h4_results.csv", index=False)
    pipe.draws.to_csv(RESULTS / "h4_pipeline_draws.csv")
    pd.concat([versions_h4.assign(kind="h4"), versions_km.assign(kind="km_share_by_15")],
              ignore_index=True).to_csv(RESULTS / "h4_threshold_versions.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(versions_h4.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main(time_only="--time-only" in sys.argv)
