"""Slow labels on the warehouse: for the full data, for an outer fold's
training fires, and in each draw of the re-pooling bootstrap.

Full data: the warehouse's thresholds (int_thresholds_binned) and recovery
outcome (int_recovery), censoring weights from the new results'
ipcw_weights.parquet (model/paths.py; never the archived results).

Outer fold (only the training fires enter):
  thresholds  re-pooled from the training fires (analysis/bootstrap.repool)
  status      sql/rules/recovery.sql on the training fires' points with them
  weights     both censoring models refitted on the training fires
              (h4.IPCWRefit), for the tuning weights (settling summer) and the
              training weights (area x the year-3 weight)
  cutoffs     tuned on the training fires' older points (model/labels.py)
  own_tau     the NBR 1-5 threshold for the own-threshold label: re-pooled
              for training fires; for each test fire, its own tau_f and SE_f
              shrunk toward the training fires' vegetation pool with their
              sigma2_between (labels.shrink_to_pool)
Test fires' labels use the training cutoffs (the caller applies them); their
scoring weights come from ipcw_weights.parquet, the same in every fold.

Bootstrap draw (ClusterBootstrap.run, 33 clusters with replacement): the same
steps on the drawn fires, a fire drawn k times counting k times.

Random point folds (the check that ignores fires): every fire is a training
fire, so the full-data thresholds, outcome and censoring weights apply; the
cutoffs are tuned on the fold's training points only (full(point_mask)).

Labeled points: an observed year-3 RI and not gap-censored in the warehouse
outcome. Tuning also leaves out points gap-censored under the fold's or
draw's own outcome.

References (docs/references_checked.md):
  Robins, J. M., & Finkelstein, D. M. (2000). Correcting for noncompliance and dependent
    censoring in an AIDS clinical trial with inverse probability of censoring weighted (IPCW)
    log-rank tests. Biometrics, 56(3), 779–788. https://doi.org/10.1111/j.0006-341X.2000.00779.x
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import bootstrap as bs  # noqa: E402
import h4  # noqa: E402
import ipcw  # noqa: E402
from points4c import Points  # noqa: E402

import labels as lb  # noqa: E402
from paths import IPCW_WEIGHTS  # noqa: E402

INDICES = ("nbr", "ndvi")
VEG = ("forest", "shrubland")
OBSERVED_SQL = """
    SELECT y.point_id, y.rel_year, y.ri_{idx} AS ri
    FROM mart_point_year AS y JOIN mart_point_recovery USING (point_id)
    WHERE NOT y.is_control AND y.rel_year >= 1 AND y.valid AND y.is_natural
    ORDER BY y.point_id, y.rel_year
"""


def index_points(con, idx, weights):
    """points4c.Points for one index: its censoring weights and, for NDVI,
    its RI on the same observed summers."""
    pts = Points(con, ipcw=weights.loc[weights["idx"] == idx, ["point_id", "rel_year", "weight"]])
    if idx != "nbr":
        obs = con.execute(OBSERVED_SQL.format(idx=idx)).df()
        same = (np.array_equal(pts.code[obs["point_id"]].to_numpy(), pts.obs_code)
                and np.array_equal(obs["rel_year"].to_numpy(dtype=int), pts.obs_year))
        if not same:
            raise ValueError(f"{idx} observed summers differ from NBR's")
        pts.obs_ri = obs["ri"].to_numpy(dtype=float)
    return pts


@dataclass
class FoldLabels:
    cutoffs: dict          # idx -> vegetation group -> labels.tune_cutoff result
    train_weight: dict     # idx -> area x year-3 censoring weight (0 off the training fires)
    own_tau: pd.Series     # event_id -> NBR 1-5 threshold for the own-threshold label
    undefined: list        # (idx, bin) cells whose sigma2_between was undefined
    n_gap_now: dict        # idx -> tuning points left out as gap-censored in this outcome

    def chosen(self, idx):
        return {v: self.cutoffs[idx][v]["chosen_cutoff"] for v in VEG}

    def best(self, idx):
        return {v: self.cutoffs[idx][v]["best_cutoff"] for v in VEG}


class LabelEngine:
    def __init__(self, con, indices=INDICES, n_draws=lb.N_DRAWS, seed=lb.SEED, grid=lb.GRID):
        self.con = con
        self.indices = indices
        self.n_draws, self.seed = n_draws, seed
        self.grid = np.asarray(grid, dtype=float)
        self.engine = bs.ClusterBootstrap(con)
        weights = pd.read_parquet(IPCW_WEIGHTS)
        self.pts = {idx: index_points(con, idx, weights) for idx in indices}
        df = self.pts[indices[0]].df
        self.point_id = df["point_id"].to_numpy()
        self.fire = df["event_id"].to_numpy()
        self.cluster = df["cluster_id"].to_numpy()
        self.veg = df["veg_group"].to_numpy()
        self.older = (df["fire_group"] == "older").to_numpy()
        self.fire_table = con.execute("""
            SELECT event_id, fire_name, cluster_id, fire_group, veg_group
            FROM mart_fire_summary ORDER BY event_id
        """).df().set_index("event_id")
        ip, io = ipcw.load_points(con), ipcw.load_observed_ri(con)
        self.refit = {idx: h4.IPCWRefit(ip, io, idx=idx) for idx in indices}
        self.ri3 = {idx: self.pts[idx].ri_at(3) for idx in indices}
        self.ri15 = {idx: self.pts[idx].ri_at(15) for idx in indices}

        mart = con.execute("""
            SELECT point_id, ri_y3_nbr, ri_y3_ndvi, censor_reason_nbr, censor_reason_ndvi,
                   tau_y3_nbr
            FROM mart_point_recovery ORDER BY point_id
        """).df()
        if not np.array_equal(mart["point_id"].to_numpy(), self.point_id):
            raise ValueError("mart_point_recovery and the points differ")
        self.gap, self.labeled = {}, {}
        for idx in indices:
            if not np.allclose(self.ri3[idx], mart[f"ri_y3_{idx}"].to_numpy(dtype=float),
                               equal_nan=True, rtol=0, atol=1e-12):
                raise ValueError(f"year-3 RI differs from mart_point_recovery ({idx})")
            self.gap[idx] = (mart[f"censor_reason_{idx}"] == "gap").to_numpy()
            self.labeled[idx] = ~np.isnan(self.ri3[idx]) & ~self.gap[idx]
        self.tau_y3_nbr = mart["tau_y3_nbr"].to_numpy(dtype=float)
        self.warehouse_thresholds = con.execute(
            "SELECT * FROM int_thresholds_binned").df()
        self.warehouse_outcome = con.execute("""
            SELECT point_id, idx, recovered, recovery_lower, recovery_upper, censor_year,
                   censor_reason, still_not_recovered, year15_status
            FROM int_recovery ORDER BY point_id, idx
        """).df()

    # ------------------------------------------------------------ cutoffs

    def cutoffs(self, idx, copies, thresholds, recovery, C, point_mask=None):
        """Each vegetation group's tuned cutoff for one recovery outcome,
        threshold set and censoring-weight matrix; and how many tuning points
        were left out as gap-censored in this outcome only. point_mask limits
        the tuning to those points."""
        pts = self.pts[idx]
        out = pts.outcomes(recovery[recovery["idx"] == idx].drop(columns="idx"))
        t15 = thresholds[(thresholds["idx"] == idx) & (thresholds["bin"] == "11-15")]
        tau15 = pd.Series(self.fire).map(t15.set_index("event_id")["tau_pooled"]).to_numpy(float)
        keep, positive, w, _ = lb.tuning_weights(out["year15_status"], out["recovery_upper"],
                                                 self.ri15[idx], tau15, pts.obs_code,
                                                 pts.obs_year, pts.area, C)
        keep &= self.older & (out["copies"] > 0) & self.labeled[idx]
        if point_mask is not None:
            keep &= np.asarray(point_mask, dtype=bool)
        gap_now = out["censor_reason"] == "gap"
        n_gap_now = int((keep & gap_now).sum())
        keep &= ~gap_now
        copies = pd.Series(copies)
        cluster_copies = (copies.groupby(self.fire_table["cluster_id"].reindex(copies.index))
                          .first().to_dict())
        res = {}
        for veg in VEG:
            m = keep & (self.veg == veg)
            res[veg] = lb.tune_cutoff(self.ri3[idx][m], positive[m], w[m], self.cluster[m],
                                      self.grid, self.n_draws, self.seed, copies=cluster_copies)
        return res, n_gap_now

    # ---------------------------------------------------------- the scopes

    def full(self, point_mask=None):
        """Full-data labels (module docstring); point_mask: tune the cutoffs on
        these points only (random point folds)."""
        copies = self.engine.all_fires_once()
        cutoffs, weight, n_gap = {}, {}, {}
        for idx in self.indices:
            pts = self.pts[idx]
            cutoffs[idx], n_gap[idx] = self.cutoffs(idx, copies, self.warehouse_thresholds,
                                                    self.warehouse_outcome, pts.ipcw, point_mask)
            weight[idx] = pts.area * pts.ipcw[:, 2]
        own = pd.Series(self.tau_y3_nbr).groupby(self.fire).first()
        own.index.name = "event_id"
        return FoldLabels(cutoffs, weight, own.rename("tau_y3"), [], n_gap)

    def fold(self, train_fires):
        """Labels for an outer fold whose training fires are train_fires."""
        copies = pd.Series(1, index=sorted(train_fires))
        thresholds, undefined = self.engine.repool(copies)
        recovery = self.engine.recovery(copies, thresholds)
        train = np.isin(self.fire, copies.index)
        cutoffs, weight, n_gap = {}, {}, {}
        for idx in self.indices:
            pts = self.pts[idx]
            C = pts.ipcw_matrix(self.refit[idx].weights(copies))
            cutoffs[idx], n_gap[idx] = self.cutoffs(idx, copies, thresholds, recovery, C)
            tw = np.where(train, pts.area * C[:, 2], 0.0)
            if np.any(tw[train & self.labeled[idx]] <= 0):
                raise ValueError("a labeled training point has no year-3 censoring weight")
            weight[idx] = tw
        return FoldLabels(cutoffs, weight, self.own_thresholds(thresholds, copies.index),
                          undefined, n_gap)

    def own_thresholds(self, thresholds, train_fires):
        """NBR 1-5 threshold per fire for the own-threshold label (module docstring)."""
        t = thresholds[(thresholds["idx"] == "nbr") & (thresholds["bin"] == "1-5")]
        t = t.set_index("event_id")
        pools = t.groupby("veg_group")["tau_pool"].first().to_dict()
        sigma2 = float(t["sigma2_between"].iloc[0])
        ft = self.engine.fire_thresholds
        test = ft[(ft["idx"] == "nbr") & (ft["bin"] == "1-5") & ~ft["event_id"].isin(train_fires)]
        test_tau = pd.Series(lb.shrink_to_pool(test["tau_f"], test["se_f"], test["veg_group"],
                                               pools, sigma2), index=test["event_id"].to_numpy())
        out = pd.concat([t["tau_pooled"], test_tau]).sort_index()
        out.index.name = "event_id"
        return out.rename("tau_y3")

    def stability(self, idx="nbr", n_draws=lb.N_DRAWS, seed=lb.SEED):
        """The re-pooling bootstrap of the cutoffs: thresholds, status,
        censoring weights and cutoffs are all redone in each draw."""
        pts = self.pts[idx]

        def statistic(sample):
            C = pts.ipcw_matrix(self.refit[idx].weights(sample.copies))
            res, _ = self.cutoffs(idx, sample.copies, sample.thresholds, sample.recovery, C)
            return {f"{veg}_{k}": res[veg][k] for veg in VEG
                    for k in ("chosen_cutoff", "best_cutoff", "best_j", "se")}

        return self.engine.run(statistic, n_draws=n_draws, seed=seed)
