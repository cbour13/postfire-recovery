"""Fire-cluster bootstrap for the first analysis (decided before it was run).

Each draw resamples the 33 inference clusters with replacement (999 draws,
seed 42). A cluster drawn k times counts k times everywhere: its fires'
control-summers in the pooled thresholds, its fires' tau_f and SE_f in the
between-fire variance, and its points in any statistic.

Two engines share the same draws:
  ClusterBootstrap.run(statistic_fn)
      re-pools thresholds and relabels points in every draw. Each fire's own
      control trend, tau_f and SE_f depend only on its own data, so they are
      read once from int_thresholds_binned. Each draw recomputes the
      vegetation-group pools and the between-fire variance from the drawn
      fires with their copies (sql/intermediate_models.partial_pool), then
      reruns sql/rules/recovery.sql on the drawn fires.
  run_plain(statistic_fn, fire_cluster)
      only resamples clusters, for statistics that don't use thresholds.

statistic_fn(sample) gets a Sample and returns a number or a dict of named
numbers. sample.copies holds each drawn fire's copies, and the statistic must
weight each fire's rows by it. Draw 0 is the original sample (every cluster
once) and gives the estimate; draws 1 to B give the intervals.

When a bin holds no more distinct fires than vegetation groups in a draw,
sigma2_between and w_f are missing there, every fire keeps its group's pool,
and the draw is counted (also decided then).

Draw isolation (added after the review of the first analysis): recovery.sql
reads fixed view names (rec_points, rec_summers, rec_thresholds), so
ClusterBootstrap drops every view and registered input of a draw before the
draw starts and again once
its outcome is read; a draw can only read its own inputs, and one whose
inputs are missing fails instead of reading another draw's. Each outcome is
checked to cover exactly the drawn fires' points.
"""
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sql"))
from intermediate_models import QUANTILE, partial_pool, weighted_quantile  # noqa: E402
from recovery_models import load_control_ri, recovery_for_fires, run_rule, year_bin  # noqa: E402

import config  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
N_DRAWS = config.N_DRAWS_CLUSTER
SEED = config.SEED
LEVEL = config.LEVEL
INDICES = ("nbr", "ndvi")
# A draw's views (recovery.sql's inputs and outputs, and the warehouse build's
# setup views) and registered data frames; rec_bins is the same for every draw and stays.
DRAW_VIEWS = ("rec_result", "rec_natural", "rec_observed", "rec_judged", "rec_points",
              "rec_summers", "rec_kept")
DRAW_REGISTERED = ("rec_thresholds", "bs_drawn", "rec_fires")


@dataclass
class Sample:
    draw: int                    # 0 is the original sample
    copies: pd.Series            # event_id -> times drawn (drawn fires only)
    thresholds: pd.DataFrame = None
    recovery: pd.DataFrame = None


@dataclass
class Result:
    estimate: pd.Series          # the statistic on the original sample
    draws: pd.DataFrame          # one row per draw (1 to B), one column per statistic
    intervals: pd.DataFrame      # percentile interval per statistic
    seconds_per_draw: float
    undefined_draws: int = 0     # draws with at least one bin undefined
    pooling: pd.DataFrame = field(default=None)   # per draw, index and bin


# ---------------------------------------------------------------- the draws

def draw_clusters(n_clusters, n_draws=N_DRAWS, seed=SEED):
    """n_draws rows of n_clusters cluster positions, drawn with replacement."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_clusters, size=(n_draws, n_clusters))


def fire_copies(drawn_clusters, fire_cluster):
    """Each fire's copies when these cluster labels (repeats allowed) are
    drawn. fire_cluster: event_id -> cluster label. Undrawn fires are left out."""
    times = pd.Series(list(drawn_clusters)).value_counts()
    copies = fire_cluster.map(times).dropna().astype(int)
    return copies[copies > 0]


def percentile_intervals(draws, level=LEVEL):
    """Percentile interval of each column (numpy's linear rule), leaving out
    missing draws and counting them."""
    tail = (1 - level) / 2 * 100
    return pd.DataFrame({
        "lower": draws.apply(lambda c: np.nanpercentile(c, tail)),
        "upper": draws.apply(lambda c: np.nanpercentile(c, 100 - tail)),
        "n_missing": draws.isna().sum(),
    })


def _as_series(value):
    return pd.Series(value if isinstance(value, dict) else {"value": value}, dtype=float)


def _run(make_sample, statistic_fn, fire_cluster, n_draws, seed, level):
    """Shared driver: draw 0 is every cluster once, then the bootstrap draws.
    make_sample(draw, copies) returns (Sample, pooling rows)."""
    clusters = np.sort(fire_cluster.unique())
    sample, _ = make_sample(0, fire_cluster.map(lambda _: 1))
    estimate = _as_series(statistic_fn(sample))

    rows, pooling = [], []
    start = time.perf_counter()
    for d, positions in enumerate(draw_clusters(len(clusters), n_draws, seed), start=1):
        sample, pool_rows = make_sample(d, fire_copies(clusters[positions], fire_cluster))
        rows.append(_as_series(statistic_fn(sample)).rename(d))
        pooling.extend(pool_rows)
    seconds = (time.perf_counter() - start) / n_draws

    draws = pd.DataFrame(rows)
    draws.index.name = "draw"
    pooling = pd.DataFrame(pooling) if pooling else None
    undefined = 0 if pooling is None else int(pooling.groupby("draw")["undefined"].any().sum())
    return Result(estimate, draws, percentile_intervals(draws, level), seconds, undefined, pooling)


def run_plain(statistic_fn, fire_cluster, n_draws=N_DRAWS, seed=SEED, level=LEVEL):
    """Plain cluster bootstrap: sample.copies only, no re-pooling."""
    return _run(lambda d, copies: (Sample(d, copies), []),
                statistic_fn, fire_cluster, n_draws, seed, level)


# ---------------------------------------------------------- the re-pooling

def repool(fire_thresholds, control_ri, copies):
    """Re-pool the drawn fires' thresholds, per index and bin.

    fire_thresholds: event_id, veg_group, idx, bin, tau_f, se_f (each fire's
    own values, from int_thresholds_binned). control_ri: one row per
    control-summer with event_id, veg_group, idx, bin, ri, weight.
    copies: event_id -> times drawn.

    tau_pool per vegetation group: weighted 10th percentile of the drawn
    fires' control-summers, each weighted by control weight x copies. Then
    partial_pool() on the fires repeated by their copies. A bin with no more
    distinct fires than groups gets sigma2_between and w_f missing and
    tau_pooled = its group's pool.

    Returns (one row per drawn fire, index and bin; list of undefined (idx, bin)).
    """
    copies = pd.Series(copies)
    fires_in = fire_thresholds[fire_thresholds["event_id"].isin(copies.index)]
    controls_in = control_ri[control_ri["event_id"].isin(copies.index)]
    out, undefined = [], []
    for (idx, label), fires in fires_in.groupby(["idx", "bin"], sort=True):
        rows = controls_in[(controls_in["idx"] == idx) & (controls_in["bin"] == label)]
        pool_weight = rows["weight"] * rows["event_id"].map(copies)
        tau_pool = {g: weighted_quantile(part["ri"], pool_weight.loc[part.index], QUANTILE)
                    for g, part in rows.groupby("veg_group")}
        fires = fires.sort_values("event_id")
        if fires["event_id"].nunique() <= fires["veg_group"].nunique():
            undefined.append((idx, label))
            sigma2, w = np.nan, np.full(len(fires), np.nan)
            tau_hat = fires["veg_group"].map(tau_pool).to_numpy(dtype=float)
        else:
            k = fires["event_id"].map(copies).to_numpy()
            sigma2, w_all, tau_all = partial_pool(np.repeat(fires["tau_f"].to_numpy(), k),
                                                  np.repeat(fires["se_f"].to_numpy(), k),
                                                  np.repeat(fires["veg_group"].to_numpy(), k),
                                                  tau_pool)
            first = np.cumsum(k) - k     # the copies of a fire get identical values
            w, tau_hat = w_all[first], tau_all[first]
        out.append(fires.assign(tau_pool=fires["veg_group"].map(tau_pool),
                                sigma2_between=sigma2, w_f=w, tau_pooled=tau_hat))
    return pd.concat(out, ignore_index=True), undefined


class ClusterBootstrap:
    """The re-pooling engine on the warehouse (read only; it creates temp
    views and tables on con)."""

    def __init__(self, con):
        self.con = con
        fires = con.execute("SELECT event_id, cluster_id FROM mart_fire_summary "
                            "ORDER BY event_id").df()
        self.fire_cluster = fires.set_index("event_id")["cluster_id"]
        self.fire_thresholds = con.execute("""
            SELECT event_id, veg_group, idx, bin, tau_f, se_f FROM int_thresholds_binned
        """).df()
        self.control_ri = self._load_control_ri()
        self._prepare_recovery_inputs()

    def _load_control_ri(self):
        """The warehouse build's control-summers (recovery_models.load_control_ri),
        long by index."""
        block_size = self.con.execute("SELECT DISTINCT block_size_m FROM int_block_size").fetchone()[0]
        wide = load_control_ri(self.con, block_size)
        wide = wide.assign(bin=year_bin(wide["rel_year"]))
        long = pd.concat([wide[["event_id", "veg_group", "bin", "weight"]]
                          .assign(idx=idx, ri=wide[f"ri_{idx}"]) for idx in INDICES],
                         ignore_index=True)
        return long[long["ri"].notna() & long["bin"].notna()].reset_index(drop=True)

    def _prepare_recovery_inputs(self):
        """Build the recovery rule's inputs, as the warehouse build does, once for
        every fire (recovery_for_fires), then keep the burned points' rows as
        temp tables. Only burned points get an outcome, and the rule judges
        each point on its own summers, so leaving out control summers changes
        nothing (a speed fix)."""
        thresholds = self.con.execute("""
            SELECT event_id, idx, bin, tau_pooled AS tau FROM int_thresholds_binned
        """).df()
        recovery_for_fires(self.con, list(self.fire_cluster.index), thresholds)
        self.con.execute("""
            CREATE OR REPLACE TEMP TABLE bs_points AS SELECT * FROM rec_points;
            CREATE OR REPLACE TEMP TABLE bs_summers AS
            SELECT * FROM rec_summers WHERE point_id IN (SELECT point_id FROM bs_points);
        """)
        self.points_per_fire = self.con.execute(
            "SELECT event_id, count(*) AS n FROM bs_points GROUP BY event_id").df() \
            .set_index("event_id")["n"]
        self._clear_draw()

    def _clear_draw(self):
        """Drop the draw views and registered inputs (module docstring)."""
        for name in DRAW_VIEWS:
            self.con.execute(f"DROP VIEW IF EXISTS {name}")
        for name in DRAW_REGISTERED:
            self.con.unregister(name)

    def all_fires_once(self):
        return self.fire_cluster.map(lambda _: 1)

    def repool(self, copies):
        return repool(self.fire_thresholds, self.control_ri, copies)

    def recovery(self, copies, thresholds):
        """sql/rules/recovery.sql on the drawn fires' kept burned points, with
        their re-pooled thresholds. One row per point and index (each point
        once; its fire's copies are in the copies column)."""
        self._clear_draw()
        try:
            self.con.register("bs_drawn", pd.DataFrame({"event_id": sorted(copies.index)}))
            self.con.register("rec_thresholds", thresholds.rename(columns={"tau_pooled": "tau"})
                              [["event_id", "idx", "bin", "tau"]])
            self.con.execute("""
                CREATE TEMP VIEW rec_points AS
                SELECT * FROM bs_points WHERE event_id IN (SELECT event_id FROM bs_drawn);
                CREATE TEMP VIEW rec_summers AS
                SELECT * FROM bs_summers WHERE event_id IN (SELECT event_id FROM bs_drawn);
            """)
            run_rule(self.con, "recovery")
            out = self.con.execute("""
                SELECT r.*, p.event_id FROM rec_result AS r JOIN rec_points AS p USING (point_id)
                ORDER BY r.point_id, r.idx
            """).df()
        finally:
            self._clear_draw()
        expected = int(self.points_per_fire.reindex(copies.index).sum())
        per_index = out.groupby("idx").size()
        if set(out["event_id"]) != set(copies.index) or (per_index != expected).any():
            raise ValueError("a draw's recovery outcome does not cover exactly its fires' points")
        return out.assign(copies=out["event_id"].map(copies).astype(int))

    def _sample(self, draw, copies):
        thresholds, undefined = self.repool(copies)
        pooling = (thresholds.groupby(["idx", "bin"])
                   .agg(sigma2_between=("sigma2_between", "first"),
                        n_fires=("event_id", "nunique"))
                   .reset_index())
        pooling["undefined"] = [cell in undefined for cell in zip(pooling["idx"], pooling["bin"])]
        pooling["draw"] = draw
        sample = Sample(draw, copies, thresholds, self.recovery(copies, thresholds))
        return sample, (pooling.to_dict("records") if draw > 0 else [])

    def run(self, statistic_fn, n_draws=N_DRAWS, seed=SEED, level=LEVEL):
        return _run(self._sample, statistic_fn, self.fire_cluster, n_draws, seed, level)

    def run_plain(self, statistic_fn, n_draws=N_DRAWS, seed=SEED, level=LEVEL):
        return run_plain(statistic_fn, self.fire_cluster, n_draws, seed, level)
