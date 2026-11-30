"""Build the second set of intermediate tables (binned thresholds, recovery,
disturbance) in data/warehouse.duckdb.

Reads the staging tables and the int_ tables of sql/intermediate_models.py,
and writes:
  int_year_bins           the years-since-fire bins: 1-5, 6-10, 11-15, 16+
  int_thresholds_binned   per fire, index and bin: own threshold, bootstrap SE,
                          its vegetation group's pool in the bin and the
                          partially pooled threshold
  int_point_year_judged   per kept point, index and post-fire summer: bin,
                          pooled threshold, observed, at or above it
  int_recovery            per kept burned point and index: the recovery outcome
  int_recovery_single     the same against the one threshold per fire
                          (int_thresholds), for comparison only
  int_ri_nbr_change       per kept point and observed summer: change in NBR RI
                          and in the NBR control trend from the previous one
  int_disturbance_flags   per kept point: first disturbance flag year from NBR
                          (robustness input only; nothing is censored on it)

Thresholds need a weighted percentile and a bootstrap, so they are Python and
reuse sql/intermediate_models.py's functions. The recovery and disturbance rules are SQL, in
sql/rules/; this script only creates their inputs and saves their outputs.
binned_thresholds(), recovery_for_fires() and disturbance_for_fires() take
the fires to use, so the analysis (analysis/bootstrap.py) can rerun them on
bootstrap samples of clusters.

Usage: .venv/bin/python sql/recovery_models.py [warehouse] (run_sql.py runs it
after intermediate_models.py, on its build file; the default is
data/warehouse.duckdb).
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import intermediate_models as im  # noqa: E402  (the frozen pooling of the external test)
from intermediate_models import (INDICES, N_DRAWS, QUANTILE, SEED, WAREHOUSE, YEAR_BINS,
                                 block_bootstrap_quantile, block_ids, partial_pool, to_albers,
                                 weighted_quantile)

RULES_DIR = Path(__file__).resolve().parent / "rules"
THRESHOLD_COLUMNS = ["event_id", "veg_group", "idx", "bin", "n_controls", "n_control_years",
                     "tau_f", "se_f", "w_f", "tau_pool", "sigma2_between", "tau_pooled"]
ANALYSIS_PERIODS = ("pretrend", "baseline", "post")   # the periods in int_point_year_ri


# ---------------------------------------------------------------- the rules

def year_bin(rel_year):
    """The years-since-fire bin of each rel_year; None for 0 or below (or missing)."""
    r = pd.Series(rel_year).astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    out = np.full(r.shape, None, dtype=object)
    for label, lo, hi in YEAR_BINS:
        out[(r >= lo) & (r <= (np.inf if hi is None else hi))] = label
    return out


def year_bins_table():
    """YEAR_BINS as a table for the SQL rules; rel_year_hi is NULL for 16+."""
    return pd.DataFrame({
        "bin": [label for label, _, _ in YEAR_BINS],
        "rel_year_lo": pd.array([lo for _, lo, _ in YEAR_BINS], dtype="Int64"),
        "rel_year_hi": pd.array([hi for _, _, hi in YEAR_BINS], dtype="Int64"),
    })


def binned_thresholds(control_ri, fires, n_draws=N_DRAWS, seed=SEED, frozen=None):
    """Each listed fire's threshold per index and years-since-fire bin.

    control_ri: one row per kept control-summer, with event_id, veg_group
    (the fire's, from stg_fires), point_id, rel_year, ri_nbr, ri_ndvi, weight
    (int_control_weights) and block (its 2,500 m square). Summers before the
    fire fall in no bin and are ignored.

    Per fire and bin: tau_f = weighted 10th percentile of that bin's
    control-summers; se_f = SD of it over block-bootstrap draws (whole blocks
    of controls with all their summers in the bin, seed 42). Per bin and
    vegetation group: tau_pool = weighted 10th percentile of the listed fires'
    control-summers of that group (decided after the methods check of the built data);
    then partial_pool() gives sigma2_between (one value per bin), w_f and
    tau_pooled. A fire with no control-summers in a bin gets no row for it.

    fires: the event_ids to use. A fire listed k times (its cluster drawn k
    times in a bootstrap sample) counts k times in tau_pool and
    sigma2_between; the output still has one row per fire.

    frozen: a frozen pooling table (intermediate_models.read_frozen_pooling),
    or None. When given, each bin's tau_pool and sigma2_between come from it
    instead of from the listed fires, and each fire is shrunk by
    intermediate_models.frozen_pool (the external test, docs/freeze.md).
    """
    copies = pd.Series(list(fires)).value_counts()
    rows = control_ri[control_ri["event_id"].isin(copies.index)]
    if (rows.groupby("event_id")["veg_group"].nunique() != 1).any():
        raise ValueError("every fire needs exactly one vegetation group")
    rows = rows.assign(bin=year_bin(rows["rel_year"]))
    out = []
    for idx in INDICES:
        col = f"ri_{idx}"
        for label, _, _ in YEAR_BINS:
            in_bin = rows[(rows["bin"] == label) & rows[col].notna()]
            if in_bin.empty:
                continue
            if frozen is None:
                pool_weight = in_bin["weight"] * in_bin["event_id"].map(copies)
                tau_pool = {g: weighted_quantile(part[col], pool_weight.loc[part.index], QUANTILE)
                            for g, part in in_bin.groupby("veg_group")}
            else:
                tau_pool, sigma2 = im.frozen_lookup(frozen, idx, label)
            per_fire = []
            for event_id, f in in_bin.groupby("event_id", sort=True):
                draws = block_bootstrap_quantile(f[col], f["weight"], f["block"], QUANTILE,
                                                 n_draws, seed)
                per_fire.append({"event_id": event_id, "veg_group": f["veg_group"].iloc[0],
                                 "idx": idx, "bin": label,
                                 "n_controls": f["point_id"].nunique(),
                                 "n_control_years": len(f),
                                 "tau_f": weighted_quantile(f[col], f["weight"], QUANTILE),
                                 "se_f": draws.std(ddof=1)})
            per_fire = pd.DataFrame(per_fire)
            if frozen is not None:
                out.append(per_fire.assign(
                    w_f=im.frozen_weight(per_fire["se_f"], sigma2), tau_pool=per_fire["veg_group"].map(tau_pool),
                    sigma2_between=sigma2,
                    tau_pooled=im.frozen_pool(per_fire["tau_f"], per_fire["se_f"], per_fire["veg_group"], tau_pool, sigma2)))
                continue
            # Pool with each fire repeated as often as it is listed, then keep
            # the first copy of each (the copies get identical values).
            k = per_fire["event_id"].map(copies).to_numpy()
            sigma2, w, tau_hat = partial_pool(np.repeat(per_fire["tau_f"].to_numpy(), k),
                                              np.repeat(per_fire["se_f"].to_numpy(), k),
                                              np.repeat(per_fire["veg_group"].to_numpy(), k),
                                              tau_pool)
            first = np.cumsum(k) - k
            out.append(per_fire.assign(w_f=w[first], tau_pool=per_fire["veg_group"].map(tau_pool),
                                       sigma2_between=sigma2, tau_pooled=tau_hat[first]))
    return pd.concat(out, ignore_index=True)[THRESHOLD_COLUMNS]


def run_rule(con, name):
    """Run sql/rules/<name>.sql on con. The caller creates the rule's inputs first."""
    con.execute((RULES_DIR / f"{name}.sql").read_text())


# ------------------------------------------------------------- the pipeline

def load_control_ri(con, block_size):
    """Kept controls' post-fire RI with their fire's vegetation group, their
    weight and block (as in sql/intermediate_models.py)."""
    ri = con.execute("""
        SELECT r.event_id, f.veg_group, r.point_id, r.rel_year, r.ri_nbr, r.ri_ndvi, w.weight,
               p.longitude, p.latitude
        FROM int_point_year_ri AS r
        JOIN int_control_weights AS w USING (point_id)
        JOIN stg_points AS p USING (point_id)
        JOIN stg_fires AS f ON f.event_id = r.event_id
        WHERE r.is_control AND r.rel_year >= 1
        ORDER BY r.event_id, r.point_id, r.rel_year
    """).df()
    xy = to_albers(ri)
    return ri.assign(block=block_ids(xy["x"], xy["y"], block_size))


def kept_points_view(con, fires, prefix):
    """Temp view <prefix>_kept: the listed fires' kept points with fire group and
    the reason stg_points gives for the end of the natural record."""
    con.register(f"{prefix}_fires", pd.DataFrame({"event_id": sorted(set(fires))}))
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW {prefix}_kept AS
        SELECT p.point_id, p.event_id, p.is_control, f.fire_group, p.censor_reason
        FROM stg_points AS p
        JOIN stg_point_screen AS k USING (point_id)
        JOIN stg_fires AS f USING (event_id)
        WHERE k.keep AND p.event_id IN (SELECT event_id FROM {prefix}_fires)
    """)


def recovery_for_fires(con, fires, thresholds):
    """Run sql/rules/recovery.sql on the listed fires' kept points.

    thresholds: event_id, idx, bin, tau. Every post-fire summer of a kept
    point is judged (controls too, for mart_point_year); only burned points
    get an outcome. Leaves the views rec_judged and rec_result on con.
    """
    kept_points_view(con, fires, "rec")
    con.register("rec_thresholds", thresholds[["event_id", "idx", "bin", "tau"]])
    con.register("rec_bins", year_bins_table())
    con.execute("""
        CREATE OR REPLACE TEMP VIEW rec_points AS
        SELECT point_id, event_id, fire_group, censor_reason AS natural_end_reason
        FROM rec_kept
        WHERE NOT is_control;

        -- Gap and unnatural summers have no RI (int_point_year_ri holds valid,
        -- natural summers only) but stay in, so the rule sees them.
        CREATE OR REPLACE TEMP VIEW rec_summers AS
        WITH s AS (
            SELECT s.point_id, k.event_id, s.rel_year, s.valid, s.is_natural,
                   r.ri_nbr, r.ri_ndvi
            FROM stg_point_summer AS s
            JOIN rec_kept AS k USING (point_id)
            LEFT JOIN int_point_year_ri AS r USING (point_id, summer_year)
            WHERE s.period = 'post'
        )
        SELECT point_id, event_id, 'nbr' AS idx, rel_year, valid, is_natural, ri_nbr AS ri FROM s
        UNION ALL
        SELECT point_id, event_id, 'ndvi' AS idx, rel_year, valid, is_natural, ri_ndvi AS ri FROM s;
    """)
    run_rule(con, "recovery")


def disturbance_for_fires(con, fires):
    """Run sql/rules/disturbance.sql on the listed fires' kept points, burned
    and control, over the summers in int_point_year_ri's periods. Leaves the
    views dist_kept, dist_change and dist_result on con."""
    kept_points_view(con, fires, "dist")
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW dist_summers AS
        SELECT s.point_id, k.event_id, s.rel_year, s.valid, s.is_natural, r.ri_nbr AS ri
        FROM stg_point_summer AS s
        JOIN dist_kept AS k USING (point_id)
        LEFT JOIN int_point_year_ri AS r USING (point_id, summer_year)
        WHERE s.period IN {ANALYSIS_PERIODS};

        CREATE OR REPLACE TEMP VIEW dist_trend AS
        SELECT event_id, rel_year, trend
        FROM int_control_trend
        WHERE idx = 'nbr';
    """)
    run_rule(con, "disturbance")


def main(warehouse=WAREHOUSE, frozen_pooling=None):
    """frozen_pooling: the frozen pooling table's path for the external test
    (run_sql.py --frozen-pooling), or None."""
    frozen = im.read_frozen_pooling(frozen_pooling)
    con = duckdb.connect(str(warehouse))
    block_size = con.execute("SELECT DISTINCT block_size_m FROM int_block_size").fetchall()
    assert len(block_size) == 1, "int_block_size should hold one block size"
    block_size = block_size[0][0]
    fires = con.execute("SELECT event_id FROM stg_fires ORDER BY event_id").df()["event_id"].tolist()

    thresholds = binned_thresholds(load_control_ri(con, block_size), fires, frozen=frozen)
    # The one threshold per fire of sql/intermediate_models.py, applied in every bin: the comparison.
    con.register("year_bins_frame", year_bins_table())
    single = con.execute("""
        SELECT t.event_id, t.idx, b.bin, t.tau_hat_f AS tau
        FROM int_thresholds AS t CROSS JOIN year_bins_frame AS b
    """).df()

    con.begin()
    try:
        con.register("frame", year_bins_table())
        con.execute("CREATE OR REPLACE TABLE int_year_bins AS SELECT * FROM frame")
        con.register("frame", thresholds)
        con.execute("CREATE OR REPLACE TABLE int_thresholds_binned AS SELECT * FROM frame")
        con.unregister("frame")

        recovery_for_fires(con, fires, thresholds.rename(columns={"tau_pooled": "tau"}))
        con.execute("""
            CREATE OR REPLACE TABLE int_point_year_judged AS
            SELECT point_id, event_id, idx, rel_year, bin, tau, observed, above FROM rec_judged;
            CREATE OR REPLACE TABLE int_recovery AS SELECT * FROM rec_result;
        """)
        recovery_for_fires(con, fires, single)
        con.execute("CREATE OR REPLACE TABLE int_recovery_single AS SELECT * FROM rec_result")

        disturbance_for_fires(con, fires)
        con.execute("""
            CREATE OR REPLACE TABLE int_ri_nbr_change AS
            SELECT point_id, rel_year, ri_change AS ri_nbr_change,
                   trend_change AS trend_nbr_change
            FROM dist_change;
            CREATE OR REPLACE TABLE int_disturbance_flags AS
            SELECT k.point_id, k.event_id, k.is_control, d.first_disturbance_year
            FROM dist_kept AS k LEFT JOIN dist_result AS d USING (point_id);
        """)
        con.commit()
    except Exception:
        con.rollback()
        raise

    for name in ["int_year_bins", "int_thresholds_binned", "int_point_year_judged",
                 "int_recovery", "int_recovery_single", "int_ri_nbr_change",
                 "int_disturbance_flags"]:
        rows = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        print(f"{name:<24} {rows:>10,} rows")
    con.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("warehouse", nargs="?", default=WAREHOUSE)
    parser.add_argument("--frozen-pooling", default=None)
    a = parser.parse_args()
    main(a.warehouse, a.frozen_pooling)
