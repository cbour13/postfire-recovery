"""Robustness checks of the main set (decided after the 4D questions).

The main set, recomputed under each check (exploratory: 999 Webb draws, no
Holm adjustment):
  M1  stage 1's severity-4 and distance coefficients (analysis/stage1.py),
      each with its wild cluster restricted bootstrap p (Webb, seed 42); the
      severity-4 interval by test inversion, as for H1
  M2  older fires' censoring-weighted Kaplan-Meier share recovered by year
      15, at severity 4 and over all severities, forest and shrubland
      (analysis/km.py, upper bound)
  M3  H4, the forest minus shrubland share recovered by year 15 at severity
      3-4 in older fires (analysis/h4.py), Webb p and interval
  M4  stage 2's rain and recent coefficients, unweighted, CR2 with
      Bell-McCaffrey df (analysis/stage2.py); only when a check changes
      stage 1

A check is a Variant: the index, the warehouse, a prepare step that changes
the inputs (points, their post-fire summers, the control-summers behind the
thresholds, the fires), how thresholds are set ("estimate": the warehouse
build's binned_thresholds on the variant's control-summers, which re-estimates
each fire's own threshold and re-pools; "common": one threshold per bin for
every fire), and the censoring weights ("saved": analysis/ipcw.py's; "refit": the
same model refitted on the variant's points and RI, whose prev_ri covariate
changes with the index). The recovery rule is sql/rules/recovery.sql,
rerun on the variant's summers and thresholds.

The main specification (MAIN) reproduces the main results of stage 1, stage 2,
the Kaplan-Meier shares and H4 exactly (tests/test_robustness.py).

Checks (lettered as in the written plan for these checks, kept outside the
repository):
  a  NDVI recovery index (NDVI thresholds and censoring weights)
  b  each point's own pre-fire baseline, no control adjustment:
     NBR(t) / NBR(pre), thresholds from the controls' same ratio; main NBR
     censoring weights (M2, M3)
  c  controls only 2 to 5 km from the perimeter: the warehouse build's
     control models (weights, trends, RI) rerun on those controls, block
     size kept; weights refitted
  d  reburned points dropped entirely (any reburn record); main censoring
     weights kept: refitted without reburned points, every censoring event is
     a management record, which FACTS has only on Forest Service land, so the
     other ownership groups have no events and their coefficients no finite
     estimate (perfect separation). Also: years 1 and 2 of later-reburned vs
     never-reburned points
  e  points whose most recent earlier fire was 10 to 15 years before
     ignition dropped; weights refitted
  g  RICO, LA BREA and WALKER dropped (points and controls); thresholds
     re-pooled; weights refitted
  h  NBR screen at 0.05 and at 0.15 (data/warehouse_nbr005.duckdb,
     data/warehouse_nbr015.duckdb, built by run_sql.py --nbr-screen);
     weights refitted
  i  disturbance flags: burned points censored from their flag year
     (natural record ends by "disturbance"); flagged controls' summers from
     their flag year left out of the thresholds, which are re-estimated and
     re-pooled; censoring weights kept, so flag censoring is treated as
     uninformative (M1-M3)
  j  six-summer baseline: RI6 = RI x (B3 / B6) x exp(m6 - m3), for burned
     and control points; B3, B6 geometric means over valid summers -3..-1
     and -6..-1 (summers with the index at or below 0 can't be logged and
     are left out of B6), m3, m6 the mean control-trend year effects over
     the same years; thresholds re-estimated; weights refitted
  k  one common threshold per bin: the weighted 10th percentile of all
     fires' control-summers, no fire-specific part (M2, M3)
  l  rows copied from the stage 1 checks (labels ending ", 4B": Huber,
     Conley) and from the time-to-recovery checks (labels ending ", 4C": one
     threshold per fire, vegetation-blind)
  f  (sensor switch) is in analysis/sensor_switch.py.

Rows added for the second-round full rerun (section 5.4 of the written plan
for the second round of analysis and section 5.6 of its amendment, both kept
outside the repository):
  one row per robustness build, the main set on that build's own warehouse
  with the censoring weights refitted and its own block size: era-consistent
  cutoffs on the corrected scale (build 1), registered cutoffs on the
  corrected scale (2), the NBR screen at 0.05 and 0.15 (3, the h rows),
  uncorrected NBR (4), block size held at 2,500 m (5), stored NDVI, which is
  builds 6 and 10 in one since the main NBR is the index-level line (the NDVI
  index on that build), the corrections on forest fires only (7, NBR and
  NDVI rows), and the trend-fit cutoffs 0.03 and 0.05 (8, 9).
  ndvi_without_large_changes (added after the corrected warehouse was built):
  the NDVI index with the kept points left out that have a corrected-minus-
  stored NDVI change over 0.10 in a baseline or status-deciding summer
  (analysis/ndvi_change_check.py lists them); burned ones leave the sample,
  controls leave the weights, trends, recovery indexes and thresholds (the
  warehouse build's control models rerun on the remaining points).
Every row also reports the kept burned and control points of its warehouse,
and, for older fires, the share recovered by year 15 and the share not
recovered by 2026 by vegetation group and severity (M2_*, notrec2026_*).

Writes data/results/robustness.csv (one row per check),
robustness_controls_2_5km.csv and robustness_reburn_targeting.csv.
Usage: .venv/bin/python analysis/robustness.py
"""
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import cr2  # noqa: E402
import h4  # noqa: E402
import intermediate_models as im  # noqa: E402
import ipcw  # noqa: E402
import km  # noqa: E402
import recovery_models as rm  # noqa: E402
import stage1  # noqa: E402
import stage2  # noqa: E402
import wild_bootstrap as wb  # noqa: E402
from points4c import Points  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
SAMPLING_AREAS = ROOT / "data" / "interim" / "sampling_areas.gpkg"
NDVI_POINTS_CSV = ROOT / "data" / "results_v2" / "ndvi_change_check" / "points_large_change.csv"
SEED = 42
N_DRAWS = 999
ALL_PARTS = ("M1", "M2", "M3", "M4")
INNER_KM = 2.0
PRIOR_FIRE_YEARS = (10, 15)
LOW_NBR_FIRES = ("RICO", "LA BREA", "WALKER")
SIX_YEARS, THREE_YEARS = (-6, -5, -4, -3, -2, -1), (-3, -2, -1)


# ---------------------------------------------------------------- the rules

def trend_means(trends):
    """Per fire and index: m6 and m3, the mean year effect over years -6..-1
    and -3..-1 (int_control_trend's year_effect)."""
    t = trends[trends["rel_year"].isin(SIX_YEARS)]
    m6 = t.groupby(["event_id", "idx"])["year_effect"].mean().rename("m6")
    m3 = (t[t["rel_year"].isin(THREE_YEARS)].groupby(["event_id", "idx"])["year_effect"]
          .mean().rename("m3"))
    return pd.concat([m6, m3], axis=1).reset_index()


def six_summer_baselines(pre, idx):
    """B6 per point: the geometric mean of the index over valid summers -6..-1
    whose value is above 0. For NBR inclusion reads the original value, nbr_raw
    (decision D8, docs/deviations.md); for NDVI it reads the corrected value
    itself (a change made after the full rerun, once the NDVI screens had
    moved to the corrected NDVI). In general: inclusion on <idx>_raw
    when the frame has that column, else on the index. pre: point_id,
    rel_year, valid, <idx> and, for NBR, nbr_raw (six_summer_pre_fire)."""
    included = pre[f"{idx}_raw"] if f"{idx}_raw" in pre else pre[idx]
    p = pre[pre["rel_year"].isin(SIX_YEARS) & pre["valid"] & (included > 0)]
    return (np.exp(np.log(p[idx]).groupby(p["point_id"]).mean()).rename("b6")
            .reset_index())


def ri6(ri, b3, b6, m6, m3):
    """The six-summer index from the three-summer one (module docstring, j)."""
    return ri * (b3 / b6) * np.exp(m6 - m3)


def common_thresholds(control_ri, idx, fires):
    """One threshold per bin for every listed fire: the weighted 10th
    percentile (control weights) of all fires' control-summers in the bin."""
    c = control_ri.assign(bin=rm.year_bin(control_ri["rel_year"]))
    c = c[c[f"ri_{idx}"].notna() & c["bin"].notna()]
    rows = []
    for label, g in c.groupby("bin", sort=True):
        tau = im.weighted_quantile(g[f"ri_{idx}"], g["weight"], im.QUANTILE)
        rows += [{"event_id": f, "idx": idx, "bin": label, "tau_pooled": tau} for f in fires]
    return pd.DataFrame(rows)


def censor_at_flags(summers, points, flags):
    """Burned points flagged at year f: summers f onward are no longer
    natural, and the natural record ends by 'disturbance'. flags: point_id ->
    first flag year."""
    f = summers["point_id"].map(flags)
    s = summers.assign(is_natural=summers["is_natural"] & ~(summers["rel_year"] >= f))
    p = points.copy()
    p.loc[p["point_id"].isin(flags.index), "natural_end_reason"] = "disturbance"
    return s, p


def drop_flagged_control_summers(control_ri, flags):
    f = control_ri["point_id"].map(flags)
    return control_ri[~(control_ri["rel_year"] >= f)].reset_index(drop=True)


def distance_to_perimeter(xy, perimeters):
    """Metres from each point (event_id, x, y in EPSG:3310) to its own fire's perimeter."""
    import shapely
    geom = perimeters.set_index("event_id").geometry
    shapes = geom.reindex(xy["event_id"]).to_numpy()
    return pd.Series(shapely.distance(shapes, shapely.points(xy["x"], xy["y"])), index=xy.index)


def far_controls(dist_m, inner_km=INNER_KM):
    """c: which controls are at least inner_km from their fire's perimeter
    (distances in metres; a control at or inside the perimeter is an error)."""
    dist_m = pd.Series(dist_m)
    if (dist_m <= 0).any():
        raise ValueError("a kept control lies inside its fire's perimeter")
    return dist_m >= inner_km * 1000


def prior_fire_10_15(ignition_year, prev_fire_year, years=PRIOR_FIRE_YEARS):
    """e: whose most recent earlier fire burned 10 to 15 years (both ends
    included) before ignition; no earlier fire is False."""
    gap = pd.Series(ignition_year, dtype=float) - pd.Series(prev_fire_year, dtype=float)
    return gap.between(*years).fillna(False).astype(bool)


def kept_rows(previous, variant, warehouse_name):
    """h: a variant's rows from a previous robustness.csv, with a note; empty
    when there are none. No longer used by main() (since the technical fixes
    after an audit of the code):
    a missing warehouse now stops the run instead of carrying old rows over."""
    if previous is None or "variant" not in previous:
        return pd.DataFrame()
    rows = previous[previous["variant"] == variant].copy()
    note = (f"kept from the previous run: {warehouse_name} missing, so not recomputed "
            "with this code")
    rows["note"] = [note if pd.isna(n) or not str(n) else f"{n}; {note}"
                    for n in rows.get("note", pd.Series([np.nan] * len(rows), index=rows.index))]
    return rows


def threshold_table(thresholds, kind):
    """One row per vegetation group and bin ("group_pool": the pool tau_pool
    every fire of the group shrinks toward) or per bin ("common": the one
    threshold every fire faces): idx, veg_group, bin, tau."""
    if kind == "group_pool":
        keys, col = ["idx", "veg_group", "bin"], "tau_pool"
    else:
        keys, col = ["idx", "bin"], "tau_pooled"
    g = thresholds.groupby(keys)[col]
    if (g.nunique() > 1).any():
        raise ValueError(f"{col} differs between fires within a {', '.join(keys)} cell")
    out = g.first().rename("tau").reset_index()
    if kind != "group_pool":
        out.insert(1, "veg_group", "all")
    return out.assign(kind=kind)[["kind", "idx", "veg_group", "bin", "tau"]]


def reburn_groups(natural_end, last_natural, reburn_year):
    """treated: record ended by reburn, years 1 and 2 natural; never: natural to
    the end of the data with no reburn record; check: no reburn record at all."""
    natural_end = np.asarray(natural_end, dtype=object)
    no_record = pd.isna(np.asarray(reburn_year, dtype=float))
    treated = (natural_end == "reburn") & (np.asarray(last_natural) >= 2)
    return treated, (natural_end == "none") & no_record, no_record


# ------------------------------------------------------------ the variants

@dataclass
class Inputs:
    points: pd.DataFrame       # kept burned points, sorted by point_id
    summers: pd.DataFrame      # their post-fire summers, ri_nbr and ri_ndvi where observed
    control_ri: pd.DataFrame   # control-summers behind the thresholds (load_control_ri)
    fires: pd.DataFrame        # event_id, fire_name, cluster_id, veg_group, fire_group, rain
    block_size: float          # the warehouse's own int_block_size (load_inputs); no default
    info: dict = field(default_factory=dict)


@dataclass
class Variant:
    check: str
    name: str
    label: str
    idx: str = "nbr"
    warehouse: Path = WAREHOUSE
    prepare: object = None
    thresholds: str = "estimate"
    weights: str = "saved"
    parts: tuple = ALL_PARTS
    draws: int = N_DRAWS          # Webb draws for M1 and M3


def load_inputs(con):
    points = con.execute("""
        SELECT m.point_id, m.event_id, m.fire_name, m.cluster_id, m.fire_group, m.veg_group,
               m.severity_class, m.area_weight, m.park_or_wilderness, m.slope_deg, m.northness,
               m.elevation_m, m.dist_to_edge_m, m.baseline_nbr, m.baseline_ndvi, m.owner_group,
               p.censor_reason AS natural_end_reason, p.reburn_year, p.prev_fire_year,
               f.ignition_year
        FROM mart_point_recovery AS m
        JOIN stg_points AS p USING (point_id)
        JOIN stg_fires AS f ON f.event_id = m.event_id
        ORDER BY m.point_id
    """).df()
    summers = con.execute("""
        SELECT s.point_id, m.event_id, s.rel_year, s.summer_year, s.valid, s.is_natural,
               r.ri_nbr, r.ri_ndvi
        FROM stg_point_summer AS s
        JOIN mart_point_recovery AS m USING (point_id)
        LEFT JOIN int_point_year_ri AS r USING (point_id, summer_year)
        WHERE s.period = 'post'
        ORDER BY s.point_id, s.rel_year
    """).df()
    # Each warehouse's own block size: a rebuild at another NBR screen (check h)
    # sets its own from its controls' correlogram.
    block = con.execute("SELECT DISTINCT block_size_m FROM int_block_size").fetchall()
    if len(block) != 1:
        raise ValueError(f"int_block_size should hold one block size, not {block}")
    fires = con.execute("SELECT event_id, fire_name, cluster_id, veg_group, fire_group, "
                        "rain_y12_pct FROM mart_fire_summary ORDER BY event_id").df()
    return Inputs(points, summers, rm.load_control_ri(con, block[0][0]), fires, block[0][0])


def keep_points(inp, keep):
    ids = set(inp.points.loc[keep, "point_id"])
    return replace(inp, points=inp.points[keep].reset_index(drop=True),
                   summers=inp.summers[inp.summers["point_id"].isin(ids)].reset_index(drop=True))


def drop_fires(inp, names):
    gone = set(inp.fires.loc[inp.fires["fire_name"].isin(names), "event_id"])
    if len(gone) != len(names):
        raise ValueError(f"expected fires {names}")
    out = keep_points(inp, ~inp.points["event_id"].isin(gone).to_numpy())
    return replace(out, control_ri=inp.control_ri[~inp.control_ri["event_id"].isin(gone)]
                   .reset_index(drop=True),
                   fires=inp.fires[~inp.fires["event_id"].isin(gone)].reset_index(drop=True))


def own_baseline(inp, con):
    """b: NBR(t) / NBR(pre) and NDVI(t) / NDVI(pre) where the index is observed."""
    raw = con.execute("""
        SELECT s.point_id, s.rel_year, s.nbr / k.baseline_nbr AS raw_nbr,
               s.ndvi / k.baseline_ndvi AS raw_ndvi
        FROM stg_point_summer AS s JOIN stg_point_screen AS k USING (point_id)
        WHERE k.keep AND s.period = 'post'
    """).df()

    def swap(df):
        d = df.merge(raw, on=["point_id", "rel_year"], how="left", validate="one_to_one")
        for i in ("nbr", "ndvi"):
            d[f"ri_{i}"] = d[f"raw_{i}"].where(d[f"ri_{i}"].notna())
        return d.drop(columns=["raw_nbr", "raw_ndvi"])
    return replace(inp, summers=swap(inp.summers), control_ri=swap(inp.control_ri))


def part_b_on(inp, con, pts, sub):
    """The warehouse build's control models (sql/intermediate_models.py:
    control weights, trends, recovery indexes) rerun on a subset of the kept
    points; returns the variant's post-fire summers, the control-summers
    behind the thresholds and the balance table. pts: every kept point; sub: the rows of it to use."""
    weights, _, balance = im.fit_control_weights(sub)
    summers = im.load_point_summers(con)
    summers = summers[summers["point_id"].isin(set(sub["point_id"]))]
    trends, _ = im.fit_control_trends(summers, weights)
    ri = im.point_year_ri(summers, trends)
    new = ri[ri["period"] == "post"][["point_id", "summer_year", "ri_nbr", "ri_ndvi"]]
    s = inp.summers.drop(columns=["ri_nbr", "ri_ndvi"]).merge(
        new, on=["point_id", "summer_year"], how="left", validate="one_to_one")
    c = (ri[ri["is_control"] & (ri["rel_year"] >= 1)]
         .merge(weights[["point_id", "weight"]], on="point_id", validate="many_to_one")
         .merge(pts[["point_id", "longitude", "latitude"]], on="point_id", validate="many_to_one"))
    c["veg_group"] = c["event_id"].map(inp.fires.set_index("event_id")["veg_group"])
    cxy = im.to_albers(c)
    c["block"] = im.block_ids(cxy["x"], cxy["y"], inp.block_size)
    cols = ["event_id", "veg_group", "point_id", "rel_year", "ri_nbr", "ri_ndvi", "weight",
            "longitude", "latitude", "block"]
    return s, c[cols].sort_values(["event_id", "point_id", "rel_year"]).reset_index(drop=True), balance


def controls_2_5km(inp, con):
    """c: the warehouse build's control models (sql/intermediate_models.py) on
    burned points and the controls at least INNER_KM from their fire's
    perimeter."""
    import geopandas as gpd
    pts = im.load_kept_points(con)
    ctrl = pts[pts["is_control"]]
    xy = im.to_albers(ctrl).set_index(ctrl.index)
    dist = distance_to_perimeter(xy, gpd.read_file(SAMPLING_AREAS, layer="perimeter"))
    keep = set(ctrl.loc[far_controls(dist).to_numpy(), "point_id"])
    sub = pts[~pts["is_control"] | pts["point_id"].isin(keep)].reset_index(drop=True)
    s, c, balance = part_b_on(inp, con, pts, sub)
    per_fire = (balance.groupby(["event_id", "fire_name"], as_index=False)
                .agg(n_controls=("n_controls", "first"), effective_n=("effective_n", "first"),
                     share_to_target=("share_to_target", "first"),
                     converged=("converged", "all"),
                     worst_std_diff=("std_diff_after", lambda s: s.abs().max())))
    per_fire["n_controls_all"] = per_fire["event_id"].map(ctrl.groupby("event_id").size())
    return replace(inp, summers=s, control_ri=c, info={"controls_2_5km": per_fire})


def read_listed_points(path=NDVI_POINTS_CSV):
    """The kept points analysis/ndvi_change_check.py lists (a corrected-minus-
    stored NDVI change over 0.10 in a baseline or status-deciding summer)."""
    if not Path(path).exists():
        raise SystemExit(f"{path} missing: run analysis/ndvi_change_check.py first")
    return set(pd.read_csv(path)["point_id"])


def without_listed_points(inp, con):
    """The listed points left out everywhere (a row added after the corrected
    warehouse was built): burned ones leave the sample, controls leave the
    weights, trends, recovery indexes and thresholds."""
    listed = read_listed_points()
    pts = im.load_kept_points(con)
    sub = pts[~pts["point_id"].isin(listed)].reset_index(drop=True)
    s, c, balance = part_b_on(inp, con, pts, sub)
    left = pts[pts["point_id"].isin(listed)]
    info = pd.DataFrame([{"listed_points": len(listed), "kept_points_left_out": len(left),
                          "burned_left_out": int((~left["is_control"]).sum()),
                          "controls_left_out": int(left["is_control"].sum()),
                          "smallest_effective_n": float(balance["effective_n"].min())}])
    out = replace(inp, summers=s, control_ri=c, info={"ndvi_points_left_out": info})
    return keep_points(out, ~out.points["point_id"].isin(listed).to_numpy())


def disturbance(inp, con):
    """i: censor flagged burned points and drop flagged controls' summers."""
    flags = con.execute("SELECT point_id, is_control, first_disturbance_year FROM "
                        "int_disturbance_flags WHERE first_disturbance_year IS NOT NULL").df()
    burned = flags[~flags["is_control"]].set_index("point_id")["first_disturbance_year"]
    controls = flags[flags["is_control"]].set_index("point_id")["first_disturbance_year"]
    s, p = censor_at_flags(inp.summers, inp.points, burned)
    kept = drop_flagged_control_summers(inp.control_ri, controls)
    return replace(inp, summers=s, points=p, control_ri=kept,
                   info={"disturbance_flags": pd.DataFrame([{
                       "flagged_burned_points": len(burned),
                       "flagged_control_points": len(controls),
                       "control_summers_removed": len(inp.control_ri) - len(kept),
                       "control_summers_before": len(inp.control_ri)}])})


def six_summer_pre_fire(con):
    """Kept points' pre-fire summers for check j. The frame carries nbr_raw,
    so NBR's inclusion (a value above 0) reads the original NBR (decision D8,
    docs/deviations.md). It carries no stored NDVI: NDVI's inclusion reads the
    corrected NDVI (a change made after the full rerun, once the NDVI screens
    had moved to the corrected NDVI; until then this query passed ndvi_stored
    as ndvi_raw)."""
    return con.execute("""
        SELECT s.point_id, s.rel_year, s.valid AND s.is_natural AS valid, s.nbr, s.nbr_raw, s.ndvi,
               k.baseline_nbr, k.baseline_ndvi
        FROM stg_point_summer AS s JOIN stg_point_screen AS k USING (point_id)
        WHERE k.keep AND s.rel_year BETWEEN -6 AND -1
    """).df()


def six_summer(inp, con):
    """j: RI6 for burned and control summers (module docstring)."""
    pre = six_summer_pre_fire(con)
    base = pre.drop_duplicates("point_id")[["point_id", "baseline_nbr", "baseline_ndvi"]]
    for i in ("nbr", "ndvi"):
        base = base.merge(six_summer_baselines(pre, i).rename(columns={"b6": f"b6_{i}"}),
                          on="point_id", how="left", validate="one_to_one")
    m = trend_means(con.execute("SELECT event_id, idx, rel_year, year_effect "
                                "FROM int_control_trend").df())
    m = m.pivot(index="event_id", columns="idx", values=["m6", "m3"])
    m.columns = [f"{a}_{b}" for a, b in m.columns]

    def convert(df):
        d = df.merge(base, on="point_id", how="left", validate="many_to_one")
        d = d.merge(m, left_on="event_id", right_index=True, how="left", validate="many_to_one")
        for i in ("nbr", "ndvi"):
            d[f"ri_{i}"] = ri6(d[f"ri_{i}"], d[f"baseline_{i}"], d[f"b6_{i}"], d[f"m6_{i}"],
                               d[f"m3_{i}"])
        return d[df.columns]
    return replace(inp, summers=convert(inp.summers), control_ri=convert(inp.control_ri))


# ------------------------------------------------------------ the pipeline

class VariantPoints(Points):
    """analysis/points4c.Points built from a variant's inputs instead of the marts."""

    def __init__(self, points, summers, idx, weights):
        self.df = points.reset_index(drop=True)
        self.n = len(self.df)
        self.code = pd.Series(np.arange(self.n), index=self.df["point_id"].to_numpy())
        self.veg = np.searchsorted(km.VEG_GROUPS, self.df["veg_group"].to_numpy())
        self.severity = self.df["severity_class"].to_numpy()
        self.older = (self.df["fire_group"] == "older").to_numpy()
        self.park = self.df["park_or_wilderness"].fillna(False).to_numpy(dtype=bool)
        self.area = self.df["area_weight"].to_numpy(dtype=float)
        post = summers[summers["rel_year"] >= 1]
        self.max_year = int(post["rel_year"].max())
        obs = post[post["valid"] & post["is_natural"]].sort_values(["point_id", "rel_year"])
        if obs[f"ri_{idx}"].isna().any():
            raise ValueError("an observed summer has no RI")
        last = lambda d: d.groupby("point_id")["rel_year"].max().reindex(self.df["point_id"])  # noqa: E731
        self.last_observed = last(obs).fillna(0).to_numpy(dtype=int)
        self.last_natural = last(post[post["is_natural"]]).fillna(0).to_numpy(dtype=int)
        self.obs_code = self.code[obs["point_id"]].to_numpy()
        self.obs_year = obs["rel_year"].to_numpy(dtype=int)
        self.obs_ri = obs[f"ri_{idx}"].to_numpy(dtype=float)
        self.set_ipcw(weights)


class IndexH4(h4.H4Data):
    """h4.H4Data with the variant's index for the year-15 threshold."""

    def __init__(self, pts, idx):
        super().__init__(pts)
        self.idx = idx

    def tau15(self, thresholds):
        t = thresholds[(thresholds["idx"] == self.idx) & (thresholds["bin"] == "11-15")]
        return pd.Series(self.fire).map(t.set_index("event_id")["tau_pooled"]).to_numpy(float)


def thresholds_for(inp, v):
    fires = inp.fires["event_id"].tolist()
    if v.thresholds == "common":
        return common_thresholds(inp.control_ri, v.idx, fires)
    other = "ndvi" if v.idx == "nbr" else "nbr"
    t = rm.binned_thresholds(inp.control_ri.assign(**{f"ri_{other}": np.nan}), fires)
    return t[t["idx"] == v.idx].reset_index(drop=True)


def recovery(inp, thresholds, idx):
    """sql/rules/recovery.sql on the variant's points, summers and thresholds."""
    con = duckdb.connect()
    con.register("rec_points", inp.points[["point_id", "event_id", "fire_group",
                                           "natural_end_reason"]])
    con.register("rec_summers", inp.summers.assign(idx=idx, ri=inp.summers[f"ri_{idx}"])
                 [["point_id", "event_id", "idx", "rel_year", "valid", "is_natural", "ri"]])
    con.register("rec_thresholds", thresholds.rename(columns={"tau_pooled": "tau"})
                 [["event_id", "idx", "bin", "tau"]])
    con.register("rec_bins", rm.year_bins_table())
    rm.run_rule(con, "recovery")
    out = con.execute("SELECT * FROM rec_result ORDER BY point_id").df()
    con.close()
    return out.drop(columns="idx")


def censoring_weights(inp, v):
    if v.weights == "saved":
        w = pd.read_parquet(RESULTS / "ipcw_weights.parquet")
        w = w[(w["idx"] == v.idx) & w["point_id"].isin(set(inp.points["point_id"]))]
        return w[["point_id", "rel_year", "weight"]]
    post = inp.summers[inp.summers["rel_year"] >= 1]
    ends = post.groupby("point_id").agg(
        last_year=("rel_year", "max"),
        last_natural=("rel_year", lambda r: r[post.loc[r.index, "is_natural"]].max()))
    pts = inp.points.merge(ends, left_on="point_id", right_index=True, how="left")
    pts["last_natural"] = pts["last_natural"].fillna(0).astype(int)
    pts = pts.rename(columns={"natural_end_reason": "censor_reason"})
    obs = post[post["valid"] & post["is_natural"]][["point_id", "rel_year", f"ri_{v.idx}"]]
    natural, _, _ = ipcw.weights_for(pts, obs, v.idx, ipcw.LAMBDA)
    return natural[["point_id", "rel_year", "weight"]]


def stage1_part(inp, pts, n_draws, family_draws, intervals):
    df = inp.points.assign(ri_y3=pts.ri_at(3), weight=pts.ipcw[:, 2])
    df = df[df["ri_y3"].notna()].reset_index(drop=True)
    if (df["weight"] <= 0).any():
        raise ValueError("a stage 1 point has no year-3 censoring weight")
    X, _, beta = stage1.fit_main(df)
    y, w, cl = df["ri_y3"].to_numpy(), df["weight"].to_numpy(), df["cluster_id"].to_numpy()
    cols = list(X.columns)
    res = {"n_points_stage1": len(df)}
    for term, key in (("sev4", "sev4"), ("dist_km", "dist")):
        out = wb.wcr_test(y, X.to_numpy(), cl, cols.index(term), weights=w,
                          n_draws=family_draws, seed=SEED)
        res[f"M1_{key}"], res[f"M1_{key}_p"] = out["beta"], out["p"]
    if intervals:
        res["M1_sev4_lo"], res["M1_sev4_hi"] = stage1.wcr_interval(
            y, X.to_numpy(), cl, cols.index("sev4"), w, n_draws=family_draws, seed=SEED)
    fire_cols = [c for c in cols if c.startswith("fire|")]
    effects = pd.DataFrame({"event_id": [c.split("|", 1)[1] for c in fire_cols],
                            "fire_effect": beta[fire_cols].to_numpy()})
    return res, effects


def stage2_part(inp, effects):
    fires = inp.fires.merge(effects, on="event_id", validate="one_to_one").sort_values(
        "event_id", ignore_index=True)
    X = stage2.design(fires)
    out = cr2.cr2(fires["fire_effect"].to_numpy(), X.to_numpy(), fires["cluster_id"].to_numpy())
    cols = list(X.columns)
    res = {}
    for term, key in (("rain_per10", "rain"), ("recent", "recent")):
        j = cols.index(term)
        res[f"M4_{key}"], res[f"M4_{key}_p"] = out["beta"][j], out["p"][j]
    return res


def km_headline(stat):
    """From a Kaplan-Meier statistic, for older fires and the upper bound: the
    share recovered by year 15 (M2_*) and the share not recovered by 2026
    (notrec2026_*), by vegetation group and severity 1 to 4 and all."""
    res = {}
    for veg in km.VEG_GROUPS:
        for sev in ("1", "2", "3", "4", "all"):
            res[f"M2_{veg}_{sev}"] = stat[f"F|older|upper|{veg}|{sev}|15"]
            res[f"notrec2026_{veg}_{sev}"] = stat[f"notrec2026|older|upper|{veg}|{sev}"]
    return res


def kept_counts(con):
    """Kept burned and control points of a warehouse."""
    rows = dict(con.execute("SELECT p.is_control, count(*) FROM stg_points AS p JOIN stg_point_screen AS k "
                            "USING (point_id) WHERE k.keep GROUP BY 1").fetchall())
    return {"n_kept_burned": int(rows.get(False, 0)), "n_kept_controls": int(rows.get(True, 0))}


def run_variant(v, n_draws=N_DRAWS, family_draws=None, intervals=True, return_inputs=False):
    """The main set for one variant (module docstring). family_draws: Webb
    draws for M1 and M3 (default n_draws)."""
    family_draws = family_draws or n_draws
    start = time.perf_counter()
    con = duckdb.connect(str(v.warehouse), read_only=True)
    inp = load_inputs(con)
    kept = kept_counts(con)
    if v.prepare is not None:
        inp = v.prepare(inp, con)
    con.close()
    thresholds = thresholds_for(inp, v)
    rec = recovery(inp, thresholds, v.idx)
    pts = VariantPoints(inp.points, inp.summers, v.idx, censoring_weights(inp, v))
    out = pts.outcomes(rec)
    res = {"check": v.check, "variant": v.name, "label": v.label, "idx": v.idx,
           "parts": " ".join(v.parts), "n_points": pts.n,
           "n_fires": inp.points["event_id"].nunique(),
           "n_clusters": inp.points["cluster_id"].nunique(),
           "n_draws": family_draws, "block_size_m": inp.block_size, **kept}
    if "M1" in v.parts or "M4" in v.parts:
        s1, effects = stage1_part(inp, pts, n_draws, family_draws, intervals)
        res.update(s1)
        if "M4" in v.parts:
            res.update(stage2_part(inp, effects))
    if "M2" in v.parts:
        res.update(km_headline(km.KMStatistic(pts)(out)))
    if "M3" in v.parts:
        d = IndexH4(pts, v.idx).build(out, thresholds, pts.ipcw, "upper")
        r = h4.test_h4(d, n_draws=family_draws, seed=SEED, interval=intervals)
        res.update({"M3_h4": r["estimate"], "M3_h4_p": r["p"], "n_points_h4": r["n_points"],
                    "M3_forest_share": r["forest_share"],
                    "M3_shrubland_share": r["shrubland_share"]})
        if intervals:
            res.update({"M3_h4_lo": r["ci_lo"], "M3_h4_hi": r["ci_hi"]})
    res["recovered_share"] = float(np.average(out["recovered"], weights=pts.area))
    res["seconds"] = time.perf_counter() - start
    kind = "common" if v.thresholds == "common" else "group_pool"
    inp.info["thresholds"] = threshold_table(thresholds, kind).assign(variant=v.name)
    return (res, inp) if return_inputs else res


def drop_by(column_rule):
    return lambda inp, con: keep_points(inp, column_rule(inp.points))


MAIN = Variant("main", "main", "main specification (NBR)")
VARIANTS = [
    MAIN,
    Variant("a", "ndvi", "NDVI recovery index", idx="ndvi"),
    Variant("b", "own_baseline", "own pre-fire baseline, no control adjustment",
            prepare=own_baseline, parts=("M2", "M3")),
    Variant("c", "controls_2_5km", "controls 2 to 5 km out only", prepare=controls_2_5km,
            weights="refit"),
    Variant("d", "reburn_dropped", "reburned points dropped",
            prepare=drop_by(lambda p: p["reburn_year"].isna().to_numpy())),
    Variant("e", "prior_fire_10_15", "earlier fire 10 to 15 years before dropped",
            prepare=drop_by(lambda p: ~prior_fire_10_15(p["ignition_year"], p["prev_fire_year"])
                            .to_numpy()),
            weights="refit"),
    Variant("g", "drop_low_nbr_fires", "without RICO, LA BREA and WALKER",
            prepare=lambda inp, con: drop_fires(inp, LOW_NBR_FIRES), weights="refit"),
    Variant("h", "screen_nbr005", "NBR screen 0.05",
            warehouse=ROOT / "data" / "warehouse_nbr005.duckdb", weights="refit"),
    Variant("h", "screen_nbr015", "NBR screen 0.15",
            warehouse=ROOT / "data" / "warehouse_nbr015.duckdb", weights="refit"),
    Variant("i", "disturbance_flags", "disturbance flags censored", prepare=disturbance,
            parts=("M1", "M2", "M3")),
    Variant("j", "six_summer_baseline", "six-summer baseline", prepare=six_summer,
            weights="refit"),
    Variant("k", "common_threshold", "one common threshold per bin", thresholds="common",
            parts=("M2", "M3"), draws=9999),
    # One row per robustness build (section 5.4 of the second-round written plan
    # and 5.6 of its amendment); the NBR screens of build 3 are the two h rows above.
    Variant("build 1", "era_consistent_cutoffs", "era-consistent cutoffs on the corrected scale",
            warehouse=ROOT / "data" / "warehouse_screens-translated.duckdb", weights="refit"),
    Variant("build 2", "registered_cutoffs_corrected", "registered cutoffs on the corrected scale",
            warehouse=ROOT / "data" / "warehouse_screens-registered.duckdb", weights="refit"),
    Variant("build 4", "nbr_uncorrected", "uncorrected NBR (NDVI corrected)",
            warehouse=ROOT / "data" / "warehouse_rawnbr.duckdb", weights="refit"),
    Variant("build 5", "block_2500", "block size held at 2,500 m",
            warehouse=ROOT / "data" / "warehouse_block2500.duckdb", weights="refit"),
    Variant("builds 6 and 10", "ndvi_stored",
            "NDVI index on stored NDVI (builds 6 and 10 are one build: with the index-level line as the "
            "main NBR, stored NDVI is also the previous method for both indices)", idx="ndvi",
            warehouse=ROOT / "data" / "warehouse_ndvistored.duckdb", weights="refit"),
    Variant("build 7", "corrections_forest_only", "corrections on forest fires only (NBR)",
            warehouse=ROOT / "data" / "warehouse_corrforest.duckdb", weights="refit"),
    Variant("build 7", "corrections_forest_only_ndvi", "corrections on forest fires only (NDVI index)",
            idx="ndvi", warehouse=ROOT / "data" / "warehouse_corrforest.duckdb", weights="refit"),
    Variant("build 8", "trend_cutoff_003", "control summers with raw NBR at or below 0.03 out of the trend fit",
            warehouse=ROOT / "data" / "warehouse_trend003.duckdb", weights="refit"),
    Variant("build 9", "trend_cutoff_005", "control summers with raw NBR at or below 0.05 out of the trend fit",
            warehouse=ROOT / "data" / "warehouse_trend005.duckdb", weights="refit"),
    Variant("a", "ndvi_without_large_changes",
            "NDVI index without the kept points whose corrected NDVI moved by more than 0.10 in a baseline or "
            "status-deciding summer (added Nov 16 after the build)", idx="ndvi",
            prepare=without_listed_points, weights="refit"),
]


# ------------------------------------------------------- copied rows (l)

def copied_rows():
    huber = pd.read_csv(RESULTS / "stage1_huber.csv").set_index("term")
    rows = [{"check": "l", "variant": "huber", "label": "Huber (unweighted), 4B", "idx": "nbr",
             "parts": "M1", "M1_sev4": huber.loc["sev4", "huber_unweighted"],
             "M1_dist": huber.loc["dist_km", "huber_unweighted"],
             "note": "coefficients only; RLM takes no weights"}]
    conley = pd.read_csv(RESULTS / "stage1_conley.csv")
    for mult, g in conley.groupby("multiple"):
        g = g.set_index("term")
        se = g.loc["sev4", "se_conley"]
        rows.append({"check": "l", "variant": f"conley_{mult:g}x",
                     "label": f"Conley SEs, {mult:g} x fade distance, 4B", "idx": "nbr",
                     "parts": "M1", "M1_sev4": g.loc["sev4", "beta"],
                     "M1_sev4_lo": g.loc["sev4", "beta"] - 1.959963984540054 * se,
                     "M1_sev4_hi": g.loc["sev4", "beta"] + 1.959963984540054 * se,
                     "M1_sev4_p": g.loc["sev4", "p_normal"], "M1_dist": g.loc["dist_km", "beta"],
                     "M1_dist_p": g.loc["dist_km", "p_normal"],
                     "note": f"normal p; cutoffs {g['cutoff_forest_m'].iloc[0]:.0f} m forest, "
                             f"{g['cutoff_shrubland_m'].iloc[0]:.0f} m shrubland"})
    ver = pd.read_csv(RESULTS / "h4_threshold_versions.csv")
    for name, label in (("single", "one threshold per fire, 4C"),
                        ("vegetation_blind", "vegetation-blind thresholds, 4C")):
        h = ver[(ver["version"] == name) & (ver["kind"] == "h4")].iloc[0]
        k = ver[(ver["version"] == name) & (ver["kind"] == "km_share_by_15")].set_index(
            ["veg_group", "severity"])["km_share_by_15"]
        rows.append({"check": "l", "variant": name, "label": label, "idx": "nbr",
                     "parts": "M2 M3", "M3_h4": h["estimate"], "M3_h4_p": h["p"],
                     "M3_forest_share": h["forest_share"], "M3_shrubland_share": h["shrubland_share"],
                     "n_points_h4": h["n_points"], "n_draws": int(h["n_draws"]),
                     **{f"M2_{veg}_{sev}": k[(veg, sev)] for veg in ("forest", "shrubland")
                        for sev in ("4", "all")},
                     "note": "H4 with 9,999 draws, no interval saved"})
    return rows


# ------------------------------------------------------- reburn, years 1-2

def reburn_targeting(con, inp, pts):
    """d: RI in years 1 and 2, later-reburned vs never-reburned points, as in
    analysis/management.targeting (treated + severity + fire dummies, area
    weights, WCR, 999 draws, by inference cluster), in the fires with at
    least one later-reburned point."""
    st = inp.points.set_index("point_id")
    treated, never_main, never_check = reburn_groups(st["natural_end_reason"].to_numpy(),
                                                     pts.last_natural, st["reburn_year"].to_numpy())
    fires = sorted(set(inp.points.loc[treated, "event_id"]))
    in_fires = inp.points["event_id"].isin(fires).to_numpy()
    rows = []
    for control, never in (("never_reburned_natural_to_2026", never_main),
                           ("no_reburn_record", never_check)):
        for year in (1, 2):
            ri = pts.ri_at(year)
            m = in_fires & (treated | never) & ~np.isnan(ri)
            d = inp.points[m]
            fire_d = pd.get_dummies(d["event_id"]).astype(float)
            X = np.column_stack([treated[m].astype(float),
                                 *[(pts.severity[m] == k).astype(float) for k in (2, 3, 4)],
                                 fire_d.to_numpy()])
            out = wb.wcr_test(ri[m], X, d["cluster_id"].to_numpy(), 0, weights=pts.area[m],
                              n_draws=N_DRAWS, seed=SEED)
            a, t = pts.area[m], treated[m]
            rows.append({"control": control, "rel_year": year,
                         "reburned_minus_never": out["beta"], "se_cr1": out["se"],
                         "p_wcr": out["p"], "n_draws": N_DRAWS, "n_reburned": int(t.sum()),
                         "n_never": int((~t).sum()), "fires": d["event_id"].nunique(),
                         "clusters": d["cluster_id"].nunique(),
                         "raw_mean_reburned": (a[t] * ri[m][t]).sum() / a[t].sum(),
                         "raw_mean_never": (a[~t] * ri[m][~t]).sum() / a[~t].sum()})
    return pd.DataFrame(rows)


def main():
    path = RESULTS / "robustness.csv"
    # Every variant's warehouse must exist: rows are never carried over from an
    # older robustness.csv (a fix after an audit of the code), so a build that is
    # missing stops the run before anything is computed.
    missing = [v for v in VARIANTS if not v.warehouse.exists()]
    if missing:
        raise SystemExit("missing warehouse(s), build them with run_sql.py first: "
                         + ", ".join(f"{v.name} ({v.warehouse.name})" for v in missing))
    rows, extra, thresholds = [], {}, []
    for v in VARIANTS:
        res, inp = run_variant(v, family_draws=v.draws, return_inputs=True)
        rows.append(res)
        thresholds.append(inp.info.pop("thresholds"))
        extra.update(inp.info)
        shown = {k: (round(x, 4) if isinstance(x, float) else x) for k, x in res.items()
                 if k.startswith(("M", "n_"))}
        print(f"{v.check} {v.name}: {res['seconds']:.0f} s {shown}", flush=True)
    rows.extend(copied_rows())
    table = pd.DataFrame(rows)
    order_names = [v.name for v in VARIANTS] + [r["variant"] for r in copied_rows()]
    table = table.iloc[np.argsort([order_names.index(n) for n in table["variant"]], kind="stable")]
    first = ["check", "variant", "label", "idx", "parts"]
    order = first + sorted(c for c in table.columns if c.startswith("M")) + \
        [c for c in table.columns if c not in first and not c.startswith("M")]
    RESULTS.mkdir(parents=True, exist_ok=True)
    table[order].to_csv(path, index=False)
    pd.concat(thresholds, ignore_index=True)[["variant", "kind", "idx", "veg_group", "bin", "tau"]] \
        .to_csv(RESULTS / "robustness_thresholds.csv", index=False)
    if "controls_2_5km" in extra:
        extra["controls_2_5km"].to_csv(RESULTS / "robustness_controls_2_5km.csv", index=False)
    if "disturbance_flags" in extra:
        extra["disturbance_flags"].to_csv(RESULTS / "robustness_disturbance_flags.csv", index=False)
    if "ndvi_points_left_out" in extra:
        extra["ndvi_points_left_out"].to_csv(RESULTS / "robustness_ndvi_points_left_out.csv", index=False)

    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    inp = load_inputs(con)
    pts = VariantPoints(inp.points, inp.summers, "nbr", censoring_weights(inp, MAIN))
    target = reburn_targeting(con, inp, pts)
    con.close()
    target.to_csv(RESULTS / "robustness_reburn_targeting.csv", index=False)
    print(target.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
