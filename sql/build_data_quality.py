"""Write docs/data_quality.md from the warehouse.

run_sql.py runs this last, after every SQL test passes, so the numbers in the
report always match the tables. Edit this script, not the report.

Shares of points are plain counts (no area weights): this report describes
the sample and the pipeline, not burned area.

Usage: .venv/bin/python sql/build_data_quality.py
"""
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
OUT = ROOT / "docs" / "data_quality.md"
LAYERS = [("raw_", "Raw"), ("stg_", "Staging"), ("int_", "Intermediate"), ("mart_", "Marts")]
SMALL_BIN = 30   # fire-bins with fewer controls than this are listed


def pct(df, *cols, digits=1):
    """Format shares (0 to 1) as percents; blank where missing."""
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{100 * v:.{digits}f}%")
    return out


def num(df, *cols, digits=3):
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    return out


def md(df):
    """A markdown table; whole numbers get thousands separators."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_integer_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
        elif pd.api.types.is_float_dtype(out[c]) and out[c].dropna().apply(float.is_integer).all():
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    return out.to_markdown(index=False, disable_numparse=True)


def section(title, text, *tables):
    parts = [f"## {title}", text.strip()]
    parts += [md(t) if isinstance(t, pd.DataFrame) else t for t in tables]
    return "\n\n".join(parts)


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    q = lambda sql: con.execute(sql).df()
    data_end = con.execute("SELECT max(summer_year) FROM stg_point_summer").fetchone()[0]
    out = [f"# Data quality report\n\nWritten by `sql/build_data_quality.py` from "
           f"`data/warehouse.duckdb`; `run_sql.py` rebuilds it "
           f"after every SQL test passes. Do not edit by hand. The last summer in the data is "
           f"{data_end}. Shares of points are plain counts, not area-weighted."]

    # ---------------------------------------------------------------- rows
    tables = q("SELECT table_name FROM duckdb_tables() ORDER BY table_name")["table_name"]
    rows = []
    for prefix, layer in LAYERS:
        for t in tables[tables.str.startswith(prefix)]:
            rows.append({"layer": layer, "table": t,
                         "rows": con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]})
    out.append(section("Rows at each layer", "Every table in the warehouse.", pd.DataFrame(rows)))

    # --------------------------------------------------------------- drops
    points = q("""
        SELECT p.point_id, p.event_id, f.fire_name, f.fire_group, f.veg_group,
               CASE WHEN p.is_control THEN 'control' ELSE 'burned' END AS point_type,
               coalesce(k.drop_reason, 'kept') AS reason
        FROM stg_points AS p
        JOIN stg_point_screen AS k USING (point_id)
        JOIN stg_fires AS f USING (event_id)
    """)
    reasons = sorted(r for r in points["reason"].unique() if r != "kept")
    overall = (points.pivot_table(index="reason", columns="point_type", values="point_id",
                                  aggfunc="count", fill_value=0)
               .reindex(["kept"] + reasons).reset_index())
    for t in ("burned", "control"):
        overall[f"{t} share"] = overall[t] / overall[t].sum()
    overall = pct(overall[["reason", "burned", "burned share", "control", "control share"]],
                  "burned share", "control share")

    def drops_by(keys, point_type):
        d = points[points["point_type"] == point_type]
        t = d.pivot_table(index=keys, columns="reason", values="point_id", aggfunc="count",
                          fill_value=0).reindex(columns=["kept"] + reasons, fill_value=0)
        t.insert(0, "sampled", t.sum(axis=1))
        t.insert(2, "dropped share", 1 - t["kept"] / t["sampled"])
        return pct(t.reset_index(), "dropped share")

    out.append(section(
        "Points dropped, and why",
        "Each point gets the first screen it fails (stg_point_screen). A point dropped from "
        "one index is dropped from both. Reasons: `baseline_incomplete` (fewer than 3 valid "
        "baseline summers), `baseline_nonpositive_*` (a baseline summer at or below 0), "
        "`low_nbr` / `low_ndvi` (6-summer pre-fire mean NBR below 0.1 or NDVI below 0.2), "
        "`developed_or_farm` (NLCD 21 to 24, 81, 82), `private_forest` (a forest-fire point "
        "outside the public land ownership layer: the rule the sampling areas used, applied "
        "to the points after the review of the built data).",
        overall,
        "**By vegetation group and fire group, burned points**", drops_by(["fire_group", "veg_group"], "burned"),
        "**By vegetation group and fire group, control points**", drops_by(["fire_group", "veg_group"], "control"),
        "**By fire, burned points**", drops_by(["fire_group", "veg_group", "fire_name"], "burned"),
        "**By fire, control points**", drops_by(["fire_group", "veg_group", "fire_name"], "control")))

    # ------------------------------------------------ screening summers
    screening = q("""
        SELECT k.n_valid_pre6 AS valid_screening_summers,
               count(*) FILTER (WHERE NOT p.is_control) AS kept_burned,
               count(*) FILTER (WHERE p.is_control) AS kept_controls
        FROM stg_points AS p JOIN stg_point_screen AS k USING (point_id)
        WHERE k.keep
        GROUP BY ALL ORDER BY ALL
    """)
    screening["share"] = (screening["kept_burned"] + screening["kept_controls"]) / (
        screening["kept_burned"].sum() + screening["kept_controls"].sum())
    out.append(section(
        "Valid summers behind the screening means",
        "The 6-summer screening means (years -6 to -1) use the valid summers among the 6; a "
        "kept point always has its 3 baseline summers valid, so 3 to 6 count.",
        pct(screening, "share")))

    # ------------------------------------------------------------ ownership
    owners = q("""
        SELECT f.veg_group AS fire_veg_group, p.owner_group,
               count(*) FILTER (WHERE NOT p.is_control) AS kept_burned,
               count(*) FILTER (WHERE p.is_control) AS kept_controls
        FROM stg_points AS p
        JOIN stg_point_screen AS k USING (point_id)
        JOIN stg_fires AS f USING (event_id)
        WHERE k.keep
        GROUP BY ALL ORDER BY ALL
    """)
    for c in ("kept_burned", "kept_controls"):
        owners[f"{c} share"] = owners[c] / owners.groupby("fire_veg_group")[c].transform("sum")
    owners = owners[["fire_veg_group", "owner_group", "kept_burned", "kept_burned share",
                     "kept_controls", "kept_controls share"]]
    nonprofit = con.execute("""
        SELECT count(*) FROM stg_points AS p
        JOIN stg_point_screen AS k USING (point_id)
        JOIN raw_point_ownership AS o USING (point_id)
        WHERE k.keep AND p.veg_group = 'forest'
          AND o.owner_group_raw = 'Non-Profit Conservancies and Trusts'
    """).fetchone()[0]
    out.append(section(
        "Land ownership of kept points",
        "From the CAL FIRE public land ownership layer (extract/point_ownership.py; added "
        "after the review of the built data). `private` is land outside the layer plus "
        "non-profit conservancies and trusts. Building the sampling areas removed land "
        "outside the layer from forest fires only, so the "
        f"{nonprofit:,} private points kept in forest fires are all on non-profit land. Shares "
        "are within each fire vegetation group.",
        pct(owners, "kept_burned share", "kept_controls share")))

    # -------------------------------------------------- sampling-area removals
    areas = q("""
        SELECT fire_group, veg_group, fire_name, perimeter_ha, prior_fire_share,
               private_share_in_perimeter, ring_ha_before_removals, ring_ha_after_removals
        FROM raw_sampling_area_summary ORDER BY fire_group, veg_group, fire_name
    """)
    areas["ring_removed_share"] = 1 - areas["ring_ha_after_removals"] / areas["ring_ha_before_removals"]
    areas = areas.drop(columns=["ring_ha_before_removals", "ring_ha_after_removals"])
    areas["perimeter_ha"] = areas["perimeter_ha"].round().astype("int64")
    out.append(section(
        "Area removed before sampling",
        "`prior_fire_share`: share of the perimeter removed by the 10-year prior-fire rule. "
        "`private_share_in_perimeter`: share of the perimeter on private land, removed in "
        "forest fires. `ring_removed_share`: share of the 1 to 5 km control ring removed "
        "(recent burns, private land in forest fires).",
        pct(areas, "prior_fire_share", "private_share_in_perimeter", "ring_removed_share")))

    # ------------------------------------------------------------ controls
    ctrl = q("""
        WITH kept AS (
            SELECT p.event_id, count(*) FILTER (WHERE p.is_control) AS sampled,
                   count(*) FILTER (WHERE p.is_control AND k.keep) AS kept
            FROM stg_points AS p JOIN stg_point_screen AS k USING (point_id)
            GROUP BY p.event_id
        ), ess AS (
            SELECT event_id, any_value(effective_n) AS effective_n,
                   any_value(share_to_target) AS share_to_target
            FROM int_balance GROUP BY event_id
        )
        SELECT f.fire_group, f.veg_group, f.fire_name, kept.sampled, kept.kept,
               ess.effective_n, ess.share_to_target
        FROM stg_fires AS f JOIN kept USING (event_id) JOIN ess USING (event_id)
        ORDER BY f.fire_group, f.veg_group, f.fire_name
    """)
    by_group = (ctrl.groupby(["fire_group", "veg_group"], as_index=False)
                .agg(fires=("fire_name", "count"), kept=("kept", "sum"),
                     min_kept=("kept", "min"), median_effective_n=("effective_n", "median"),
                     min_effective_n=("effective_n", "min")))
    total = pd.DataFrame([{"fire_group": "all", "veg_group": "", "fires": len(ctrl),
                           "kept": ctrl["kept"].sum(), "min_kept": ctrl["kept"].min(),
                           "median_effective_n": ctrl["effective_n"].median(),
                           "min_effective_n": ctrl["effective_n"].min()}])
    by_group = pd.concat([by_group, total], ignore_index=True)
    out.append(section(
        "Control points per fire and fire group",
        "Kept controls and the effective number of controls, (sum w)^2 / sum w^2, from the "
        "entropy-balancing weights (at least 100 required). `share_to_target` below 1 marks "
        "the fires whose balance target was moved toward their controls to reach 100.",
        num(by_group, "median_effective_n", "min_effective_n", digits=1),
        num(ctrl, "effective_n", digits=1).pipe(num, "share_to_target", digits=3)))

    # ------------------------------------- controls inside other perimeters
    con.execute("LOAD spatial")
    overlap = q(f"""
        WITH perimeters AS (
            SELECT g.event_id, g.geom, f.fire_name, f.ignition_date
            FROM ST_Read('{ROOT / "data" / "interim" / "sampling_areas.gpkg"}', layer = 'perimeter') AS g
            JOIN stg_fires AS f USING (event_id)
        ),
        controls AS (
            SELECT p.point_id, p.fire_name, p.ignition_date, p.last_natural_summer, k.keep,
                   ST_Transform(ST_Point(p.longitude, p.latitude), 'EPSG:4326', 'EPSG:3310',
                                always_xy := true) AS geom
            FROM stg_points AS p JOIN stg_point_screen AS k USING (point_id)
            WHERE p.is_control
        )
        SELECT c.fire_name AS control_of, g.fire_name AS inside_perimeter_of,
               CASE WHEN g.ignition_date > c.ignition_date THEN 'later' ELSE 'earlier' END
                   AS that_fire_is,
               round(date_diff('day', c.ignition_date, g.ignition_date) / 365.25, 1)
                   AS years_apart,
               count(*) AS controls, count(*) FILTER (WHERE c.keep) AS kept,
               count(*) FILTER (WHERE g.ignition_date > c.ignition_date
                                  AND c.last_natural_summer <= year(g.ignition_date)
                                      - CASE WHEN g.ignition_date <= make_date(year(g.ignition_date), 8, 31)
                                             THEN 1 ELSE 0 END) AS record_ended_by_it
        FROM controls AS c
        JOIN perimeters AS g ON ST_Intersects(g.geom, c.geom)
        GROUP BY ALL
        ORDER BY controls DESC
    """)
    out.append(section(
        "Control points inside another study fire's perimeter",
        f"{overlap['controls'].sum():,} controls ({overlap['kept'].sum():,} kept) lie inside a "
        "different study fire's perimeter; none lies inside its own. The sampling-area step "
        "(extract/prepare_sampling_areas.py) reported these overlapping pairs and changed no "
        "geometry. Inside an earlier fire: it burned more "
        "than 10 years before, which the ring rule allows. Inside a later fire: the control "
        "stays in the trend until that fire ends its natural record (`record_ended_by_it`; "
        "by the date rule of stg_points, an event on or before August 31 of a year ends the "
        "record after the previous summer, a later one after that year's summer), then "
        "drops out. The SQL test controls_outside_perimeters checks both.", overlap))

    # ------------------------------------------------- natural record ends
    ends = q(f"""
        SELECT f.fire_group,
               CASE WHEN p.is_control THEN 'control' ELSE 'burned' END AS point_type,
               count(*) AS kept_points,
               avg((p.censor_reason = 'reburn' AND p.last_natural_summer < {data_end})::int)
                   AS ended_by_reburn,
               avg((p.censor_reason = 'management' AND p.last_natural_summer < {data_end})::int)
                   AS ended_by_management,
               -- An event after ignition that leaves the record whole: it would
               -- end it at or after the last summer (set after the review of the built data).
               count(*) FILTER (WHERE p.censor_reason = 'none'
                                  AND (p.reburn_date > p.ignition_date
                                       OR (p.reburn_date IS NULL AND p.reburn_year IS NOT NULL)
                                       OR p.mgmt_date > p.ignition_date
                                       OR (p.mgmt_date IS NULL AND p.mgmt_year IS NOT NULL)))
                   AS event_after_last_summer
        FROM stg_points AS p
        JOIN stg_point_screen AS k USING (point_id)
        JOIN stg_fires AS f USING (event_id)
        WHERE k.keep
        GROUP BY ALL ORDER BY ALL
    """)
    before = con.execute("""
        SELECT count(*), count(*) FILTER (WHERE k.keep)
        FROM stg_points AS p JOIN stg_point_screen AS k USING (point_id)
        WHERE p.reburn_date <= p.ignition_date OR p.mgmt_date <= p.ignition_date
    """).fetchone()
    out.append(section(
        "Natural records ended by reburn or management",
        f"Kept points whose natural record ends before the last summer ({data_end}). When a "
        "reburn and a management event end it in the same summer, the earlier date wins and "
        "ties count as management. `event_after_last_summer`: an event that would end the "
        f"record only after the {data_end} summer; the record is whole, so stg_points gives "
        "censor_reason `none` and the recovery rule end_of_data (set after the review of "
        "the built data). Events dated on or before the fire's ignition date are ignored "
        f"(set after the same review): {before[0]:,} "
        f"sampled point(s), {before[1]:,} of them kept.",
        pct(ends, "ended_by_reburn", "ended_by_management")))

    # ----------------------------------------------------------------- gaps
    gaps = q("""
        SELECT s.summer_year, f.fire_group, f.fire_name, NOT s.valid AS gap
        FROM stg_point_summer AS s
        JOIN stg_points AS p USING (point_id)
        JOIN stg_point_screen AS k USING (point_id)
        JOIN stg_fires AS f USING (event_id)
        WHERE k.keep AND s.is_natural AND s.period IN ('pretrend', 'baseline', 'post')
    """)
    by_year = gaps.pivot_table(index="summer_year", columns="fire_group", values="gap",
                               aggfunc="mean")
    by_year.insert(0, "all", gaps.groupby("summer_year")["gap"].mean())
    by_year.insert(0, "summers", gaps.groupby("summer_year")["gap"].size())
    by_year = by_year.reset_index()
    by_fire = (gaps.groupby(["fire_group", "fire_name"], as_index=False)
               .agg(summers=("gap", "size"), gap_share=("gap", "mean")))
    by_group = (gaps.groupby("fire_group", as_index=False)
                .agg(summers=("gap", "size"), gap_share=("gap", "mean")))
    out.append(section(
        "Gap summers (fewer than 3 clear scenes)",
        "Share of kept points' natural summers in the pre-trend, baseline and post-fire "
        "periods with fewer than 3 clear scenes. Gaps are skipped, never filled. Many come "
        "from smoke, so they aren't random.",
        pct(by_group, "gap_share"),
        "**By summer**", pct(by_year, "all", "older", "recent"),
        "**By fire**", pct(by_fire, "gap_share")))
    del gaps

    # ----------------------------------------------- trend control-years <= 0
    trend_drops = q("""
        SELECT f.fire_group, f.fire_name, count(*) AS control_summers,
               count(*) FILTER (WHERE s.nbr <= 0)  AS nbr_at_or_below_0,
               count(*) FILTER (WHERE s.ndvi <= 0) AS ndvi_at_or_below_0
        FROM stg_point_summer AS s
        JOIN stg_points AS p USING (point_id)
        JOIN stg_point_screen AS k USING (point_id)
        JOIN stg_fires AS f USING (event_id)
        WHERE k.keep AND p.is_control AND s.valid AND s.is_natural
          AND s.period IN ('pretrend', 'baseline', 'post')
        GROUP BY ALL ORDER BY ALL
    """)
    trend_drops["nbr_share"] = trend_drops["nbr_at_or_below_0"] / trend_drops["control_summers"]
    total = trend_drops[["control_summers", "nbr_at_or_below_0", "ndvi_at_or_below_0"]].sum()
    shown = trend_drops[(trend_drops["nbr_at_or_below_0"] > 0) | (trend_drops["ndvi_at_or_below_0"] > 0)]
    out.append(section(
        "Control-years left out of the control trend (index at or below 0)",
        f"Kept controls' valid, natural summers can't be logged when the index is at or "
        f"below 0, so they are left out of that index's trend fit. In all, "
        f"{total['nbr_at_or_below_0']:,} of {total['control_summers']:,} control-summers "
        f"({total['nbr_at_or_below_0'] / total['control_summers']:.2%}) for NBR and "
        f"{total['ndvi_at_or_below_0']:,} for NDVI. Fires with any:",
        pct(shown, "nbr_share", digits=2)))

    # ------------------------------------------------------------ thresholds
    thr = q("SELECT t.*, f.fire_name FROM int_thresholds_binned AS t JOIN stg_fires AS f USING (event_id)")
    single = q("""SELECT idx, veg_group, median(tau_hat_f) AS single_median
                  FROM int_thresholds GROUP BY ALL""")
    summary = (thr.groupby(["idx", "bin", "veg_group"], sort=False, as_index=False)
               .agg(fires=("event_id", "count"), median_tau_f=("tau_f", "median"),
                    median_tau_pooled=("tau_pooled", "median"), tau_pool=("tau_pool", "first"),
                    sigma2_between=("sigma2_between", "first"), min_w_f=("w_f", "min"),
                    max_w_f=("w_f", "max"), min_controls=("n_controls", "min"))
               .merge(single, on=["idx", "veg_group"]))
    order = {"1-5": 0, "6-10": 1, "11-15": 2, "16+": 3}
    summary = summary.sort_values(["idx", "bin", "veg_group"],
                                  key=lambda s: s.map(order) if s.name == "bin" else s)
    small = (thr[thr["n_controls"] < SMALL_BIN]
             .sort_values(["idx", "n_controls"])[["idx", "bin", "fire_name", "n_controls",
                                                  "n_control_years", "tau_f", "w_f", "tau_pooled"]])
    out.append(section(
        "Thresholds by years-since-fire bin",
        "Per bin: each fire's weighted 10th percentile of control RI (tau_f), partially "
        "pooled toward its vegetation group's pool in that bin (tau_pool, the weighted 10th "
        "percentile of the group's control RI; decided after the methods check of the "
        "warehouse build). "
        "`sigma2_between` is one value per bin, from each fire's distance to its group's mean "
        "tau_f (n - 2). `single_median` is the median of the one pooled threshold per fire "
        "from sql/intermediate_models.py (int_thresholds, pooled the same way), kept as the "
        "comparison. A fire with no "
        "control-summers in a bin has no row for it (recent fires stop at 6-10).",
        num(summary, "median_tau_f", "median_tau_pooled", "tau_pool", "min_w_f", "max_w_f",
            "single_median").pipe(num, "sigma2_between", digits=5),
        f"**Fire-bins with fewer than {SMALL_BIN} controls**",
        num(small, "tau_f", "w_f", "tau_pooled") if len(small) else "None."))

    # ------------------------------------------------------ recovery outcomes
    rec = q("""
        SELECT r.idx, p.severity_class, p.severity_label, f.fire_group, f.fire_name,
               r.recovered, r.year15_status, m.ri_y3_nbr IS NULL AS no_y3,
               coalesce(r.recovered AND r.recovery_lower = r.recovery_upper, false) AS exact,
               coalesce(r.recovered AND r.recovery_lower < r.recovery_upper, false) AS interval,
               coalesce(r.censor_reason = 'end_of_data', false) AS right_end_of_data,
               coalesce(r.censor_reason = 'reburn', false)      AS right_reburn,
               coalesce(r.censor_reason = 'management', false)  AS right_management,
               coalesce(r.censor_reason = 'gap', false)         AS right_gap
        FROM int_recovery AS r
        JOIN stg_points AS p USING (point_id)
        JOIN stg_fires AS f USING (event_id)
        JOIN mart_point_recovery AS m USING (point_id)
    """)
    shares = ["exact", "interval", "right_end_of_data", "right_reburn", "right_management",
              "right_gap"]

    def outcome(keys, data=rec):
        t = data.groupby(keys, as_index=False).agg(points=("recovered", "size"),
                                                   **{c: (c, "mean") for c in shares})
        return pct(t, *shares)

    nbr = rec[rec["idx"] == "nbr"]
    by_fire = (nbr.groupby(["fire_group", "fire_name"], as_index=False)
               .agg(points=("recovered", "size"), no_observed_y3=("no_y3", "mean"),
                    **{c: (c, "mean") for c in shares}))
    out.append(section(
        "Recovery outcomes and censoring",
        "Kept burned points. Recovery is ruled out in an observed summer below its "
        "threshold or followed by an observed summer below its own, and in a gap summer only "
        "when the next observed summer is below its threshold; E is the earliest summer "
        "where it isn't (set after the review of the built data). `exact`: recovered with a "
        "known year (E is the "
        "recovery year). `interval`: recovered between E, a gap summer, and the recovery "
        "year. `right_*`: not recovered, right-censored at E - 1, by reason: `gap` when E is "
        "a gap summer, else whatever ended the natural record, else end_of_data. Rows of "
        "each table sum to 100%.",
        "**By index and severity**", outcome(["idx", "severity_class", "severity_label"]),
        "**By index and fire group**", outcome(["idx", "fire_group"]),
        "**By fire (NBR)**, with the share of points with no observed year-3 summer",
        pct(by_fire, "no_observed_y3", *shares)))

    y15 = (rec[rec["fire_group"] == "older"]
           .pivot_table(index="year15_status", columns="idx", values="recovered", aggfunc="size",
                        fill_value=0).reset_index())
    out.append(section(
        "Year-15 status, older fires",
        "Points of recent fires are all `too_recent`. `spans_15`: the recovery interval "
        "[E, R] has E <= 15 < R. `censored_before_15`: not recovered and censored before "
        "year 15, by reburn, management or a gap (or rarely at the end of the data, when no "
        "summer after year 15 is observed).", y15))

    # ----------------------------------------------- no observed year 3
    y3 = q("""
        SELECT f.fire_group,
               count(*) AS burned_points,
               avg((m.ri_y3_nbr IS NULL)::int) AS no_observed_y3,
               avg((m.ri_y3_nbr IS NULL AND s.is_natural AND NOT s.valid)::int) AS gap_in_y3,
               avg((m.ri_y3_nbr IS NULL AND NOT s.is_natural)::int) AS record_ended_before_y3
        FROM mart_point_recovery AS m
        JOIN stg_fires AS f USING (event_id)
        JOIN stg_point_summer AS s ON s.point_id = m.point_id AND s.rel_year = 3
        GROUP BY ROLLUP (f.fire_group) ORDER BY f.fire_group NULLS LAST
    """).fillna({"fire_group": "all"})
    out.append(section(
        "Burned points with no observed year-3 summer",
        "Year 3 is unobserved when it is a gap or comes after the natural record ended.",
        pct(y3, "no_observed_y3", "gap_in_y3", "record_ended_before_y3")))

    # ------------------------------------------------------ disturbance flags
    dist = q("""
        SELECT f.fire_group, f.veg_group,
               CASE WHEN d.is_control THEN 'control' ELSE 'burned' END AS point_type,
               count(*) AS kept_points,
               avg((d.first_disturbance_year IS NOT NULL)::int) AS flagged,
               median(d.first_disturbance_year) AS median_flag_year
        FROM int_disturbance_flags AS d JOIN stg_fires AS f USING (event_id)
        GROUP BY GROUPING SETS ((point_type), (f.fire_group, f.veg_group, point_type))
        ORDER BY f.fire_group NULLS FIRST, f.veg_group, point_type
    """).fillna({"fire_group": "all", "veg_group": ""})
    out.append(section(
        "Disturbance flags (robustness input only)",
        "Kept points flagged after year 2 for an NBR recovery-index drop of at least 0.2 that "
        "stays down the next observed summer while the fire's control trend moves less than "
        "0.05. The main marts don't censor on it.",
        num(pct(dist, "flagged"), "median_flag_year", digits=1)))

    # --------------------------------------- one threshold per fire instead
    change = q("""
        SELECT b.idx, f.fire_group,
               count(*) AS burned_points,
               count(*) FILTER (WHERE b.recovered AND NOT s.recovered) AS recovered_binned_only,
               count(*) FILTER (WHERE NOT b.recovered AND s.recovered) AS recovered_single_only,
               count(*) FILTER (WHERE b.recovered AND s.recovered
                                  AND b.recovery_upper <> s.recovery_upper) AS both_other_year,
               count(*) FILTER (WHERE b.year15_status <> s.year15_status) AS year15_status_changed
        FROM int_recovery AS b
        JOIN int_recovery_single AS s USING (point_id, idx)
        JOIN stg_points AS p USING (point_id)
        JOIN stg_fires AS f USING (event_id)
        GROUP BY GROUPING SETS ((b.idx), (b.idx, f.fire_group))
        ORDER BY b.idx, f.fire_group NULLS FIRST
    """).fillna({"fire_group": "all"})
    change["changed_status"] = change["recovered_binned_only"] + change["recovered_single_only"]
    change["changed_share"] = change["changed_status"] / change["burned_points"]
    out.append(section(
        "Recovery under one threshold per fire (comparison)",
        "The same 2-summer rule run against the single pooled threshold per fire from "
        "sql/intermediate_models.py (int_thresholds) in every year instead of the binned "
        "thresholds. "
        "`changed_status`: recovered under one version and not the other.",
        pct(change, "changed_share")))

    con.close()
    OUT.write_text("\n\n".join(out) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
