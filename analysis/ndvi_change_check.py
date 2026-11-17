"""How far the corrected NDVI moved from the stored NDVI, and where: a check
Christian asked for on Nov 16, 2026, after the corrected warehouse was built.
It changes nothing; it describes, and it produces the list of points behind
one robustness row added the same day (the NDVI results with those points
left out).

Population: kept points, summers through 2012 (the corrected NDVI equals the
stored one from 2013 on), every point-summer with both values. Corrected is
the main build's NDVI: candidate 1's pooled band lines, clipped to -1 to 1.

Tables:
  distribution          percentiles of corrected minus stored
  by_side, by_group_side, by_mix, by_fire
                        how many point-summers and points changed by more
                        than 0.10 and by more than 0.15 (absolute change), by
                        burned or control, vegetation group, satellite mix
                        (Landsat 5 only, 7 only or both, from the stored clear
                        counts) and fire
  by_red_bin            the same against the summer's median raw red
                        reflectance over its clear Landsat 5 and 7 scenes:
                        under 0.015, 0.015 to 0.02, 0.02 to 0.03, 0.03 and over
  where                 how many of the large changes fall in a baseline
                        summer (years -3 to -1) or in a summer that decides a
                        burned point's status: the year-3 summer (ri_y3 against
                        its threshold), or a post-fire summer the recovery rule
                        reads before the year-15 status is settled (up to the
                        summer confirming first passage for a recovered point,
                        every observed post-fire summer through year 16
                        otherwise). No summer through 2012 is later than year
                        10, so none is year 15 itself.
  status_crosscheck     burned points with such a change against the others:
                        how often the year-15 and year-3 NDVI status differ
                        between the main build and the stored-NDVI build
  points_large_change   the kept points with a change over 0.10 in a baseline
                        or deciding summer

Run from the project folder:
    .venv/bin/python -I analysis/ndvi_change_check.py
Writes data/results_v2/ndvi_change_check/.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import manifest  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
STORED_BUILD = ROOT / "data" / "warehouse_ndvistored.duckdb"
SCENES = ROOT / "data" / "raw" / "scenes"
OUT = ROOT / "data" / "results_v2" / "ndvi_change_check"
POINTS_CSV = OUT / "points_large_change.csv"
LAST_SUMMER = 2012
LARGE, VERY_LARGE = 0.10, 0.15
LAST_RULE_YEAR = 16
RED_EDGES = [-np.inf, 0.015, 0.02, 0.03, np.inf]
RED_LABELS = ["under 0.015", "0.015 to 0.02", "0.02 to 0.03", "0.03 and over"]
LABEL = "added on 2026-11-16 after the corrected warehouse was built; descriptive, decides nothing"


def flag_summers(frame):
    """Marks each point-summer: baseline (years -3 to -1), year3 (a burned
    point's observed summer 3 years after fire), read_by_rule (a burned point's
    observed post-fire summer the recovery rule reads before the year-15
    status is settled), first_passage (the recovery summer or the summer
    confirming it) and deciding (any of the first three). Observed means
    valid and natural. frame: point_id, is_control, period, rel_year, valid,
    is_natural, recovered_ndvi, r_year, confirm_year."""
    f = frame.copy()
    rel = pd.to_numeric(f["rel_year"], errors="coerce").to_numpy(dtype=float)       # NaN for summers with no year since fire
    burned = ~f["is_control"].to_numpy(dtype=bool)
    observed = f["valid"].to_numpy(dtype=bool) & f["is_natural"].to_numpy(dtype=bool)
    recovered = f["recovered_ndvi"].fillna(False).to_numpy(dtype=bool)
    r_year = pd.to_numeric(f["r_year"], errors="coerce").to_numpy(dtype=float)
    confirm = pd.to_numeric(f["confirm_year"], errors="coerce").to_numpy(dtype=float)
    limit = np.minimum(np.where(recovered, np.where(np.isnan(confirm), r_year, confirm), LAST_RULE_YEAR), LAST_RULE_YEAR)
    f["baseline"] = (f["period"] == "baseline").to_numpy(dtype=bool)
    f["year3"] = burned & observed & (rel == 3)
    f["read_by_rule"] = burned & observed & (rel >= 1) & (rel <= limit)
    f["first_passage"] = burned & observed & recovered & ((rel == r_year) | (rel == confirm))
    f["deciding"] = f["baseline"] | f["year3"] | f["read_by_rule"]
    return f


def large_change_points(flagged, threshold=LARGE):
    """The points with an absolute change over the threshold in a deciding
    summer: how many such summers, the largest change, and which kinds."""
    hit = flagged[flagged["deciding"] & (flagged["diff"].abs() > threshold)]
    if not len(hit):
        return pd.DataFrame(columns=["point_id", "is_control", "large_deciding_summers", "largest_abs_change",
                                     "in_baseline", "in_year3", "in_read_by_rule"])
    g = hit.assign(a=hit["diff"].abs()).groupby("point_id", sort=True)
    return g.agg(is_control=("is_control", "first"), large_deciding_summers=("a", "size"), largest_abs_change=("a", "max"),
                 in_baseline=("baseline", "any"), in_year3=("year3", "any"), in_read_by_rule=("read_by_rule", "any")).reset_index()


def counts(frame, by):
    """Point-summers and points, and those with a change over 0.10 and 0.15."""
    g = frame.groupby(by, observed=True)
    out = g.agg(point_summers=("a", "size"), points=("point_id", "nunique"),
                ps_over_010=("a", lambda s: int((s > LARGE).sum())), ps_over_015=("a", lambda s: int((s > VERY_LARGE).sum())),
                median_change=("diff", "median"))
    for name, t in (("points_over_010", LARGE), ("points_over_015", VERY_LARGE)):
        out[name] = frame[frame["a"] > t].groupby(by, observed=True)["point_id"].nunique()
        out[name] = out[name].fillna(0).astype(int)
    out["share_ps_over_010"] = out["ps_over_010"] / out["point_summers"]
    return out[["point_summers", "points", "ps_over_010", "points_over_010", "ps_over_015", "points_over_015",
                "share_ps_over_010", "median_change"]].reset_index()


def load():
    con = duckdb.connect()
    con.execute(f"ATTACH '{WAREHOUSE}' AS w (READ_ONLY)")
    con.execute(f"ATTACH '{STORED_BUILD}' AS o (READ_ONLY)")
    con.execute(f"""CREATE TEMP TABLE red AS
        SELECT point_id, summer, median(red) AS red_median
        FROM read_parquet('{SCENES}/*/*.parquet')
        WHERE (satellite = 'L5' AND summer BETWEEN 1995 AND 2011) OR (satellite = 'L7' AND summer BETWEEN 1999 AND {LAST_SUMMER})
        GROUP BY 1, 2""")
    d = con.execute(f"""
        SELECT s.point_id, p.event_id, f.fire_name, f.veg_group, p.is_control, s.summer_year, s.period, s.rel_year, s.valid,
               s.is_natural, s.n_l5, s.n_l7, s.ndvi, s.ndvi_stored, s.ndvi - s.ndvi_stored AS diff, r.red_median
        FROM w.stg_point_summer s JOIN w.stg_points p USING (point_id) JOIN w.stg_fires f USING (event_id)
        JOIN w.stg_point_screen k USING (point_id)
        LEFT JOIN red r ON r.point_id = s.point_id AND r.summer = s.summer_year
        WHERE k.keep AND s.summer_year <= {LAST_SUMMER} AND s.ndvi IS NOT NULL AND s.ndvi_stored IS NOT NULL""").df()
    rec = con.execute("""
        SELECT m.point_id, m.recovered_ndvi, m.recovery_upper_ndvi AS r_year, m.year15_status_ndvi, m.ri_y3_ndvi, m.tau_y3_ndvi,
               om.year15_status_ndvi AS year15_status_stored, om.ri_y3_ndvi AS ri_y3_stored, om.tau_y3_ndvi AS tau_y3_stored,
               (SELECT min(s.rel_year) FROM w.stg_point_summer s WHERE s.point_id = m.point_id AND s.valid AND s.is_natural
                       AND s.rel_year > m.recovery_upper_ndvi) AS confirm_year
        FROM w.mart_point_recovery m JOIN o.mart_point_recovery om USING (point_id)""").df()
    con.close()
    return d, rec


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    OUT.mkdir(parents=True, exist_ok=True)
    d, rec = load()
    d["a"] = d["diff"].abs()
    d["mix"] = np.where(d["n_l7"] == 0, "Landsat 5 only", np.where(d["n_l5"] == 0, "Landsat 7 only", "both"))
    d["side"] = np.where(d["is_control"], "control", "burned")
    d["red_bin"] = pd.cut(d["red_median"], RED_EDGES, right=False, labels=RED_LABELS)
    e = flag_summers(d.merge(rec, on="point_id", how="left"))
    pct = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    dist = pd.DataFrame({"all": d["diff"].describe(percentiles=pct), "forest": d.loc[d["veg_group"] == "forest", "diff"].describe(percentiles=pct),
                         "shrubland": d.loc[d["veg_group"] == "shrubland", "diff"].describe(percentiles=pct)}).rename_axis("statistic").reset_index()
    tables = {"distribution": dist, "by_side": counts(d, "side"), "by_group_side": counts(d, ["veg_group", "side"]),
              "by_mix": counts(d, "mix"), "by_fire": counts(d, ["veg_group", "fire_name"]).sort_values("ps_over_010", ascending=False),
              "by_red_bin": counts(d, "red_bin"), "by_red_bin_group": counts(d, ["red_bin", "veg_group"])}
    burned = ~e["is_control"]
    rows = []
    for label, mask in [("all point-summers through 2012", pd.Series(True, index=e.index)),
                        ("baseline summer, burned points", e["baseline"] & burned),
                        ("baseline summer, controls", e["baseline"] & ~burned),
                        ("year-3 summer, burned", e["year3"]),
                        ("post-fire summer read before the year-15 status is settled, burned", e["read_by_rule"]),
                        ("of which the first-passage summer or its confirming summer", e["first_passage"]),
                        ("any baseline or deciding summer", e["deciding"]),
                        ("none of these", ~e["deciding"])]:
        sub = e[mask]
        rows.append({"where": label, "point_summers": len(sub), "points": sub["point_id"].nunique(),
                     "ps_over_010": int((sub["a"] > LARGE).sum()), "points_over_010": sub.loc[sub["a"] > LARGE, "point_id"].nunique(),
                     "ps_over_015": int((sub["a"] > VERY_LARGE).sum()), "points_over_015": sub.loc[sub["a"] > VERY_LARGE, "point_id"].nunique()})
    tables["where"] = pd.DataFrame(rows)
    listed = large_change_points(e, LARGE).merge(
        d.drop_duplicates("point_id")[["point_id", "event_id", "fire_name", "veg_group"]], on="point_id", validate="one_to_one")
    r = rec.assign(large=rec["point_id"].isin(set(listed.loc[~listed["is_control"], "point_id"])))
    both = r["ri_y3_ndvi"].notna() & r["ri_y3_stored"].notna()
    y3_differs = both & ((r["ri_y3_ndvi"] >= r["tau_y3_ndvi"]) != (r["ri_y3_stored"] >= r["tau_y3_stored"]))
    tables["status_crosscheck"] = pd.DataFrame({
        "burned_kept_points": r.groupby("large").size(),
        "year15_status_differs": r[r["year15_status_ndvi"] != r["year15_status_stored"]].groupby("large").size(),
        "with_year3_value_in_both": r[both].groupby("large").size(),
        "year3_status_differs": r[y3_differs].groupby("large").size()}).fillna(0).astype(int).rename(
        index={True: "with a change over 0.10 in a baseline or deciding summer", False: "without"}).rename_axis("burned points").reset_index()
    for name, t in tables.items():
        t.assign(label=LABEL).to_csv(OUT / f"{name}.csv", index=False)
    listed.assign(label=LABEL).to_csv(POINTS_CSV, index=False)
    lines = [f"Corrected minus stored NDVI at kept points, summers through {LAST_SUMMER}: {LABEL}.",
             f"{len(d):,} point-summers at {d['point_id'].nunique():,} kept points; changes over {LARGE}: {int((d['a'] > LARGE).sum()):,} "
             f"point-summers at {d.loc[d['a'] > LARGE, 'point_id'].nunique():,} points; over {VERY_LARGE}: {int((d['a'] > VERY_LARGE).sum()):,} at "
             f"{d.loc[d['a'] > VERY_LARGE, 'point_id'].nunique():,} points.",
             f"Points with a change over {LARGE} in a baseline or deciding summer: {len(listed):,} "
             f"({int((~listed['is_control']).sum()):,} burned, {int(listed['is_control'].sum()):,} controls), listed in {POINTS_CSV.name}."]
    for name, t in tables.items():
        lines += ["", name, t.round(4).to_string(index=False)]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3]))
    manifest.write(OUT, manifest.build({"main": WAREHOUSE, "stored_ndvi_build": STORED_BUILD},
                                       {"label": LABEL, "large": LARGE, "very_large": VERY_LARGE, "last_summer": LAST_SUMMER,
                                        "listed_points": int(len(listed))},
                                       note="Read-only check of corrected against stored NDVI; the listed points feed the robustness row "
                                            "that leaves them out of the NDVI results."))
    return listed


if __name__ == "__main__":
    main()
