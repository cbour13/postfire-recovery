"""Summary and manifest of every warehouse build (section 5.4 of the written
plan for the second round of analysis and section 5.6 of its amendment, both
kept outside the repository): kept points by vegetation group and side, the
block size the rule gave and the one used, the control summers left out of
the NBR trend fit, the kept-sample difference from the archive, and each file's
SHA-256. Written to data/results_v2/builds/.

Run from the project folder (after run_sql.py has built the warehouses):
    .venv/bin/python -I analysis/builds_summary.py
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import manifest  # noqa: E402
import run_sql  # noqa: E402

OUT = ROOT / "data" / "results_v2" / "builds"
DEFAULTS = {"nbr_correction": "indexmap", "ndvi": "corrected", "correction_groups": "all", "nbr_screen": 0.10,
            "screen_scale": "original", "trend_cutoff": 0.0, "block_size": "rule"}
# name -> (warehouse stem, switches that differ from the main build)
BUILDS = {
    "main": ("warehouse", {}),
    "era_consistent_cutoffs": ("warehouse_screens-translated", {"screen_scale": "corrected-translated"}),
    "registered_cutoffs_corrected": ("warehouse_screens-registered", {"screen_scale": "corrected-registered"}),
    "nbr_screen_005": ("warehouse_nbr005", {"nbr_screen": 0.05}),
    "nbr_screen_015": ("warehouse_nbr015", {"nbr_screen": 0.15}),
    "nbr_uncorrected": ("warehouse_rawnbr", {"nbr_correction": "none"}),
    "block_2500": ("warehouse_block2500", {"block_size": 2500}),
    # Builds 6 and 10 are one build: with the index-level line as the main NBR
    # (adopted before the full rerun), "stored NDVI" and "the old method for both
    # indices" coincide.
    "ndvi_stored_builds_6_and_10": ("warehouse_ndvistored", {"ndvi": "stored"}),
    "correction_forest_only": ("warehouse_corrforest", {"correction_groups": ["forest"]}),
    "trend_cutoff_003": ("warehouse_trend003", {"trend_cutoff": 0.03}),
    "trend_cutoff_005": ("warehouse_trend005", {"trend_cutoff": 0.05}),
}


NOTES = {"ndvi_stored_builds_6_and_10": "builds 6 and 10 are one build: with the index-level line as the main NBR, "
                                        "stored NDVI is also the previous method for both indices"}


def clipped_ndvi(con):
    """The stored point-summers whose corrected NDVI the clip rule changed."""
    return con.execute("""
        SELECT s.point_id, f.fire_name, p.is_control, s.summer_year, s.period, s.rel_year, k.keep, s.valid,
               c.ndvi_bandmap AS ndvi_unclipped, s.ndvi_bandmap AS ndvi_clipped, s.ndvi_stored
        FROM stg_point_summer AS s
        JOIN raw_point_summer_corrected AS c ON c.point_id = s.point_id AND c.summer_year = s.summer_year
        JOIN stg_points AS p ON p.point_id = s.point_id JOIN stg_fires AS f USING (event_id)
        JOIN stg_point_screen AS k ON k.point_id = s.point_id
        WHERE c.ndvi_bandmap > 1 OR c.ndvi_bandmap < -1
        ORDER BY s.point_id, s.summer_year""").df()


def summarize(name, stem, switches):
    path = ROOT / "data" / f"{stem}.duckdb"
    con = duckdb.connect(str(path), read_only=True)
    kept = con.execute("""SELECT p.veg_group, p.is_control, count(*) FILTER (WHERE k.keep) AS kept
                          FROM stg_points p JOIN stg_point_screen k USING (point_id) GROUP BY 1, 2""").df()
    k = {(g, c): int(n) for g, c, n in kept.itertuples(index=False)}
    block = con.execute("SELECT DISTINCT block_size_m, block_size_rule_m, block_size_not_demeaned_m FROM int_block_size").fetchall()
    assert len(block) == 1, block
    corrections = con.execute("SELECT nbr_correction, ndvi, groups FROM raw_correction_switches").fetchone()
    # Corrected NDVI values the build uses that the clip rule changed (corrected NDVI
    # clipped to -1 to 1, adopted with the corrections before the full rerun).
    clipped = con.execute("""
        SELECT count(*) FROM stg_point_summer AS s
        JOIN raw_point_summer_corrected AS c ON c.point_id = s.point_id AND c.summer_year = s.summer_year
        WHERE (c.ndvi_bandmap > 1 OR c.ndvi_bandmap < -1) AND s.ndvi IS NOT DISTINCT FROM s.ndvi_bandmap
          AND s.ndvi IS DISTINCT FROM s.ndvi_stored""").fetchone()[0]
    bad = run_sql.kept_sample_mismatches(con)
    con.close()
    reports = ROOT / "data" / "interim" / ("" if stem == "warehouse" else f"{stem}_reports")
    dropped = pd.read_csv(reports / "day3b_trend_dropped_at_or_below_0.csv")
    d_nbr = dropped[dropped["idx"] == "nbr"]
    return {"build": name, "warehouse": str(path.relative_to(ROOT)), **{**DEFAULTS, **switches},
            "switches_in_file": f"{corrections[0]}/{corrections[1]}/{corrections[2]}",
            "kept_burned_forest": k[("forest", False)], "kept_controls_forest": k[("forest", True)],
            "kept_burned_shrubland": k[("shrubland", False)], "kept_controls_shrubland": k[("shrubland", True)],
            "kept_burned": k[("forest", False)] + k[("shrubland", False)],
            "kept_controls": k[("forest", True)] + k[("shrubland", True)],
            "block_size_m": block[0][0], "block_size_rule_m": block[0][1], "block_size_not_demeaned_m": block[0][2],
            "control_summers_nbr": int(d_nbr["n_control_summers"].sum()),
            "trend_fit_dropped_nbr": int(d_nbr["n_dropped_at_or_below_0"].sum()),
            "points_differing_from_archive": len(bad),
            "kept_here_not_in_archive": int(bad["keep"].fillna(False).sum()),
            "ndvi_values_clipped": int(clipped), "note": NOTES.get(name, ""),
            "sha256": manifest.sha256_of(path)}


def main(builds=BUILDS, out=OUT, note="Builds of section 5.4 of the written plan for the second round of analysis and section 5.6 of its amendment."):
    pd.set_option("display.width", 250)
    rows = [summarize(name, stem, sw) for name, (stem, sw) in builds.items()
            if (ROOT / "data" / f"{stem}.duckdb").exists()]
    missing = [name for name, (stem, _) in builds.items() if not (ROOT / "data" / f"{stem}.duckdb").exists()]
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "builds_summary.csv", index=False)
    show = table[["build", "kept_burned", "kept_controls", "kept_burned_shrubland", "kept_controls_shrubland",
                  "block_size_m", "block_size_rule_m", "trend_fit_dropped_nbr", "points_differing_from_archive",
                  "kept_here_not_in_archive", "ndvi_values_clipped"]]
    print(show.to_string(index=False))
    con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
    clipped = clipped_ndvi(con)
    con.close()
    clipped.to_csv(out / "ndvi_clipped.csv", index=False)
    print(clipped.round(4).to_string(index=False))
    if missing:
        print(f"not built: {missing}")
    # The check recorded in the manifest (PASS or FAIL) since the NDVI screens read the
    # corrected NDVI: the main build's kept sample equals the archive's except for
    # exactly the listed points.
    con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
    expected = run_sql.expected_sample_changes()
    problems = run_sql.sample_gate_problems(run_sql.kept_sample_mismatches(con), expected)
    con.close()
    m = manifest.build({name: ROOT / "data" / f"{stem}.duckdb" for name, (stem, _) in builds.items()}
                       | {"archive_v1": ROOT / "data" / "archive_v1" / "warehouse.duckdb"},
                       {"builds": {name: {**DEFAULTS, **sw} for name, (_, sw) in builds.items()},
                        "gate": f"main build's kept sample equals data/archive_v1's except for exactly the "
                                f"{len(expected)} points of calibration/ndvi_screen_changes.csv: "
                                + ("PASS" if problems.empty else f"FAIL ({len(problems)} problem(s))")},
                       note=note)
    manifest.write(out, m)
    return table


if __name__ == "__main__":
    main()
