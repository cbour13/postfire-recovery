"""The integrity check, which stops the run on any mismatch (section 4 of the
amendment to my written plan for the second round of analysis, kept outside
the repository): the stored summer medians of raw_point_summer rebuilt from
the exported scenes with the original export's rules, and compared.

Rules reproduced from extract/ndvi_annual.py: a summer's scenes come from
Landsat 5 and 7 through 2011, 7 alone in 2012, 8 from 2013, 8 and 9 from
2022; a scene counts where QA_PIXEL bits 1 to 4 are zero and all three bands
are present; NDVI uses the Landsat 5 and 7 red and NIR adjusted with the
coefficients in extract/harmonize.py ("ols", the Earth Engine tutorial's
ETM+ to OLI numbers from a different Roy 2016 paper), Landsat 8 and 9
unadjusted; NBR is always unadjusted; the summer value is the median over the
clear scenes. This adjustment appears only here and in robustness builds 6
and 10 (stored NDVI), where old data are reproduced.

The check: clear_scenes and the per-satellite counts must match exactly, ndvi and
nbr within 1e-6, for every stored point-summer. The even-count median
convention (lower middle, upper middle, or their mean) is the one that
matches every even-count point-summer; if none does, or any row mismatches,
stop. The heavy lifting runs in DuckDB so the full 16 million rows fit.

Run from the project folder:
    .venv/bin/python -I extract/scene_integrity.py [--fire WITCH]
Writes data/results_v2/scene_integrity/<fire or all>_{summary.json,mismatches.csv}.
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harmonize as hz  # noqa: E402
import pipeline_paths as pp  # noqa: E402  (docs/freeze.md)
import scene_export as se  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = pp.BUILT_WAREHOUSE
OUT = pp.SCENE_INTEGRITY_OUT
STORED = {"L5": (1995, 2011), "L7": (1999, 2012), "L8": (2013, 2026), "L9": (2022, 2026)}
CONVENTIONS = ("lower", "upper", "mean")
TOLERANCE = 1e-6
COUNTS = ["clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"]


def stored_satellites(summer):
    return tuple(s for s, (lo, hi) in STORED.items() if lo <= summer <= hi)


def ols_adjust(red, nir):
    c = hz.COEFFICIENTS["ols"]
    return c["red"][0] * red + c["red"][1], c["nir"][0] * nir + c["nir"][1]


def scene_indices(red, nir, swir2, satellite):
    """(ndvi, nbr) of one scene as the stored export computed them."""
    r, n = ols_adjust(red, nir) if satellite in hz.ETM_LIKE else (red, nir)
    return (n - r) / (n + r), (nir - swir2) / (nir + swir2)


def rebuild_sql(source, convention):
    """SQL rebuilding the stored point-summer rows from a scene source (a table
    name or a read_parquet(...) expression with the export's columns)."""
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}")
    c = hz.COEFFICIENTS["ols"]
    red_adj = f"({c['red'][0]!r} * red + {c['red'][1]!r})"
    nir_adj = f"({c['nir'][0]!r} * nir + {c['nir'][1]!r})"
    spans = " OR ".join(f"(satellite = '{s}' AND summer BETWEEN {lo} AND {hi})" for s, (lo, hi) in STORED.items())
    pick = {"lower": "{x}_lower", "upper": "{x}_upper", "mean": "({x}_lower + {x}_upper) / 2"}[convention]
    # NBR and the counts use only scenes with non-negative NIR and SWIR2
    # (scene_export.nbr_valid: Earth Engine's normalizedDifference masked the
    # others); NDVI uses every clear scene, as the original export did.
    return f"""
        WITH clear AS (
            SELECT point_id, summer, satellite,
                   CASE WHEN satellite IN ('L5', 'L7')
                        THEN ({nir_adj} - {red_adj}) / ({nir_adj} + {red_adj})
                        ELSE (nir - red) / (nir + red) END AS ndvi,
                   (nir - swir2) / (nir + swir2) AS nbr,
                   (nir >= 0 AND swir2 >= 0) AS nbr_ok
            FROM {source}
            WHERE (qa_pixel & {se.QA_CLEAR_MASK}) = 0
              AND red IS NOT NULL AND nir IS NOT NULL AND swir2 IS NOT NULL
              AND ({spans})
        ),
        ranked AS (
            SELECT *,
                   row_number() OVER (PARTITION BY point_id, summer, nbr_ok ORDER BY nbr) AS r_nbr,
                   count(*) OVER (PARTITION BY point_id, summer, nbr_ok) AS n_nbr,
                   row_number() OVER (PARTITION BY point_id, summer ORDER BY ndvi) AS r_ndvi,
                   count(*) OVER (PARTITION BY point_id, summer) AS n_ndvi
            FROM clear
        ),
        middles AS (
            SELECT point_id, summer,
                   count(*) FILTER (WHERE nbr_ok) AS clear_scenes,
                   count(*) FILTER (WHERE nbr_ok AND satellite = 'L5') AS n_l5,
                   count(*) FILTER (WHERE nbr_ok AND satellite = 'L7') AS n_l7,
                   count(*) FILTER (WHERE nbr_ok AND satellite = 'L8') AS n_l8,
                   count(*) FILTER (WHERE nbr_ok AND satellite = 'L9') AS n_l9,
                   max(CASE WHEN nbr_ok AND r_nbr = (n_nbr + 1) // 2 THEN nbr END) AS nbr_lower,
                   max(CASE WHEN nbr_ok AND r_nbr = n_nbr // 2 + 1   THEN nbr END) AS nbr_upper,
                   max(CASE WHEN r_ndvi = (n_ndvi + 1) // 2 THEN ndvi END) AS ndvi_lower,
                   max(CASE WHEN r_ndvi = n_ndvi // 2 + 1   THEN ndvi END) AS ndvi_upper
            FROM ranked
            GROUP BY point_id, summer
        )
        SELECT point_id, summer, clear_scenes, n_l5, n_l7, n_l8, n_l9,
               {pick.format(x='ndvi')} AS ndvi, {pick.format(x='nbr')} AS nbr
        FROM middles
        ORDER BY point_id, summer
    """


def rebuild(scenes, convention):
    """scenes: a DataFrame with the export's columns, or a DuckDB source string."""
    con = duckdb.connect()
    if isinstance(scenes, pd.DataFrame):
        con.register("scene_frame", scenes)
        source = "scene_frame"
    else:
        source = scenes
    out = con.execute(rebuild_sql(source, convention)).df()
    con.close()
    for c in COUNTS:
        out[c] = out[c].astype(int)
    return out


def compare(rebuilt, stored, tol=TOLERANCE):
    """Stored point-summers whose counts differ or whose ndvi or nbr differ by
    more than tol from the rebuilt values (a point-summer the scenes never
    reach counts as zero clear scenes)."""
    m = stored.merge(rebuilt, on=["point_id", "summer"], how="left", suffixes=("_stored", "_rebuilt"),
                     validate="one_to_one")
    for c in COUNTS:
        m[f"{c}_rebuilt"] = m[f"{c}_rebuilt"].fillna(0).astype(int)
    reasons = []
    bad = np.zeros(len(m), dtype=bool)
    for c in COUNTS:
        off = m[f"{c}_stored"].to_numpy() != m[f"{c}_rebuilt"].to_numpy()
        bad |= off
        reasons.append(np.where(off, c + " ", ""))
    for v in ("ndvi", "nbr"):
        a, b = m[f"{v}_stored"].to_numpy(dtype=float), m[f"{v}_rebuilt"].to_numpy(dtype=float)
        both_nan = np.isnan(a) & np.isnan(b)
        off = ~both_nan & ~(np.abs(a - b) <= tol)
        bad |= off
        reasons.append(np.where(off, v + " ", ""))
    m["reason"] = ["".join(r).strip() for r in zip(*reasons)]
    return m[bad].reset_index(drop=True)


def value_mismatches(rebuilt, stored, tol=TOLERANCE):
    """Mismatches of ndvi or nbr only (counts aside), for choosing the convention."""
    bad = compare(rebuilt, stored, tol)
    return bad[bad["reason"].str.contains("ndvi|nbr")]


def choose_convention(by_convention, stored, tol=TOLERANCE):
    """The conventions under which no stored value differs from the rebuilt one."""
    return [c for c, r in by_convention.items() if len(value_mismatches(r, stored, tol)) == 0]


def stored_rows(con, event_id=None):
    where = f"WHERE p.event_id = '{event_id}'" if event_id else ""
    return con.execute(f"""
        SELECT s.point_id, s.summer_year AS summer, s.ndvi, s.nbr, s.clear_scenes, s.n_l5, s.n_l7, s.n_l8, s.n_l9
        FROM raw_point_summer AS s JOIN stg_points AS p USING (point_id) {where}
        ORDER BY s.point_id, s.summer_year
    """).df()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", default=None, help="fire_name or event_id; default every fire exported")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, fire_name FROM stg_fires ORDER BY event_id").df()
    if args.fire:
        fires = fires[(fires["fire_name"] == args.fire) | (fires["event_id"] == args.fire)]
        if len(fires) != 1:
            raise SystemExit(f"--fire {args.fire!r} matches {len(fires)} fire(s)")
    folders = [se.OUT_DIR / e for e in fires["event_id"] if (se.OUT_DIR / e / "manifest.json").exists()]
    if len(folders) != len(fires):
        missing = sorted(set(fires["event_id"]) - {f.name for f in folders})
        raise SystemExit(f"{len(missing)} fire(s) not exported yet: {missing[:5]}")
    label = fires["fire_name"].iloc[0].replace(" ", "_") if args.fire else "all"
    source = "read_parquet([" + ", ".join(f"'{f}/*.parquet'" for f in folders) + "])"
    stored = pd.concat([stored_rows(con, e) for e in fires["event_id"]], ignore_index=True)
    con.close()
    by_convention = {c: rebuild(source, c) for c in CONVENTIONS}
    chosen = choose_convention(by_convention, stored)
    mismatches = {c: compare(r, stored) for c, r in by_convention.items()}
    even = stored["clear_scenes"] % 2 == 0
    summary = {"fires": int(len(fires)), "stored_point_summers": int(len(stored)),
               "even_count_point_summers": int((even & (stored["clear_scenes"] > 0)).sum()),
               "mismatches_by_convention": {c: int(len(m)) for c, m in mismatches.items()},
               "count_mismatches": int(len(mismatches["mean"][mismatches["mean"]["reason"].str.contains("clear|n_l")])),
               "conventions_matching_all_values": chosen,
               "gate": "PASS" if (chosen and len(mismatches[chosen[0]]) == 0) else "FAIL", "tolerance": TOLERANCE}
    print(json.dumps(summary, indent=2))
    (OUT / f"{label}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    worst = mismatches[chosen[0]] if chosen else mismatches["mean"]
    worst.to_csv(OUT / f"{label}_mismatches.csv", index=False)
    if summary["gate"] != "PASS":
        print(worst.head(20).to_string(index=False))
        raise SystemExit("STOP: the integrity gate failed (plan brief amendment 1, section 4)")
    print(f"gate PASS with the '{chosen[0]}' even-count convention; wrote {OUT.relative_to(ROOT)}/{label}_*")


if __name__ == "__main__":
    main()
