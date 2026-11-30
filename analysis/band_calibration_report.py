"""One readable summary of the band-calibration outputs (section 8 of the
amendment, which switched to band-level calibration, to the written plan for
the second round of analysis, kept outside the repository): for each candidate
the fitted coefficients with intervals, the tolerance tests T1 to T4 (T1 leave
one inference cluster out, T2 leave one year out, T3 burned points by years
since fire, T4 fifths of the level) for NBR and NDVI on both links, the
band-level gaps, the tables of the NBR-correction checks (a) to (d) (Landsat 7
against Landsat 8, freshly burned land, MODIS, Landsat 8 against Landsat 9),
the MODIS tests (Test 1, the Landsat-minus-MODIS step at the 2012 to 2013
sensor switch; Test 2, the Landsat 5 share check) and diagnostics, the
tolerance failures and the passed-list misses; then the selection. It only reads the tables written by
extract/band_calibration.py and extract/correction_checks.py and formats
them; no number is computed here beyond rounding.

Run from the project folder:
    .venv/bin/python -I analysis/band_calibration_report.py [FOLDER]
Writes <FOLDER>/candidates_summary.txt (default data/results_v2/band_calibration).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data" / "results_v2" / "band_calibration"
CANDIDATES = ("pooled_normalized", "pooled", "group_normalized", "group")
LINKS = ("l7_to_l8", "l5_to_l7")
LABELS = {"pooled_normalized": "2 pooled lines, BRDF normalized", "pooled": "1 pooled lines",
          "group_normalized": "4 lines per vegetation group, BRDF normalized", "group": "3 lines per vegetation group"}


def read(folder, name):
    path = folder / name
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 1 else pd.DataFrame()


def fmt(table, cols, digits=4):
    if not len(table):
        return "    (no rows)"
    return "\n".join("    " + line for line in table[cols].round(digits).to_string(index=False).splitlines())


def candidate_lines(folder, c):
    out = [f"{'=' * 100}", f"CANDIDATE {LABELS[c]}  [{c}]", "=" * 100]
    coef = read(folder, f"{c}_coefficients.csv")
    out += ["Coefficients (older -> reference: y = c + d x; fitted line D = a + b M with CR2 95% intervals by cluster):",
            fmt(coef, ["link", "group", "band", "n_pairs", "clusters", "c", "d", "a", "a_low", "a_high", "b", "b_low", "b_high"], 5)]
    for link in LINKS:
        for v in ("nbr", "ndvi"):
            for tag in ("T1", "T2"):
                t = read(folder, f"{c}_{link}_{tag}_{v}_group.csv")
                out += [f"{link} {tag} {v.upper()} by vegetation group (raw gap, held-out gap):",
                        fmt(t, ["veg_group", "n", "clusters", f"raw_{v}_mean", f"gap_{v}_mean", f"gap_{v}_low", f"gap_{v}_high"])]
            t = read(folder, f"{c}_{link}_T1_{v}_years.csv")
            out += [f"{link} T3 {v.upper()} burned points by years since fire (cells under 1,000 pairs are reported only):",
                    fmt(t, ["veg_group", "years_bin", "n", "clusters", f"raw_{v}_mean", f"gap_{v}_mean"])]
            t = read(folder, f"{c}_{link}_T1_{v}_fifth.csv")
            out += [f"{link} T4 {v.upper()} by fifth of level:", fmt(t, ["fifth", "n", f"raw_{v}_mean", f"gap_{v}_mean"])]
        t = read(folder, f"{c}_{link}_T1_bands_group.csv")
        cols = ["veg_group", "n"] + [f"{k}_{b}_mean" for b in ("red", "nir", "swir2") for k in ("raw", "gap")]
        out += [f"{link} band-level held-out gaps, T1 (not gating):", fmt(t, [x for x in cols if x in t.columns])]
    a = read(folder, f"{c}_check_a.csv")
    out += ["Check (a) other years, Landsat 7 mapped against 8 (rule: 2017 to 2019 within 0.005; 2020 and 2021 reported):",
            fmt(a, ["summer", "veg_group", "n", "raw_nbr_mean", "gap_nbr_mean", "raw_ndvi_mean", "gap_ndvi_mean"])]
    b, bf = read(folder, f"{c}_check_b.csv"), read(folder, f"{c}_check_b_fifths.csv")
    out += ["Check (b) freshly burned land:", fmt(b, ["veg_group", "n", "clusters", "raw_nbr_mean", "gap_nbr_mean", "raw_ndvi_mean", "gap_ndvi_mean"]),
            "  by fifth of level:", fmt(bf, ["fifth", "n", "raw_nbr_mean", "gap_nbr_mean", "gap_ndvi_mean"])]
    d, df = read(folder, f"{c}_check_d.csv"), read(folder, f"{c}_check_d_fifths.csv")
    out += ["Check (d) Landsat 8 against 9, 2022 to 2026:", fmt(d, ["veg_group", "n", "clusters", "gap_nbr_mean", "gap_ndvi_mean"]),
            "  by fifth of level:", fmt(df, ["fifth", "n", "gap_nbr_mean", "gap_ndvi_mean"])]
    for v in ("nbr", "ndvi"):
        t = read(folder, f"{c}_modis_tests_{v}.csv")
        cols = ["controls", "difference", "sample", "trend", "step", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "verdict"]
        out += [f"MODIS Test 1 {v.upper()} (registered controls are the registered test; never-disturbed is the diagnostic's set):",
                fmt(t, cols)]
        t = read(folder, f"{c}_modis_l5_{v}.csv")
        out += [f"MODIS Test 2 {v.upper()} (Landsat 5 share x 0.3):",
                fmt(t, ["controls", "difference", "scaled_0_3", "scaled_lo", "scaled_hi", "flagged"])]
        for name, title in (("diag1", "Diagnostic 1, without 2013 to 2016"), ("diag2", "Diagnostic 2, rain control")):
            t = read(folder, f"{c}_modis_{name}_{v}.csv")
            t = t[t["difference"] == "d_corrected"] if len(t) else t
            out += [f"{title}, {v.upper()}, corrected step:", fmt(t, ["controls", "sample", "trend", "step", "ci90_lo", "ci90_hi", "verdict"])]
        t = read(folder, f"{c}_modis_diag3_{v}.csv")
        t = t[t["difference"] == "d_corrected"] if len(t) else t
        out += [f"Diagnostic 3, rain within windows, {v.upper()}, corrected:",
                fmt(t, ["controls", "window", "sample", "rain10_coef", "ci95_lo", "ci95_hi", "p_wcr"])]
    failures = (folder / f"{c}_failures.txt").read_text().strip() if (folder / f"{c}_failures.txt").exists() else "(missing)"
    out += ["T1 to T4 tolerance (NBR and NDVI, both links):", "    " + failures.replace("\n", "\n    ")]
    cells = read(folder, f"{c}_passed_cells.csv")
    if len(cells):
        missed = cells[(cells["excess"] > 0) | cells["excess"].isna()]
        out += [f"Passed list: {len(cells) - len(missed)} of {len(cells)} cells passed; misses:",
                fmt(missed, ["cell", "limit", "value_indexmap", "value", "excess"], 5) if len(missed) else "    none"]
    return out


def main(folder=DEFAULT):
    folder = Path(folder)
    lines = []
    selection = json.load(open(folder / "selection.json")) if (folder / "selection.json").exists() else {}
    if selection:
        lines.append("SELECTION (order: pooled normalized, pooled, per group normalized, per group)")
        for c in CANDIDATES:
            e = selection.get(c)
            if e:
                lines.append(f"  {c:<18} tolerance {'PASS' if e['tolerance'] else 'FAIL'}; passed list "
                             f"{'PASS' if e['list_passes'] else 'FAIL'} (misses {e['misses']})")
        lines += [f"  selected: {selection.get('selected') or 'NONE'}", ""]
    for c in CANDIDATES:
        if (folder / f"{c}_coefficients.csv").exists():
            lines += candidate_lines(folder, c) + [""]
    (folder / "candidates_summary.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {folder / 'candidates_summary.txt'} ({len(lines)} lines)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
