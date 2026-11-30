"""The committed list of every test and diagnostic cell of the NBR-correction
checks that the current index-level NBR correction (Landsat 8 = 0.02164 +
0.97795 x stored, fitted in the first round) passed, read from the saved
tables. Section 5.4 of the amendment (which switched to band-level
calibration) to the written plan for the second round of analysis, kept
outside the repository, required this list to be made from the saved verdict
tables and committed before anything was fitted.

A cell is a test applied to one slice of the data, with the rule that
governs it:
  T1 leave one cluster out, by vegetation group; T4 by fifth of level (the
    first-round calibration, data/interim/nbr_calibration_tables.csv);
  T2 leave one year out, by group; T3 burned points by years since fire, cells
    with at least 1,000 pairs; check (a) Landsat 7 against Landsat 8 in other
    years, 2017 and 2018, by year and group (2019 failed and is not listed;
    2020 and 2021 were reported only);
    check (b) freshly burned land, by group and the lowest fifth; check (d)
    Landsat 8 against 9, by group and fifth (data/results_v2/nbr_checks/);
  MODIS Test 1 (the Landsat-minus-MODIS step at the 2012 to 2013 sensor
    switch) cells whose verdict was pass and Test 2 (the Landsat 5 share,
    scaled by 0.3) not flagged, for the corrected series; the cells of the
    MODIS diagnostics run after the NBR-correction checks, 1 (without the
    drought years 2013 to 2016) and 2 (with water-year rain), that read pass
    (diagnostic 3, Landsat minus MODIS against rain within 2001 to 2011 and
    2013 to 2019, has no pass rule).
Rules: a mean gap is within 0.005 (0.01 for fifths) and never larger than the
raw gap; a MODIS or diagnostic step passes when its 90% interval lies inside
plus or minus 0.01; Test 2 is not flagged (95% interval excluding 0 with the
scaled coefficient beyond 0.005).

A band candidate must pass every listed cell; it may miss at most one by no
more than 0.001 beyond that cell's limit (set before any band fit), reported.

Run from the project folder:
    .venv/bin/python -I analysis/passed_cells.py
Writes calibration/passed_cells_indexmap_nbr.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_TABLES = ROOT / "data" / "interim" / "nbr_calibration_tables.csv"
CHECKS = ROOT / "data" / "results_v2" / "nbr_checks"
DIAGNOSTICS = CHECKS / "post_phase2_diagnostics"
OUT = ROOT / "calibration" / "passed_cells_indexmap_nbr.csv"
GROUP_LIMIT, FIFTH_LIMIT, STEP_LIMIT, L5_LIMIT = 0.005, 0.01, 0.01, 0.005
MIN_PAIRS = 1000
MISS_ALLOWANCE, MAX_MISSES = 0.001, 1
COLUMNS = ["test", "cell", "limit_kind", "limit", "value_indexmap", "raw_abs", "source"]


def _rows(test, cells, kind, limit, values, raw, source):
    return pd.DataFrame({"test": test, "cell": list(cells), "limit_kind": kind, "limit": limit,
                         "value_indexmap": list(values), "raw_abs": list(raw), "source": source})[COLUMNS]


def _within(values, limit, raw_abs=None, strict=False):
    v = np.abs(np.asarray(values, dtype=float))
    ok = (v < limit) if strict else (v <= limit)
    if raw_abs is not None:
        ok &= v <= np.asarray(raw_abs, dtype=float)
    return ok


def group_cells(test, table, value_col, raw_col, keys, source, limit=GROUP_LIMIT, min_n=None):
    """Cells by the key columns whose mean gap is within the limit and not
    larger than the raw gap (and with at least min_n pairs when given)."""
    t = table.copy()
    if min_n is not None:
        t = t[t["n"] >= min_n]
    ok = _within(t[value_col], limit, t[raw_col].abs())
    t = t[ok]
    cells = [test + "|" + "|".join(str(r[k]) for k in keys) for _, r in t.iterrows()]
    return _rows(test, cells, "abs_le_and_le_raw", limit, t[value_col], t[raw_col].abs(), source)


def fifth_cells(test, table, value_col, source, limit=FIFTH_LIMIT):
    ok = _within(table[value_col], limit, strict=True)
    t = table[ok]
    return _rows(test, [f"{test}|fifth={int(f)}" for f in t["fifth"]], "abs_lt", limit, t[value_col],
                 [np.nan] * len(t), source)


def check_a_cells(table, years=(2017, 2018)):
    t = table[table["summer"].isin(years)]
    return group_cells("a", t, "mapped_mean", "d_mean", ["summer", "veg_group"], "nbr_checks/check_a.csv")


def t3_cells(table):
    return group_cells("T3", table, "held_pooled_mean", "d_mean", ["veg_group", "years_bin"], "nbr_checks/t3.csv",
                       min_n=MIN_PAIRS)


def modis_test1_cells(table, test="modis1"):
    t = table[(table["difference"] == "d_corrected") & (table["verdict"] == "pass")]
    cells = [f"{test}|{r['sample']}|trend={bool(r['trend'])}" for _, r in t.iterrows()]
    return _rows(test, cells, "interval90_within", STEP_LIMIT, t["step"], [np.nan] * len(t),
                 "nbr_checks/modis_tests_nbr.csv")


def modis_test2_cells(table):
    t = table[(table["difference"] == "d_corrected") & (~table["flagged"].astype(bool))]
    return _rows("modis2", ["modis2|corrected"] * len(t), "not_flagged", L5_LIMIT, t["scaled_0_3"],
                 [np.nan] * len(t), "nbr_checks/modis_l5_share_nbr.csv")


def diagnostic_cells(table, name):
    t = table[(table["difference"] == "d_corrected") & (table["verdict"] == "pass")]
    cells = [f"{name}|{r['controls']}|{r['sample']}|trend={bool(r['trend'])}" for _, r in t.iterrows()]
    return _rows(name, cells, "interval90_within", STEP_LIMIT, t["step"], [np.nan] * len(t),
                 f"post_phase2_diagnostics/{name}")


def collect():
    cal = pd.read_csv(CALIBRATION_TABLES)
    by_group = cal[cal["table"] == "validation_by_group"]
    by_fifth = cal[cal["table"] == "validation_by_fifth"]
    parts = [
        group_cells("T1", by_group.assign(n=by_group["n"]), "held_pooled_mean", "d_mean", ["veg_group"],
                    "interim/nbr_calibration_tables.csv validation_by_group"),
        fifth_cells("T4", by_fifth, "held_pooled_mean", "interim/nbr_calibration_tables.csv validation_by_fifth"),
        group_cells("T2", pd.read_csv(CHECKS / "t2.csv"), "loyo_mean", "d_mean", ["veg_group"], "nbr_checks/t2.csv"),
        t3_cells(pd.read_csv(CHECKS / "t3.csv")),
        check_a_cells(pd.read_csv(CHECKS / "check_a.csv")),
        group_cells("b", pd.read_csv(CHECKS / "check_b.csv"), "mapped_mean", "d_mean", ["veg_group"], "nbr_checks/check_b.csv"),
        fifth_cells("b_fifth", pd.read_csv(CHECKS / "check_b_fifths.csv").query("fifth == 1"), "mapped_mean",
                    "nbr_checks/check_b_fifths.csv (lowest fifth)"),
        group_cells("d", pd.read_csv(CHECKS / "check_d.csv").assign(raw=lambda t: t["d_mean"].abs() + 1.0), "d_mean", "raw",
                    ["veg_group"], "nbr_checks/check_d.csv"),
        fifth_cells("d_fifth", pd.read_csv(CHECKS / "check_d_fifths.csv"), "d_mean", "nbr_checks/check_d_fifths.csv"),
        modis_test1_cells(pd.read_csv(CHECKS / "modis_tests_nbr.csv")),
        modis_test2_cells(pd.read_csv(CHECKS / "modis_l5_share_nbr.csv")),
        diagnostic_cells(pd.read_csv(DIAGNOSTICS / "diag1_without_drought_years.csv"), "diag1"),
        diagnostic_cells(pd.read_csv(DIAGNOSTICS / "diag2_rain_control.csv"), "diag2"),
    ]
    table = pd.concat(parts, ignore_index=True)
    # Check (d) compares two sensors with no correction, so its "raw gap"
    # clause is vacuous; the limit alone applies.
    table.loc[table["test"] == "d", ["limit_kind", "raw_abs"]] = ["abs_le", np.nan]
    return table


# ------------------------------------------------------------------ judging a candidate
def excess(kind, value, limit, raw_abs=None, ci90=(None, None), scaled=None, flagged=None):
    """How far a candidate's statistic falls beyond a cell's limit; 0 when it
    passes."""
    if kind in ("abs_le", "abs_le_and_le_raw", "abs_lt"):
        over = max(abs(float(value)) - limit, 0.0)
        if kind == "abs_le_and_le_raw" and raw_abs is not None and np.isfinite(raw_abs):
            over = max(over, abs(float(value)) - float(raw_abs))
        return max(over, 0.0)
    if kind == "interval90_within":
        return max(max(abs(float(ci90[0])), abs(float(ci90[1]))) - limit, 0.0)
    if kind == "not_flagged":
        return max(abs(float(scaled)) - limit, 0.0) if flagged else 0.0
    raise ValueError(f"unknown limit kind {kind!r}")


def list_verdict(excesses, allowance=MISS_ALLOWANCE, max_misses=MAX_MISSES):
    """(passes, misses): a candidate passes the list with at most max_misses
    cells missed, each by no more than the allowance."""
    misses = {k: float(v) for k, v in excesses.items() if v > 0}
    passes = len(misses) <= max_misses and all(v <= allowance for v in misses.values())
    return passes, misses


def main():
    table = collect()
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print(f"{len(table)} cells written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
