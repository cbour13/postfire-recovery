"""The old-against-new table of the second-round full rerun of the recovery
analysis: every reported quantity of the archived first-round results
(data/results) beside the rerun on corrected data (the results folder of the
run, data/results_v2), with three flags fixed in advance in the written plan
for the second round of analysis (kept outside the repository):

  sign change        the old and new estimates have opposite signs
  5% crossing        the p-value is under 0.05 in one version and not in the other
  move               the estimate moved by more than half the width of the old
                     interval, |new - old| > (old upper - old lower) / 2; the
                     column change_in_old_half_widths gives the move in units
                     of that half-width so another cut can be read off

Nothing is tested or decided here: the two sets of files are read and lined
up by their key columns. A file or row present on one side only is listed as
such. Compared: H1 to H5 with Holm, stage 1 and stage 2 coefficients, H4, the
shares recovered by year 5, 10 and 15 and not recovered by 2026 by vegetation
group and severity, hazard ratios and tests, the pre-trend tests and
breakdown values, management shares, targeting and the tipping grid, the
sensor-switch rows, the NDVI check, the recovery curves, the LandTrendr
agreement, and the full robustness table.

Run from the project folder (after analysis/run_all.py):
    RESULTS_DIR=data/results_v2 .venv/bin/python analysis/compare_versions.py
Writes comparison.csv (every row), comparison_flags.csv (flagged rows) and
comparison_headline.csv (H1 to H5 and the year-15 and 2026 shares).

A second comparison against another results folder, written beside the first
(added after the change of the NDVI screen rule, for the results under the
registered NDVI screens):
    RESULTS_DIR=data/results_v2 .venv/bin/python analysis/compare_versions.py \
        --old data/results_v2_registered_screens_2026-11-17 --prefix comparison_registered_screens
It also lines up the rain model's tables when the old folder has them.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import result_paths

ALPHA = 0.05


@dataclass(frozen=True)
class Quantity:
    estimate: str
    lo: str = None
    hi: str = None
    p: str = None


@dataclass(frozen=True)
class Spec:
    file: str
    keys: list
    quantities: list
    new_file: str = None        # when the rerun's file has another name


def q(estimate, lo=None, hi=None, p=None):
    return Quantity(estimate, lo, hi, p)


SPECS = [
    Spec("hypotheses_results.csv", ["hypothesis"], [q("estimate", "ci_lo", "ci_hi", "p_holm"), q("p_raw")]),
    Spec("stage1_coefficients.csv", ["term"], [q("beta", "ci_lo", "ci_hi", "p_wcr")]),
    Spec("stage2_coefficients.csv", ["model", "term"], [q("beta", "ci_lo", "ci_hi", "p")]),
    Spec("h4_results.csv", ["version", "bound"], [q("estimate", "ci_lo", "ci_hi", "p"), q("forest_share"), q("shrubland_share")]),
    Spec("km_summary.csv", ["spec", "bound", "veg_group", "severity"],
         [q("share_by_15", "share_by_15_lower", "share_by_15_upper"),
          q("not_recovered_2026", "not_recovered_2026_lower", "not_recovered_2026_upper"),
          q("share_by_10", "share_by_10_lower", "share_by_10_upper"), q("share_by_5", "share_by_5_lower", "share_by_5_upper"),
          q("median", "median_lower", "median_upper"), q("n_points")]),
    Spec("hazard_ratios.csv", ["contrast", "period", "bound", "veg_group"], [q("log_hr", p="p"), q("hr", "lower", "upper")]),
    Spec("hazard_tests.csv", ["bound", "veg_group"], [q("F", p="p")]),
    Spec("pretrend_test.csv", ["group", "idx", "rel_year"], [q("estimate", "lower", "upper", "p_value")]),
    Spec("honestdid_breakdown.csv", ["case", "group", "panel_group", "year"], [q("estimate"), q("breakdown_mbar")]),
    Spec("management_censoring.csv", ["level", "group"], [q("share_management"), q("share_reburn"), q("n_points")]),
    Spec("management_targeting.csv", ["control", "rel_year"], [q("treated_minus_never", p="p_wcr")]),
    Spec("tipping_grid.csv", ["delta"], [q("h4_estimate", p="h4_p_holm")]),
    Spec("park_stage1.csv", ["term"], [q("beta", p="p_wcr")]),
    Spec("sensor_switch.csv", ["part", "veg_group", "model"],
         [q("switch", p="p_wcr"), q("recent_hr", "recent_lower", "recent_upper", "recent_p"), q("era_hr", "era_lower", "era_upper", "era_p")]),
    Spec("ndvi_km.csv", ["idx", "veg_group", "severity"], [q("share_by_15"), q("not_recovered_2026"), q("median")]),
    Spec("curves.csv", ["curve", "veg_group", "group", "rel_year"], [q("median", "lower", "upper")]),
    Spec("curves_thresholds.csv", ["veg_group", "bin"], [q("median_tau_pooled")]),
    Spec("stage1_fire_effects.csv", ["event_id"], [q("fire_effect")]),
    Spec("landtrendr_agreement.csv", ["fire_name", "run"], [q("spearman"), q("median_diff"), q("status_agreement"), q("n_points")]),
    Spec("landtrendr_agreement.csv", ["fire_name", "run"], [q("spearman"), q("median_diff"), q("status_agreement"), q("n_points")],
         new_file="landtrendr_agreement_rawinput.csv"),
    Spec("robustness.csv", ["variant"],
         [q("M1_sev4", "M1_sev4_lo", "M1_sev4_hi", "M1_sev4_p"), q("M1_dist", p="M1_dist_p"), q("M3_h4", "M3_h4_lo", "M3_h4_hi", "M3_h4_p"),
          q("M4_rain", p="M4_rain_p"), q("M4_recent", p="M4_recent_p"), q("M2_forest_4"), q("M2_forest_all"), q("M2_shrubland_4"),
          q("M2_shrubland_all"), q("recovered_share"), q("n_points"), q("block_size_m")]),
]
# The rain model's tables, compared when the old folder has them.
RAIN_SPECS = [
    Spec("rain/rain_model_coefficients.csv", ["version", "label", "term"], [q("estimate", "ci_lo", "ci_hi", "p_wcr")]),
    Spec("rain/h3_robustness.csv", ["row"], [q("beta_per10", "ci_lo", "ci_hi", "p")]),
]
HEADLINE = {"hypotheses_results.csv": None,
            "km_summary.csv": ("share_by_15", "not_recovered_2026"),
            "h4_results.csv": ("estimate",)}


def key_text(frame, keys):
    return frame[keys].astype(str).apply(lambda r: "; ".join(f"{k}={v}" for k, v in zip(keys, r)), axis=1)


def compare(old, new, keys, quantities, file):
    """One row per key and quantity: old, new, change, the move in old
    half-widths, the p-values and the flags."""
    o = old.assign(key=key_text(old, keys)).drop_duplicates("key").set_index("key")
    n = new.assign(key=key_text(new, keys)).drop_duplicates("key").set_index("key")
    rows = []
    for key in list(dict.fromkeys(list(o.index) + list(n.index))):
        for qty in quantities:
            in_old, in_new = key in o.index and qty.estimate in o, key in n.index and qty.estimate in n

            def num(frame, present, col):
                if not present or col is None or col not in frame:
                    return np.nan
                return pd.to_numeric(pd.Series([frame.loc[key, col]]), errors="coerce").iloc[0]
            ov, nv = num(o, in_old, qty.estimate), num(n, in_new, qty.estimate)
            lo, hi = num(o, in_old, qty.lo), num(o, in_old, qty.hi)
            op, np_ = num(o, in_old, qty.p), num(n, in_new, qty.p)
            status = "both" if (key in o.index and key in n.index) else ("old only" if key in o.index else "new only")
            both = status == "both" and np.isfinite(ov) and np.isfinite(nv)
            change = nv - ov if both else np.nan
            half = (hi - lo) / 2 if np.isfinite(lo) and np.isfinite(hi) and hi > lo else np.nan
            ratio = abs(change) / half if both and np.isfinite(half) else np.nan
            sign = bool(both and ov * nv < 0)
            cross = bool(both and np.isfinite(op) and np.isfinite(np_) and ((op < ALPHA) != (np_ < ALPHA)))
            move = bool(np.isfinite(ratio) and ratio > 1.0 + 1e-12)
            rows.append({"file": file, "key": key, "quantity": qty.estimate, "status": status, "old": ov, "new": nv,
                         "change": change, "old_lower": lo, "old_upper": hi, "new_lower": num(n, in_new, qty.lo),
                         "new_upper": num(n, in_new, qty.hi), "change_in_old_half_widths": ratio, "p_old": op, "p_new": np_,
                         "flag_sign_change": sign, "flag_p_crosses_5pct": cross, "flag_move": move,
                         "flagged": sign or cross or move})
    return pd.DataFrame(rows)


def compare_file(spec, old_dir, new_dir):
    old_path, new_path = Path(old_dir) / spec.file, Path(new_dir) / (spec.new_file or spec.file)
    label = spec.file if not spec.new_file else f"{spec.file} vs {spec.new_file}"
    # Like with like: when the old folder has the renamed file too (a copy of
    # an earlier rerun, not the archive), that file is compared with itself.
    if spec.new_file and (Path(old_dir) / spec.new_file).exists():
        old_path, label = Path(old_dir) / spec.new_file, spec.new_file
    if not old_path.exists() or not new_path.exists():
        status = "old file missing" if not old_path.exists() else "new file missing"
        return pd.DataFrame([{"file": label, "key": "", "quantity": "", "status": status, "flagged": False}])
    return compare(pd.read_csv(old_path), pd.read_csv(new_path), spec.keys, spec.quantities, label)


def main(old_dir=None, new_dir=None, prefix="comparison"):
    """old_dir: the results compared against (default: the archive). prefix:
    the name of the three files written into new_dir, so a second comparison
    (--old DIR --prefix NAME) sits beside the archive one."""
    old_dir, new_dir = Path(old_dir or result_paths.ARCHIVE), Path(new_dir or result_paths.RESULTS)
    if old_dir.resolve() == new_dir.resolve():
        raise SystemExit("old and new results are the same folder; set RESULTS_DIR to the rerun's folder")
    specs = SPECS + (RAIN_SPECS if (old_dir / "rain").is_dir() else [])
    table = pd.concat([compare_file(s, old_dir, new_dir) for s in specs], ignore_index=True)
    table.to_csv(new_dir / f"{prefix}.csv", index=False)
    flagged = table[table["flagged"].fillna(False).astype(bool)]
    flagged.to_csv(new_dir / f"{prefix}_flags.csv", index=False)
    head = table[table.apply(lambda r: r["file"] in HEADLINE and (HEADLINE[r["file"]] is None or r["quantity"] in HEADLINE[r["file"]]), axis=1)]
    head.to_csv(new_dir / f"{prefix}_headline.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", 400)
    counts = table.groupby("file").agg(rows=("key", "size"), flagged=("flagged", lambda s: int(s.fillna(False).sum())),
                                       sign=("flag_sign_change", lambda s: int(s.fillna(False).sum())),
                                       p5=("flag_p_crosses_5pct", lambda s: int(s.fillna(False).sum())),
                                       move=("flag_move", lambda s: int(s.fillna(False).sum())),
                                       one_side=("status", lambda s: int((s != "both").sum())))
    print(counts.to_string())
    print(f"{len(table):,} rows, {len(flagged):,} flagged; wrote {new_dir}/{prefix}*.csv")
    return table


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default=None, help="the results folder compared against (default: the archive)")
    parser.add_argument("--prefix", default="comparison", help="name of the three files written")
    args = parser.parse_args()
    old = None if args.old is None else result_paths.resolve(args.old, None)
    main(old, prefix=args.prefix)
