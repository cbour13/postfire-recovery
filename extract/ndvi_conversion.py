"""Fit and test the conversions between satellites for one index on the
pairs already on disk (section 5.1 of my written plan for the second round
of analysis, kept outside the repository; decision D2 (docs/deviations.md):
NDVI fitted on unadjusted NDVI with Landsat 8 as the reference scale).

Links: Landsat 5 to 7 on the 1999 to 2011 pairs
(data/interim/landsat5_check_values.csv) and Landsat 7 to 8 on the 2013 to
2016 pairs (data/interim/nbr_calibration_values.csv), both sampled at every
point of the 36 fires. Landsat 5 scenes use both links chained; Landsat 7
scenes use the second.

For each link and each candidate (sensor_conversion.CANDIDATES, simplest
first): the fit on all pairs, its map's monotonicity over the observed
range, T1 (leave one inference cluster out), T2 (leave one year out), T3
(T1's gaps on burned points in post-fire summers by years since fire) and
T4 (T1's gaps by fifth of M), with CR2 intervals by cluster. The first
candidate meeting the tolerance on every test is selected; if none does,
the script stops and reports all four.

Run from the project folder:
    .venv/bin/python -I extract/ndvi_conversion.py [--index ndvi|nbr] [--out DIR]
Writes <out>/<index>_<link>_{tests,by_year,fifths,t3}.csv, <index>_candidates.csv,
<index>_report.txt and, for a selected candidate, calibration/<index>_<link>.csv
(the form's parameters, read by the scene conversion). --out defaults to
data/results_v2/conversions; the calibration files are written only there.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harmonization_check as hc  # noqa: E402
import nbr_calibration as nc  # noqa: E402
import nbr_checks as nk  # noqa: E402
import sensor_conversion as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POINTS_CSV = ROOT / "data" / "raw" / "points.csv"
CALIBRATION_DIR = ROOT / "calibration"
DEFAULT_OUT = ROOT / "data" / "results_v2" / "conversions"
LINKS = {"l5_to_l7": ("L5", "L7", ROOT / "data" / "interim" / "landsat5_check_values.csv"),
         "l7_to_l8": ("L7", "L8", ROOT / "data" / "interim" / "nbr_calibration_values.csv")}
VALUE_COLUMN = {"ndvi": "ndvi_raw", "nbr": "nbr_raw"}


def link_pairs(link, index, points, fires):
    older, newer, path = LINKS[link]
    values = pd.read_csv(path)
    p, counts = nc.sensor_pairs(values, points, fires, older, newer)
    col = VALUE_COLUMN[index]
    pairs = p[["point_id", "summer", "event_id", "is_control", "veg_group", "cluster_id"]].assign(
        older=p[f"{col}_{older.lower()}"], newer=p[f"{col}_{newer.lower()}"])
    pairs["d"] = pairs["older"] - pairs["newer"]
    pairs["m"] = (pairs["older"] + pairs["newer"]) / 2
    return pairs.reset_index(drop=True), counts


def evaluate(pairs, rel, candidate):
    """Every test of one candidate on one link's pairs: tables and the verdict."""
    apply, forms = sc.fit_candidate(pairs, candidate)
    lo, hi = pairs["older"].min(), pairs["older"].max()
    monotone = all(sc.strictly_increasing(lambda x, g=g: apply(x, np.full(len(np.atleast_1d(x)), g)), lo, hi)
                   for g in pairs["veg_group"].unique())
    p = pairs.copy()
    p["t1"] = sc.held_out_gaps(p, candidate, "cluster_id")
    p["t2"] = sc.held_out_gaps(p, candidate, "summer")
    p["fifth"] = hc.level_bins(p["m"], np.zeros(len(p)), 5) + 1
    groups = nk.table_by(p, ["veg_group"], ["d", "t1", "t2"])
    by_year = nk.table_by(p, ["summer", "veg_group"], ["d", "t1", "t2"])
    fifths = nk.table_by(p, ["fifth"], ["d", "t1"])
    burned = p.merge(rel, on=["point_id", "summer"], how="left", validate="one_to_one")
    burned = burned[~burned["is_control"] & (burned["rel_year"] >= 1)].copy()
    burned["years_bin"] = sc.years_bin(burned["rel_year"])
    t3 = nk.table_by(burned, ["veg_group", "years_bin"], ["d", "t1"]) if len(burned) else pd.DataFrame(
        columns=["veg_group", "years_bin", "n", "clusters", "d_mean", "t1_mean"])
    failures = []
    if not monotone:
        failures.append("map not strictly increasing over the observed range")
    for test in ("t1", "t2"):
        ok, why = nk.group_rule(groups, f"{test}_mean", "d_mean")
        failures += [f"{test.upper()} {w}" for w in why]
    if len(t3):
        ok, why = nk.group_rule(t3, "t1_mean", "d_mean", label=("veg_group", "years_bin"), min_n=sc.MIN_PAIRS)
        failures += [f"T3 {w}" for w in why]
    for j, mean in zip(fifths["fifth"], fifths["t1_mean"]):
        if not abs(mean) < sc.FIFTH_LIMIT:
            failures.append(f"T4 fifth {j}: |mean| {abs(mean):.4f} not under {sc.FIFTH_LIMIT}")
    # The SD across clusters of the cluster-mean held-out gap (reported, not a pass condition).
    cluster_sd = float(p.groupby("cluster_id")["t1"].mean().std(ddof=1))
    return {"forms": forms, "groups": groups, "by_year": by_year, "fifths": fifths, "t3": t3,
            "monotone": monotone, "cluster_sd": cluster_sd, "failures": failures, "passed": not failures}


def form_rows(link, candidate, forms):
    rows = []
    for group, h in forms.items():
        row = {"link": link, "candidate": candidate, "group": group, "form": type(h).__name__.lower()}
        if isinstance(h, sc.Line):
            row.update(a=h.a, b=h.b, intercept=h.c, slope=h.d)
        else:
            row.update({f"knot{i + 1}": k for i, k in enumerate(h.knots)})
            row.update({f"coef{i + 1}": c for i, c in enumerate(h.coef)})
        rows.append(row)
    return rows


def main(index="ndvi", out=DEFAULT_OUT):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fires, rel = nk.load_fires_and_rel()
    points = pd.read_csv(POINTS_CSV)
    summary, lines, chosen = [], [], {}
    for link in LINKS:
        started = time.time()
        pairs, counts = link_pairs(link, index, points, fires)
        lines.append(f"{index} {link}: {len(pairs):,} pairs ({counts}), {pairs['cluster_id'].nunique()} clusters, "
                     f"summers {pairs['summer'].min()} to {pairs['summer'].max()}")
        print(lines[-1])
        results = {}
        for candidate in sc.CANDIDATES:
            r = evaluate(pairs, rel, candidate)
            results[candidate] = r
            summary.append({"index": index, "link": link, "candidate": candidate, "passed": r["passed"],
                            "monotone": r["monotone"], "cluster_sd_t1": r["cluster_sd"],
                            "failures": "; ".join(r["failures"]),
                            **{f"{g}_t1": v for g, v in zip(r["groups"]["veg_group"], r["groups"]["t1_mean"])},
                            **{f"{g}_t2": v for g, v in zip(r["groups"]["veg_group"], r["groups"]["t2_mean"])},
                            **{f"{g}_raw": v for g, v in zip(r["groups"]["veg_group"], r["groups"]["d_mean"])}})
            lines.append(f"  {candidate:<13} {'PASS' if r['passed'] else 'FAIL'}"
                         + (f" ({'; '.join(r['failures'])})" if r["failures"] else ""))
            print(lines[-1])
            for name in ("groups", "by_year", "fifths", "t3"):
                r[name].assign(candidate=candidate).to_csv(out / f"{index}_{link}_{candidate}_{name}.csv", index=False)
        table = pd.DataFrame([{"candidate": c, "passed": r["passed"]} for c, r in results.items()])
        selected = sc.select(table)
        chosen[link] = selected
        lines.append(f"  selected: {selected or 'NONE (nothing selected; all four reported)'}; {time.time() - started:.0f} s")
        print(lines[-1])
        if selected:
            rows = form_rows(link, selected, results[selected]["forms"])
            pd.DataFrame(rows).to_csv(out / f"{index}_{link}_selected_form.csv", index=False)
            if out == DEFAULT_OUT:
                CALIBRATION_DIR.mkdir(exist_ok=True)
                pd.DataFrame(rows).to_csv(CALIBRATION_DIR / f"{index}_{link}.csv", index=False)
    pd.DataFrame(summary).to_csv(out / f"{index}_candidates.csv", index=False)
    (out / f"{index}_report.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return chosen


if __name__ == "__main__":
    args = sys.argv[1:]
    idx = args[args.index("--index") + 1] if "--index" in args else "ndvi"
    folder = args[args.index("--out") + 1] if "--out" in args else DEFAULT_OUT
    main(idx, folder)
