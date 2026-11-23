"""Does shrubland's lower bar hold in NBR units? (docs/bar_scale_spec.md,
committed first; exploratory, added after the results were seen, for the
independent review's issue 3.) Reads the main warehouse; nothing is refitted.

Part 1, per vegetation group, over the controls' consecutive post-fire
summers behind the thresholds (recovery_models.load_control_ri): the weighted
spread of the yearly change in NBR and in the recovery index, the index units
per NBR unit, 1 / (baseline x trend), and the split of the shrubland/forest
spread ratio into an NBR part and a units part on the log scale.

Part 2, per fire and bin: the registered bar (tau_pooled) times the fire's
burned points' median baseline NBR, and the bar's shortfall in NBR units,
(1 - tau_pooled) x that baseline; per group the median over fires, and the
split of the shrubland/forest shortfall ratio into an NBR part and a baseline
part. The pre-set reading is in the specification.

Writes data/results_v2/bar_scale/.
Usage: RESULTS_DIR=data/results_v2 .venv/bin/python analysis/bar_scale.py
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "sql"):
    sys.path.insert(0, str(ROOT / sub))

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
MAIN_BIN = "11-15"
RI_TOL = 1e-9


def weighted_sd(x, w):
    """sqrt(sum w (x - mean_w)^2 / sum w)."""
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    m = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - m) ** 2, weights=w)))


def yearly_changes(rows):
    """Consecutive summers (t - 1 and t) of each control: the change in NBR
    and in RI, with the control's weight and the index units at t."""
    r = rows.sort_values(["point_id", "rel_year"], ignore_index=True)
    prev = r.groupby("point_id")[["rel_year", "nbr", "ri"]].shift(1)
    ok = (r["rel_year"] - prev["rel_year"]) == 1
    out = r.loc[ok, ["point_id", "rel_year", "weight", "units"]].copy()
    out["d_nbr"] = (r["nbr"] - prev["nbr"])[ok]
    out["d_ri"] = (r["ri"] - prev["ri"])[ok]
    return out.reset_index(drop=True)


def log_split(ratio, first, second):
    """log(ratio) = log(first) + log(second) + remainder; each part's share."""
    total = np.log(ratio)
    a, b = np.log(first), np.log(second)
    return {"first_share": float(a / total), "second_share": float(b / total),
            "remainder_share": float((total - a - b) / total)}


def bar_in_nbr(tau, baseline):
    """The bar times the baseline, and the bar's shortfall in NBR units."""
    return {"bar_times_baseline": float(tau * baseline), "shortfall_nbr": float((1 - tau) * baseline)}


def bars_split(shortfall_index_shrub, shortfall_index_forest, baseline_shrub, baseline_forest):
    """The shrubland/forest ratio of the shortfall in index units, split into
    the ratio in NBR units and the inverse ratio of the baselines."""
    index_ratio = shortfall_index_shrub / shortfall_index_forest
    nbr_ratio = (shortfall_index_shrub * baseline_shrub) / (shortfall_index_forest * baseline_forest)
    baseline_ratio = baseline_forest / baseline_shrub
    s = log_split(index_ratio, nbr_ratio, baseline_ratio)
    return {"index_ratio": float(index_ratio), "nbr_ratio": float(nbr_ratio), "inverse_baseline_ratio": float(baseline_ratio),
            "nbr_share": s["first_share"], "baseline_share": s["second_share"]}


def reading(baseline_share, shortfall_nbr_shrub, shortfall_nbr_forest):
    """The specification's pre-set reading."""
    return {"mainly_from_dividing_by_a_low_baseline": bool(baseline_share > 0.5),
            "holds_in_nbr_units": bool(shortfall_nbr_shrub > shortfall_nbr_forest)}


def load(con):
    import recovery_models as rm
    block = con.execute("SELECT DISTINCT block_size_m FROM int_block_size").fetchall()[0][0]
    c = rm.load_control_ri(con, block)
    c = c[c["ri_nbr"].notna()][["event_id", "veg_group", "point_id", "rel_year", "ri_nbr", "weight"]]
    nbr = con.execute("SELECT point_id, rel_year, nbr FROM stg_point_summer WHERE rel_year >= 1").df()
    base = con.execute("SELECT point_id, baseline_nbr FROM stg_point_screen").df()
    trend = con.execute("SELECT event_id, rel_year, trend FROM int_control_trend WHERE idx = 'nbr'").df()
    c = (c.merge(nbr, on=["point_id", "rel_year"], how="left", validate="one_to_one")
          .merge(base, on="point_id", how="left", validate="many_to_one")
          .merge(trend, on=["event_id", "rel_year"], how="left", validate="many_to_one"))
    c["units"] = 1.0 / (c["baseline_nbr"] * c["trend"])
    gap = float((c["ri_nbr"] - c["nbr"] * c["units"]).abs().max())
    if not gap <= RI_TOL:
        raise SystemExit(f"STOP: the controls' RI is not NBR / (baseline x trend): largest gap {gap}")
    thr = con.execute("SELECT event_id, veg_group, bin, tau_pooled FROM int_thresholds_binned WHERE idx = 'nbr'").df()
    burned = con.execute("SELECT event_id, area_weight, baseline_nbr FROM mart_point_recovery").df()
    names = con.execute("SELECT event_id, fire_name, fire_group FROM stg_fires").df()
    return c.rename(columns={"ri_nbr": "ri"}), thr, burned, names, gap


def main():
    import intermediate_models as im
    import manifest
    import result_paths
    out = result_paths.RESULTS / "bar_scale"
    if result_paths.RESULTS != ROOT / "data" / "results_v2":
        raise SystemExit("set RESULTS_DIR=data/results_v2")
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    c, thr, burned, names, gap = load(con)
    con.close()

    # Part 1
    rows = []
    for g, part in c.groupby("veg_group", sort=True):
        d = yearly_changes(part.rename(columns={"ri": "ri"}))
        per_point = part.groupby("point_id")
        lvl_nbr = part["nbr"] - per_point["nbr"].transform("mean")
        lvl_ri = part["ri"] - per_point["ri"].transform("mean")
        pts = part.drop_duplicates("point_id")
        rows.append({"veg_group": g, "control_summers": len(part), "yearly_changes": len(d), "controls": pts["point_id"].nunique(),
                     "fires": part["event_id"].nunique(),
                     "sd_yearly_change_nbr": weighted_sd(d["d_nbr"], d["weight"]),
                     "sd_yearly_change_ri": weighted_sd(d["d_ri"], d["weight"]),
                     "mean_index_units_per_nbr_unit": float(np.average(d["units"], weights=d["weight"])),
                     "median_baseline_nbr_controls": float(im.weighted_quantile(pts["baseline_nbr"].to_numpy(), pts["weight"].to_numpy(), 0.5)),
                     "sd_level_around_own_mean_nbr": weighted_sd(lvl_nbr, part["weight"]),
                     "sd_level_around_own_mean_ri": weighted_sd(lvl_ri, part["weight"])})
    spread = pd.DataFrame(rows).set_index("veg_group")
    s, f = spread.loc["shrubland"], spread.loc["forest"]
    split_rows = []
    for what, ri_col, nbr_col in (("yearly change", "sd_yearly_change_ri", "sd_yearly_change_nbr"),
                                  ("level around own mean", "sd_level_around_own_mean_ri", "sd_level_around_own_mean_nbr")):
        ratios = (s[ri_col] / f[ri_col], s[nbr_col] / f[nbr_col], s["mean_index_units_per_nbr_unit"] / f["mean_index_units_per_nbr_unit"])
        sp = log_split(*ratios)
        split_rows.append({"spread": what, "ri_ratio_shrub_over_forest": ratios[0], "nbr_ratio": ratios[1], "units_ratio": ratios[2],
                           "nbr_share": sp["first_share"], "units_share": sp["second_share"], "remainder_share": sp["remainder_share"],
                           "larger_part": "units (dividing by a low baseline)" if sp["second_share"] > sp["first_share"] else "NBR"})

    # Part 2
    med = burned.groupby("event_id").apply(lambda d: im.weighted_quantile(d["baseline_nbr"].to_numpy(), d["area_weight"].to_numpy(), 0.5),
                                           include_groups=False).rename("median_baseline_nbr_burned")
    b = thr.merge(med, left_on="event_id", right_index=True, how="left").merge(names, on="event_id", how="left")
    b["bar_times_baseline"] = b["tau_pooled"] * b["median_baseline_nbr_burned"]
    b["shortfall_index"] = 1 - b["tau_pooled"]
    b["shortfall_nbr"] = b["shortfall_index"] * b["median_baseline_nbr_burned"]
    cols = ["tau_pooled", "median_baseline_nbr_burned", "bar_times_baseline", "shortfall_index", "shortfall_nbr"]
    by_group = b.groupby(["bin", "veg_group"])[cols].median().join(b.groupby(["bin", "veg_group"]).size().rename("fires")).reset_index()
    split2 = []
    for bin_, g in by_group.groupby("bin", sort=False):
        g = g.set_index("veg_group")
        sp = bars_split(g.loc["shrubland", "shortfall_index"], g.loc["forest", "shortfall_index"],
                        g.loc["shrubland", "median_baseline_nbr_burned"], g.loc["forest", "median_baseline_nbr_burned"])
        r = reading(sp["baseline_share"], g.loc["shrubland", "shortfall_nbr"], g.loc["forest", "shortfall_nbr"])
        split2.append({"bin": bin_, "main": bin_ == MAIN_BIN, **sp, "shortfall_nbr_shrubland": g.loc["shrubland", "shortfall_nbr"],
                       "shortfall_nbr_forest": g.loc["forest", "shortfall_nbr"], **r})

    spread.reset_index().to_csv(out / "spread_by_group.csv", index=False)
    pd.DataFrame(split_rows).to_csv(out / "spread_split.csv", index=False)
    b.sort_values(["veg_group", "fire_name", "bin"]).to_csv(out / "bars_by_fire.csv", index=False)
    by_group.to_csv(out / "bars_by_group.csv", index=False)
    pd.DataFrame(split2).to_csv(out / "bars_split.csv", index=False)
    manifest.write(out, manifest.build({"main": WAREHOUSE}, {"ri_check_largest_gap": gap, "main_bin": MAIN_BIN,
                                                               "spec": "docs/bar_scale_spec.md"},
                                       note="Exploratory, added after the results were seen (independent review, issue 3)."))
    pd.set_option("display.width", 250)
    print(f"RI = NBR / (baseline x trend): largest gap {gap:.1e}")
    print(spread.round(4).to_string())
    print(pd.DataFrame(split_rows).round(4).to_string(index=False))
    print(by_group.round(4).to_string(index=False))
    print(pd.DataFrame(split2).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
