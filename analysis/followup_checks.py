"""Four exploratory checks added after the results were seen, following a
critique of the findings draft (docs/followup_checks_spec.md, committed before
any of them was run). No pass rule, no adjustment for
multiple tests. The registered definitions, hypotheses and verdicts are not
changed, and nothing here replaces a registered number.

  a  Falling back. The registered rule is a first passage. Among recovered
     points: the share with a later observed summer below its bar, and with
     two in a row; overall, in 2013 to 2016 and outside those years. The
     share at or above the bar in years 10 and 15 (older fires, weighted for
     censoring), and H4's test on the year-15 state.
  b  Share of the drop regained: G_t = (RI_t - RI_1) / (1 - RI_1) at years 3
     and 15, defined for points whose year-1 index is below their fire's bar
     for years 1 to 5 (sensitivity row: 1 - RI_1 at least 0.10); medians by
     vegetation group and severity, and stage 1 refitted on G_3.
  c  The registered Kaplan-Meier share not recovered at years 15 and 20
     (older fires), with the points and fires at risk at each.
  d  The registered hazard model on robustness check j's six-summer baseline
     build: recent against older fires; and each recent fire's baseline years.
  e  The Rambachan-Roth relative-magnitudes bounds with the scale taken only
     from pre-fire changes outside the three-summer window
     (analysis/honestdid_scale.R), beside the registered ones.

NBR, the main warehouse, the registered thresholds and recovery outcome, the
censoring weights of the second-round rerun. Writes into the results folder
under followup/.

Usage: RESULTS_DIR=data/results_v2 FIGURES_DIR=docs/figures_v2 \\
       .venv/bin/python analysis/followup_checks.py [--only a|b|c|d]
The script stops if RESULTS_DIR is not set (it would point at the archive).
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import bootstrap as bs  # noqa: E402
import config  # noqa: E402
import result_paths  # noqa: E402
import survival as sv  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
RESULTS = result_paths.RESULTS
OUT = RESULTS / "followup"
VEG_GROUPS = ("forest", "shrubland")
SEVERITIES = (1, 2, 3, 4)
DROUGHT_YEARS = (2013, 2016)           # the drought window set in docs/followup_checks_spec.md
STATE_YEARS = (10, 15)
KM_YEARS = (15, 20)
FLOOR = 0.10                           # the sensitivity row's smallest year-1 drop; this project's own setting
SEED = config.SEED


# ------------------------------------------------------------ a. falling back

def fall_back_flags(obs, confirm, years=None, outside=False):
    """Per recovered point: how many observed summers it has after its
    confirming summer (n_later), whether one of them is below its bar
    (any_below), how many successive pairs of them there are (n_pairs) and
    whether one pair is below twice (two_in_a_row).

    obs: one row per observed post-fire summer with point_id, rel_year, above
    (at or above its bar) and summer_year. confirm: point_id -> the year since
    fire of the confirming summer, for recovered points only. years (lo, hi):
    count only later summers whose calendar year is inside the window, or
    outside it with outside=True; a pair counts when both its summers do.
    Successive means next in the point's observed summers, gaps stepped over."""
    confirm = pd.Series(confirm)
    o = obs[obs["point_id"].isin(confirm.index)].sort_values(["point_id", "rel_year"])
    if set(confirm.index) - set(o["point_id"]):
        raise ValueError("a recovered point has no observed summer")
    later = o[o["rel_year"].to_numpy() > o["point_id"].map(confirm).to_numpy()].copy()
    later["below"] = ~later["above"].astype(bool)
    if years is None:
        later["inside"] = True
    else:
        inside = later["summer_year"].between(*years)
        later["inside"] = ~inside if outside else inside
    g = later.groupby("point_id", sort=False)
    later["next_below"] = g["below"].shift(-1)
    later["next_inside"] = g["inside"].shift(-1)
    pair = later["inside"] & later["next_inside"].eq(True)
    later["pair"] = pair
    later["pair_below"] = pair & later["below"] & later["next_below"].eq(True)
    later["counted_below"] = later["inside"] & later["below"]
    t = later.groupby("point_id").agg(n_later=("inside", "sum"), any_below=("counted_below", "any"),
                                      n_pairs=("pair", "sum"), two_in_a_row=("pair_below", "any"))
    t = t.reindex(confirm.index)
    out = pd.DataFrame({"point_id": confirm.index, "n_later": t["n_later"].fillna(0).astype(int).to_numpy(),
                        "any_below": t["any_below"].eq(True).to_numpy(),
                        "n_pairs": t["n_pairs"].fillna(0).astype(int).to_numpy(),
                        "two_in_a_row": t["two_in_a_row"].eq(True).to_numpy()})
    return out


def _cells(frame):
    """(vegetation group, severity label, rows): each class, then all classes."""
    for veg in VEG_GROUPS:
        part = frame[frame["veg_group"] == veg]
        for sev in SEVERITIES:
            yield veg, str(sev), part[part["severity_class"] == sev]
        yield veg, "all", part


def fall_back_table(flags, points):
    """Area-weighted shares per vegetation group and severity (and all
    severities): among the recovered points with a later observed summer,
    the share with one below its bar; among those with two later summers in
    a row, the share with two below in a row; and both among all recovered
    points. Cells without a recovered point are left out."""
    d = flags.merge(points[["point_id", "event_id", "veg_group", "severity_class", "area_weight"]], on="point_id",
                    validate="one_to_one")
    rows = []
    for veg, sev, g in _cells(d):
        if not len(g):
            continue
        w = g["area_weight"].to_numpy(dtype=float)
        seen, pairs = (g["n_later"] > 0).to_numpy(), (g["n_pairs"] > 0).to_numpy()
        anyb, two = g["any_below"].to_numpy(), g["two_in_a_row"].to_numpy()

        def share(flag, among):
            return float((w * flag)[among].sum() / w[among].sum()) if among.any() else np.nan
        rows.append({"veg_group": veg, "severity": sev, "fires": g["event_id"].nunique(), "recovered_points": len(g),
                     "points_with_a_later_summer": int(seen.sum()),
                     "fires_with_a_later_summer": int(g["event_id"][seen].nunique()),
                     "median_later_summers": float(np.median(g["n_later"][seen])) if seen.any() else np.nan,
                     "share_any_below": share(anyb, seen),
                     "share_any_below_of_all_recovered": share(anyb, np.ones(len(g), dtype=bool)),
                     "points_with_two_later_in_a_row": int(pairs.sum()),
                     "share_two_in_a_row": share(two, pairs),
                     "share_two_in_a_row_of_all_recovered": share(two, np.ones(len(g), dtype=bool))})
    return pd.DataFrame(rows)


def state_sums(d):
    """Per fire and cell: the weight at or above the bar and the weight in
    all. d: event_id, veg_group, severity_class, w, above (one row per point
    observed in the year)."""
    d = d.assign(wa=d["w"] * d["above"].astype(float))
    fires = sorted(d["event_id"].unique())
    num, den = {}, {}
    for veg, sev, g in _cells(d):
        s = g.groupby("event_id")[["wa", "w"]].sum().reindex(fires, fill_value=0.0)
        num[f"{veg}|{sev}"], den[f"{veg}|{sev}"] = s["wa"], s["w"]
    return {"fires": fires, "num": pd.DataFrame(num), "den": pd.DataFrame(den)}


def state_shares(sums, copies):
    """Every cell's weighted share at or above the bar for these fire copies."""
    c = pd.Series(copies).reindex(sums["fires"], fill_value=0).to_numpy(dtype=float)
    num, den = c @ sums["num"].to_numpy(), c @ sums["den"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.Series(np.where(den > 0, num / den, np.nan), index=sums["num"].columns)


def state_h4_inputs(older, severity, forest, fire, above, observed, weight):
    """H4's sample (older fires, severity 3 and 4) restricted to points
    observed in year 15, with y = at or above the bar that year."""
    keep = np.asarray(older, dtype=bool) & np.isin(severity, (3, 4)) & np.asarray(observed, dtype=bool)
    w = np.asarray(weight, dtype=float)[keep]
    if np.any(w <= 0):
        raise ValueError("a point observed in year 15 has no censoring weight there")
    return {"y": np.asarray(above, dtype=float)[keep], "w": w, "fire": np.asarray(fire)[keep],
            "forest": np.asarray(forest, dtype=float)[keep]}


# ---------------------------------------------- b. share of the drop regained

def share_regained(ri_t, ri_1):
    """(RI_t - RI_1) / (1 - RI_1): the share of the year-1 shortfall regained."""
    ri_t, ri_1 = np.asarray(ri_t, dtype=float), np.asarray(ri_1, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ri_t - ri_1) / (1.0 - ri_1)


def defined_by_bar(ri_1, bar):
    """The rule: the year-1 index is observed and below the fire's bar for
    years 1 to 5 (at or above it, there is no drop to regain)."""
    ri_1, bar = np.asarray(ri_1, dtype=float), np.asarray(bar, dtype=float)
    with np.errstate(invalid="ignore"):
        return ~np.isnan(ri_1) & (ri_1 < bar)


def defined_by_floor(ri_1, floor=FLOOR):
    """The sensitivity row's rule: a year-1 drop of at least `floor`."""
    ri_1 = np.asarray(ri_1, dtype=float)
    with np.errstate(invalid="ignore"):
        return ~np.isnan(ri_1) & (1.0 - ri_1 >= floor - 1e-12)


# ------------------------------------- c. Kaplan-Meier at years 15 and 20

def km_at_years(end, event, W, group, n_groups, copies, fire, years=KM_YEARS):
    """The registered weighted Kaplan-Meier (analysis/survival.py) read at the
    given years: S (groups x years), and unweighted counts of points and
    fires still at risk at each year and of points recovering in it."""
    T = max(years)
    at, ev = sv.risk_sums(end, event, np.asarray(W)[:, :T], group, n_groups, copies)
    S = sv.km_survival(at, ev)[:, [t - 1 for t in years]]
    end, group, fire = np.asarray(end), np.asarray(group), np.asarray(fire)
    drawn = np.asarray(copies) > 0
    points = np.zeros((n_groups, len(years)), dtype=int)
    fires = np.zeros((n_groups, len(years)), dtype=int)
    events = np.zeros((n_groups, len(years)), dtype=int)
    for k in range(n_groups):
        for j, t in enumerate(years):
            m = (group == k) & drawn & (end >= t)
            points[k, j], fires[k, j] = int(m.sum()), len(np.unique(fire[m]))
            events[k, j] = int((m & (end == t) & np.asarray(event, dtype=bool)).sum())
    return {"S": S, "points_at_risk": points, "fires_at_risk": fires, "recoveries": events}


# --------------------------------------------------- d. baseline years

def count_years(years):
    y = np.asarray(list(years), dtype=int)
    return {"through_2012": int((y <= 2012).sum()), "in_2013_2016": int(((y >= 2013) & (y <= 2016)).sum())}


def refuse_archive(results):
    """These checks read and write the results of the second-round rerun only.
    Run without RESULTS_DIR set, the analysis scripts point at the archived
    first-round results; stop instead of reading archived censoring weights or
    writing into the archive."""
    if Path(results).resolve() == result_paths.ARCHIVE.resolve():
        raise SystemExit("RESULTS_DIR is not set: this would read and write the archived results. "
                         "Run with RESULTS_DIR=data/results_v2 FIGURES_DIR=docs/figures_v2.")


# ------------------------- e. Rambachan-Roth scale outside the window

RR_RULES = ("outside", "touching")


def change_of_s(num_pre, first_year=-6):
    """HonestDiD's index s -> the consecutive change it names (from, to), for
    num_pre pre-fire coefficients starting at first_year, reference next."""
    years = list(range(first_year, first_year + num_pre + 1))
    return {k - num_pre + 1: (years[k], years[k + 1]) for k in range(num_pre)}


def allowed_s(num_pre, rule):
    """outside: changes with both summers before the three-summer window;
    touching: also the one that ends in it; all: every change."""
    all_s = list(range(-(num_pre - 1), 1))
    return {"outside": all_s[:2], "touching": all_s[:3], "all": all_s}[rule]


def pre_changes(pre):
    """Consecutive changes of the pre-fire coefficients, the reference (0) last."""
    return np.diff(np.r_[np.asarray(pre, dtype=float), 0.0]).tolist()


def scale(pre, s_set):
    """The largest absolute change among those named by s_set."""
    ch = pre_changes(pre)
    return float(max(abs(ch[len(ch) - 1 + s]) for s in s_set))


def run_e(con):
    import json
    import subprocess
    cases = json.loads((RESULTS / "honestdid_cases.json").read_text())
    for c in cases:
        if c["num_pre"] != 5 or change_of_s(5)[0] != (-2, -1):
            raise SystemExit("a Rambachan-Roth case does not have the five pre-fire years -6 to -2")
    bounds, breakdowns = [], []
    for rule in RR_RULES:
        b, k = OUT / f"e_bounds_{rule}.csv", OUT / f"e_breakdown_{rule}.csv"
        subprocess.run(["Rscript", str(ROOT / "analysis" / "honestdid_scale.R"), str(RESULTS / "honestdid_cases.json"), rule,
                        str(b), str(k)], check=True)
        bounds.append(pd.read_csv(b))
        breakdowns.append(pd.read_csv(k))
    reg_b = pd.read_csv(RESULTS / "honestdid_bounds.csv")
    reg_b = reg_b[reg_b["restriction"] == "relative_magnitudes"][["group", "panel_group", "year", "M", "lb", "ub"]]
    reg_k = pd.read_csv(RESULTS / "honestdid_breakdown.csv")[["group", "panel_group", "year", "breakdown_mbar", "max_pre_change"]]
    B = pd.concat(bounds, ignore_index=True).merge(reg_b.rename(columns={"lb": "registered_lb", "ub": "registered_ub"}),
                                                   on=["group", "panel_group", "year", "M"], validate="many_to_one")
    K = pd.concat(breakdowns, ignore_index=True).merge(
        reg_k.rename(columns={"breakdown_mbar": "registered_breakdown_mbar", "max_pre_change": "registered_max_pre_change"}),
        on=["group", "panel_group", "year"], validate="many_to_one")
    changes = {(c["group"], c["panel_group"]): pre_changes(c["betahat"][:c["num_pre"]]) for c in cases}
    names = change_of_s(5)
    K["largest_change_years"] = [f"{names[int(np.argmax(np.abs(changes[(g, p)])) - 4)][0]} to "
                                 f"{names[int(np.argmax(np.abs(changes[(g, p)])) - 4)][1]}"
                                 for g, p in zip(K["group"], K["panel_group"])]
    K["registered_scale_inside_window"] = [int(np.argmax(np.abs(changes[(g, p)]))) - 4 in (-1, 0)
                                           for g, p in zip(K["group"], K["panel_group"])]
    if not np.allclose(K["registered_scale"], K["registered_max_pre_change"], rtol=0, atol=1e-12):
        raise SystemExit("the registered scale differs from the saved one")
    B.to_csv(OUT / "e_honestdid_outside_window_bounds.csv", index=False)
    K.to_csv(OUT / "e_honestdid_outside_window_breakdown.csv", index=False)
    return B, K


# ================================================================ pipelines

def _labels():
    return [(v, str(s)) for v in VEG_GROUPS for s in SEVERITIES] + [(v, "all") for v in VEG_GROUPS]


def run_a(con):
    import h4
    from points4c import Points, warehouse_outcomes
    pts = Points(con)
    out = pts.outcomes(warehouse_outcomes(con))
    obs = con.execute("""
        SELECT y.point_id, y.rel_year, y.summer_year, y.above_nbr AS above, y.ri_nbr AS ri, y.tau_nbr AS tau
        FROM mart_point_year AS y JOIN mart_point_recovery USING (point_id)
        WHERE NOT y.is_control AND y.rel_year >= 1 AND y.valid AND y.is_natural
        ORDER BY y.point_id, y.rel_year
    """).df()
    if obs["above"].isna().any() or not np.array_equal(obs["above"].to_numpy(bool), (obs["ri"] >= obs["tau"]).to_numpy()):
        raise SystemExit("an observed summer's flag differs from its index against its bar")
    if not (np.array_equal(pts.code[obs["point_id"]].to_numpy(), pts.obs_code) and np.array_equal(obs["rel_year"].to_numpy(), pts.obs_year)):
        raise SystemExit("the observed summers differ from the shared loader's")

    # a1: the confirming summer is the next observed summer after the recovery year
    rec = np.flatnonzero(out["recovered"])
    confirm_year = sv.next_observed(pts.obs_code, pts.obs_year, rec, out["recovery_upper"][rec])
    if np.any(confirm_year < 1):
        raise SystemExit("a recovery has no confirming summer")
    confirm = pd.Series(confirm_year, index=pts.df["point_id"].to_numpy()[rec])
    check = obs.set_index(["point_id", "rel_year"])["above"]
    rec_ids = pts.df["point_id"].to_numpy()[rec]
    if not (check.loc[list(zip(rec_ids, out["recovery_upper"][rec]))].all() and check.loc[list(zip(rec_ids, confirm_year))].all()):
        raise SystemExit("a recovery year or confirming summer is below its bar")
    tables = []
    for window, kwargs in (("all later summers", {}), ("2013 to 2016", {"years": DROUGHT_YEARS}),
                           ("outside 2013 to 2016", {"years": DROUGHT_YEARS, "outside": True})):
        flags = fall_back_flags(obs, confirm, **kwargs)
        tables.append(fall_back_table(flags, pts.df).assign(window=window))
        if not kwargs:
            flags.merge(pts.df[["point_id", "event_id", "fire_name", "veg_group", "fire_group", "severity_class"]],
                        on="point_id").to_csv(OUT / "a1_fall_back_points.csv", index=False)
    a1 = pd.concat(tables, ignore_index=True)
    a1.insert(0, "window", a1.pop("window"))
    a1.to_csv(OUT / "a1_fall_back.csv", index=False)

    # a2: state at years 10 and 15, older fires
    km_summary = pd.read_csv(RESULTS / "km_summary.csv")
    km_summary = km_summary[(km_summary["spec"] == "older") & (km_summary["bound"] == "upper")]
    cluster = pts.df.loc[pts.older].groupby("event_id")["cluster_id"].first()
    rows, states = [], {}
    for t in STATE_YEARS:
        o = obs[obs["rel_year"] == t].merge(pts.df[["point_id", "event_id", "veg_group", "fire_group", "severity_class",
                                                    "area_weight"]], on="point_id")
        o = o[o["fire_group"] == "older"]
        code = pts.code[o["point_id"]].to_numpy()
        o = o.assign(w=pts.W[code, t - 1])
        if (o["w"] <= 0).any():
            raise SystemExit(f"a point observed in year {t} has no censoring weight there")
        sums = state_sums(o)
        res = bs.run_plain(lambda s, sums=sums: state_shares(sums, s.copies).to_dict(), cluster)
        states[t] = o
        for veg, sev in _labels():
            key = f"{veg}|{sev}"
            part = o[(o["veg_group"] == veg) & ((o["severity_class"].astype(str) == sev) if sev != "all" else True)]
            k = km_summary[(km_summary["veg_group"] == veg) & (km_summary["severity"].astype(str) == sev)].iloc[0]
            rows.append({"year": t, "veg_group": veg, "severity": sev, "points_observed": len(part),
                         "fires": part["event_id"].nunique(), "share_at_or_above_bar": res.estimate[key],
                         "lower": res.intervals.loc[key, "lower"], "upper": res.intervals.loc[key, "upper"],
                         "registered_km_share_recovered_by_year": k[f"share_by_{t}"],
                         "registered_km_lower": k[f"share_by_{t}_lower"], "registered_km_upper": k[f"share_by_{t}_upper"]})
    pd.DataFrame(rows).to_csv(OUT / "a2_state_at_years.csv", index=False)

    # a3: H4's test on the year-15 state
    o15 = states[15]
    above = np.zeros(pts.n, dtype=bool)
    observed = np.zeros(pts.n, dtype=bool)
    code = pts.code[o15["point_id"]].to_numpy()
    above[code], observed[code] = o15["above"].to_numpy(bool), True
    d = state_h4_inputs(pts.older, pts.severity, (pts.df["veg_group"] == "forest").to_numpy(float),
                        pts.df["event_id"].to_numpy(), above, observed, pts.W[:, 14])
    r = h4.test_h4(d)
    reg = pd.read_csv(RESULTS / "h4_results.csv")
    sample = pts.older & np.isin(pts.severity, (3, 4))
    a3 = pd.DataFrame([{"what": "H4's test on the year-15 state (at or above the bar in year 15)", **r,
                        "points_in_h4_sample_classes": int(sample.sum()), "points_observed_in_year_15": int((sample & observed).sum())}])
    a3.to_csv(OUT / "a3_h4_on_year15_state.csv", index=False)
    return a1, pd.DataFrame(rows), a3, reg


def run_b(con):
    import stage1
    import wild_bootstrap as wb
    from curves import Cell
    from points4c import Points
    pts = Points(con)
    t15 = con.execute("SELECT event_id, tau_pooled FROM int_thresholds_binned WHERE idx = 'nbr' AND bin = '1-5'").df()
    bar = pts.df["event_id"].map(t15.set_index("event_id")["tau_pooled"]).to_numpy(dtype=float)
    ri1 = pts.ri_at(1)
    rules = {"below the fire's bar in year 1": defined_by_bar(ri1, bar), f"year-1 drop of at least {FLOOR:.2f}": defined_by_floor(ri1)}
    fires = np.array(sorted(pts.df["event_id"].unique()))
    fire_code = np.searchsorted(fires, pts.df["event_id"].to_numpy())
    cluster_all = pts.df.groupby("event_id")["cluster_id"].first()
    rows, counts = [], []
    for rule, ok1 in rules.items():
        for t in (3, 15):
            rit = pts.ri_at(t)
            scope = pts.older if t == 15 else np.ones(pts.n, dtype=bool)
            both = scope & ~np.isnan(ri1) & ~np.isnan(rit)
            use = both & ok1
            g = share_regained(rit, ri1)
            w = pts.W[:, t - 1]
            if np.any(w[use] <= 0):
                raise SystemExit(f"a point observed in year {t} has no censoring weight there")
            cells = {}
            for veg, sev in _labels():
                m = use & (pts.df["veg_group"].to_numpy() == veg) & ((pts.severity == int(sev)) if sev != "all" else True)
                b = both & (pts.df["veg_group"].to_numpy() == veg) & ((pts.severity == int(sev)) if sev != "all" else True)
                counts.append({"rule": rule, "year": t, "veg_group": veg, "severity": sev, "points_with_both_years": int(b.sum()),
                               "points_with_g_defined": int(m.sum()), "points_left_out": int((b & ~ok1).sum()),
                               "fires": len(np.unique(fire_code[m])), "smallest_g": float(g[m].min()) if m.any() else np.nan,
                               "largest_g": float(g[m].max()) if m.any() else np.nan,
                               "share_below_minus_1": float(np.mean(g[m] < -1)) if m.any() else np.nan,
                               "share_above_2": float(np.mean(g[m] > 2)) if m.any() else np.nan,
                               "median_ri_1": float(np.median(ri1[m])) if m.any() else np.nan})
                if m.any():
                    cells[f"{veg}|{sev}"] = Cell(g[m], w[m], fire_code[m])
            cl = cluster_all[pts.df.loc[scope, "event_id"].unique()]

            def statistic(s, cells=cells):
                c = s.copies.reindex(fires).fillna(0).to_numpy(dtype=float)
                return {k: cell.median(c) for k, cell in cells.items()}
            res = bs.run_plain(statistic, cl)
            for key in cells:
                veg, sev = key.split("|")
                rows.append({"rule": rule, "year": t, "veg_group": veg, "severity": sev, "median_share_regained": res.estimate[key],
                             "lower": res.intervals.loc[key, "lower"], "upper": res.intervals.loc[key, "upper"]})
    med = pd.DataFrame(rows).merge(pd.DataFrame(counts), on=["rule", "year", "veg_group", "severity"])
    med.to_csv(OUT / "b_share_regained.csv", index=False)

    # H1 refitted on G_3
    df = stage1.load(con)
    code = pts.code[df["point_id"]].to_numpy()
    if not np.allclose(df["ri_y3"].to_numpy(), pts.ri_at(3)[code], rtol=0, atol=1e-12):
        raise SystemExit("stage 1's year-3 index differs from the shared loader's")
    h1 = []

    def refit(frame, label, rule):
        X, _, beta = stage1.fit_main(frame)
        y, w, cl, cols = frame["ri_y3"].to_numpy(), frame["weight"].to_numpy(), frame["cluster_id"].to_numpy(), list(X.columns)
        for term, draws in (("sev2", config.N_DRAWS_WILD_OTHER), ("sev3", config.N_DRAWS_WILD_OTHER), ("sev4", config.N_DRAWS_WILD)):
            r = wb.wcr_test(y, X.to_numpy(), cl, cols.index(term), weights=w, n_draws=draws, seed=SEED)
            row = {"outcome": label, "rule": rule, "term": term, "beta": r["beta"], "se_cr1": r["se"], "p_wcr": r["p"],
                   "n_draws": draws, "points": len(frame), "fires": frame["event_id"].nunique(), "clusters": len(np.unique(cl))}
            if term == "sev4":
                row["ci_lo"], row["ci_hi"] = stage1.wcr_interval(y, X.to_numpy(), cl, cols.index(term), weights=w,
                                                                 n_draws=draws, seed=SEED)
            h1.append(row)
    refit(df, "year-3 recovery index (the registered H1, refitted here as a check)", "")
    saved = pd.read_csv(RESULTS / "stage1_coefficients.csv").set_index("term")
    if abs(h1[2]["beta"] - saved.loc["sev4", "beta"]) > 1e-9:
        raise SystemExit("the refit does not reproduce the saved H1")
    g3 = share_regained(df["ri_y3"].to_numpy(), ri1[code])
    for rule, ok1 in rules.items():
        keep = ok1[code]
        refit(df[keep].assign(ri_y3=g3[keep]).reset_index(drop=True), "share of the year-1 drop regained by year 3", rule)
    h1 = pd.DataFrame(h1)
    h1.to_csv(OUT / "b_h1_on_share_regained.csv", index=False)
    return med, h1


def run_c(con):
    import km
    from points4c import Points, warehouse_outcomes
    pts = Points(con)
    labels = _labels()
    sev_code = pts.veg * len(SEVERITIES) + (pts.severity - 1)
    g_sev = np.where(pts.older, sev_code, -1)
    g_all = np.where(pts.older, pts.veg, -1)
    stat = km.KMStatistic(pts)
    fire = pts.df["event_id"].to_numpy()

    def tables(out):
        end = stat.risk_end(out, "upper")
        W = stat.weights(out, "upper", end)
        a = km_at_years(end, out["recovered"], W, g_sev, len(VEG_GROUPS) * len(SEVERITIES), out["copies"], fire)
        b = km_at_years(end, out["recovered"], W, g_all, len(VEG_GROUPS), out["copies"], fire)
        return {k: np.vstack([a[k], b[k]]) for k in a}

    def statistic(out):
        t = tables(out)
        return {f"S|{veg}|{sev}|{year}": t["S"][i, j] for i, (veg, sev) in enumerate(labels) for j, year in enumerate(KM_YEARS)}

    main_out = pts.outcomes(warehouse_outcomes(con))
    t0 = tables(main_out)
    saved = pd.read_csv(RESULTS / "km_curves.csv")
    saved = saved[(saved["spec"] == "older") & (saved["bound"] == "upper") & (saved["rel_year"] == 15)]
    for i, (veg, sev) in enumerate(labels):
        s = saved[(saved["veg_group"] == veg) & (saved["severity"].astype(str) == sev)]["share_recovered"].iloc[0]
        if abs((1 - t0["S"][i, 0]) - s) > 1e-12:
            raise SystemExit(f"year 15 differs from the saved Kaplan-Meier curve ({veg}, {sev})")
    engine = bs.ClusterBootstrap(con)
    start = time.perf_counter()
    res = engine.run(lambda s: statistic(pts.outcomes(s.recovery)))
    print(f"c: re-pooling bootstrap, {len(res.draws)} draws in {time.perf_counter() - start:.0f} s, "
          f"{res.undefined_draws} draws with an undefined bin", flush=True)
    if not np.allclose(res.estimate.to_numpy(), pd.Series(statistic(main_out)).to_numpy(), equal_nan=True, rtol=0, atol=1e-12):
        raise SystemExit("draw 0 differs from the warehouse outcome")
    rows = []
    for i, (veg, sev) in enumerate(labels):
        for j, year in enumerate(KM_YEARS):
            key = f"S|{veg}|{sev}|{year}"
            rows.append({"veg_group": veg, "severity": sev, "year": year, "share_not_recovered": t0["S"][i, j],
                         "lower": res.intervals.loc[key, "lower"], "upper": res.intervals.loc[key, "upper"],
                         "draws_without_a_value": int(res.intervals.loc[key, "n_missing"]),
                         "points_at_risk": int(t0["points_at_risk"][i, j]), "fires_at_risk": int(t0["fires_at_risk"][i, j]),
                         "recoveries_in_that_year": int(t0["recoveries"][i, j])})
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "c_km_not_recovered.csv", index=False)
    # which fires are still at risk at each year (all severities)
    end = stat.risk_end(main_out, "upper")
    fr = []
    for year in KM_YEARS:
        m = pts.older & (end >= year)
        g = pts.df[m].groupby(["veg_group", "fire_name"]).size().rename("points_at_risk").reset_index().assign(year=year)
        fr.append(g)
    fires_at_risk = pd.concat(fr, ignore_index=True)
    ign = con.execute("SELECT fire_name, ignition_date FROM mart_fire_summary").df()
    fires_at_risk = fires_at_risk.merge(ign, on="fire_name")
    fires_at_risk.to_csv(OUT / "c_fires_at_risk.csv", index=False)
    return c, fires_at_risk


def run_d(con):
    import hazard
    import robustness as rb
    from points4c import Points, warehouse_outcomes

    def ratios(pts, out):
        rows_all = hazard.point_years(pts, out, "upper")
        res = []
        for veg in VEG_GROUPS:
            rows = rows_all[rows_all["veg_group"] == veg].reset_index(drop=True)
            X, beta, V, G = hazard.fit_group(rows)
            hr = hazard.hazard_ratios(beta, V, list(X.columns), G - 1)
            r = hr[hr["contrast"] == "recent vs older"].iloc[0]
            res.append({"veg_group": veg, "hr": r["hr"], "lower": r["lower"], "upper": r["upper"], "p": r["p"], "clusters": G,
                        "fires": rows["event_id"].nunique(), "points": rows["code"].nunique(), "point_years": len(rows),
                        "recoveries": int(rows["event"].sum())})
        return pd.DataFrame(res)

    pts = Points(con)
    main = ratios(pts, pts.outcomes(warehouse_outcomes(con)))
    saved = pd.read_csv(RESULTS / "hazard_ratios.csv")
    saved = saved[(saved["bound"] == "upper") & (saved["contrast"] == "recent vs older")].set_index("veg_group")
    if not np.allclose(main.set_index("veg_group")["hr"], saved["hr"].reindex(VEG_GROUPS), rtol=0, atol=1e-9):
        raise SystemExit("the main hazard ratios are not reproduced")

    # check j, exactly as analysis/robustness.run_variant builds it
    v = next(x for x in rb.VARIANTS if x.name == "six_summer_baseline")
    inp = v.prepare(rb.load_inputs(con), con)
    thresholds = rb.thresholds_for(inp, v)
    rec = rb.recovery(inp, thresholds, v.idx)
    p6 = rb.VariantPoints(inp.points, inp.summers, v.idx, rb.censoring_weights(inp, v))
    out6 = p6.outcomes(rec)
    s1, _ = rb.stage1_part(inp, p6, 99, 99, False)
    h4d = rb.IndexH4(p6, v.idx).build(out6, thresholds, p6.ipcw, "upper")
    h4_est = rb.h4.share_difference(h4d["y"], h4d["w"], h4d["forest"])
    row = pd.read_csv(RESULTS / "robustness.csv")
    row = row[row["variant"] == "six_summer_baseline"].iloc[0]
    if abs(s1["M1_sev4"] - row["M1_sev4"]) > 1e-9 or abs(h4_est - row["M3_h4"]) > 1e-9:
        raise SystemExit("the six-summer build does not reproduce its saved robustness row")
    six = ratios(p6, out6)
    d = pd.concat([main.assign(build="main (three-summer baseline)"), six.assign(build="six-summer baseline (check j)")],
                  ignore_index=True)
    d.insert(0, "build", d.pop("build"))
    d.to_csv(OUT / "d_hazard_six_summer.csv", index=False)

    # each recent fire's baseline years
    years = con.execute("""
        SELECT f.event_id, f.fire_name, f.veg_group, f.fire_group, f.ignition_date, s.rel_year, min(s.summer_year) AS summer_year,
               count(DISTINCT s.summer_year) AS n
        FROM mart_fire_summary AS f JOIN mart_point_recovery AS m USING (event_id)
        JOIN stg_point_summer AS s USING (point_id)
        WHERE s.rel_year BETWEEN -6 AND -1
        GROUP BY ALL ORDER BY f.event_id, s.rel_year
    """).df()
    if (years["n"] != 1).any():
        raise SystemExit("a fire's baseline summer has more than one calendar year")
    pre = rb.six_summer_pre_fire(con)
    burned = set(con.execute("SELECT point_id FROM mart_point_recovery").df()["point_id"])
    pre = pre[pre["point_id"].isin(burned)]
    usable = (pre["valid"] & (pre["nbr_raw"] > 0)).groupby(pre["point_id"]).sum()
    ev = con.execute("SELECT point_id, event_id FROM mart_point_recovery").df().set_index("point_id")["event_id"]
    all_six = (usable == 6).groupby(ev.reindex(usable.index).to_numpy()).mean()
    rows = []
    for (event, name, veg, group, ign), g in years.groupby(["event_id", "fire_name", "veg_group", "fire_group", "ignition_date"]):
        six_years = g["summer_year"].tolist()
        three = g[g["rel_year"] >= -3]["summer_year"].tolist()
        c3, c6 = count_years(three), count_years(six_years)
        rows.append({"fire_name": name, "veg_group": veg, "fire_group": group, "ignition_date": str(ign)[:10],
                     "three_summer_baseline_years": f"{min(three)} to {max(three)}", "three_through_2012": c3["through_2012"],
                     "three_in_2013_2016": c3["in_2013_2016"], "six_summer_baseline_years": f"{min(six_years)} to {max(six_years)}",
                     "six_through_2012": c6["through_2012"], "six_in_2013_2016": c6["in_2013_2016"],
                     "share_of_points_with_all_six_usable": float(all_six.get(event, np.nan))})
    b = pd.DataFrame(rows).sort_values(["fire_group", "veg_group", "ignition_date"]).reset_index(drop=True)
    b.to_csv(OUT / "d_baseline_years.csv", index=False)
    return d, b


def main(argv=None):
    import manifest
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["a", "b", "c", "d", "e"])
    args = parser.parse_args(argv)
    refuse_archive(RESULTS)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    for name, fn in (("a", run_a), ("b", run_b), ("c", run_c), ("d", run_d), ("e", run_e)):
        if args.only and args.only != name:
            continue
        start = time.perf_counter()
        con = duckdb.connect(str(WAREHOUSE), read_only=True)
        fn(con)
        con.close()
        print(f"{name}: done in {time.perf_counter() - start:.0f} s", flush=True)
    manifest.write(OUT, manifest.build({"main": WAREHOUSE}, {"step": "follow-up checks", "only": args.only or "all"},
                                       note="Exploratory checks added after the results were seen (docs/followup_checks_spec.md)."))


if __name__ == "__main__":
    main()
