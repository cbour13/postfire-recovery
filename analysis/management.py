"""Management checks (NBR; decided before the first analysis was run, with
the choices below settled among the design questions of the time-to-recovery
analysis).

a) Censoring shares. The area-weighted share of kept burned points censored
   by management and by reburn, by severity, severity x vegetation and fire.
   Headline: the NBR outcome's censor reason (the record ended by that
   event before an NBR recovery). Extra column: the natural record ended by
   that event at any time, recovered or not (stg_points.censor_reason).
b) Is treatment aimed at the worst land? Treated: the natural record ended by
   management with years 1 and 2 natural (first managed summer year 3 or
   later). Never treated (main): the record runs to the end of the
   data with no management record; check: no management record at
   all, reburned points included with their natural years. Fires: the 23
   with at least one treated point. Two regressions, RI in year 1 and in year
   2 (points with that summer observed), on treated + severity indicators
   (class 1 the reference) + one dummy per fire, weighted by area. p: wild
   cluster restricted bootstrap (analysis/wild_bootstrap.py), Webb, 999
   draws, seed 42, by inference cluster.
c) National park and wilderness only: stage 1 (analysis/stage1.py's model and
   inference) on park_or_wilderness points; the Kaplan-Meier part is in
   analysis/km.py (spec park_older). Approximate.
d) Tipping point. Older fires. A point censored before year 15 at year
   c, not recovered by c, is imputed with q = 1 - S(15) / S(c), S its
   severity x vegetation group's weighted Kaplan-Meier (analysis/km.py, upper
   bound, S(0) = 1); management-censored points get q (1 - delta), capped to
   [0, 1]; reburn- or gap-censored points get q. Points whose status by 15 is
   known keep it (spans_15 counted not recovered). Every point counts by its
   area weight (imputation replaces the censoring weights).
     H4(delta): the same linear probability model on these outcomes, WCR p
       (9,999 draws, seed 42, 18 fires); its Holm-adjusted p with the other
       four p-values fixed. It flips where that crosses 0.05.
     Forest severity 4 share recovered by 15: flips where it crosses 0.5.
   delta runs from -1 (managed land would have recovered at twice the rate)
   to 1 (not at all).

Writes data/results/management_censoring.csv, management_targeting.csv,
park_stage1.csv, tipping_grid.csv and tipping_flips.csv, and
docs/figures/tipping_point.png.
Usage: .venv/bin/python analysis/management.py (after km.py, h4.py and holm.py)

References (docs/references_checked.md):
  USDA Forest Service, Activity FACTS Common Attributes, Region 05,
    https://data.fs.usda.gov/geodata/edw/edw_resources/fc/Actv_CommonAttribute_PL_Region05.zip;
    downloaded Nov 7, 2026 (file date of the zip); the geodatabase files inside are dated Nov 1,
    2026, and no other extract date is recorded; used Nov 7, 2026.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import wild_bootstrap as wb  # noqa: E402

import config  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
FIGURES = result_paths.FIGURES
SEED = config.SEED
HORIZON = config.HORIZON
ALPHA = config.ALPHA
N_DRAWS_FAMILY = config.N_DRAWS_WILD        # H4 and the tipping point
N_DRAWS_OTHER = config.N_DRAWS_WILD_OTHER   # the targeting test and exploratory terms
DELTA_GRID = np.round(np.arange(-1.0, 1.0001, 0.05), 2)


# ------------------------------------------------------------ tipping point

def conditional_rate(S, c, horizon=HORIZON):
    """1 - S(horizon) / S(c), S given for years 1 .. T and S(0) = 1."""
    S = np.r_[1.0, np.asarray(S, dtype=float)]
    return 1 - S[horizon] / S[np.asarray(c, dtype=int)]


def impute(y, known, q, managed, delta):
    """Known outcomes kept; managed points q (1 - delta) capped to [0, 1]; others q."""
    fill = np.where(managed, np.clip(np.asarray(q) * (1 - delta), 0, 1), q)
    return np.where(known, y, fill).astype(float)


def find_flips(holds, lo, hi, step, tol=1e-3):
    """The nearest delta above and below 0 where holds(delta) differs from
    holds(0): a grid walk out from 0, then bisection. None if no change."""
    base = holds(0.0)

    def walk(end, sign):
        prev, d = 0.0, 0.0
        while sign * d < sign * end - 1e-12:
            d = min(d + step, end) if sign > 0 else max(d - step, end)
            if holds(d) != base:
                a, b = prev, d
                while abs(b - a) > tol:
                    m = (a + b) / 2
                    a, b = (m, b) if holds(m) == base else (a, m)
                return b
            prev = d
        return None

    return walk(hi, 1), walk(lo, -1)


class Tipping:
    def __init__(self, pts, out, S, other_p):
        """S: {(veg, severity): S(1..16)} for older fires; other_p: the raw p
        of H1, H2, H3, H5 as entered in Holm."""
        self.pts, self.other_p = pts, list(other_p)
        status = out["year15_status"]
        self.older = pts.older
        self.known = np.isin(status, ("recovered_by_15", "not_recovered_by_15", "spans_15"))
        self.censored = status == "censored_before_15"
        self.y = (status == "recovered_by_15").astype(float)
        self.managed = self.censored & (out["censor_reason"] == "management")
        q = np.full(pts.n, np.nan)
        veg = pts.df["veg_group"].to_numpy()
        for (v, sev), curve in S.items():
            m = self.censored & self.older & (veg == v) & (pts.severity == sev)
            q[m] = conditional_rate(curve, out["censor_year"][m])
        self.q = q
        self.forest = (veg == "forest").astype(float)
        self.fire = pts.df["event_id"].to_numpy()
        self.h4 = self.older & np.isin(pts.severity, (3, 4)) & (self.known | self.censored)

    def h4_test(self, delta):
        import holm
        m = self.h4
        y = impute(self.y, self.known, self.q, self.managed, delta)[m]
        X = np.column_stack([np.ones(m.sum()), self.forest[m]])
        out = wb.wcr_test(y, X, self.fire[m], 1, weights=self.pts.area[m], n_draws=N_DRAWS_FAMILY,
                          seed=SEED)
        p, _ = holm.bootstrap_p(out["p"], N_DRAWS_FAMILY)
        p_holm = holm.holm(np.r_[self.other_p[:3], p, self.other_p[3:]])[3]
        return {"h4_estimate": out["beta"], "h4_p": out["p"], "h4_p_holm": p_holm}

    def forest_share(self, delta, sev):
        m = self.older & (self.forest == 1) & (self.pts.severity == sev) & (self.known | self.censored)
        y = impute(self.y, self.known, self.q, self.managed, delta)[m]
        a = self.pts.area[m]
        return (a * y).sum() / a.sum()


def tipping(pts, out, km_stat_out, other_p):
    S = {(veg, sev): np.array([1 - km_stat_out[f"F|older|upper|{veg}|{sev}|{t}"]
                               for t in range(1, 17)])
         for veg in ("forest", "shrubland") for sev in (1, 2, 3, 4)}
    tp = Tipping(pts, out, S, other_p)
    grid = []
    for d in DELTA_GRID:
        row = {"delta": d, **tp.h4_test(d)}
        row.update({f"forest_share_sev{s}": tp.forest_share(d, s) for s in (1, 2, 3, 4)})
        grid.append(row)
    grid = pd.DataFrame(grid)

    h4_holds = lambda d: tp.h4_test(d)["h4_p_holm"] <= ALPHA  # noqa: E731
    base_share = tp.forest_share(0.0, 4)
    share_holds = lambda d: (tp.forest_share(d, 4) < 0.5) == (base_share < 0.5)  # noqa: E731
    flips = []
    for name, holds, text in (
            ("h4", h4_holds, "H4 significant at the Holm-adjusted 5% level"),
            ("forest_sev4", share_holds,
             f"forest severity-4 share recovered by 15 {'below' if base_share < 0.5 else 'at or above'} 0.5")):
        up, down = find_flips(holds, -1.0, 1.0, 0.05)
        near = [d for d in (up, down) if d is not None]
        flips.append({"conclusion": name, "statement_at_delta_0": text,
                      "holds_at_delta_0": bool(holds(0.0)), "delta_up": up, "delta_down": down,
                      "delta": min(near, key=abs) if near else np.nan})
    counts = {"h4_points": int(tp.h4.sum()),
              "h4_managed_before_15": int((tp.h4 & tp.managed).sum()),
              "h4_managed_forest": int((tp.h4 & tp.managed & (tp.forest == 1)).sum()),
              "h4_other_censored_before_15": int((tp.h4 & tp.censored & ~tp.managed).sum()),
              "forest_sev4_points": int((tp.older & (tp.forest == 1) & (pts.severity == 4)
                                         & (tp.known | tp.censored)).sum()),
              "forest_sev4_managed_before_15": int((tp.older & (tp.forest == 1)
                                                    & (pts.severity == 4) & tp.managed).sum())}
    # The extreme beyond the grid: every management-censored point recovered
    # by 15 (q (1 - delta) capped at 1 for a very negative delta).
    extreme = tp.h4_test(-1e9)
    counts.update(all_managed_recovered_h4_estimate=extreme["h4_estimate"],
                  all_managed_recovered_h4_p_holm=extreme["h4_p_holm"],
                  all_managed_recovered_forest_sev4_share=tp.forest_share(-1e9, 4))
    return grid, pd.DataFrame(flips), counts


# ------------------------------------------------------- censoring shares

def censoring_shares(con):
    df = con.execute("""
        SELECT m.point_id, m.event_id, m.fire_name, m.fire_group, m.veg_group,
               m.severity_class, m.area_weight, m.censor_reason_nbr, p.censor_reason AS natural_end
        FROM mart_point_recovery AS m JOIN stg_points AS p USING (point_id)
    """).df()
    for event in ("management", "reburn"):
        df[f"a_{event}"] = df["area_weight"] * (df["censor_reason_nbr"] == event)
        df[f"b_{event}"] = df["area_weight"] * (df["natural_end"] == event)
    cols = ["a_management", "a_reburn", "b_management", "b_reburn"]
    rows = []
    for level, keys in (("all", []), ("severity", ["severity_class"]),
                        ("severity_x_veg", ["veg_group", "severity_class"]),
                        ("fire", ["fire_name", "veg_group", "fire_group"])):
        g = df.groupby(keys) if keys else df.assign(_all="all").groupby("_all")
        s = g[cols].sum().div(g["area_weight"].sum(), axis=0)
        s["n_points"] = g.size()
        s = s.reset_index()
        s["group"] = s[keys].astype(str).agg(" | ".join, axis=1) if keys else "all"
        rows.append(s[["group", "n_points", *cols]].assign(level=level))
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns={"a_management": "share_management", "a_reburn": "share_reburn",
                               "b_management": "share_management_any_time",
                               "b_reburn": "share_reburn_any_time"})


# --------------------------------------------------------------- targeting

def treatment_groups(natural_end, last_natural, mgmt_year):
    """b's groups: treated (record ended by management with years 1 and 2
    natural), never treated to 2026 (natural to the end of the data, no
    management record) and no management record at all."""
    natural_end = np.asarray(natural_end, dtype=object)
    no_record = pd.isna(np.asarray(mgmt_year, dtype=object)).astype(bool)
    treated = (natural_end == "management") & (np.asarray(last_natural) >= 2)
    return treated, (natural_end == "none") & no_record, no_record


def targeting(con, pts):
    st = con.execute("""
        SELECT point_id, censor_reason AS natural_end, mgmt_year FROM stg_points
    """).df().set_index("point_id").reindex(pts.df["point_id"])
    treated, never, no_record = treatment_groups(st["natural_end"].to_numpy(), pts.last_natural,
                                                 st["mgmt_year"].to_numpy())
    controls = {"never_treated_to_2026": never, "no_management_record": no_record}
    fires = sorted(set(pts.df.loc[treated, "event_id"]))
    in_fires = pts.df["event_id"].isin(fires).to_numpy()
    rows = []
    for control, never in controls.items():
        for year in (1, 2):
            ri = pts.ri_at(year)
            m = in_fires & (treated | never) & ~np.isnan(ri)
            d = pts.df[m]
            fire_d = pd.get_dummies(d["event_id"]).astype(float)
            X = np.column_stack([treated[m].astype(float),
                                 *[(pts.severity[m] == k).astype(float) for k in (2, 3, 4)],
                                 fire_d.to_numpy()])
            out = wb.wcr_test(ri[m], X, d["cluster_id"].to_numpy(), 0, weights=pts.area[m],
                              n_draws=N_DRAWS_OTHER, seed=SEED)
            a, t = pts.area[m], treated[m]
            rows.append({"control": control, "rel_year": year, "treated_minus_never": out["beta"],
                         "se_cr1": out["se"], "p_wcr": out["p"], "n_draws": N_DRAWS_OTHER,
                         "n_treated": int(t.sum()), "n_never": int((~t).sum()),
                         "fires": d["event_id"].nunique(), "clusters": d["cluster_id"].nunique(),
                         "raw_mean_treated": (a[t] * ri[m][t]).sum() / a[t].sum(),
                         "raw_mean_never": (a[~t] * ri[m][~t]).sum() / a[~t].sum()})
    return pd.DataFrame(rows), fires


# ------------------------------------------------------------ park stage 1

def park_stage1(con):
    import stage1
    df = stage1.load(con)
    park = con.execute("SELECT point_id, park_or_wilderness FROM mart_point_recovery").df()
    df = df.merge(park, on="point_id", validate="one_to_one")
    df = df[df["park_or_wilderness"].fillna(False)].reset_index(drop=True)
    X, means, beta = stage1.fit_main(df)
    draws = {t: (N_DRAWS_FAMILY if t in stage1.FAMILY else N_DRAWS_OTHER) for t in stage1.TERMS}
    table = stage1.coefficient_table(df["ri_y3"].to_numpy(), X, df["cluster_id"].to_numpy(),
                                     df["weight"].to_numpy(), draws)
    full = pd.read_csv(RESULTS / "stage1_coefficients.csv").set_index("term")
    table["beta_all_points"] = table["term"].map(full["beta"])
    table["p_all_points"] = table["term"].map(full["p_wcr"])
    return table.assign(n_points=len(df), n_fires=df["event_id"].nunique(),
                        n_clusters=df["cluster_id"].nunique())


def main():
    import holm
    import km
    from points4c import Points, warehouse_outcomes
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    pts = Points(con)
    out = pts.outcomes(warehouse_outcomes(con))

    shares = censoring_shares(con)
    target, fires = targeting(con, pts)
    park = park_stage1(con)
    family = pd.read_csv(RESULTS / "hypotheses_results.csv").set_index("hypothesis")
    other_p = family.loc[["H1", "H2", "H3", "H5"], "p_raw"].to_numpy()
    grid, flips, counts = tipping(pts, out, km.KMStatistic(pts)(out), other_p)
    con.close()

    shares.to_csv(RESULTS / "management_censoring.csv", index=False)
    target.to_csv(RESULTS / "management_targeting.csv", index=False)
    park.to_csv(RESULTS / "park_stage1.csv", index=False)
    grid.to_csv(RESULTS / "tipping_grid.csv", index=False)
    flips.assign(**counts).to_csv(RESULTS / "tipping_flips.csv", index=False)

    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    print(shares[shares["level"] != "fire"].to_string(index=False, float_format=fmt))
    top = shares[shares["level"] == "fire"].sort_values("share_management", ascending=False)
    print(top.head(12).to_string(index=False, float_format=fmt))
    print(f"targeting fires: {len(fires)}")
    print(target.to_string(index=False, float_format=fmt))
    print(park[["term", "beta", "se_cr1", "p_wcr", "n_draws", "beta_all_points", "p_all_points",
                "n_points", "n_fires", "n_clusters"]].to_string(index=False, float_format=fmt))
    print(counts)
    print(grid[grid["delta"].isin([-1, -0.5, -0.25, 0, 0.25, 0.5, 1])]
          .to_string(index=False, float_format=fmt))
    print(flips.to_string(index=False))

    import survival_plots
    survival_plots.plot_tipping(grid, flips.set_index("conclusion")["delta"].to_dict(),
                             FIGURES / "tipping_point.png")


if __name__ == "__main__":
    main()
