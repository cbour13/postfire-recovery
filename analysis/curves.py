"""Recovery curves, NBR (decided before the first analysis was run).

Curve point: the weighted median RI of kept burned points with a valid,
natural summer in that year since fire, each weighted by its area weight x its
censoring weight at that year (analysis/ipcw.py). The median rule is the
project's weighted_quantile at 0.5 (sql/intermediate_models.py).

  severity       one line per severity class, panels forest and shrubland,
                 years 1 to 24 saved, 1 to 16 plotted (every older fire is
                 observed through year 16; recent fires drop out after years
                 6 to 9). Each panel also shows the median, across its fires,
                 of the partially pooled NBR threshold (tau_pooled) per bin.
  older_recent   older vs recent fires, years 1 to 6, by vegetation group,
                 pooled across severity (approximate: 8 to 10 fires and as
                 few as 7 clusters per line). Main version standardized
                 to one severity mix: within a panel each weight is multiplied
                 by (pooled share of the point's severity class) / (its fire
                 group's share of that class), both shares from area weights
                 over the panel's year 1-6 point-years (decided before the
                 first analysis was run).
                 The unadjusted version is saved as a check.

95% bands: plain cluster bootstrap (analysis/bootstrap.run_plain; 33 clusters,
999 draws, seed 42), percentile intervals. A draw multiplies each fire's rows
by its copies and recomputes the severity shares; censoring weights stay fixed.

Writes data/results/curves.csv, curves_thresholds.csv and curves_mix_shares.csv,
and draws docs/figures/day4_curves_by_severity.png (analysis/curves_plots.py).
docs/figures/curves_older_recent.png is drawn by analysis/survival_plots.py.
Usage: .venv/bin/python analysis/curves.py
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sql"))
sys.path.insert(0, str(ROOT / "analysis"))
from intermediate_models import _quantile_sorted  # noqa: E402
import bootstrap as bs  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
FIGURES = result_paths.FIGURES
VEG_GROUPS = ("forest", "shrubland")
FIRE_GROUPS = ("older", "recent")
SEVERITIES = (1, 2, 3, 4)
COMPARE_YEARS = range(1, 7)
PLOT_LAST_YEAR = 16


class Cell:
    """The rows behind one curve point, sorted by RI once. median(copies)
    is the weighted median with each row's weight times its fire's copies
    (and times its severity's factor, if given); missing if nothing is drawn."""

    def __init__(self, values, base, fire, severity=None):
        order = np.argsort(np.asarray(values, dtype=float), kind="stable")
        self.values = np.asarray(values, dtype=float)[order]
        self.base = np.asarray(base, dtype=float)[order]
        self.fire = np.asarray(fire)[order]
        self.severity = None if severity is None else np.asarray(severity)[order]

    def median(self, copies, severity_factor=None):
        w = self.base * copies[self.fire]
        if severity_factor is not None:
            w = w * severity_factor[self.severity]
        total = w.sum()
        if not total > 0:
            return np.nan
        return _quantile_sorted(self.values, w, 0.5)


def mix_factors(area, fire_group, copies):
    """Severity-mix factors for one panel. area: one row per fire, one column
    per severity class, the fire's area-weight sum over the panel's year 1-6
    point-years; fire_group and copies indexed like area. Returns
    (fire group x severity) pooled share / fire group's share."""
    a = area.mul(copies.reindex(area.index), axis=0)
    pooled = a.sum() / a.to_numpy().sum()
    by_group = a.groupby(fire_group.reindex(area.index)).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        share = by_group.div(by_group.sum(axis=1), axis=0)
        return pooled / share


# ------------------------------------------------------------------ the data

def load_panel(con):
    df = con.execute("""
        SELECT y.point_id, y.event_id, y.rel_year, y.ri_nbr AS ri, m.veg_group, m.fire_group,
               m.severity_class, m.area_weight
        FROM mart_point_year AS y JOIN mart_point_recovery AS m USING (point_id)
        WHERE NOT y.is_control AND y.period = 'post' AND y.valid AND y.is_natural
    """).df()
    w = pd.read_parquet(RESULTS / "ipcw_weights.parquet")
    w = w.loc[w["idx"] == "nbr", ["point_id", "rel_year", "weight"]]
    df = df.merge(w, on=["point_id", "rel_year"], how="left", validate="one_to_one")
    if df["weight"].isna().any() or df["ri"].isna().any():
        raise ValueError("a valid, natural post-fire summer has no RI or censoring weight")
    return df.rename(columns={"weight": "ipcw"}).assign(w=lambda d: d["area_weight"] * d["ipcw"])


class Curves:
    """Every curve point as a Cell, and the bootstrap statistic over them."""

    def __init__(self, panel):
        self.fires = np.array(sorted(panel["event_id"].unique()))
        code = np.searchsorted(self.fires, panel["event_id"].to_numpy())
        panel = panel.assign(code=code)
        self.severity, self.compare, self.area, self.group = {}, {}, {}, {}
        for (veg, sev, year), g in panel.groupby(["veg_group", "severity_class", "rel_year"]):
            self.severity[("severity", veg, str(sev), int(year))] = Cell(g["ri"], g["w"], g["code"])
        early = panel[panel["rel_year"].isin(COMPARE_YEARS)]
        for (veg, fg, year), g in early.groupby(["veg_group", "fire_group", "rel_year"]):
            self.compare[(veg, fg, int(year))] = Cell(g["ri"], g["w"], g["code"],
                                                      g["severity_class"])
        for veg, g in early.groupby("veg_group"):
            self.area[veg] = (g.pivot_table(index="event_id", columns="severity_class",
                                            values="area_weight", aggfunc="sum")
                              .reindex(columns=list(SEVERITIES)).fillna(0.0))
            self.group[veg] = g.groupby("event_id")["fire_group"].first()

    def statistic(self, copies_by_fire):
        copies = copies_by_fire.reindex(self.fires).fillna(0).to_numpy(dtype=float)
        out = {"|".join(map(str, k)): c.median(copies) for k, c in self.severity.items()}
        copies = pd.Series(copies, index=self.fires)
        factors = {veg: mix_factors(self.area[veg], self.group[veg], copies) for veg in self.area}
        for (veg, fg, year), cell in self.compare.items():
            out[f"older_recent_unadjusted|{veg}|{fg}|{year}"] = cell.median(copies.to_numpy())
            by_sev = np.full(max(SEVERITIES) + 1, np.nan)
            if fg in factors[veg].index:
                by_sev[list(SEVERITIES)] = factors[veg].loc[fg, list(SEVERITIES)].to_numpy()
            out[f"older_recent_standardized|{veg}|{fg}|{year}"] = cell.median(copies.to_numpy(),
                                                                               by_sev)
        return out


def counts(panel):
    sev = (panel.groupby(["veg_group", "severity_class", "rel_year"])
           .agg(n_fires=("event_id", "nunique"), n_points=("point_id", "size")).reset_index()
           .rename(columns={"severity_class": "group"}).assign(group=lambda d: d["group"].astype(str)))
    cmp = (panel[panel["rel_year"].isin(COMPARE_YEARS)]
           .groupby(["veg_group", "fire_group", "rel_year"])
           .agg(n_fires=("event_id", "nunique"), n_points=("point_id", "size")).reset_index()
           .rename(columns={"fire_group": "group"}))
    return pd.concat([sev.assign(curve="severity"),
                      cmp.assign(curve="older_recent_standardized"),
                      cmp.assign(curve="older_recent_unadjusted")], ignore_index=True)


def curve_table(result, n):
    parts = pd.Series(result.estimate.index).str.split("|", expand=True)
    table = pd.DataFrame({"curve": parts[0], "veg_group": parts[1], "group": parts[2],
                          "rel_year": parts[3].astype(int), "median": result.estimate.to_numpy(),
                          "lower": result.intervals["lower"].to_numpy(),
                          "upper": result.intervals["upper"].to_numpy(),
                          "n_missing_draws": result.intervals["n_missing"].to_numpy()})
    return table.merge(n, on=["curve", "veg_group", "group", "rel_year"], how="left",
                       validate="one_to_one").sort_values(["curve", "veg_group", "group", "rel_year"])


def mix_shares(panel):
    """Each fire group's area-weighted severity shares over year 1-6
    point-years (the rule) and over distinct points (a check)."""
    early = panel[panel["rel_year"].isin(COMPARE_YEARS)]
    rows = []
    for veg, g in early.groupby("veg_group"):
        points = g.drop_duplicates("point_id")
        for label, d in (("point_years", g), ("points", points)):
            pooled = d.groupby("severity_class")["area_weight"].sum()
            pooled /= pooled.sum()
            for fg, h in d.groupby("fire_group"):
                s = h.groupby("severity_class")["area_weight"].sum()
                s /= s.sum()
                for sev in SEVERITIES:
                    rows.append({"veg_group": veg, "fire_group": fg, "severity_class": sev,
                                 "basis": label, "share": s.get(sev, 0.0),
                                 "pooled_share": pooled.get(sev, 0.0)})
    return pd.DataFrame(rows)


def threshold_steps(con):
    """Median across each panel's fires of tau_pooled (NBR) per bin."""
    t = con.execute("SELECT veg_group, bin, tau_pooled FROM int_thresholds_binned "
                    "WHERE idx = 'nbr'").df()
    return (t.groupby(["veg_group", "bin"])
            .agg(median_tau_pooled=("tau_pooled", "median"), n_fires=("tau_pooled", "size"))
            .reset_index())


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    panel = load_panel(con)
    fire_cluster = con.execute("SELECT event_id, cluster_id FROM mart_fire_summary "
                               "ORDER BY event_id").df().set_index("event_id")["cluster_id"]
    steps = threshold_steps(con)
    con.close()
    print(f"panel: {len(panel):,} point-years, {panel['point_id'].nunique():,} points, "
          f"{panel['event_id'].nunique()} fires")

    curves = Curves(panel)
    start = time.perf_counter()
    result = bs.run_plain(lambda s: curves.statistic(s.copies), fire_cluster)
    print(f"plain bootstrap: {len(result.draws)} draws, {time.perf_counter() - start:.1f} s")

    table = curve_table(result, counts(panel))
    shares = mix_shares(panel)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "curves.csv", index=False)
    steps.to_csv(RESULTS / "curves_thresholds.csv", index=False)
    shares.to_csv(RESULTS / "curves_mix_shares.csv", index=False)

    wide = shares.pivot_table(index=["veg_group", "fire_group", "severity_class"],
                              columns="basis", values="share")
    print(f"largest gap between point-year and distinct-point severity shares: "
          f"{(wide['point_years'] - wide['points']).abs().max():.4f}")
    print(f"most missing draws in any curve point plotted: "
          f"{int(table.loc[table['rel_year'] <= PLOT_LAST_YEAR, 'n_missing_draws'].max())}")
    show = table[(table["curve"] == "severity") & table["rel_year"].isin([1, 3, 5, 10, 15])]
    print(show[["veg_group", "group", "rel_year", "median", "lower", "upper", "n_fires"]]
          .head(20).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    import curves_plots
    curves_plots.plot_all(table, steps, FIGURES)


if __name__ == "__main__":
    main()
