"""Robustness check a, the NDVI recovery index (extras): NDVI recovery
curves and the two indices side by side.

Curves are built exactly as analysis/curves.py builds NBR's (weighted
median RI of kept burned points observed that year; weight = area weight x
the index's own censoring weight; plain cluster bootstrap, 33 clusters, 999
draws, seed 42), with NDVI's RI and NDVI's censoring weights:
  severity      by severity class, forest and shrubland (NDVI)
  pooled        pooled over severity, by vegetation group, for NBR and NDVI,
                so the two indices can be read on one scale (Hislop et al.,
                2018, is cited for context only, in words; none of its
                results is used)
Time to recovery by severity for both indices: the older-fire Kaplan-Meier
share recovered by years 5, 10 and 15 and the median (analysis/km.py's
KMStatistic, upper bound), point estimates, with each index's own
thresholds, recovery outcome and censoring weights.

Writes data/results/ndvi_curves.csv, ndvi_km.csv and ndvi_thresholds.csv;
the figures are drawn by analysis/robustness_plots.py.
Usage: .venv/bin/python analysis/ndvi_check.py

References (docs/references_checked.md):
  Hislop, S., Jones, S., Soto-Berelov, M., Skidmore, A., Haywood, A., & Nguyen, T. H. (2018).
    Using Landsat spectral indices in time-series to assess wildfire disturbance and recovery.
    Remote Sensing, 10(3), 460. https://doi.org/10.3390/rs10030460
"""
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
import curves  # noqa: E402
import km  # noqa: E402
import robustness as rb  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
INDICES = ("nbr", "ndvi")


def load_panel(con, idx):
    """curves.load_panel for either index."""
    df = con.execute(f"""
        SELECT y.point_id, y.event_id, y.rel_year, y.ri_{idx} AS ri, m.veg_group, m.fire_group,
               m.severity_class, m.area_weight
        FROM mart_point_year AS y JOIN mart_point_recovery AS m USING (point_id)
        WHERE NOT y.is_control AND y.period = 'post' AND y.valid AND y.is_natural
    """).df()
    w = pd.read_parquet(RESULTS / "ipcw_weights.parquet")
    w = w.loc[w["idx"] == idx, ["point_id", "rel_year", "weight"]]
    df = df.merge(w, on=["point_id", "rel_year"], how="left", validate="one_to_one")
    if df["weight"].isna().any() or df["ri"].isna().any():
        raise ValueError("a valid, natural post-fire summer has no RI or censoring weight")
    return df.rename(columns={"weight": "ipcw"}).assign(w=lambda d: d["area_weight"] * d["ipcw"])


class Both:
    """NDVI's severity cells and both indices' severity-pooled cells."""

    def __init__(self, panels):
        self.fires = np.array(sorted(panels["nbr"]["event_id"].unique()))
        self.cells = {}
        for idx, panel in panels.items():
            code = np.searchsorted(self.fires, panel["event_id"].to_numpy())
            panel = panel.assign(code=code)
            if idx == "ndvi":
                for (veg, sev, year), g in panel.groupby(["veg_group", "severity_class",
                                                          "rel_year"]):
                    self.cells[("severity", idx, veg, str(sev), int(year))] = curves.Cell(
                        g["ri"], g["w"], g["code"])
            for (veg, year), g in panel.groupby(["veg_group", "rel_year"]):
                self.cells[("pooled", idx, veg, "all", int(year))] = curves.Cell(
                    g["ri"], g["w"], g["code"])

    def statistic(self, copies_by_fire):
        copies = copies_by_fire.reindex(self.fires).fillna(0).to_numpy(dtype=float)
        return {"|".join(map(str, k)): c.median(copies) for k, c in self.cells.items()}


def km_by_severity(con):
    rows = []
    for idx in INDICES:
        v = rb.Variant("a", idx, idx, idx=idx)
        inp = rb.load_inputs(con)
        thresholds = rb.thresholds_for(inp, v)
        pts = rb.VariantPoints(inp.points, inp.summers, idx, rb.censoring_weights(inp, v))
        stat = km.KMStatistic(pts)(pts.outcomes(rb.recovery(inp, thresholds, idx)))
        for veg in km.VEG_GROUPS:
            for sev in ("1", "2", "3", "4", "all"):
                key = f"older|upper|{veg}|{sev}"
                rows.append({"idx": idx, "veg_group": veg, "severity": sev,
                             **{f"share_by_{t}": stat[f"F|{key}|{t}"] for t in km.REPORT_YEARS},
                             "median": stat[f"median|{key}"],
                             "not_recovered_2026": stat[f"notrec2026|{key}"]})
    return pd.DataFrame(rows)


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    panels = {idx: load_panel(con, idx) for idx in INDICES}
    fire_cluster = con.execute("SELECT event_id, cluster_id FROM mart_fire_summary "
                               "ORDER BY event_id").df().set_index("event_id")["cluster_id"]
    thresholds = (con.execute("SELECT veg_group, idx, bin, tau_pooled FROM int_thresholds_binned")
                  .df().groupby(["idx", "veg_group", "bin"])
                  .agg(median_tau_pooled=("tau_pooled", "median"), n_fires=("tau_pooled", "size"))
                  .reset_index())
    kms = km_by_severity(con)
    con.close()

    both = Both(panels)
    start = time.perf_counter()
    result = bs.run_plain(lambda s: both.statistic(s.copies), fire_cluster)
    print(f"plain bootstrap: {len(result.draws)} draws, {time.perf_counter() - start:.1f} s")
    parts = pd.Series(result.estimate.index).str.split("|", expand=True)
    table = pd.DataFrame({"curve": parts[0], "idx": parts[1], "veg_group": parts[2],
                          "group": parts[3], "rel_year": parts[4].astype(int),
                          "median": result.estimate.to_numpy(),
                          "lower": result.intervals["lower"].to_numpy(),
                          "upper": result.intervals["upper"].to_numpy(),
                          "n_missing_draws": result.intervals["n_missing"].to_numpy()})
    n = []
    for idx, panel in panels.items():
        for keys, cols in ((["veg_group", "severity_class", "rel_year"], "severity"),
                           (["veg_group", "rel_year"], "pooled")):
            c = panel.groupby(keys).agg(n_fires=("event_id", "nunique"),
                                        n_points=("point_id", "size")).reset_index()
            c["group"] = c["severity_class"].astype(str) if cols == "severity" else "all"
            n.append(c.drop(columns=[k for k in ["severity_class"] if k in c]).assign(
                curve=cols, idx=idx))
    table = table.merge(pd.concat(n, ignore_index=True),
                        on=["curve", "idx", "veg_group", "group", "rel_year"], how="left")
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.sort_values(["curve", "idx", "veg_group", "group", "rel_year"]).to_csv(
        RESULTS / "ndvi_curves.csv", index=False)
    kms.to_csv(RESULTS / "ndvi_km.csv", index=False)
    thresholds.to_csv(RESULTS / "ndvi_thresholds.csv", index=False)
    show = table[(table["curve"] == "pooled") & table["rel_year"].isin([1, 3, 5, 10, 15])]
    print(show.pivot_table(index=["veg_group", "rel_year"], columns="idx", values="median")
          .round(3).to_string())
    print(kms.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
