"""A diagnostic added after the band candidates' results were seen; it
decides nothing and changes no list or rule.

The committed list of cells the index-level NBR map passed
(calibration/passed_cells_indexmap_nbr.csv) took its MODIS and diagnostic
cells from the tables of the NBR-correction checks, which were computed on the
first-round warehouse (inclusion screens on mapped values, 24,940 kept
controls). The band candidates were judged on the warehouse rebuilt under the
sample rules (screens on original values, 24,431 kept controls). This script
re-evaluates the index-level map itself on that rebuilt warehouse's kept
sample for those cells, so a candidate's miss can be told apart from the
change of sample.

Run from the project folder (while data/warehouse.duckdb is the sample-rule
build, whose nbr column is the index-level map):
    .venv/bin/python -I analysis/indexmap_current_sample.py
Writes data/results_v2/band_calibration/indexmap_on_phase3_sample_modis_nbr.csv
and indexmap_on_phase3_sample_cells.csv.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "analysis"))
import band_calibration as bc  # noqa: E402
import correction_checks as cc  # noqa: E402
import modis_diagnostics as md  # noqa: E402
import passed_cells as pc  # noqa: E402

OUT = bc.OUT
NOTE = ("index-level map on the kept sample of the sample-rule rebuild; computed after the candidates' results were seen; "
        "diagnostic only")


def main():
    pd.set_option("display.width", 250)
    con = duckdb.connect(str(bc.WAREHOUSE), read_only=True)
    not_indexmap = con.execute("""SELECT count(*) FROM stg_point_summer AS s CROSS JOIN raw_nbr_calibration AS c
                                  WHERE s.summer_year <= c.last_summer
                                    AND abs(s.nbr - (c.intercept + c.slope * s.nbr_raw)) > 1e-12""").fetchone()[0]
    if not_indexmap:
        raise SystemExit("data/warehouse.duckdb's nbr is not the index-level map; this diagnostic needs the sample-rule build")
    info = bc.point_info(con)
    medians = con.execute("SELECT point_id, summer_year AS summer, nbr AS nbr_bandmap, ndvi AS ndvi_bandmap "
                          "FROM stg_point_summer").df()
    summers = con.execute(f"""
        SELECT s.point_id, s.summer_year AS summer, s.valid, s.is_natural, r.nbr AS nbr_raw, r.ndvi AS ndvi_stored,
               r.n_l5, r.clear_scenes
        FROM stg_point_summer AS s JOIN raw_point_summer AS r USING (point_id, summer_year)
        WHERE s.summer_year BETWEEN {cc.MODIS_SUMMERS.start} AND {cc.MODIS_SUMMERS.stop - 1}""").df()
    fires = con.execute("SELECT event_id, fire_name, fire_group, veg_group, cluster_id FROM stg_fires ORDER BY event_id").df()
    rain = con.execute("SELECT event_id, water_year, rain_pct_normal FROM stg_weather_water_year").df()
    con.close()
    series = md.modis_series(fires)[["event_id", "summer", "n_pixels_ring", "modis_nbr", "modis_ndvi"]]
    parts = []
    for label, never in (("registered", False), ("never_disturbed", True)):
        landsat = cc.landsat_means_from_medians(medians, summers, info, never)
        res = cc.modis_and_diagnostics(cc.modis_frame(series, landsat, fires, rain, "nbr"), "nbr", label)
        parts += [res[name].assign(table=name) for name in ("tests", "diag1", "diag2")]
    t = pd.concat(parts, ignore_index=True).assign(note=NOTE)
    t.to_csv(OUT / "indexmap_on_phase3_sample_modis_nbr.csv", index=False)
    cells = pd.read_csv(pc.OUT)
    cells = cells[cells["test"].isin(["modis1", "diag2"])]
    rows = []
    for _, c in cells.iterrows():
        p = c["cell"].split("|")
        if p[0] == "modis1":
            sel = t[(t["table"] == "tests") & (t["controls"] == "registered") & (t["sample"] == p[1])
                    & (t["trend"] == (p[2] == "trend=True"))]
        else:
            sel = t[(t["table"] == "diag2") & (t["controls"] == p[1]) & (t["sample"] == p[2])
                    & (t["trend"] == (p[3] == "trend=True"))]
        x = sel[sel["difference"] == "d_corrected"].iloc[0]
        rows.append({"cell": c["cell"], "phase2_step": c["value_indexmap"], "step_phase3_sample": x["step"],
                     "ci90_lo": x["ci90_lo"], "ci90_hi": x["ci90_hi"], "verdict": x["verdict"],
                     "excess": pc.excess("interval90_within", x["step"], c["limit"], ci90=(x["ci90_lo"], x["ci90_hi"])),
                     "note": NOTE})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "indexmap_on_phase3_sample_cells.csv", index=False)
    print(out.drop(columns="note").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
