"""The dry run's check (docs/freeze.md, section "The dry run"): for fires of the 36 run
through the frozen pipeline, every value the run produced against the stored
one, exactly. Reads the stored files read-only and writes only into the run
folder: results/dry_run_comparison.csv and results/dry_run_summary.json.

Compared, for the listed fires only:
  raw files     fires_table.csv, points.csv, class_areas.csv,
                sampling_area_summary.csv and point_ownership.csv, row by row
                as text; sampling_areas.gpkg, layer by layer, geometry as WKB
                and attributes; each point_summer_<fire>.csv byte for byte;
                every scene part, row by row; the weather days, value by
                value; the corrected medians, row by row
  warehouse     every staging, intermediate and mart table with a fire or a
                point column, the fires' rows, both ways (EXCEPT ALL), and
                int_block_size's block size used
  analysis      the NBR censoring weights against ipcw_weights.parquet; the
                three saved fits' risk at the run's rows against their risk
                at the stored warehouse's rows
A table, file or column that is known to differ is reported with the reason,
never hidden: gridMET's provisional days (docs/freeze.md).

Usage: .venv/bin/python external_test/compare_stored.py <run>
"""
import hashlib
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "sql", "model", "extract", "external_test"):
    sys.path.insert(0, str(ROOT / sub))
import frozen_pipeline as fp  # noqa: E402

STORED_RAW = ROOT / "data" / "raw"
STORED_INTERIM = ROOT / "data" / "interim"
STORED_WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
STORED_WEIGHTS = ROOT / "data" / "results_v2" / "ipcw_weights.parquet"
LAYERS = ["perimeter", "prior_fire_area", "private_area", "burned_sampling_area", "control_ring"]
SKIP_TABLES = {"raw_correction_switches", "raw_nbr_calibration", "raw_facts_codes", "int_year_bins", "int_block_size"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_as_text(path, key, values):
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    return t[t[key].isin(values)].sort_values(list(t.columns)).reset_index(drop=True)


def compare_text(name, stored, run, key, values):
    a, b = rows_as_text(stored, key, values), rows_as_text(run, key, values)
    same = list(a.columns) == list(b.columns) and a.equals(b)
    return {"item": name, "rows_stored": len(a), "rows_run": len(b), "identical": bool(same and len(a) > 0),
            "detail": "" if same else f"columns {list(a.columns) == list(b.columns)}; differing rows "
                                      f"{int((a != b).any(axis=1).sum()) if a.shape == b.shape else 'shape differs'}"}


def compare_areas(run, events):
    import geopandas as gpd
    import shapely
    out = []
    for layer in LAYERS:
        a = gpd.read_file(STORED_INTERIM / "sampling_areas.gpkg", layer=layer)
        b = gpd.read_file(run / "interim" / "sampling_areas.gpkg", layer=layer)
        a = a[a["event_id"].isin(events)].sort_values("event_id").reset_index(drop=True)
        b = b[b["event_id"].isin(events)].sort_values("event_id").reset_index(drop=True)
        same_attr = a.drop(columns="geometry").equals(b.drop(columns="geometry"))
        same_geom = len(a) == len(b) and all(shapely.to_wkb(x) == shapely.to_wkb(y) for x, y in zip(a.geometry, b.geometry))
        out.append({"item": f"sampling_areas.gpkg, layer {layer}", "rows_stored": len(a), "rows_run": len(b),
                    "identical": bool(same_attr and same_geom and len(a) > 0),
                    "detail": "" if (same_attr and same_geom) else f"attributes {same_attr}, geometry (WKB) {same_geom}"})
    return out


def compare_scenes(run, events):
    out = []
    for e in events:
        sa = sorted((STORED_RAW / "scenes" / e).glob("*.parquet"))
        sb = sorted((run / "raw" / "scenes" / e).glob("*.parquet"))
        names_same = [p.name for p in sa] == [p.name for p in sb]
        differing = []
        rows = 0
        if names_same:
            for pa, pb in zip(sa, sb):
                a, b = pd.read_parquet(pa), pd.read_parquet(pb)
                keys = [c for c in ("point_id", "scene", "index") if c in a]
                a = a.sort_values(keys).reset_index(drop=True)
                b = b.sort_values(keys).reset_index(drop=True)
                rows += len(a)
                if not (list(a.columns) == list(b.columns) and a.equals(b)):
                    differing.append(pa.name)
        out.append({"item": f"scenes, {e}", "rows_stored": rows, "rows_run": rows if names_same else None,
                    "identical": bool(names_same and not differing and sa),
                    "detail": "" if names_same and not differing else
                    (f"parts differ: {differing[:5]}" if names_same else f"part files differ: {len(sa)} stored, {len(sb)} run")})
    return out


def compare_weather(run, events):
    out = []
    for e in events:
        a = pd.DataFrame(json.loads((STORED_RAW / "weather" / f"{e}.json").read_text())).set_index("id").sort_index()
        b = pd.DataFrame(json.loads((run / "raw" / "weather" / f"{e}.json").read_text())).set_index("id").sort_index()
        same_days = a.index.equals(b.index)
        if same_days:
            diff = (a.ne(b) & ~(a.isna() & b.isna())).any(axis=1)
            days = sorted(a.index[diff])
        else:
            days = ["the days differ"]
        out.append({"item": f"weather, {e}", "rows_stored": len(a), "rows_run": len(b), "identical": not days,
                    "detail": "" if not days else f"{len(days)} day(s) differ: {days[:12]}"})
    return out


def compare_corrected(run, points):
    a = pd.read_parquet(STORED_RAW / "corrected" / "point_summer_corrected.parquet")
    b = pd.read_parquet(run / "raw" / "corrected" / "point_summer_corrected.parquet")
    a = a[a["point_id"].isin(points)]
    keys = ["point_id", "summer"]
    a = a.sort_values(keys).reset_index(drop=True)[sorted(a.columns)]
    b = b.sort_values(keys).reset_index(drop=True)[sorted(b.columns)]
    same = list(a.columns) == list(b.columns) and a.equals(b)
    return {"item": "corrected medians (point_summer_corrected.parquet)", "rows_stored": len(a), "rows_run": len(b),
            "identical": bool(same and len(a) > 0), "detail": "" if same else f"columns {list(a.columns)} vs {list(b.columns)}"}


def compare_tables(run, events):
    con = duckdb.connect()
    con.execute(f"ATTACH '{STORED_WAREHOUSE}' AS s (READ_ONLY)")
    con.execute(f"ATTACH '{run / 'warehouse.duckdb'}' AS r (READ_ONLY)")
    con.register("ev", pd.DataFrame({"event_id": events}))
    con.execute("CREATE TEMP TABLE pts AS SELECT point_id FROM s.stg_points WHERE event_id IN (SELECT event_id FROM ev)")
    tables = con.execute("SELECT table_name FROM information_schema.tables WHERE table_catalog = 's' ORDER BY 1").df()["table_name"]
    out = []
    for t in tables:
        if t in SKIP_TABLES:
            continue
        cols = con.execute(f"SELECT column_name FROM information_schema.columns WHERE table_catalog = 's' AND table_name = '{t}' "
                           "ORDER BY ordinal_position").df()["column_name"].tolist()
        cols_r = con.execute(f"SELECT column_name FROM information_schema.columns WHERE table_catalog = 'r' AND table_name = '{t}' "
                             "ORDER BY ordinal_position").df()["column_name"].tolist()
        if "event_id" in cols:
            where = "event_id IN (SELECT event_id FROM ev)"
        elif "point_id" in cols:
            where = "point_id IN (SELECT point_id FROM pts)"
        else:
            out.append({"item": f"warehouse {t}", "identical": None, "detail": "no fire or point column; not compared"})
            continue
        n_s = con.execute(f"SELECT count(*) FROM s.{t} WHERE {where}").fetchone()[0]
        n_r = con.execute(f"SELECT count(*) FROM r.{t} WHERE {where}").fetchone()[0] if cols_r else None
        if cols != cols_r:
            out.append({"item": f"warehouse {t}", "rows_stored": n_s, "rows_run": n_r, "identical": False,
                        "detail": f"columns differ: {sorted(set(cols) ^ set(cols_r))}"})
            continue
        only_s = con.execute(f"SELECT count(*) FROM (SELECT * FROM s.{t} WHERE {where} EXCEPT ALL SELECT * FROM r.{t} WHERE {where})").fetchone()[0]
        only_r = con.execute(f"SELECT count(*) FROM (SELECT * FROM r.{t} WHERE {where} EXCEPT ALL SELECT * FROM s.{t} WHERE {where})").fetchone()[0]
        out.append({"item": f"warehouse {t}", "rows_stored": n_s, "rows_run": n_r, "identical": bool(only_s == 0 and only_r == 0 and n_s > 0),
                    "detail": "" if only_s == only_r == 0 else f"{only_s} stored row(s) not in the run, {only_r} run row(s) not stored"})
    used = (con.execute("SELECT DISTINCT block_size_m FROM s.int_block_size").fetchall(),
            con.execute("SELECT DISTINCT block_size_m, block_size_rule_m FROM r.int_block_size").fetchall())
    out.append({"item": "warehouse int_block_size", "identical": used[0][0][0] == used[1][0][0],
                "detail": f"block size used: stored {used[0][0][0]:.0f} m, run {used[1][0][0]:.0f} m (frozen); the run's "
                          f"rule on its own fires gives {used[1][0][1]:.0f} m, recorded and not used"})
    con.close()
    return out


def compare_weights(run, points):
    a = pd.read_parquet(STORED_WEIGHTS)
    a = a[(a["idx"] == "nbr") & a["point_id"].isin(points)].sort_values(["point_id", "rel_year"]).reset_index(drop=True)
    b = pd.read_parquet(run / "results" / "ipcw_weights.parquet").sort_values(["point_id", "rel_year"]).reset_index(drop=True)
    same = a.equals(b[a.columns])
    gap = float(np.abs(a["weight"].to_numpy() - b["weight"].to_numpy()).max()) if len(a) == len(b) else np.inf
    return {"item": "NBR censoring weights (ipcw_weights.parquet)", "rows_stored": len(a), "rows_run": len(b),
            "identical": bool(same and len(a) > 0), "detail": "" if same else f"largest gap {gap:.3g}"}


def compare_risk(run, events):
    import final_fit
    out = []
    q = f"""SELECT point_id, {', '.join(final_fit.RAW)} FROM mart_point_recovery
            WHERE event_id IN ({', '.join(repr(e) for e in events)}) ORDER BY point_id"""
    a = duckdb.connect(str(STORED_WAREHOUSE), read_only=True).execute(q).df()
    b = duckdb.connect(str(run / "warehouse.duckdb"), read_only=True).execute(q).df()
    preds = pd.read_parquet(run / "results" / "predictions.parquet").set_index("point_id").loc[b["point_id"]]
    for m in fp.MODELS:
        saved = final_fit.load(fp.MODEL_DIR, m)
        ra, rb = final_fit.risk(saved, a[final_fit.RAW]), final_fit.risk(saved, b[final_fit.RAW])
        same = a["point_id"].equals(b["point_id"]) and np.array_equal(ra, rb) and np.array_equal(rb, preds[f"risk_{m}"].to_numpy())
        out.append({"item": f"risk, saved {m} fit", "rows_stored": len(a), "rows_run": len(b), "identical": bool(same),
                    "detail": "" if same else f"largest gap {float(np.abs(ra - rb).max()):.3g}"})
    return out


def main(run):
    run = fp.check_out(run)
    fires = pd.read_csv(run / "fires.csv", dtype={"event_id": str})
    events = sorted(fires["event_id"])
    members = set(pd.read_csv(fp.FIRES_36_CSV)["event_id"])
    if not set(events) <= members:
        raise SystemExit("the dry-run check is for fires of the 36 only")
    points = set(pd.read_csv(STORED_RAW / "points.csv", usecols=["point_id", "event_id"]).query("event_id in @events")["point_id"])
    rows = [compare_text("fires_table.csv", STORED_RAW / "fires_table.csv", run / "raw" / "fires_table.csv", "event_id", events),
            compare_text("points.csv", STORED_RAW / "points.csv", run / "raw" / "points.csv", "event_id", events),
            compare_text("class_areas.csv", STORED_INTERIM / "class_areas.csv", run / "interim" / "class_areas.csv", "event_id", events),
            compare_text("sampling_area_summary.csv", STORED_INTERIM / "sampling_area_summary.csv",
                         run / "interim" / "sampling_area_summary.csv", "event_id", events),
            compare_text("point_ownership.csv", STORED_RAW / "point_ownership.csv", run / "raw" / "point_ownership.csv",
                         "point_id", points)]
    rows += compare_areas(run, events)
    for e in events:
        a, b = STORED_RAW / "landsat" / f"point_summer_{e}.csv", run / "raw" / "landsat" / f"point_summer_{e}.csv"
        rows.append({"item": f"point_summer_{e}.csv", "identical": b.exists() and digest(a) == digest(b),
                     "detail": "byte for byte" if b.exists() and digest(a) == digest(b) else "differs"})
    rows += compare_scenes(run, events)
    rows += compare_weather(run, events)
    rows.append(compare_corrected(run, points))
    rows += compare_tables(run, events)
    rows.append(compare_weights(run, points))
    rows += compare_risk(run, events)
    table = pd.DataFrame(rows)
    results = run / "results"
    results.mkdir(parents=True, exist_ok=True)
    table.to_csv(results / "dry_run_comparison.csv", index=False)
    differing = table[table["identical"] == False]  # noqa: E712
    summary = {"fires": events, "items": int(len(table)), "identical": int((table["identical"] == True).sum()),  # noqa: E712
               "differing": differing[["item", "detail"]].to_dict("records"),
               "not_compared": table[table["identical"].isna()]["item"].tolist()}
    (results / "dry_run_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
