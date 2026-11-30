"""Read-only count behind the change of rule made after the full rerun: how
the kept sample changes when the two NDVI inclusion screens (a baseline NDVI
at or below 0; mean NDVI over years -6 to -1 below 0.20) read the corrected
NDVI instead of the stored NDVI, and how many control summers change sides
in the NDVI trend fit (summers at or below 0 are left out of the fit).

Why the count was made: the stored NDVI carries the Roy et al. (2016) band
adjustment for Landsat 5 and 7, so published coefficients decided which
points pass the NDVI screens.

How it works. sql/staging/stg_point_screen.sql is run twice as a plain query
on a warehouse opened read-only: once with its two NDVI reads on ndvi_stored
("stored", the rule before the change) and once with them on ndvi
("corrected", the rule after it). The NBR reads are never touched. Both
versions are written from the file whichever of the two it holds, so the script runs
before and after the change of rule and says which version the warehouse's
own stg_point_screen equals. The corrected NDVI and the stored NDVI are both
columns of stg_point_summer, which the change of rule does not alter.

This is the script that produced the count reported with the change of rule,
with three changes that do not alter the computation: fixed paths, the list of changed
points written instead of all 72,000 points, and the two versions built from
the file as described above.

Run from the project folder:
    .venv/bin/python -I analysis/ndvi_screen_count.py [--warehouse PATH] [--out DIR]
Writes, in calibration/ndvi_screen_count/ by default: output.txt (everything
printed), points_changed.csv (the points that change sides) and by_fire.csv.
It changes no warehouse and no result.
"""
import argparse
import re
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
SCREEN_SQL = ROOT / "sql" / "staging" / "stg_point_screen.sql"
OUT = ROOT / "calibration" / "ndvi_screen_count"
HEAD = "CREATE OR REPLACE TABLE stg_point_screen AS"
NDVI_READS = (re.compile(r"min\((ndvi_stored|ndvi)\)"), re.compile(r"avg\((ndvi_stored|ndvi)\)"))


def screen_queries(sql):
    """The screen as a plain query in its two versions: {"stored": ...,
    "corrected": ...}. Only the two NDVI reads differ."""
    if sql.count(HEAD) != 1:
        raise SystemExit(f"{SCREEN_SQL.name} should hold '{HEAD}' exactly once")
    body = sql.split(HEAD, 1)[1].strip().rstrip(";")
    for pattern in NDVI_READS:
        if len(pattern.findall(body)) != 1:
            raise SystemExit(f"{SCREEN_SQL.name} should hold one read matching {pattern.pattern}")
    out = {}
    for name, column in (("stored", "ndvi_stored"), ("corrected", "ndvi")):
        text = body
        for pattern in NDVI_READS:
            text = pattern.sub(lambda m: m.group(0).replace(m.group(1), column), text)
        out[name] = text
    return out


def changes(points, stored, corrected):
    """One row per point with both versions' keep, drop reason and six-summer
    mean NDVI, and change: enters, leaves or same."""
    t = points.join(stored[["keep", "drop_reason", "mean6_ndvi"]].rename(columns=lambda c: c + "_stored"))
    t = t.join(corrected[["keep", "drop_reason", "mean6_ndvi"]].rename(columns=lambda c: c + "_corrected"))
    t["kind"] = t["is_control"].map({True: "control", False: "burned"})
    t["change"] = "same"
    t.loc[t["keep_corrected"] & ~t["keep_stored"], "change"] = "enters"
    t.loc[~t["keep_corrected"] & t["keep_stored"], "change"] = "leaves"
    return t


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--warehouse", default=str(WAREHOUSE))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*parts):
        text = " ".join(str(p) for p in parts)
        print(text)
        lines.append(text)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    con = duckdb.connect(args.warehouse, read_only=True)
    queries = screen_queries(SCREEN_SQL.read_text())
    stored = con.execute(queries["stored"]).df().set_index("point_id")
    corrected = con.execute(queries["corrected"]).df().set_index("point_id")
    built = con.execute("SELECT point_id, keep, drop_reason FROM stg_point_screen").df().set_index("point_id")
    for name, version in (("stored", stored), ("corrected", corrected)):
        same = (version["keep"].equals(built.loc[version.index, "keep"])
                and (version["drop_reason"].fillna("") == built.loc[version.index, "drop_reason"].fillna("")).all())
        say(f"the warehouse's own stg_point_screen equals the screen on {name} NDVI: {'yes' if same else 'no'}")

    points = con.execute("""SELECT p.point_id, p.event_id, p.is_control, f.fire_name, f.veg_group, f.fire_group,
                                   f.cluster_id
                            FROM stg_points p JOIN stg_fires f USING (event_id)""").df().set_index("point_id")
    t = changes(points, stored, corrected)
    moved = t[t["change"] != "same"]

    say("\nkept with the NDVI screens on stored NDVI", int(t["keep_stored"].sum()),
        "| kept with them on corrected NDVI", int(t["keep_corrected"].sum()))
    say("\nchange by kind:\n", pd.crosstab(t["change"], t["kind"], margins=True).to_string())
    r = t.assign(stored=t["drop_reason_stored"].fillna("kept"), corrected=t["drop_reason_corrected"].fillna("kept"))
    say("\nreason on stored NDVI -> reason on corrected NDVI (all points whose reason changes):")
    say(r[r["stored"] != r["corrected"]].groupby(["stored", "corrected", "kind"]).size().unstack(fill_value=0).to_string())
    say("\nby vegetation group:\n", pd.crosstab([moved["veg_group"], moved["kind"]], moved["change"], margins=True).to_string())
    say("\nby fire group (older or recent):\n",
        pd.crosstab([moved["fire_group"], moved["kind"]], moved["change"], margins=True).to_string())
    by_fire = (moved.groupby(["fire_name", "veg_group", "fire_group", "cluster_id", "kind", "change"]).size()
               .unstack(["kind", "change"], fill_value=0))
    by_fire.columns = [f"{k}_{c}" for k, c in by_fire.columns]
    by_fire["total"] = by_fire.sum(axis=1)
    kept_stored = t[t["keep_stored"]].groupby("fire_name").size().rename("kept_on_stored")
    by_fire = (by_fire.reset_index().merge(kept_stored, on="fire_name")
               .sort_values(["total", "fire_name"], ascending=[False, True]))
    say("\nby fire:\n", by_fire.to_string(index=False))
    say("\nfires touched:", moved["fire_name"].nunique(), "of", points["fire_name"].nunique(),
        "| clusters touched:", moved["cluster_id"].nunique(), "of", points["cluster_id"].nunique())
    for name in ("burned", "control"):
        part = moved[moved["kind"] == name]
        say(f"  {name}: fires {part['fire_name'].nunique()}, clusters {part['cluster_id'].nunique()}")
    say("\nmean NDVI of the six pre-fire summers at the points that change sides (stored, then corrected):")
    say(moved.groupby("change")[["mean6_ndvi_stored", "mean6_ndvi_corrected"]].agg(["count", "min", "median", "max"]).T
        .round(6).to_string())

    # The NDVI trend fit: control summers at or below 0 are left out of the fit.
    cs = con.execute("""SELECT s.point_id, s.ndvi, s.ndvi_stored
                        FROM stg_point_summer s JOIN stg_points p USING (point_id)
                        WHERE p.is_control AND s.valid AND s.is_natural
                          AND s.period IN ('pretrend', 'baseline', 'post')""").df()
    cs = cs.merge(t[["keep_stored", "keep_corrected", "fire_name", "veg_group"]], left_on="point_id", right_index=True)
    for label, col in (("controls kept on stored NDVI", "keep_stored"), ("controls kept on corrected NDVI", "keep_corrected")):
        d = cs[cs[col]]
        out_stored, out_corrected = d["ndvi_stored"] <= 0, d["ndvi"] <= 0
        say(f"\nNDVI trend fit, {label}: control summers {len(d)}; left out reading stored NDVI {int(out_stored.sum())}; "
            f"left out reading corrected NDVI {int(out_corrected.sum())}; would enter the fit "
            f"{int((out_stored & ~out_corrected).sum())}; would leave it {int((~out_stored & out_corrected).sum())}")
        differ = d[out_stored != out_corrected]
        if len(differ):
            say(differ.groupby(["fire_name", "veg_group"]).size().to_string())
    con.close()

    cols = ["event_id", "fire_name", "veg_group", "fire_group", "cluster_id", "kind", "change", "drop_reason_stored",
            "drop_reason_corrected", "mean6_ndvi_stored", "mean6_ndvi_corrected"]
    (moved[cols].sort_values(["change", "fire_name", "kind"]).rename_axis("point_id").reset_index()
     .sort_values(["change", "fire_name", "kind", "point_id"]).to_csv(out / "points_changed.csv", index=False))
    by_fire.to_csv(out / "by_fire.csv", index=False)
    (out / "output.txt").write_text("\n".join(lines) + "\n")
    return t


if __name__ == "__main__":
    main()
