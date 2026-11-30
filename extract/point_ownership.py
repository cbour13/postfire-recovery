"""The land owner of every sample point (added after the review of the built data).

Reads the 72,000 points (data/raw/points.gpkg, EPSG:3310) and the CAL FIRE
public land ownership layer (data/external/ownership/Land_Ownership.shp,
EPSG:3857), and writes data/raw/point_ownership.csv, one row per point:
  owner_agency     Own_Agency of the polygon that covers the point
  owner_level      Own_Level
  owner_group_raw  Own_Group
  owner_group      forest_service, other_federal, state_local or private
A point outside the layer has no agency, level or raw group and is private.

The layer is reprojected to California Albers (EPSG:3310) and repaired as in
sample_points.py (its check 8): invalid shapes go through make_valid with
"structure", only polygon parts are kept, and a point on a polygon's edge
counts as inside it. It stops with an error on an Own_Group value not in
OWNER_GROUPS, or on a point covered by two or more polygons (which polygon
wins would be a decision).

run_sql.py loads the CSV as the table raw_point_ownership.

Usage: .venv/bin/python -I extract/point_ownership.py

References (docs/references_checked.md):
  CAL FIRE FRAP, California Land Ownership Public, California Natural Resources Agency open
    data,
    https://gis.data.cnra.ca.gov/api/download/v1/items/bd68c63f1905437a879115380b1f0201/shapefile?layers=0;
    downloaded Nov 7, 2026 (file date of Land_Ownership.zip); the shapefile files inside are
    dated June 23, 2026; no version number recorded; used Nov 7, 2026.
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))   # python -I leaves it off the path
import pipeline_paths as pp  # noqa: E402  (where this run reads and writes; docs/freeze.md)

ROOT = Path(__file__).resolve().parents[1]
POINTS_GPKG = pp.POINTS_GPKG
OWNERSHIP_SHP = pp.EXTERNAL_LAYERS / "ownership" / "Land_Ownership.shp"
OUT_CSV = pp.OWNERSHIP_CSV
CA_ALBERS = "EPSG:3310"
LAYER_CRS = "EPSG:3857"
COLUMNS = ["point_id", "owner_agency", "owner_level", "owner_group_raw", "owner_group"]

# Every Own_Group value in the layer (decided after the review of the built data).
OWNER_GROUPS = {
    "US Forest Service": "forest_service",
    "US Bureau of Land Management": "other_federal",
    "US National Park Service": "other_federal",
    "US Bureau of Reclamation": "other_federal",
    "US Fish and Wildlife Service": "other_federal",
    "US Department of Defense": "other_federal",
    "Other Federal Lands": "other_federal",
    "US Bureau of Indian Affairs / Tribal": "other_federal",
    "CA Dept. of Parks and Recreation": "state_local",
    "CA Dept. of Fish and Wildlife": "state_local",
    "Other State Lands": "state_local",
    "CA Dept. of Forestry and Fire Protection": "state_local",
    "Local Government": "state_local",
    "Non-Profit Conservancies and Trusts": "private",
}


def owner_group(own_group):
    """The owner group of one Own_Group value; None (outside the layer) is private."""
    if own_group is None or pd.isna(own_group):
        return "private"
    if own_group not in OWNER_GROUPS:
        raise ValueError(f"Own_Group value with no owner group: {own_group!r}")
    return OWNER_GROUPS[own_group]


def polygonal(geom):
    """Only the polygon parts of a shape (as polygonal() in sample_points.py)."""
    parts = [p for p in shapely.get_parts(geom)
             if isinstance(p, (shapely.Polygon, shapely.MultiPolygon))]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def prepare_layer(layer):
    """Reproject to California Albers, repair invalid shapes with make_valid
    ("structure"), keep polygon parts only, and drop records left empty."""
    layer = layer.to_crs(CA_ALBERS)
    invalid = layer.geometry.notna() & ~layer.geometry.is_valid
    layer.loc[invalid, "geometry"] = layer.loc[invalid, "geometry"].make_valid(
        method="structure", keep_collapsed=False)
    mixed = ~layer.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    geometry = layer.geometry.copy()
    geometry[mixed] = [shapely.Polygon() if g is None else polygonal(g) for g in geometry[mixed]]
    layer = layer.set_geometry(geometry)
    print(f"ownership layer: {int(invalid.sum())} invalid shapes repaired, "
          f"{int(layer.geometry.is_empty.sum())} empty records dropped")
    return layer[~layer.geometry.is_empty].reset_index(drop=True)


def join_ownership(points, layer):
    """One row per point: the attributes of the polygon that covers it, if any,
    and its owner group. points: point_id and geometry in EPSG:3310; layer:
    Own_Agency, Own_Level, Own_Group and geometry in any CRS."""
    if points.crs != CA_ALBERS:
        raise ValueError(f"points must be in {CA_ALBERS}, not {points.crs}")
    layer = prepare_layer(layer)
    # predicate "intersects": a point on a polygon's edge counts as inside it.
    point_idx, poly_idx = layer.sindex.query(points.geometry.to_numpy(), predicate="intersects")
    hits = pd.Series(point_idx).value_counts()
    if (hits > 1).any():
        raise ValueError(f"{int((hits > 1).sum())} points lie in two or more ownership "
                         f"polygons, e.g. {points['point_id'].iloc[hits[hits > 1].index[0]]}")
    out = pd.DataFrame({"point_id": points["point_id"].to_numpy(),
                        "owner_agency": None, "owner_level": None, "owner_group_raw": None})
    attrs = layer.iloc[poly_idx]
    out.loc[point_idx, "owner_agency"] = attrs["Own_Agency"].to_numpy()
    out.loc[point_idx, "owner_level"] = attrs["Own_Level"].to_numpy()
    out.loc[point_idx, "owner_group_raw"] = attrs["Own_Group"].to_numpy()
    out["owner_group"] = out["owner_group_raw"].map(owner_group, na_action=None)
    return out[COLUMNS]


def main():
    points = gpd.read_file(POINTS_GPKG, columns=["point_id", "event_id", "veg_group",
                                                 "is_control"], engine="pyogrio")
    layer = gpd.read_file(OWNERSHIP_SHP, columns=["Own_Agency", "Own_Level", "Own_Group"],
                          engine="pyogrio")
    if layer.crs != LAYER_CRS:
        raise SystemExit(f"expected the ownership layer in {LAYER_CRS}, found {layer.crs}")
    unknown = sorted(set(layer["Own_Group"].dropna()) - set(OWNER_GROUPS))
    if unknown:
        raise SystemExit(f"STOP: Own_Group values with no owner group: {unknown}")

    out = join_ownership(points, layer)
    assert len(out) == len(points) and out["point_id"].is_unique
    out.to_csv(OUT_CSV, index=False)

    summary = (out.merge(points[["point_id", "veg_group", "is_control"]], on="point_id")
               .assign(kind=lambda d: d["is_control"].map({True: "control", False: "burned"}))
               .pivot_table(index="owner_group", columns=["veg_group", "kind"],
                            values="point_id", aggfunc="count", fill_value=0))
    print(f"wrote {OUT_CSV.relative_to(ROOT)}: {len(out):,} points, "
          f"{int(out['owner_group_raw'].isna().sum()):,} outside the layer")
    print("All sampled points (kept or not), by fire vegetation group:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
