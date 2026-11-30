"""Risk maps, local side (the four-fire pilot). New work added after the
results: the frozen logistic on set A (data/frozen/model/final_fit.joblib)
predicts every eligible 30 m pixel of a fire; nothing is refitted, no frozen file or
existing result is touched, and everything is written under
data/exports/risk_maps/.

From the parts extract/risk_map_pixels.py saved, per pixel, exactly as for the
sample points:
  distance to the edge   shapely distance in EPSG:3310 from the pixel centre to
                         the boundary of the stored perimeter (sample_points.py)
  ownership              extract/point_ownership.join_ownership, unchanged
  corrected NDVI         extract/band_calibration.corrected_medians with the
                         frozen band lines (calibration/frozen/band_lines.csv),
                         as run_external.py's correct step
  screens and baseline   sql/staging/stg_points.sql, stg_point_summer.sql and
                         stg_point_screen.sql run unchanged on pixel tables with
                         the main build's switches (DuckDB with one thread, so
                         sums run in row order)
  risk                   model/final_fit.risk with the frozen fit
A pixel gets a prediction only if it could have been a sample point and passes
the screens (a rule set for the pilot); every other pixel inside the
perimeter keeps its reason and is drawn "not assessed".

Check at the stored points (also set for the pilot), before any output of a
fire is written: the pixel of each of the fire's 1,000 stored burned points
against the stored point. Identical: every raw value read from Earth Engine (MTBS
class, elevation, slope, aspect, land cover, the six pre-fire summers' medians
and counts, the corrected medians, every clear scene's bands), the ownership
group, northness, baseline NDVI, the screen outcome, the fire's acres and
group. Within 1e-6 m: distance to the edge. Within 1e-12: the risk, against
the frozen fit's prediction at the stored inputs (training fires: final_fit.
risk on the main warehouse's mart_point_recovery, which reproduces exactly
the rehearsal on the stored inputs described in docs/freeze.md
(data/results_external/rehearsal_stored_inputs_2026-11-21/); external fires:
the external test's predictions.parquet).
A failure stops that fire.

Outputs per fire (names say in-sample or out-of-sample):
  <base>_risk.tif          predicted risk, float32, 30 m MTBS grid (EPSG:5070),
                           -9999 where there is no prediction
  <base>_reason.tif        the reason code of every pixel (0 = predicted, 255 =
                           outside the perimeter); one band per file because
                           only Pillow is installed (no GDAL)
  <base>_display.png/.json the web display image and its corners, colour scale
                           and counts
  <base>_cells_90m.geojson 3 x 3 MTBS-pixel cells clipped to the perimeter

Usage: .venv/bin/python -I analysis/risk_maps.py --stage snapshot|precheck|map|outputs|display|side|readme [--fires ...]
(display: rewrites only the display PNG and JSON from the saved reasons, after the colour scale changed)
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("extract", "model", "analysis", "external_test"):
    sys.path.insert(0, str(ROOT / sub))
import risk_map_pixels as rp  # noqa: E402

OUT = rp.OUT
WORK = rp.WORK
FROZEN_MODEL = ROOT / "data" / "frozen" / "model"
STAGING = ROOT / "sql" / "staging"
STAGING_FILES = ["stg_points.sql", "stg_point_summer.sql", "stg_point_screen.sql"]
TOLERANCE = {"dist_to_edge_m": 1e-6, "risk": 1e-12}

REASON_ORDER = ["predicted", "mtbs_class_0", "mtbs_class_5", "mtbs_class_6", "no_mtbs_value", "water",
                "prior_fire_area", "private_area", "outside_sampling_area_other",
                "private_forest", "developed_or_farm", "baseline_incomplete", "baseline_nonpositive_nbr",
                "baseline_nonpositive_ndvi", "low_ndvi", "low_nbr", "input_missing"]
REASONS = {name: code for code, name in enumerate(REASON_ORDER)}
REASON_TEXT = {
    "predicted": "predicted",
    "mtbs_class_0": "MTBS class 0 (not a burn severity class 1 to 4)",
    "mtbs_class_5": "MTBS class 5, increased greenness",
    "mtbs_class_6": "MTBS class 6, non-processing area",
    "no_mtbs_value": "no MTBS value",
    "water": "ever surface water (JRC max_extent)",
    "prior_fire_area": "outside the burned sampling area: burned in the 10 years before ignition",
    "private_area": "outside the burned sampling area: private land in a forest fire",
    "outside_sampling_area_other": "outside the burned sampling area otherwise: an undated FACTS burn, or a polygon edge",
    "private_forest": "screen: forest-fire pixel outside the public ownership layer",
    "developed_or_farm": "screen: NLCD developed (21 to 24) or farm (81, 82)",
    "baseline_incomplete": "screen: fewer than 3 valid baseline summers",
    "baseline_nonpositive_nbr": "screen: a baseline NBR at or below 0",
    "baseline_nonpositive_ndvi": "screen: a baseline NDVI at or below 0",
    "low_ndvi": "screen: mean NDVI of years -6 to -1 below 0.20",
    "low_nbr": "screen: mean NBR of years -6 to -1 below 0.10",
    "input_missing": "a model input is missing",
}
OUTSIDE = 255

# Colour scale, one for every fire: risk 0 to 1, linear. The pilot's first
# blue ramp was later replaced with a multi-colour sequential ramp (pale
# yellow through orange to dark red-purple, lightness changing steadily, told
# apart under colour-blind vision). The 11 stops, at evenly spaced positions,
# are matplotlib's "inferno" colormap (matplotlib 3.11.2, to_hex) read from
# 1.0 down to 0.15 in 10 equal steps, so risk 0 is its pale yellow and risk 1
# a dark purple, not its near-black end. Interpolated in sRGB with channels
# rounded half up. Not assessed: the pure grey (equal channels) whose smallest
# Delta E (OKLab x 100) to every colour the ramp can show is largest under
# normal, protan and deutan vision (the dataviz validator's Machado,
# Oliveira and Fernandes 2009 simulation): 16.3, 16.7, 16.3; tritan 8.4.
RAMP = ["#fcffa4", "#f4df53", "#fcb418", "#f98b0b", "#eb6628", "#d54a41", "#b73557",
        "#952667", "#721a6e", "#510e6c", "#2b0b57"]
RAMP_SOURCE = ("matplotlib 3.11.2 colormap 'inferno', read from 1.0 down to 0.15 in 10 equal steps, "
               "so risk 0 is its pale yellow and risk 1 a dark purple")
SCALE = {"min": 0.0, "max": 1.0}
NOT_ASSESSED = "#c5c5c5"

RAW_POINT_TYPES = {
    "point_id": "VARCHAR", "event_id": "VARCHAR", "fire_name": "VARCHAR", "fire_group": "VARCHAR", "veg_group": "VARCHAR",
    "ignition_date": "DATE", "is_control": "BOOLEAN", "severity_class": "BIGINT", "area_weight": "DOUBLE",
    "longitude": "DOUBLE", "latitude": "DOUBLE", "elevation_m": "BIGINT", "slope_deg": "BIGINT", "aspect_deg": "BIGINT",
    "nlcd_class": "BIGINT", "dist_to_edge_m": "DOUBLE", "prev_fire_year": "BIGINT", "reburn_date": "DATE",
    "reburn_year": "BIGINT", "reburn_source": "VARCHAR", "mgmt_date": "DATE", "mgmt_year": "BIGINT",
    "mgmt_code": "BIGINT", "mgmt_category": "VARCHAR", "park_or_wilderness": "BOOLEAN"}
POINT_SUMMER_TYPES = {"point_id": "VARCHAR", "summer_year": "BIGINT", "ndvi": "DOUBLE", "nbr": "DOUBLE",
                      "clear_scenes": "BIGINT", "n_l5": "BIGINT", "n_l7": "BIGINT", "n_l8": "BIGINT", "n_l9": "BIGINT",
                      "sensor_era": "VARCHAR"}
CORRECTED_TYPES = {"point_id": "VARCHAR", "summer_year": "BIGINT", "nbr_bandmap": "DOUBLE", "ndvi_bandmap": "DOUBLE",
                   "clear_scenes_corrected": "BIGINT", "candidate": "VARCHAR"}
OWNERSHIP_TYPES = {c: "VARCHAR" for c in ("point_id", "owner_agency", "owner_level", "owner_group_raw", "owner_group")}
CALIBRATION_TYPES = {"intercept": "DOUBLE", "slope": "DOUBLE", "last_summer": "BIGINT", "switch_on": "BOOLEAN"}


# ------------------------------------------------------------------ reasons and cells
def reason_names(perim):
    """The reason of every perimeter pixel, rules in order: the MTBS class,
    water, the burned sampling area, the screens, a missing input. Columns:
    severity (-1 or blank: no value), not_water, eligible, in_prior,
    in_private, drop_reason and complete (eligible pixels)."""
    sev = pd.to_numeric(perim["severity"])
    no_value = sev.isna() | (sev == -1)
    known = no_value | sev.isin([0, 1, 2, 3, 4, 5, 6])
    if not known.all():
        raise ValueError(f"MTBS classes outside 0 to 6: {sorted(sev[~known].unique())}")
    burned = sev.isin([1, 2, 3, 4])
    water = burned & (perim["not_water"].to_numpy() != 1)
    eligible = perim["eligible"].astype(bool)
    if (eligible & (~burned | water)).any():
        raise ValueError("an eligible pixel is not a dry pixel of class 1 to 4")
    out = pd.Series(None, index=perim.index, dtype=object)
    out[no_value] = "no_mtbs_value"
    for c in (0, 5, 6):
        out[sev == c] = f"mtbs_class_{c}"
    out[water] = "water"
    outside = burned & ~water & ~eligible
    prior, private = perim["in_prior"].astype(bool), perim["in_private"].astype(bool)
    out[outside & prior] = "prior_fire_area"
    out[outside & ~prior & private] = "private_area"
    out[outside & ~prior & ~private] = "outside_sampling_area_other"
    dropped = eligible & perim["drop_reason"].notna()
    out[dropped] = perim.loc[dropped, "drop_reason"]
    kept = eligible & perim["drop_reason"].isna()
    complete = perim["complete"].astype(bool)
    out[kept & ~complete] = "input_missing"
    out[kept & complete] = "predicted"
    if out.isna().any() or not out.isin(list(REASONS)).all():
        raise ValueError(f"reasons outside the table: {sorted(set(out.dropna()) - set(REASONS))}")
    return out


def cell_table(px):
    """Per 3 x 3 cell of the MTBS grid: pixels inside the perimeter, pixels
    with a prediction, their plain mean risk (blank with none) and the share
    predicted. px: col, row and risk (blank where not predicted)."""
    d = pd.DataFrame({"cell_col": np.floor_divide(px["col"].to_numpy(), 3),
                      "cell_row": np.floor_divide(px["row"].to_numpy(), 3), "risk": px["risk"].to_numpy(float)})
    g = d.groupby(["cell_col", "cell_row"], sort=True)["risk"]
    out = pd.DataFrame({"perimeter_pixels": g.size(), "predicted_pixels": g.count(), "mean_risk": g.mean()})
    out["share_predicted"] = out["predicted_pixels"] / out["perimeter_pixels"]
    return out.reset_index()


def cell_square(cell_col, cell_row, origin=rp.MTBS_ORIGIN, pixel=rp.MTBS_PIXEL_M):
    from shapely.geometry import box
    x0, y_top = origin[0] + cell_col * 3 * pixel, origin[1] - cell_row * 3 * pixel
    return box(x0, y_top - 3 * pixel, x0 + 3 * pixel, y_top)


def grid_corners(col0, row0, width, height, origin=rp.MTBS_ORIGIN, pixel=rp.MTBS_PIXEL_M):
    """Corners of a window of the MTBS grid in EPSG:5070."""
    left, top = origin[0] + col0 * pixel, origin[1] - row0 * pixel
    right, bottom = left + width * pixel, top - height * pixel
    return {"upper_left": (left, top), "upper_right": (right, top), "lower_right": (right, bottom),
            "lower_left": (left, bottom)}


# ------------------------------------------------------------------ colours
def _rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def ramp_rgb(risk, ramp=None):
    """Colours of risks on the fixed scale: linear between evenly spaced
    stops (RAMP unless others are passed), channels rounded half up."""
    ramp = RAMP if ramp is None else ramp
    r = np.asarray(risk, dtype=float)
    if r.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    if not np.isfinite(r).all() or r.min() < SCALE["min"] or r.max() > SCALE["max"]:
        raise ValueError("a risk outside the scale")
    stops = np.array([_rgb(h) for h in ramp], dtype=float)
    pos = (r - SCALE["min"]) / (SCALE["max"] - SCALE["min"]) * (len(ramp) - 1)
    k = np.minimum(np.floor(pos).astype(int), len(ramp) - 2)
    t = (pos - k)[:, None]
    return np.floor(stops[k] + t * (stops[k + 1] - stops[k]) + 0.5).astype(np.uint8)


def display_rgba(code, risk):
    """RGBA image: predicted pixels on the ramp, not-assessed pixels grey,
    pixels outside the perimeter transparent."""
    code = np.asarray(code)
    out = np.zeros(code.shape + (4,), dtype=np.uint8)
    pred = code == REASONS["predicted"]
    values = np.asarray(risk, dtype=float)[pred]
    if np.isnan(values).any():
        raise ValueError("a predicted pixel has no risk")
    out[pred, :3] = ramp_rgb(values)
    out[pred, 3] = 255
    na = ~pred & (code != OUTSIDE)
    out[na, :3] = _rgb(NOT_ASSESSED)
    out[na, 3] = 255
    return out


# ------------------------------------------------------------------ the check
def compare(stored, pixels, exact, tolerance, key="point_id"):
    """Each stored row against the pixel route's row of the same key. Exact
    columns must be equal and tolerance columns within their limit; blank
    equals blank, and blank against a value is a mismatch. Returns (table,
    passed)."""
    m = stored.merge(pixels, on=key, how="left", suffixes=("_stored", "_pixel"), indicator=True)
    found = m["_merge"] == "both"
    rows = [{"column": "(rows found)", "rule": "every stored row has a pixel row", "compared": len(m),
             "mismatched": int((~found).sum()), "max_abs_diff": np.nan}]
    for c in list(exact) + list(tolerance):
        a, b = m[f"{c}_stored"], m[f"{c}_pixel"]
        na_a, na_b = a.isna().to_numpy(), b.isna().to_numpy()
        both = ~na_a & ~na_b
        av, bv = a.to_numpy(object)[both], b.to_numpy(object)[both]
        if c in tolerance:
            diff = np.abs(av.astype(float) - bv.astype(float)) if both.any() else np.array([])
            ok = diff <= tolerance[c]
            rule = f"within {tolerance[c]:g}"
        else:
            ok = np.array([x == y for x, y in zip(av, bv)], dtype=bool)
            try:
                diff = np.abs(av.astype(float) - bv.astype(float))
            except (TypeError, ValueError):
                diff = np.array([])
            rule = "identical"
        mismatched = int((na_a != na_b).sum() + (~ok).sum())
        rows.append({"column": c, "rule": rule, "compared": int((~(na_a & na_b)).sum()), "mismatched": mismatched,
                     "max_abs_diff": float(diff.max()) if len(diff) else np.nan})
    table = pd.DataFrame(rows)
    return table, bool(table["mismatched"].sum() == 0)


# ------------------------------------------------------------------ labels and files
def label(sample):
    if sample == "training":
        return {"sample": "training", "in_sample": True,
                "prediction": "in-sample prediction: this fire is one of the 36 the model was fitted on"}
    if sample == "external":
        return {"sample": "external", "in_sample": False,
                "prediction": "out-of-sample prediction: one of the 20 external test fires, never seen by the model"}
    raise ValueError(f"unknown sample {sample!r}")


def _round_coords(c):
    if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
        return [round(float(v), 6) for v in c]
    return [_round_coords(x) for x in c]


def _plain(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def geojson_feature(geometry, properties):
    from shapely.geometry import mapping
    g = mapping(geometry)
    return {"type": "Feature", "geometry": {"type": g["type"], "coordinates": _round_coords(g["coordinates"])},
            "properties": {k: _plain(v) for k, v in properties.items()}}


def write_geotiff(path, array, upper_left, pixel, epsg, nodata, description, metadata):
    """A one-band GeoTIFF with Pillow's own writer (uncompressed): float32
    (mode F) or uint8 (mode L), north-up, PixelIsArea, the given EPSG code, the
    GDAL nodata and metadata tags."""
    from PIL import Image, TiffImagePlugin, TiffTags
    array = np.ascontiguousarray(array)
    if array.dtype not in (np.float32, np.uint8):
        raise ValueError("float32 or uint8 only")
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd.tagtype[33550] = TiffTags.DOUBLE
    ifd[33550] = (float(pixel), float(pixel), 0.0)                                  # ModelPixelScale
    ifd.tagtype[33922] = TiffTags.DOUBLE
    ifd[33922] = (0.0, 0.0, 0.0, float(upper_left[0]), float(upper_left[1]), 0.0)   # ModelTiepoint
    ifd.tagtype[34735] = TiffTags.SHORT                                             # GeoKeyDirectory
    ifd[34735] = (1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, int(epsg), 3076, 0, 1, 9001)
    ifd.tagtype[42113] = TiffTags.ASCII
    ifd[42113] = str(nodata)                                                        # GDAL_NODATA
    items = "".join(f'<Item name="{k}">{v}</Item>' for k, v in metadata.items())
    ifd.tagtype[42112] = TiffTags.ASCII
    ifd[42112] = f"<GDALMetadata>{items}</GDALMetadata>"                            # GDAL_METADATA
    ifd[270] = description                                                          # ImageDescription
    Image.fromarray(array).save(path, format="TIFF", tiffinfo=ifd)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ screens and model
def _typed(con, name, frame, types):
    """frame as table name with the warehouse's column types; a blank stays NULL."""
    frame = frame.copy()
    for c, t in types.items():
        if c not in frame:
            frame[c] = None
        if t == "BIGINT":
            s = pd.to_numeric(frame[c])
            if ((s.dropna() % 1) != 0).any():
                raise ValueError(f"{name}.{c} holds a value that is not a whole number")
            frame[c] = s.astype("Int64")
    con.register(f"{name}_frame", frame[list(types)])
    cols = ", ".join(f"CAST(NULL AS {t}) AS {c}" if frame[c].isna().all() else f"CAST({c} AS {t}) AS {c}"
                     for c, t in types.items())
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT {cols} FROM {name}_frame")
    con.unregister(f"{name}_frame")


def screen(raw_points, point_summer, corrected, ownership, calibration, switches):
    """stg_points.sql, stg_point_summer.sql and stg_point_screen.sql, run
    unchanged on these tables; one row per point with what the model and the
    check need."""
    import duckdb
    sw = switches.iloc[0]
    groups = sw["groups"]
    every_group = groups is None or (not isinstance(groups, (list, np.ndarray)) and pd.isna(groups))
    if len(switches) != 1 or len(calibration) != 1 or not every_group:
        raise ValueError("one calibration row and one switch row of the main build (groups NULL) are needed")
    con = duckdb.connect()
    con.execute("SET threads TO 1")
    _typed(con, "raw_points", raw_points, RAW_POINT_TYPES)
    _typed(con, "raw_point_summer", point_summer, POINT_SUMMER_TYPES)
    _typed(con, "raw_point_summer_corrected", corrected, CORRECTED_TYPES)
    _typed(con, "raw_point_ownership", ownership, OWNERSHIP_TYPES)
    _typed(con, "raw_nbr_calibration", calibration, CALIBRATION_TYPES)
    con.execute("CREATE OR REPLACE TABLE raw_correction_switches AS SELECT CAST(? AS VARCHAR) AS nbr_correction, "
                "CAST(? AS VARCHAR) AS ndvi, NULL::VARCHAR[] AS groups", [sw["nbr_correction"], sw["ndvi"]])
    for name in STAGING_FILES:
        con.execute((STAGING / name).read_text())
    out = con.execute("""
        SELECT p.point_id, p.severity_class, p.elevation_m, p.slope_deg, p.aspect_deg, p.nlcd_class, p.northness,
               p.dist_to_edge_m, p.veg_group, k.baseline_ndvi, k.baseline_nbr, k.mean6_ndvi, k.mean6_nbr,
               k.n_valid_pre6, k.keep, k.drop_reason, o.owner_group_raw
        FROM stg_points AS p JOIN stg_point_screen AS k USING (point_id)
        LEFT JOIN raw_point_ownership AS o USING (point_id)
        ORDER BY p.point_id""").df()
    con.close()
    return out


_saved = {}


def predict(raw):
    """final_fit.risk with the frozen fit."""
    import final_fit as ff
    if "fit" not in _saved:
        _saved["fit"] = ff.load(FROZEN_MODEL)
    return ff.risk(_saved["fit"], pd.DataFrame(raw)[ff.RAW])


# ------------------------------------------------------------------ assembling a run
def _concat(paths):
    paths = sorted(paths)
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True) if paths else pd.DataFrame()


def warehouse_tables(fire):
    import duckdb
    con = duckdb.connect(fire["warehouse"], read_only=True)
    cal = con.execute("SELECT * FROM raw_nbr_calibration").df()
    sw = con.execute("SELECT * FROM raw_correction_switches").df()
    con.close()
    return cal, sw


def band_maps():
    import band_calibration as bc
    import frozen_pipeline as fp
    maps = pd.read_csv(fp.BAND_LINES_CSV, float_precision="round_trip")
    candidate = maps["candidate"].unique()
    if len(candidate) != 1 or bc.is_normalized(candidate[0]):
        raise SystemExit("the frozen band lines must be one candidate on raw scenes")
    lines = bc.lines_from_coefficients(maps)
    return bc.satellite_maps(lines["l5_to_l7"], lines["l7_to_l8"], bc.by_group(candidate[0])), candidate[0]


def corrected_for(scene_source, points):
    """The frozen band lines on these scenes, as run_external.py's correct step."""
    import band_calibration as bc
    maps, candidate = band_maps()
    out = bc.corrected_medians(scene_source, points[["point_id", "veg_group"]], maps).assign(candidate=candidate)
    return out.rename(columns={"summer": "summer_year", "clear_scenes": "clear_scenes_corrected"})


_layers = {}


def ownership_layer():
    import geopandas as gpd
    import point_ownership as po
    if "own" not in _layers:
        _layers["own"] = gpd.read_file(po.OWNERSHIP_SHP, columns=["Own_Agency", "Own_Level", "Own_Group"], engine="pyogrio")
    return _layers["own"]


def centres_3310(lon, lat):
    import geopandas as gpd
    return gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(rp.CA_ALBERS)


def assemble(fire, run, pixels, check_corrected=None):
    """Screens and risk for these pixels (point_id, Severity, lon, lat) from
    the run's saved parts. check_corrected: if given, the corrected medians
    are computed a second time and check_corrected(first, second) is called
    before they are used (it stops the run if the two differ; addendum A4 of
    docs/risk_map_predictions_spec.md)."""
    import geopandas as gpd
    import point_ownership as po
    import shapely
    folder = rp.fire_dir(fire) / run
    inputs = _concat(folder.glob("inputs_*.parquet"))
    comps = _concat(folder.glob("composite_*.parquet"))
    summers = rp.prefire_summers(fire["ignition_date"])
    if len(inputs) != len(pixels) or set(inputs["point_id"]) != set(pixels["point_id"]):
        raise SystemExit(f"STOP: {fire['fire_name']} {run}: inputs for {len(inputs)} of {len(pixels)} pixels")
    if len(comps) != len(pixels) * len(summers):
        raise SystemExit(f"STOP: {fire['fire_name']} {run}: {len(comps)} composite rows, {len(pixels) * len(summers)} expected")
    if run == "full":   # the faster route (for the 56-fire maps): one part per listed scene
        expected_parts = sum(len(pd.read_parquet(p)) for p in folder.glob("list_*.parquet"))
    else:
        expected_parts = len(rp.chunks(pixels["point_id"])) * len(rp.scene_tasks(summers))
    if len(list(folder.glob("scenes_*.parquet"))) != expected_parts:
        raise SystemExit(f"STOP: {fire['fire_name']} {run}: scene parts missing")
    px = pixels.merge(inputs, on="point_id", validate="one_to_one")
    pts = centres_3310(px["lon"], px["lat"])
    edge = gpd.read_file(fire["areas_gpkg"], layer="perimeter").set_index("event_id").geometry.boundary[fire["event_id"]]
    px["dist_to_edge_m"] = shapely.distance(pts.to_numpy(), edge)
    own = po.join_ownership(gpd.GeoDataFrame({"point_id": px["point_id"]}, geometry=pts.to_numpy(), crs=rp.CA_ALBERS),
                            ownership_layer())
    raw_points = pd.DataFrame({
        "point_id": px["point_id"], "event_id": fire["event_id"], "fire_name": fire["fire_name"],
        "fire_group": fire["fire_group"], "veg_group": fire["veg_group"], "ignition_date": fire["ignition_date"],
        "is_control": False, "severity_class": px["Severity"], "longitude": px["lon"], "latitude": px["lat"],
        "elevation_m": px["elevation"], "slope_deg": px["slope"], "aspect_deg": px["aspect"],
        "nlcd_class": px["nlcd_class"], "dist_to_edge_m": px["dist_to_edge_m"]})
    ps = comps.assign(sensor_era=np.where(comps["summer_year"] <= 2012, "L5/L7", "L8/L9"))
    source = "read_parquet('" + str(folder / "scenes_*.parquet") + "')"
    cor = corrected_for(source, raw_points[["point_id", "veg_group"]])
    if check_corrected is not None:
        check_corrected(cor, corrected_for(source, raw_points[["point_id", "veg_group"]]))
    cal, sw = warehouse_tables(fire)
    scr = screen(raw_points, ps, cor, own, cal, sw)
    scr["fire_acres"] = fire["acres"]
    import final_fit as ff
    scr["complete"] = scr[ff.RAW].notna().all(axis=1).to_numpy()
    scr["risk"] = np.nan
    go = scr["keep"].to_numpy(bool) & scr["complete"].to_numpy(bool)
    if go.any():
        scr.loc[go, "risk"] = predict(scr.loc[go])
    scr = scr.merge(px[["point_id", "lon", "lat"]], on="point_id")
    raw_points.to_parquet(rp.fire_dir(fire) / f"{run}_raw_points.parquet", index=False)
    own.to_parquet(rp.fire_dir(fire) / f"{run}_ownership.parquet", index=False)
    return scr, ps, cor


# ------------------------------------------------------------------ check at the stored points
EXACT = ["severity_class", "elevation_m", "slope_deg", "aspect_deg", "nlcd_class", "owner_group_raw", "northness",
         "baseline_ndvi", "keep", "drop_reason", "fire_acres", "veg_group"]
REPORTED = ["baseline_nbr", "mean6_ndvi", "mean6_nbr", "n_valid_pre6"]   # derived, reported beside the check
SUMMER_EXACT = ["ndvi", "nbr", "clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"]
CORRECTED_EXACT = ["nbr_bandmap", "ndvi_bandmap", "clear_scenes_corrected"]
SCENE_EXACT = ["red", "nir", "swir2", "qa_pixel"]
_reference = {}


def reference_risk(fire):
    """The frozen fit's prediction at the stored inputs of the fire's kept burned points."""
    if fire["sample"] == "external":
        p = pd.read_parquet(rp.EXTERNAL_RUN / "results" / "predictions.parquet")
        return p.loc[p["event_id"] == fire["event_id"], ["point_id", "risk_logistic"]].rename(columns={"risk_logistic": "risk"})
    if "training" not in _reference:
        import duckdb
        import final_fit as ff
        con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
        m = con.execute(f"SELECT point_id, event_id, {', '.join(ff.RAW)} FROM mart_point_recovery ORDER BY point_id").df()
        con.close()
        m["risk"] = predict(m)
        _reference["training"] = m
    m = _reference["training"]
    return m.loc[m["event_id"] == fire["event_id"], ["point_id", "risk"]]


def stored_side(fire, summers):
    import duckdb
    import scene_integrity as si
    con = duckdb.connect(fire["warehouse"], read_only=True)
    pts = con.execute("""
        SELECT p.point_id, p.severity_class, p.elevation_m, p.slope_deg, p.aspect_deg, p.nlcd_class, p.northness,
               p.dist_to_edge_m, p.veg_group, k.baseline_ndvi, k.baseline_nbr, k.mean6_ndvi, k.mean6_nbr, k.n_valid_pre6,
               k.keep, k.drop_reason, o.owner_group_raw, a.acres AS fire_acres
        FROM stg_points AS p JOIN stg_point_screen AS k USING (point_id)
        LEFT JOIN raw_point_ownership AS o USING (point_id) JOIN raw_fires_table AS a USING (event_id)
        WHERE p.event_id = ? AND NOT p.is_control ORDER BY p.point_id""", [fire["event_id"]]).df()
    ys = ", ".join(map(str, summers))
    ps = con.execute(f"""SELECT s.* FROM raw_point_summer s JOIN raw_points p USING (point_id)
                         WHERE p.event_id = ? AND NOT p.is_control AND s.summer_year IN ({ys})""", [fire["event_id"]]).df()
    cor = con.execute(f"""SELECT c.* FROM raw_point_summer_corrected c JOIN raw_points p USING (point_id)
                          WHERE p.event_id = ? AND NOT p.is_control AND c.summer_year IN ({ys})""", [fire["event_id"]]).df()
    con.close()
    spans = " OR ".join(f"(satellite = '{s}' AND summer BETWEEN {lo} AND {hi})" for s, (lo, hi) in si.STORED.items())
    scene_glob = str(Path(fire["scenes_dir"]) / fire["event_id"] / "*.parquet")
    sc = duckdb.sql(f"""SELECT point_id, satellite, summer, "index", red, nir, swir2, qa_pixel
                        FROM read_parquet('{scene_glob}') WHERE summer IN ({ys}) AND ({spans})
                          AND point_id LIKE '%\\_b\\_%' ESCAPE '\\'""").df()
    pts = pts.merge(reference_risk(fire), on="point_id", how="left")
    return pts, ps, cor, sc


def check(fire, run):
    """The check at the stored points for one run's values; writes the table
    and returns whether it passed."""
    import duckdb
    folder = rp.fire_dir(fire)
    mapping = pd.read_parquet(folder / "stored_pixels.parquet")
    summers = rp.prefire_summers(fire["ignition_date"])
    pixels = pd.read_parquet(folder / f"{run}_pixels.parquet")
    to_stored = mapping.set_index("point_id")["point_id_stored"]
    on = pixels[pixels["point_id"].isin(to_stored.index)].copy()
    on["point_id"] = on["point_id"].map(to_stored)
    st_pts, st_ps, st_cor, st_sc = stored_side(fire, summers)
    tables = []
    t, ok1 = compare(st_pts, on, exact=EXACT, tolerance=TOLERANCE)
    tables.append(t.assign(table="points"))
    t_rep, _ = compare(st_pts, on, exact=REPORTED, tolerance={})
    tables.append(t_rep.assign(table="points (derived, reported only)"))

    def long(frame, value_cols, key_cols):
        f = frame.copy()
        f["point_id"] = f["point_id"].map(to_stored) if f["point_id"].isin(to_stored.index).any() else f["point_id"]
        f["key"] = f[key_cols].astype(str).agg("|".join, axis=1)
        return f[["key"] + value_cols]
    ps = pd.read_parquet(folder / f"{run}_point_summer.parquet")
    ps = ps[ps["point_id"].isin(to_stored.index)]
    t, ok2 = compare(long(st_ps, SUMMER_EXACT, ["point_id", "summer_year"]), long(ps, SUMMER_EXACT, ["point_id", "summer_year"]),
                     exact=SUMMER_EXACT, tolerance={}, key="key")
    tables.append(t.assign(table="summer medians (composites)"))
    cor = pd.read_parquet(folder / f"{run}_corrected.parquet")
    cor = cor[cor["point_id"].isin(to_stored.index)]
    t, ok3 = compare(long(st_cor, CORRECTED_EXACT, ["point_id", "summer_year"]),
                     long(cor, CORRECTED_EXACT, ["point_id", "summer_year"]), exact=CORRECTED_EXACT, tolerance={}, key="key")
    tables.append(t.assign(table="corrected medians"))
    ids = "', '".join(to_stored.index)
    sc = duckdb.sql(f"""SELECT point_id, satellite, summer, "index", red, nir, swir2, qa_pixel
                        FROM read_parquet('{folder / run / 'scenes_*.parquet'}') WHERE point_id IN ('{ids}')""").df()
    st_sc_k, sc_k = long(st_sc, SCENE_EXACT, ["point_id", "index"]), long(sc, SCENE_EXACT, ["point_id", "index"])
    t, ok4 = compare(st_sc_k, sc_k, exact=SCENE_EXACT, tolerance={}, key="key")
    extra = int((~sc_k["key"].isin(st_sc_k["key"])).sum())
    t = pd.concat([t, pd.DataFrame([{"column": "(pixel rows with no stored row)", "rule": "none", "compared": len(sc_k),
                                     "mismatched": extra, "max_abs_diff": np.nan}])], ignore_index=True)
    tables.append(t.assign(table="clear scenes"))
    table = pd.concat(tables, ignore_index=True)[["table", "column", "rule", "compared", "mismatched", "max_abs_diff"]]
    passed = ok1 and ok2 and ok3 and ok4 and extra == 0
    table.to_csv(folder / f"{run}_check.csv", index=False)
    print(f"{fire['fire_name']} {run} check: {'PASS' if passed else 'FAIL'}")
    print(table.to_string(index=False))
    return passed, table


def run_assemble(fire, run):
    folder = rp.fire_dir(fire)
    eligible = pd.read_parquet(folder / "pixels" / "eligible.parquet")
    if run == "precheck":
        ids = pd.read_parquet(folder / "stored_pixels.parquet")["point_id"]
        eligible = eligible[eligible["point_id"].isin(ids)]
    scr, ps, cor = assemble(fire, run, eligible[["point_id", "Severity", "lon", "lat", "col", "row"]])
    scr = scr.merge(eligible[["point_id", "col", "row"]], on="point_id")
    scr.to_parquet(folder / f"{run}_pixels.parquet", index=False)
    ps.to_parquet(folder / f"{run}_point_summer.parquet", index=False)
    cor.to_parquet(folder / f"{run}_corrected.parquet", index=False)
    return check(fire, run)


# ------------------------------------------------------------------ outputs
def base_name(fire):
    tag = "in-sample" if fire["sample"] == "training" else "out-of-sample"
    return f"{fire['fire_name'].lower().replace(' ', '-')}_{fire['event_id']}_{tag}"


def perimeter_reasons(fire, run="map"):
    """Every pixel inside the perimeter (Earth Engine's list, plus any eligible
    pixel it lacks) with its reason and risk."""
    import shapely
    folder = rp.fire_dir(fire)
    perim = pd.read_parquet(folder / "pixels" / "perimeter.parquet")
    elig = pd.read_parquet(folder / "pixels" / "eligible.parquet")
    pix = pd.read_parquet(folder / f"{run}_pixels.parquet")
    extra = elig[~elig["point_id"].isin(perim["point_id"])]
    if len(extra):
        perim = pd.concat([perim, extra.assign(not_water=1)[["Severity", "not_water", "x", "y", "col", "row", "point_id"]]],
                          ignore_index=True)
    perim = perim.rename(columns={"Severity": "severity"})
    perim["eligible"] = perim["point_id"].isin(elig["point_id"])
    perim = perim.merge(pix[["point_id", "drop_reason", "complete", "risk"]], on="point_id", how="left")
    areas = rp.areas_of(fire)
    import geopandas as gpd
    x = rp.MTBS_ORIGIN[0] + (perim["col"].to_numpy() + 0.5) * rp.MTBS_PIXEL_M
    y = rp.MTBS_ORIGIN[1] - (perim["row"].to_numpy() + 0.5) * rp.MTBS_PIXEL_M
    centres = gpd.GeoSeries(gpd.points_from_xy(x, y), crs="EPSG:5070").to_crs(rp.CA_ALBERS).to_numpy()
    for layer, col in (("prior_fire_area", "in_prior"), ("private_area", "in_private")):
        shape = areas[layer]
        shapely.prepare(shape)
        perim[col] = shapely.covers(shape, centres) if not shape.is_empty else False
    perim["reason"] = reason_names(perim)
    perim["code"] = perim["reason"].map(REASONS).astype(np.uint8)
    perim.loc[perim["reason"] != "predicted", "risk"] = np.nan
    return perim, int(len(extra))


def grids(perim):
    """The reason-code and risk grids over the perimeter's pixel bounds, and
    the grid's corners."""
    c0, r0 = int(perim["col"].min()), int(perim["row"].min())
    w, h = int(perim["col"].max()) - c0 + 1, int(perim["row"].max()) - r0 + 1
    code = np.full((h, w), OUTSIDE, dtype=np.uint8)
    risk = np.full((h, w), np.nan)
    j, i = perim["row"].to_numpy() - r0, perim["col"].to_numpy() - c0
    code[j, i] = perim["code"].to_numpy()
    risk[j, i] = perim["risk"].to_numpy(float)
    return code, risk, grid_corners(c0, r0, w, h)


def outputs(fire):
    import geopandas as gpd
    import shapely
    folder = rp.fire_dir(fire)
    perim, extra = perimeter_reasons(fire)
    perim.to_parquet(folder / "perimeter_reasons.parquet", index=False)
    lab = label(fire["sample"])
    base = base_name(fire)
    code, risk, corners = grids(perim)
    meta = {"fire_name": fire["fire_name"], "event_id": fire["event_id"], **{k: str(v) for k, v in lab.items()},
            "model": "frozen logistic regression on feature set A (data/frozen/model/final_fit.joblib)",
            "made": time.strftime("%Y-%m-%d"), "note": "new work added after the results; nothing refitted"}
    files = []
    risk32 = np.where(np.isnan(risk), -9999.0, risk).astype(np.float32)
    p = rp.check_out(OUT / f"{base}_risk.tif")
    write_geotiff(p, risk32, corners["upper_left"], rp.MTBS_PIXEL_M, 5070, -9999,
                  f"{fire['fire_name']}: predicted risk of slow recovery, {lab['prediction']}", meta)
    files.append(p)
    p = rp.check_out(OUT / f"{base}_reason.tif")
    codes_text = "; ".join(f"{c} {n}" for n, c in REASONS.items()) + f"; {OUTSIDE} outside the perimeter"
    write_geotiff(p, code, corners["upper_left"], rp.MTBS_PIXEL_M, 5070, OUTSIDE,
                  f"{fire['fire_name']}: reason code per pixel ({codes_text})", {**meta, "codes": codes_text})
    files.append(p)
    files += write_display(fire, perim)
    # 90 m cells clipped to the perimeter
    cells = cell_table(perim[["col", "row", "risk"]])
    outline = gpd.GeoSeries([rp.areas_of(fire)["perimeter"]], crs=rp.CA_ALBERS).to_crs("EPSG:5070").iloc[0]
    shapely.prepare(outline)
    squares = [cell_square(a, b) for a, b in zip(cells["cell_col"], cells["cell_row"])]
    clipped = shapely.intersection(np.array(squares, dtype=object), outline)
    clipped = [polygon_parts(g) for g in clipped]
    empty = np.array([g.is_empty for g in clipped])
    geoms = gpd.GeoSeries([g for g, e in zip(clipped, empty) if not e], crs="EPSG:5070").to_crs("EPSG:4326")
    feats = []
    for (_, c), g in zip(cells[~empty].iterrows(), geoms):
        feats.append(geojson_feature(g, {
            "cell_id": f"{int(c.cell_col)}_{int(c.cell_row)}", "event_id": fire["event_id"], "fire_name": fire["fire_name"],
            "sample": lab["sample"], "in_sample": lab["in_sample"],
            "mean_risk": round(float(c.mean_risk), 6) if not np.isnan(c.mean_risk) else np.nan,
            "predicted_pixels": int(c.predicted_pixels), "perimeter_pixels": int(c.perimeter_pixels),
            "share_predicted": round(float(c.share_predicted), 6)}))
    p = rp.check_out(OUT / f"{base}_cells_90m.geojson")
    p.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")) + "\n")
    files.append(p)
    summary = {"fire_name": fire["fire_name"], "event_id": fire["event_id"], **lab,
               "perimeter_pixels": int(len(perim)), "eligible_pixels_not_in_perimeter_list": extra,
               "by_reason": {k: int(v) for k, v in perim["reason"].value_counts().items()},
               "cells": int((~empty).sum()), "cells_dropped_empty_after_clipping": int(empty.sum()),
               "cells_dropped_pixels": int(cells.loc[empty, "perimeter_pixels"].sum()),
               "files": {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in files}}
    (folder / "outputs_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return summary


def redisplay(fire):
    """Rewrite only the display PNG and JSON of a fire from its saved
    perimeter_reasons.parquet (after the colour scale changed); the GeoTIFFs
    and the cells are left as they are. Updates outputs_summary.json."""
    folder = rp.fire_dir(fire)
    perim = pd.read_parquet(folder / "perimeter_reasons.parquet")
    summary_path = folder / "outputs_summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["perimeter_pixels"] != len(perim) or summary["by_reason"] != {k: int(v) for k, v in perim["reason"].value_counts().items()}:
        raise SystemExit(f"{fire['fire_name']}: perimeter_reasons.parquet does not match outputs_summary.json")
    files = write_display(fire, perim)
    summary["files"].update({f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in files})
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{fire['fire_name']}: display rewritten ({', '.join(f.name for f in files)})")
    return summary


def write_display(fire, perim):
    """The display PNG (one image pixel per model pixel) and its JSON."""
    from PIL import Image
    from pyproj import Transformer
    lab = label(fire["sample"])
    base = base_name(fire)
    code, risk, corners = grids(perim)
    h, w = code.shape
    files = []
    rgba = display_rgba(code, risk)
    p = rp.check_out(OUT / f"{base}_display.png")
    Image.fromarray(rgba).save(p, format="PNG", optimize=True)
    files.append(p)
    to_wgs = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    wgs = {k: [round(v, 7) for v in to_wgs.transform(*xy)] for k, xy in corners.items()}
    lons, lats = [c[0] for c in wgs.values()], [c[1] for c in wgs.values()]
    by_reason = perim.loc[perim["reason"] != "predicted", "reason"].value_counts()
    display = {
        "fire_name": fire["fire_name"], "event_id": fire["event_id"], **lab,
        "image": f"{base}_display.png", "width": w, "height": h, "pixel_size_m": rp.MTBS_PIXEL_M,
        "grid": "the MTBS 30 m grid, EPSG:5070 (NAD83 / Conus Albers); one image pixel is one model pixel",
        "corners_wgs84": wgs,
        "coordinates_for_maplibre_image_source": [wgs["upper_left"], wgs["upper_right"], wgs["lower_right"], wgs["lower_left"]],
        "bounds_wgs84": {"west": min(lons), "south": min(lats), "east": max(lons), "north": max(lats)},
        "rotation": "the Albers grid is turned against north here, so the image must be placed by its four corners; "
                    "an overlay that takes only a bounding box (such as Leaflet's imageOverlay) would misplace it",
        "colour_scale": {"min": SCALE["min"], "max": SCALE["max"], "colours": RAMP,
                         "positions": [round(k / (len(RAMP) - 1), 6) for k in range(len(RAMP))],
                         "source": RAMP_SOURCE,
                         "interpolation": "linear in sRGB between the evenly spaced colours, channels rounded half up",
                         "not_assessed": NOT_ASSESSED, "outside_perimeter": "transparent",
                         "same_for_every_fire": True},
        "counts": {"perimeter_pixels": int(len(perim)), "predicted_pixels": int((perim["reason"] == "predicted").sum()),
                   "not_assessed_pixels": int((perim["reason"] != "predicted").sum()),
                   "not_assessed_by_reason": {k: int(v) for k, v in by_reason.items()}},
    }
    p = rp.check_out(OUT / f"{base}_display.json")
    p.write_text(json.dumps(display, indent=1) + "\n")
    files.append(p)
    return files


def polygon_parts(g):
    import shapely
    parts = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty]
    return shapely.union_all(parts) if parts else shapely.Polygon()


# ------------------------------------------------------------------ side test: the faster route against the point route
SIDE_TABLE = OUT / "side_test_comparison.csv"


def side_values(fire):
    """The side route's composites and clear scenes at every eligible pixel,
    read from the downloaded windows; scene bands scaled as Earth Engine
    scales them (x 0.0000275, then -0.2, in double precision)."""
    folder = rp.fire_dir(fire)
    side = folder / "side"
    window = json.loads((side / "window.json").read_text())
    elig = pd.read_parquet(folder / "pixels" / "eligible.parquet")
    col, row = rp.side_grid_index(elig["lon"], elig["lat"], rp.SIDE_SCALE)
    i, j = rp.side_window_index(col, row, window["col0"], window["row_top"])
    if (i < 0).any() or (j < 0).any() or (i >= window["width"]).any() or (j >= window["height"]).any():
        raise SystemExit("STOP: a pixel lies outside the download window")
    flat = j * window["width"] + i
    comps = []
    for y in rp.prefire_summers(fire["ignition_date"]):
        c = pd.read_parquet(side / f"composite_{y}.parquet").iloc[flat].reset_index(drop=True)
        comps.append(pd.DataFrame({
            "point_id": elig["point_id"].to_numpy(), "summer_year": y,
            "ndvi": np.where(c["ndvi_valid"] > 0, c["ndvi"], np.nan), "nbr": np.where(c["nbr_valid"] > 0, c["nbr"], np.nan),
            **{k: c[k].astype(int).to_numpy() for k in ["clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"]}}))
    scenes = []
    for p in sorted(side.glob("scene_*.parquet")):
        _, sat, summer, index = p.stem.split("_", 3)
        s = pd.read_parquet(p).iloc[flat].reset_index(drop=True)
        ok = s["valid"].to_numpy() > 0
        dn = s.loc[ok]
        scenes.append(pd.DataFrame({
            "point_id": elig["point_id"].to_numpy()[ok], "satellite": sat, "summer": int(summer), "index": index,
            "red": dn["red"].to_numpy(float) * 0.0000275 + (-0.2), "nir": dn["nir"].to_numpy(float) * 0.0000275 + (-0.2),
            "swir2": dn["swir2"].to_numpy(float) * 0.0000275 + (-0.2), "qa_pixel": dn["QA_PIXEL"].to_numpy(int)}))
    return pd.concat(comps, ignore_index=True), pd.concat(scenes, ignore_index=True)


def route_requests(fire):
    """Requests and Earth Engine time of the point route's composites and
    scenes (stage map) and of the side route, from work/requests.csv and
    work/stages.csv."""
    req = pd.read_csv(WORK / "requests.csv")
    stages = pd.read_csv(WORK / "stages.csv")
    req = req[req["event_id"] == fire["event_id"]]
    point = req[(req["run"] == "map") & req["kind"].isin(["composite", "scenes"])]
    side = req[req["run"] == "side"]
    st = stages[stages["event_id"] == fire["event_id"]].groupby("stage")["seconds"].sum()
    map_all = req[req["run"] == "map"]
    share = point["seconds"].sum() / map_all["seconds"].sum() if len(map_all) else np.nan
    return {"point_requests": len(point), "point_minutes": st.get("map", np.nan) * share / 60,
            "side_requests": len(side), "side_minutes": st.get("side", np.nan) / 60}


def side_compare(fire):
    """The comparison table of the side test for one fire."""
    import duckdb
    import final_fit as ff
    folder = rp.fire_dir(fire)
    ps_side, sc_side = side_values(fire)
    ps_point = pd.read_parquet(folder / "map_point_summer.parquet")
    rows = []

    def add(quantity, compared, identical, max_diff, note=""):
        rows.append({"fire_name": fire["fire_name"], "event_id": fire["event_id"], "quantity": quantity,
                     "compared": int(compared), "identical": int(identical),
                     "max_abs_diff": float(max_diff) if max_diff == max_diff else np.nan, "note": note})
    m = ps_point.merge(ps_side, on=["point_id", "summer_year"], suffixes=("_point", "_side"), validate="one_to_one")
    for c in ["ndvi", "nbr", "clear_scenes", "n_l5", "n_l7", "n_l8", "n_l9"]:
        a, b = m[f"{c}_point"].astype(float), m[f"{c}_side"].astype(float)
        same = (a == b) | (a.isna() & b.isna())
        add(f"summer composite {c}", len(m), same.sum(), (a - b).abs().max())
    con = duckdb.connect()
    con.register("side", sc_side)
    src = "read_parquet('" + str(folder / "map" / "scenes_*.parquet") + "')"
    r = con.execute(f"""
        WITH p AS (SELECT point_id, "index", red, nir, swir2, qa_pixel FROM {src}),
             j AS (SELECT p.*, s.red AS red_s, s.nir AS nir_s, s.swir2 AS swir2_s, s.qa_pixel AS qa_s,
                          p.point_id IS NOT NULL AS in_p, s.point_id IS NOT NULL AS in_s
                   FROM p FULL OUTER JOIN side AS s ON p.point_id = s.point_id AND p."index" = s."index")
        SELECT count(*) FILTER (WHERE in_p) AS point_rows, count(*) FILTER (WHERE in_s) AS side_rows,
               count(*) FILTER (WHERE in_p AND in_s) AS both_rows,
               count(*) FILTER (WHERE in_p AND in_s AND red = red_s AND nir = nir_s AND swir2 = swir2_s AND qa_pixel = qa_s) AS same,
               max(greatest(abs(red - red_s), abs(nir - nir_s), abs(swir2 - swir2_s))) AS max_band_diff,
               count(*) FILTER (WHERE in_p AND in_s AND qa_pixel <> qa_s) AS qa_diff
        FROM j""").df().iloc[0]
    con.close()
    add("clear scene rows, point route", r.point_rows, r.both_rows, np.nan, "identical = also in the side route")
    add("clear scene rows, side route", r.side_rows, r.both_rows, np.nan, "identical = also in the point route")
    add("clear scene bands and QA in both routes", r.both_rows, r.same, r.max_band_diff, f"QA differs on {int(r.qa_diff)}")
    pixels = pd.read_parquet(folder / "map_pixels.parquet")
    raw_points = pd.read_parquet(folder / "map_raw_points.parquet")
    cor_side = corrected_for(sc_side, raw_points[["point_id", "veg_group"]])
    cor_point = pd.read_parquet(folder / "map_corrected.parquet")
    mc = cor_point.merge(cor_side, on=["point_id", "summer_year"], how="outer", suffixes=("_point", "_side"), indicator=True)
    for c in ["ndvi_bandmap", "nbr_bandmap", "clear_scenes_corrected"]:
        a, b = mc[f"{c}_point"].astype(float), mc[f"{c}_side"].astype(float)
        add(f"corrected median {c}", len(mc), ((a == b) | (a.isna() & b.isna())).sum(), (a - b).abs().max(),
            f"pixel-summers in one route only: {int((mc['_merge'] != 'both').sum())}")
    cal, sw = warehouse_tables(fire)
    own = pd.read_parquet(folder / "map_ownership.parquet")
    ps_side = ps_side.assign(sensor_era=np.where(ps_side["summer_year"] <= 2012, "L5/L7", "L8/L9"))
    scr = screen(raw_points, ps_side, cor_side, own, cal, sw)
    scr["fire_acres"] = fire["acres"]
    complete = scr[ff.RAW].notna().all(axis=1).to_numpy() & scr["keep"].to_numpy(bool)
    scr["risk"] = np.nan
    if complete.any():
        scr.loc[complete, "risk"] = predict(scr.loc[complete])
    ms = pixels.merge(scr, on="point_id", suffixes=("_point", "_side"), validate="one_to_one")
    same_reason = (ms["drop_reason_point"].fillna("kept") == ms["drop_reason_side"].fillna("kept"))
    add("screen outcome (kept or the drop reason)", len(ms), same_reason.sum(), np.nan)
    a, b = ms["baseline_ndvi_point"], ms["baseline_ndvi_side"]
    add("baseline NDVI", len(ms), ((a == b) | (a.isna() & b.isna())).sum(), (a - b).abs().max())
    a, b = ms["risk_point"], ms["risk_side"]
    add("predicted risk", len(ms), ((a == b) | (a.isna() & b.isna())).sum(), (a - b).abs().max(),
        f"predicted in both: {int((a.notna() & b.notna()).sum())}")
    req = route_requests(fire)
    add("Earth Engine requests for composites and scenes", req["point_requests"], req["side_requests"], np.nan,
        f"compared = point route, identical = side route; minutes {req['point_minutes']:.1f} (point) and "
        f"{req['side_minutes']:.1f} (side)")
    table = pd.DataFrame(rows)
    old = pd.read_csv(SIDE_TABLE) if SIDE_TABLE.exists() else pd.DataFrame(columns=table.columns)
    old = old[old["event_id"] != fire["event_id"]]
    pd.concat([old, table], ignore_index=True).to_csv(rp.check_out(SIDE_TABLE), index=False)
    print(table.to_string(index=False))
    return bool(table.loc[~table["quantity"].str.startswith("Earth Engine"), "compared"].eq(
        table.loc[~table["quantity"].str.startswith("Earth Engine"), "identical"]).all())


# ------------------------------------------------------------------ snapshot of the rest of data/
def snapshot():
    files = {}
    skip = OUT.resolve()
    for p in (ROOT / "data").rglob("*"):
        if p.is_file() and skip not in p.resolve().parents:
            s = p.stat()
            files[str(p.relative_to(ROOT))] = [s.st_size, s.st_mtime_ns]
    return files


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    return {"commit": head, "status": status.splitlines()}


# ------------------------------------------------------------------ README and manifest
def _check_line(fire):
    t = pd.read_csv(rp.fire_dir(fire) / "map_check.csv")
    pts = t[t["table"] == "points"].set_index("column")
    sc = t[t["table"] == "clear scenes"]
    return (f"{int(pts.loc['(rows found)', 'compared'])} stored burned points, "
            f"{int(t.loc[t['table'] == 'summer medians (composites)', 'compared'].iloc[0]):,} summer medians, "
            f"{int(sc['compared'].iloc[0]):,} clear-scene rows; mismatches {int(t['mismatched'].sum())}; "
            f"distance to the edge at most {pts.loc['dist_to_edge_m', 'max_abs_diff']:.1e} m apart, "
            f"risk at most {pts.loc['risk', 'max_abs_diff']:.1e} apart")


def write_readme(names):
    sources = rp.fire_sources()
    fires = [sources.loc[n].to_dict() for n in names]
    summaries = {f["fire_name"]: json.loads((rp.fire_dir(f) / "outputs_summary.json").read_text()) for f in fires}
    before = json.loads((WORK / "snapshot_before.json").read_text())
    now = snapshot()
    changed = sorted(k for k in set(before["files"]) | set(now) if before["files"].get(k) != now.get(k))
    state = git_state()
    stamp = time.strftime("%Y-%m-%d %H:%M")
    reason_rows = "\n".join(f"| {REASONS[n]} | `{n}` | {REASON_TEXT[n]} |" for n in REASON_ORDER)
    fire_rows, check_rows, count_rows = [], [], []
    for f in fires:
        s = summaries[f["fire_name"]]
        lab = label(f["sample"])
        fire_rows.append(f"| {f['fire_name']} | {f['sample']}, {f['veg_group']}, ignited {f['ignition_date']} | "
                         f"{'in-sample' if lab['in_sample'] else 'out-of-sample'} |")
        check_rows.append(f"| {f['fire_name']} | PASS | {_check_line(f)} |")
        pred = s["by_reason"].get("predicted", 0)
        top = sorted(((v, k) for k, v in s["by_reason"].items() if k != "predicted"), reverse=True)[:3]
        count_rows.append(f"| {f['fire_name']} | {pred:,} of {s['perimeter_pixels']:,} "
                          f"({pred / s['perimeter_pixels']:.0%}) | " + "; ".join(f"{k} {v:,}" for v, k in top) + " |")
    text = f"""# Risk maps (pilot, four fires)

Written by `analysis/risk_maps.py` (Earth Engine side: `extract/risk_map_pixels.py`) at commit `{state['commit'][:7]}` with uncommitted changes. The data stay out of git.

**New work added after the results.** These maps were made after the study's results, the external test and the freeze. They apply the frozen model as it is: nothing was refitted, no frozen file was edited and no finding or saved result was changed. They are not part of `docs/findings.md` or `docs/model_card.md`.

## What a map shows

- **The model.** The frozen logistic regression on feature set A (`data/frozen/model/final_fit.joblib`). Its predicted risk is the probability that a pixel is slow to recover: its year-3 NBR recovery index falls below its vegetation group's frozen cutoff (forest 0.61, shrubland 0.15).
- **Pixels.** One pixel is one 30 m MTBS pixel (EPSG:5070). Each of these fires' 1,000 stored burned points sits on such a pixel's centre. Each input is made for a pixel by the same Earth Engine calls and the same code as for the sampled points: MTBS class, elevation, slope, northness, distance to the perimeter's edge, baseline NDVI (corrected with the frozen band lines), the fire's acres and group.
- **Which pixels get a prediction.** Only pixels that could have been sample points and pass the inclusion screens. Every other pixel inside the perimeter is drawn as "not assessed" and keeps its reason (table below).
- **In-sample and out-of-sample.** On the training fires the predictions are in-sample: the model was fitted on 959 labeled points of SHEEP COMPLEX and 739 of HOLY. On the external fires they are out-of-sample: the model never saw them.

| Fire | Sample | Predictions |
|---|---|---|
{chr(10).join(fire_rows)}

## Limits

- The risk is a probability of a label ("slow" at year 3). It was validated as a ranking of points within a fire (recall at a field budget), not pixel by pixel. Neighbouring pixels are not independent evidence.
- Landsat is read on a 30 m longitude/latitude grid, as for the points (about 30 m north-south and 25 m east-west here). Neighbouring map pixels can therefore repeat or skip a Landsat pixel, and this shows in the 30 m texture.
- The Landsat archive is live. The check below shows that it matched the stored points on Nov 25, 2026.

## Files, per fire

`<fire>_<event_id>_<in-sample|out-of-sample>` followed by:

| Ending | What it holds |
|---|---|
| `_risk.tif` | Predicted risk, float32, 30 m MTBS grid (EPSG:5070); -9999 where there is no prediction |
| `_reason.tif` | Reason code of every pixel (table below); 255 outside the perimeter. It is a separate file because only Pillow is installed (no GDAL), and Pillow writes one band per GeoTIFF |
| `_display.png` | 30 m display image: risk on the colour scale below, not-assessed pixels grey (`{NOT_ASSESSED}`), transparent outside the perimeter |
| `_display.json` | The image's four corners in WGS84, the colour scale, and the pixel counts by reason |
| `_cells_90m.geojson` | 3 x 3 MTBS-pixel squares (90 m) clipped to the perimeter, for Tableau |

Also here: `side_test_comparison.csv`, a side test I added of a faster extraction route: each pre-fire composite and scene downloaded once per fire and sampled locally, compared with the route the maps used. No map uses it.

Also here: `in_sample_check.md`, `.csv` and `_by_repeat.csv`, new work after the results and after these maps (`docs/in_sample_check_spec.md`): at the 36 training fires' points, the frozen fit's risk against the same fit made without each fire's cross-validation fold, with the verdict under the rule set before the result.

**Placing the display image.** The image is on the MTBS Albers grid, which is turned against north in California. Place it by its four corners (`coordinates_for_maplibre_image_source`: upper left, upper right, lower right, lower left). An overlay that takes only a bounding box, such as Leaflet's `imageOverlay`, would misplace it.

**Colour scale** (the same for every fire; I later replaced the first blue ramp with this one, and only the display PNGs and JSONs were rewritten):
- Risk 0 to 1, linear.
- {len(RAMP)} evenly spaced colours from matplotlib's `inferno` colormap (matplotlib 3.11.2), read from 1.0 down to 0.15 in equal steps: pale yellow `{RAMP[0]}` at risk 0, through orange and red, to dark purple `{RAMP[-1]}` at risk 1 (its near-black end is left out). Lightness falls steadily from risk 0 to 1, also under simulated colour-blind vision. Colours between the stops are interpolated in sRGB, with channels rounded half up.
- Not assessed: `{NOT_ASSESSED}`. This is the pure grey farthest from every colour the ramp can show: at least 16.3 Delta E (OKLab x 100) under normal, protan and deutan vision, 8.4 under tritan (Machado, Oliveira and Fernandes 2009 simulation).
- The pale low end is close to white, and the dark high end close to black. A page should outline the perimeter so that low-risk pixels on a light background, or high-risk pixels on a dark one, keep their edge.

**Cells GeoJSON fields** (one feature per 90 m cell, WGS84, coordinates to 6 decimals):
- `cell_id`: the cell's MTBS column and row in 90 m steps.
- `event_id`, `fire_name`.
- `sample`: `training` or `external`.
- `in_sample`: true for training fires.
- `mean_risk`: plain mean risk of the cell's predicted pixels; blank if it has none.
- `predicted_pixels`.
- `perimeter_pixels`: pixels whose centres lie inside the perimeter.
- `share_predicted`: predicted_pixels / perimeter_pixels.

## Reason codes

| Code | Name | Meaning |
|---|---|---|
{reason_rows}
| 255 | | outside the perimeter |

Pixels inside the perimeter, per fire:

| Fire | Predicted | Largest not-assessed reasons (pixels) |
|---|---|---|
{chr(10).join(count_rows)}

## The check at the stored points

Every output of a fire was written only after this check passed. It compares the pixel of each of the fire's 1,000 stored burned points with the stored point:
- **Identical:** every raw value read from Earth Engine (MTBS class, terrain, land cover, the six pre-fire summer medians and counts, the corrected medians, every clear scene's bands), plus ownership, northness, baseline NDVI, the screen outcome, and the fire's acres and group.
- **Distance to the edge:** within 1e-6 m.
- **Risk:** within 1e-12 of the frozen fit's prediction at the stored inputs.

| Fire | Result | Compared |
|---|---|---|
{chr(10).join(check_rows)}

The distance and risk differences come from Earth Engine returning pixel centres about 1e-14 degrees from the stored coordinates, as in the freeze's dry run (`docs/freeze.md`). Tables: `work/<event_id>/map_check.csv` (and `precheck_check.csv`, the same check run first on its own extraction).

## Made by

```bash
.venv/bin/python -I analysis/risk_maps.py --stage snapshot
.venv/bin/python -I extract/risk_map_pixels.py --stage pixels
.venv/bin/python -I extract/risk_map_pixels.py --stage precheck
.venv/bin/python -I analysis/risk_maps.py --stage precheck
.venv/bin/python -I extract/risk_map_pixels.py --stage map
.venv/bin/python -I analysis/risk_maps.py --stage map
.venv/bin/python -I analysis/risk_maps.py --stage outputs
.venv/bin/python -I analysis/risk_maps.py --stage display       # later: new colour scale, display files only
.venv/bin/python -I extract/risk_map_pixels.py --stage side     # side test only
.venv/bin/python -I analysis/risk_maps.py --stage side          # side test only
.venv/bin/python -I analysis/risk_maps.py --stage readme
```

`work/` holds every intermediate: pixel lists, Earth Engine parts, per-pixel tables, checks, and the request log (`requests.csv`, `stages.csv`). Files outside `data/exports/risk_maps/` changed during the run: {len(changed) if changed else 'none'}.

Sources: MTBS annual burn severity mosaics and burned-area boundaries, Landsat Collection 2 Level-2 (USGS), SRTM, NLCD 2019 release, JRC Global Surface Water, CAL FIRE land ownership, as listed in `docs/references_checked.md`.
"""
    readme = rp.check_out(OUT / "README.md")
    readme.write_text(text)
    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = {"written": stamp, **state, "frozen_manifest_sha256": sha256(ROOT / "calibration" / "frozen" / "manifest.json"),
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
                "outside_changed": changed, "fires": summaries}
    rp.check_out(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"README and manifest written; files outside {OUT.relative_to(ROOT)} changed: {changed or 'none'}")


# ------------------------------------------------------------------ main
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["snapshot", "precheck", "map", "outputs", "display", "side", "readme"])
    parser.add_argument("--fires", default=",".join(rp.PILOT))
    args = parser.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    if args.stage == "snapshot":
        path = rp.check_out(WORK / "snapshot_before.json")
        if path.exists():
            raise SystemExit(f"{path} exists; the snapshot is taken once, before any extraction")
        path.write_text(json.dumps({"taken": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": snapshot(), **git_state()}) + "\n")
        print(f"snapshot of data/ outside {OUT.relative_to(ROOT)} written")
        return
    import frozen_pipeline as fp
    fp.verify_frozen()
    sources = rp.fire_sources()
    names = [n.strip() for n in args.fires.split(",")]
    results = {}
    for name in names:
        fire = sources.loc[name].to_dict()
        if args.stage in ("precheck", "map"):
            passed, _ = run_assemble(fire, args.stage)
            results[name] = passed
            (rp.fire_dir(fire) / f"{args.stage}_passed.json").write_text(json.dumps({"passed": passed}) + "\n")
        elif args.stage in ("outputs", "display"):
            flag = rp.fire_dir(fire) / "map_passed.json"
            if not flag.exists() or not json.loads(flag.read_text())["passed"]:
                print(f"{name}: the check at the stored points has not passed; no output written")
                continue
            outputs(fire) if args.stage == "outputs" else redisplay(fire)
        elif args.stage == "side":
            results[name] = side_compare(fire)
    if args.stage == "readme":
        write_readme(names)
    if results:
        print({k: "PASS" if v else "FAIL" for k, v in results.items()})


if __name__ == "__main__":
    main()
