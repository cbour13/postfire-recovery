"""Predictors of feature sets A, B and C (docs/model_spec.md, section 3;
section 5.6 of my written plan for the second round of analysis, kept outside
the repository; decision D15, docs/deviations.md). Everything here is known within about a
year of the fire and uses no summer after it.

A  registered: severity indicators, elevation, slope, northness, distance to
   the fire's edge, baseline NDVI, log fire acres, forest indicator.
B  A plus: land-cover class indicators (NLCD at the point, the most common
   class the reference), baseline NBR, the slope of NBR over the valid
   summers among the six before the fire, eastness (sin(aspect) x sin(slope),
   the heat-load reading of the spec: with northness it lets a model place
   the warm direction from our own data), distance to the nearest unburned or
   low-severity pixel and the area of the point's high-severity patch (MTBS
   severity raster of the ignition year), and fire-level climate (mean annual
   precipitation and temperature over water years 1991 to the year before
   the fire).
C  B plus the PRISM 1991 to 2020 normals at the point (annual precipitation
   and mean temperature) and soil water storage from the California Soil
   Resource Lab's 800 m layer, as its value and an indicator for the few
   points where the layer has none (decided before any model result; spec,
   section 11). "C0" is C without soil, a secondary set.

MTBS severity classes, as the product codes them: 0 outside every mapped burn
of the year, 1 unburned to low, 2 low, 3 moderate, 4 high, 5 increased
greenness, 6 no data. "Unburned or low" is 0, 1, 2 or 5.

References (docs/references_checked.md):
  Monitoring Trends in Burn Severity (MTBS), USDA Forest Service, Earth Engine copy: burned
    area boundaries USFS/GTAC/MTBS/burned_area_boundaries/v1, read Nov 6 to 7, 2026; annual burn
    severity mosaics USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1, band Severity, 30 m,
    collection updated 2026-07-07, sampled Nov 7 and read again Nov 17, 2026. Class names from
    the mosaics' metadata (Severity_class_names): 1 Unburned to Low, 2 Low, 3 Moderate, 4 High.
    Reference: Eidenshink, J., Schwind, B., Brewer, K., Zhu, Z.-L., Quayle, B., & Howard, S.
    (2007). A project for monitoring trends in burn severity. Fire Ecology, 3(1), 3–21.
    https://doi.org/10.4996/fireecology.0301003
  USGS / MRLC NLCD 2019 data release, Earth Engine USGS/NLCD_RELEASES/2019_REL/NLCD, layers
    2001 (older fires) and 2016 (recent fires); read Nov 6 to 7, 2026.
  SRTM elevation, Earth Engine USGS/SRTMGL1_003, with slope and aspect from
    ee.Terrain.products; read Nov 7, 2026. Reference: Farr, T. G., et al. (2007). The Shuttle
    Radar Topography Mission. Reviews of Geophysics, 45(2), RG2004.
    https://doi.org/10.1029/2005RG000183
  gridMET, Earth Engine IDAHO_EPSCOR/GRIDMET, daily precipitation and minimum and maximum
    temperature, 1990-10-01 to 2026-09-30: the cell at each fire's centroid read Nov 8, 2026;
    every cell touching each perimeter read Nov 16 to 17, 2026. Reference: Abatzoglou, J. T.
    (2013). Development of gridded surface meteorological data for ecological applications and
    modelling. International Journal of Climatology, 33(1), 121–131.
    https://doi.org/10.1002/joc.3413
  PRISM Climate Group, Oregon State University, https://prism.oregonstate.edu. 1991-2020
    monthly normals, Earth Engine OREGONSTATE/PRISM/Norm91m, images 202001 to 202012, bands ppt
    and tmean; collection updated 2025-09-26; read Nov 17, 2026.
  CSRL soil properties, 800 m, water storage: Earth Engine community catalog
    projects/sat-io/open-datasets/CSRL_soil_properties/physical/water_storage, band b1; catalog
    date Oct 1, 2020, asset updated 2021-07-21; read Nov 18, 2026. Units not stated by the asset
    or the catalog. Reference: Walkinshaw, M., O'Geen, A. T., & Beaudette, D. E. (2020). Soil
    Properties. California Soil Resource Lab.
    https://casoilresource.lawr.ucdavis.edu/soil-properties/ (aggregated from USDA-NCSS soil
    survey data, SSURGO backfilled with STATSGO)
"""
import numpy as np
import pandas as pd
from scipy import ndimage

SEVERITY = ["sev2", "sev3", "sev4"]
SET_A = SEVERITY + ["elevation_m", "slope_deg", "northness", "dist_to_edge_m", "baseline_ndvi",
                    "log_acres", "forest"]
POINT_B = ["baseline_nbr", "prefire_nbr_slope", "eastness", "dist_unburned_low_m", "high_sev_patch_ha"]
FIRE_B = ["fire_precip_mm", "fire_tmean_c"]
POINT_C = ["prism_ppt_mm", "prism_tmean_c"]
SOIL = ["soil_awc", "soil_awc_missing"]
FIRE_LEVEL = ["log_acres", "forest"] + FIRE_B
UNBURNED_OR_LOW = (0, 1, 2, 5)
HIGH = 4
PIXEL_M = 30.0
SIX_YEARS = (-6, -5, -4, -3, -2, -1)


def eastness(aspect_deg, slope_deg):
    """sin(aspect) x sin(slope): 1 on a vertical east face, -1 on a vertical
    west face, 0 on flat ground (which faces no direction), like northness."""
    aspect, slope = np.asarray(aspect_deg, dtype=float), np.asarray(slope_deg, dtype=float)
    return np.where(slope == 0, 0.0, np.sin(np.radians(aspect)) * np.sin(np.radians(slope)))


def slope_per_year(years, values):
    """Least-squares slope of values on years; NaN with fewer than 2 points."""
    x, y = np.asarray(years, dtype=float), np.asarray(values, dtype=float)
    if len(x) < 2:
        return np.nan
    dx = x - x.mean()
    return float((dx * (y - y.mean())).sum() / (dx ** 2).sum())


def prefire_slopes(summers):
    """point_id -> slope of NBR per year over the valid summers among years -6
    to -1. summers: point_id, rel_year, valid, nbr."""
    s = summers[summers["rel_year"].isin(SIX_YEARS) & summers["valid"].astype(bool) & summers["nbr"].notna()]
    return s.groupby("point_id").apply(lambda g: slope_per_year(g["rel_year"], g["nbr"]),
                                       include_groups=False).rename("prefire_nbr_slope")


def nlcd_columns(nlcd, classes=None):
    """One 0/1 column per land-cover class, none for the most common class
    (the reference). classes fixes the columns (the classes other than the
    reference), so every fold has the same design."""
    nlcd = pd.Series(nlcd).astype(int)
    if classes is None:
        reference = nlcd.value_counts().sort_index().idxmax()
        classes = sorted(c for c in nlcd.unique() if c != reference)
    return pd.DataFrame({f"nlcd_{c}": (nlcd == c).astype(float).to_numpy() for c in classes}, index=nlcd.index)


def fire_climate(water_years, ignition_year):
    """Per fire: mean water-year precipitation (mm) and mean of the water
    years' mean temperatures (deg C) over water years 1991 through the year
    before the ignition year. water_years: event_id, water_year, rain_mm,
    mean_temp_c; ignition_year: event_id -> year."""
    rows = {}
    for event_id, year in pd.Series(ignition_year).items():
        g = water_years[(water_years["event_id"] == event_id) & (water_years["water_year"] >= 1991)
                        & (water_years["water_year"] < year)]
        if g.empty:
            raise ValueError(f"no water year before the fire for {event_id}")
        rows[event_id] = {"fire_precip_mm": float(g["rain_mm"].mean()), "fire_tmean_c": float(g["mean_temp_c"].mean()),
                          "climate_years": int(len(g))}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "event_id"
    return out


# ------------------------------------------------------ the severity raster

def pixel_of(x, y, transform):
    """Column and row of projected coordinates in a grid with the affine
    transform (pixel width, 0, left edge, 0, -pixel height, top edge)."""
    a, _, x0, _, e, y0 = transform
    return (np.floor((np.asarray(x, dtype=float) - x0) / a).astype(int),
            np.floor((np.asarray(y, dtype=float) - y0) / e).astype(int))


EDGE_TOLERANCE_M = 0.01     # a point this close to a line between cells is on it (rounding noise is far smaller)


def _cells(x, y, transform, tol):
    """For each point the two candidate columns and rows of the cells that
    hold or share it (equal when the point is inside one cell)."""
    a, _, x0, _, e, y0 = transform
    out = []
    for value, origin, size in ((np.asarray(x, dtype=float), x0, a), (np.asarray(y, dtype=float), y0, e)):
        f = (value - origin) / size
        line = np.round(f)
        on_line = np.abs(f - line) * abs(size) <= tol
        inside = np.floor(f)
        out.append((np.where(on_line, line - 1, inside).astype(int), np.where(on_line, line, inside).astype(int)))
    return out


def cells_sharing(x, y, transform, tol=EDGE_TOLERANCE_M):
    """How many grid cells hold or share each point: 1 inside a cell, 2 on a
    line between two cells, 4 at a corner."""
    (c0, c1), (r0, r1) = _cells(x, y, transform, tol)
    return (1 + (c0 != c1)) * (1 + (r0 != r1))


def grid_value_at(x, y, arr, transform, tol=EDGE_TOLERANCE_M):
    """A coarse grid read at points (projected coordinates in the grid's own
    projection; arr holds NaN where the grid has no value). A point inside a
    cell takes that cell's value. A point on a line between cells takes the
    mean of the cells that meet there, over those that have a value. NaN
    when none has. Raises if one of a point's cells is outside the window."""
    (c0, c1), (r0, r1) = _cells(x, y, transform, tol)
    rows, cols = np.concatenate([r0, r0, r1, r1]), np.concatenate([c0, c1, c0, c1])
    if len(rows) and (rows.min() < 0 or cols.min() < 0 or rows.max() >= arr.shape[0] or cols.max() >= arr.shape[1]):
        raise ValueError("a point's grid cell lies outside the window")
    values = np.asarray(arr, dtype=float)[rows, cols].reshape(4, -1)     # a cell listed twice does not change the mean
    has = np.isfinite(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(has.any(axis=0), np.where(has, values, 0.0).sum(axis=0) / has.sum(axis=0), np.nan)


def qualifies(arr):
    """True where a pixel is unburned or low severity (module docstring)."""
    return np.isin(arr, UNBURNED_OR_LOW)


def _steps_to_edge(arr, rows, cols):
    """Pixel steps from each pixel to the first pixel outside the window."""
    n_rows, n_cols = arr.shape
    return np.minimum.reduce([rows, n_rows - 1 - rows, cols, n_cols - 1 - cols]) + 1


def distance_to_unburned_low_m(arr, rows, cols, pixel=PIXEL_M, check_window=True):
    """Metres between pixel centres from each (row, col) to the nearest
    unburned or low pixel; 0 when the pixel itself qualifies. With
    check_window, stops if a nearer qualifying pixel could lie outside the
    window (the distance found exceeds the distance to the window's edge)."""
    rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
    dist = ndimage.distance_transform_edt(~qualifies(arr))[rows, cols]
    if check_window and np.any(dist > _steps_to_edge(arr, rows, cols)):
        raise ValueError("the window is too small: a nearer unburned or low pixel could lie outside it")
    return dist * pixel


def high_severity_patch_ha(arr, rows, cols, pixel=PIXEL_M, check_window=True):
    """Hectares of the group of high-severity pixels holding each (row, col),
    pixels joined by a side or a corner; 0 off high severity. With
    check_window, stops if such a patch touches the window's edge."""
    rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
    labels, n = ndimage.label(arr == HIGH, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    mine = labels[rows, cols]
    if check_window:
        edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        if np.isin(mine[mine > 0], edge[edge > 0]).any():
            raise ValueError("the window is too small: a high-severity patch with a sample point touches its edge")
    return np.where(mine > 0, sizes[mine] * (pixel ** 2) / 10000.0, 0.0)


# --------------------------------------------------------------- the designs

def soil_columns(values):
    """The soil feature as two columns: the value, 0 where the layer has
    none, and an indicator that it has none. Nothing is filled in and no
    point is dropped (docs/model_spec.md, section 11)."""
    v = pd.Series(values, dtype=float)
    return pd.DataFrame({"soil_awc": v.fillna(0.0).to_numpy(), "soil_awc_missing": v.isna().astype(float).to_numpy()},
                        index=v.index)


def feature_sets(nlcd_cols, soil=False):
    """Feature set name -> its columns, each set holding the one before it.
    With soil, C is B plus the PRISM normals plus the two soil columns, and
    C0 is C without soil (a secondary set)."""
    b = SET_A + list(nlcd_cols) + POINT_B + FIRE_B
    c0 = b + POINT_C
    if soil:
        return {"A": list(SET_A), "B": b, "C0": c0, "C": c0 + SOIL}
    return {"A": list(SET_A), "B": b, "C": c0}


def with_interactions(df, features, fire_level=FIRE_LEVEL):
    """df with, for every feature not in fire_level, a column feature|x|forest
    = feature x the forest indicator; returns the frame and the column list
    (the features, then the interactions)."""
    out = df.copy()
    names = list(features)
    for f in features:
        if f not in fire_level:
            out[f"{f}|x|forest"] = out[f].astype(float) * out["forest"].astype(float)
            names.append(f"{f}|x|forest")
    return out, names
