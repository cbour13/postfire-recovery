"""Band-level sensor calibration (sections 5.1 to 5.5 of the amendment to my
written plan for the second round of analysis, kept outside the repository),
after Chen et al. (2024) adapted to this project's pairs and tests.

Pairs: the same point and summer seen by two satellites, each with at least 3
clear scenes, after the calibration drop rules (nbr_calibration.
keep_for_calibration); each satellite's summer median of each band (red, NIR,
SWIR2) and of each index. Links: Landsat 7 to 8 on 2013 to 2016, Landsat 5
to 7 on 1999 to 2011, Landsat 5 scenes chained through both.

Lines: per band, D = a + c M with D = older - reference and M their mean,
mapped to older -> reference in closed form (sensor_conversion.Line);
candidates in the order fixed before any band fit: pooled lines on c-factor
normalized scenes (extract/brdf.py), pooled lines on unnormalized scenes,
lines per vegetation group normalized, per group unnormalized. A map that is
not strictly increasing disqualifies its candidate.

Tests on the indices exactly as applied: every held-out fit maps the held-out
scenes band by band, computes NBR and NDVI per scene and takes the summer
median per satellite; the gap is mapped older minus reference. T1 leaves one
inference cluster out, T2 one year, T3 is T1 on burned points by years since
fire (cells with at least 1,000 pairs), T4 T1 by fifth of level. Tolerance
0.005 per vegetation group (0.01 per fifth) and never larger than the raw
gap. Band-level held-out gaps are reported but do not decide the selection.
Selection: the first candidate meeting the tolerance for NBR and NDVI on both
links and passing the committed list of cells the current correction passed
(analysis/passed_cells.py; at most one miss of at most 0.001), evaluated by
extract/correction_checks.py. If none qualifies, nothing is applied and the
report lists all four.

Heavy aggregation runs in DuckDB over the per-fire scene parquet
(data/raw/scenes/<event_id>/*.parquet, or data/interim/scenes_normalized/ for
the normalized candidates); medians of an even count are the mean of the two
middle values, Earth Engine's convention.

Run from the project folder:
    .venv/bin/python -I extract/band_calibration.py [--candidates pooled ...]
    .venv/bin/python -I extract/band_calibration.py --adopt pooled --used-for ndvi --decided "..."
Writes data/results_v2/band_calibration/ and, for the selected candidate (or
the one adopted with --adopt, as was done for NDVI after no candidate
qualified), calibration/band_maps.csv and
data/raw/corrected/point_summer_corrected.parquet.

References (docs/references_checked.md):
  Chen, S., Wang, J., Liu, Q., Liang, X., Liu, R., Qin, P., Yuan, J., Wei, J., Yuan, S.,
    Huang, H., & Gong, P. (2024). Global 30 m seamless data cube (2000–2022) of land surface
    reflectance generated from Landsat 5, 7, 8, and 9 and MODIS Terra constellations. Earth
    System Science Data, 16(11), 5449–5475. https://doi.org/10.5194/essd-16-5449-2024
  Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between
    two methods of clinical measurement. The Lancet, 327(8476), 307–310.
    https://doi.org/10.1016/S0140-6736(86)90837-8
  Roy, D. P., Zhang, H. K., Ju, J., Gomez-Dans, J. L., Lewis, P. E., Schaaf, C. B., Sun, Q.,
    Li, J., Huang, H., & Kovalskyy, V. (2016). A general method to normalize Landsat reflectance
    data to nadir BRDF adjusted reflectance. Remote Sensing of Environment, 176, 255–271.
    https://doi.org/10.1016/j.rse.2016.01.023
"""
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import brdf  # noqa: E402
import harmonization_check as hc  # noqa: E402
import nbr_calibration as nc  # noqa: E402
import nbr_checks as nk  # noqa: E402
import scene_export as se  # noqa: E402
import scene_integrity as si  # noqa: E402
import sensor_conversion as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
SCENES_DIR = ROOT / "data" / "raw" / "scenes"
NORMALIZED_DIR = ROOT / "data" / "interim" / "scenes_normalized"
OUT = ROOT / "data" / "results_v2" / "band_calibration"
CORRECTED_DIR = ROOT / "data" / "raw" / "corrected"
MAPS_CSV = ROOT / "calibration" / "band_maps.csv"
# Candidates 2, 1, 4, 3, in the order fixed before any band fit.
CANDIDATES = ("pooled_normalized", "pooled", "group_normalized", "group")
LINKS = {"l5_to_l7": ("L5", "L7", 1999, 2011), "l7_to_l8": ("L7", "L8", 2013, 2016)}
BANDS = ("red", "nir", "swir2")
INDICES = ("nbr", "ndvi")
MIN_CLEAR = 3
GROUP_LIMIT, FIFTH_LIMIT, MIN_PAIRS = 0.005, 0.01, 1000
MEDIAN = "mean"      # even-count convention, settled by the scene integrity check (scene_integrity.py)


def is_normalized(candidate):
    return candidate.endswith("normalized")


def by_group(candidate):
    return candidate.startswith("group")


# ------------------------------------------------------------------ lines and maps
@dataclass(frozen=True)
class Line:
    """older -> reference: y = c + d x (sensor_conversion.Line gives c and d
    from the fitted D = a + b M)."""
    c: float
    d: float
    a: float = float("nan")
    b: float = float("nan")

    def __call__(self, x):
        return self.c + self.d * np.asarray(x, dtype=float)


def fit_lines(pairs, by_group, cluster_col="cluster_id", intervals=True):
    """Per band (and per vegetation group when asked): the line D = a + b M by
    least squares with CR2 intervals by inference cluster, and its map.
    Returns ({group: {band: Line}}, coefficient table). intervals=False skips
    the CR2 intervals (the held-out refits need only the lines)."""
    groups = {g: pairs[pairs["veg_group"] == g] for g in sorted(pairs["veg_group"].unique())} if by_group \
        else {"pooled": pairs}
    lines, rows = {}, []
    for g, p in groups.items():
        lines[g] = {}
        for band in BANDS:
            older, newer = p[f"{band}_older"].to_numpy(float), p[f"{band}_newer"].to_numpy(float)
            d, m = older - newer, (older + newer) / 2
            fitted = sc.fit_line(d, m)
            line = Line(c=fitted.c, d=fitted.d, a=fitted.a, b=fitted.b)
            lines[g][band] = line
            interval = nc.cr2_ols(d, np.column_stack([np.ones(len(m)), m]), p[cluster_col].to_numpy()) \
                if intervals and p[cluster_col].nunique() > 1 else None
            rows.append({"group": g, "band": band, "n_pairs": len(p), "clusters": int(p[cluster_col].nunique()),
                         "a": line.a, "b": line.b, "c": line.c, "d": line.d,
                         "a_low": interval["low"][0] if interval else np.nan, "a_high": interval["high"][0] if interval else np.nan,
                         "b_low": interval["low"][1] if interval else np.nan, "b_high": interval["high"][1] if interval else np.nan,
                         "monotone": line.d > 0})
    return lines, pd.DataFrame(rows)


def compose(first, second):
    """Older -> middle -> reference, per band: second(first(x))."""
    return {b: Line(c=second[b].c + second[b].d * first[b].c, d=second[b].d * first[b].d) for b in first}


IDENTITY = {b: Line(c=0.0, d=1.0) for b in BANDS}


def satellite_maps(lines_57, lines_78, by_group):
    """{group: {satellite: {band: Line}}}: Landsat 5 chained, 7 by the second
    link, 8 and 9 unchanged. Pooled lines are repeated for every group."""
    groups = sorted(set(lines_57) | set(lines_78)) if by_group else ["pooled"]
    out = {}
    for g in groups:
        l57 = lines_57[g] if by_group else lines_57["pooled"]
        l78 = lines_78[g] if by_group else lines_78["pooled"]
        out[g] = {"L5": compose(l57, l78), "L7": l78, "L8": IDENTITY, "L9": IDENTITY}
    return out


def map_bands(scenes, maps):
    """Each scene's bands through its satellite's (and group's) map."""
    out = scenes.copy()
    pooled = set(maps) == {"pooled"}
    for band in BANDS:
        c = np.zeros(len(out))
        d = np.ones(len(out))
        for g, per_sat in maps.items():
            in_group = np.ones(len(out), dtype=bool) if pooled else (out["veg_group"].to_numpy() == g)
            for sat, lines in per_sat.items():
                here = in_group & (out["satellite"].to_numpy() == sat)
                c[here], d[here] = lines[band].c, lines[band].d
        out[band] = c + d * out[band].to_numpy(float)
    return out


def indices(red, nir, swir2):
    red, nir, swir2 = (np.asarray(v, dtype=float) for v in (red, nir, swir2))
    return (nir - swir2) / (nir + swir2), (nir - red) / (nir + red)


# ------------------------------------------------------------------ medians and pairs
def index_medians(scenes):
    """Per point, summer and satellite: clear count and the summer median of
    each band and index (mean of the middles for an even count). Bands, NBR
    and the count use the scenes with non-negative NIR and SWIR2
    (scene_export.nbr_valid, the original export's NBR rule); NDVI uses all."""
    s = scenes.copy()
    s["nbr"], s["ndvi"] = indices(s["red"], s["nir"], s["swir2"])
    keys = ["point_id", "summer", "satellite"]
    ok = s[se.nbr_valid(s["nir"], s["swir2"])]
    g = ok.groupby(keys, sort=True)
    out = g[list(BANDS) + ["nbr"]].median()
    out.insert(0, "clear", g.size())
    ndvi = s.groupby(keys, sort=True)["ndvi"].median()
    return out.join(ndvi, how="left").reset_index()


def index_medians_sql(source, satellites, lo, hi):
    """index_medians in DuckDB over a parquet source, for two satellites and a
    span of summers; only point-summer-satellites with MIN_CLEAR scenes."""
    sats = ", ".join(f"'{s}'" for s in satellites)
    return f"""
        SELECT point_id, summer, satellite,
               count(*) FILTER (WHERE nir >= 0 AND swir2 >= 0) AS clear,
               median(red) FILTER (WHERE nir >= 0 AND swir2 >= 0) AS red,
               median(nir) FILTER (WHERE nir >= 0 AND swir2 >= 0) AS nir,
               median(swir2) FILTER (WHERE nir >= 0 AND swir2 >= 0) AS swir2,
               median((nir - swir2) / (nir + swir2)) FILTER (WHERE nir >= 0 AND swir2 >= 0) AS nbr,
               median((nir - red) / (nir + red)) AS ndvi
        FROM {source}
        WHERE satellite IN ({sats}) AND summer BETWEEN {lo} AND {hi}
        GROUP BY point_id, summer, satellite
        HAVING count(*) FILTER (WHERE nir >= 0 AND swir2 >= 0) >= {MIN_CLEAR}
    """


def pairs_from_medians(medians, older, newer, info):
    """Pairs of the same point and summer: older and newer medians side by
    side, the point's fire, group and cluster, after the drop rules."""
    m = medians[medians["clear"] >= MIN_CLEAR]
    cols = ["clear"] + list(BANDS) + list(INDICES)
    old = m[m["satellite"] == older].set_index(["point_id", "summer"])[cols].add_suffix("_older")
    new = m[m["satellite"] == newer].set_index(["point_id", "summer"])[cols].add_suffix("_newer")
    pairs = old.join(new, how="inner").reset_index()
    pairs = pairs.merge(info, on="point_id", how="inner", validate="many_to_one")
    if {"ignition_year", "reburn_year", "mgmt_year", "prev_fire_year"} <= set(pairs.columns):
        pairs = pairs[nc.keep_for_calibration(pairs)]
    return pairs.sort_values(["point_id", "summer"]).reset_index(drop=True)


# ------------------------------------------------------------------ held-out tests
def mapped_index_medians(scenes, maps):
    """Per point and summer: medians of the mapped bands and of NBR over the
    scenes with non-negative raw NIR and SWIR2, and of NDVI over all scenes."""
    ok = se.nbr_valid(scenes["nir"], scenes["swir2"])
    mapped = map_bands(scenes, maps)
    mapped["nbr"], mapped["ndvi"] = indices(mapped["red"], mapped["nir"], mapped["swir2"])
    keys = ["point_id", "summer"]
    out = mapped[ok].groupby(keys, sort=False)[["nbr"] + list(BANDS)].median()
    return out.join(mapped.groupby(keys, sort=False)["ndvi"].median(), how="left")


def held_out_gaps(pairs, older_scenes, reference, candidate_by_group, by, chain_from=None, fit_pairs=None):
    """For each held-out value of `by` (cluster_id or summer): lines fitted on
    the other pairs, the held-out pairs' older scenes mapped band by band,
    indices per scene, summer medians, minus the reference medians. For the
    Landsat 5 link, chain_from gives the (fixed) Landsat 7 to 8 lines the
    Landsat 5 scenes are chained through. fit_pairs: another set of pairs to
    fit the lines on (the day-apart check), still leaving out the held-out
    value of `by`. Returns one row per pair with gap_nbr, gap_ndvi and the
    band gaps."""
    keys = pairs[by].to_numpy()
    scene_keys = older_scenes[by].to_numpy()
    older = older_scenes["satellite"].iloc[0]
    variables = [v for v in list(INDICES) + list(BANDS) if f"{v}_newer" in reference.columns]
    out = pairs[["point_id", "summer"]].copy()
    for v in variables:
        out[f"gap_{v}"] = np.nan
    ref = reference.set_index(["point_id", "summer"])
    for k in np.unique(keys):
        held = keys == k
        training = pairs[~held] if fit_pairs is None else fit_pairs[fit_pairs[by].to_numpy() != k]
        lines, _ = fit_lines(training, candidate_by_group, intervals=False)
        if chain_from is None:                      # the link's own map: older -> reference
            maps = {g: {older: lines[g]} for g in lines}
        else:                                       # Landsat 5: chained through the fixed 7 to 8 lines
            maps = {g: {older: compose(lines[g], chain_from[g] if candidate_by_group else chain_from["pooled"])}
                    for g in lines}
        med = mapped_index_medians(older_scenes[scene_keys == k], maps)
        idx = pd.MultiIndex.from_frame(out.loc[held, ["point_id", "summer"]])
        for v in variables:
            out.loc[held, f"gap_{v}"] = (med[v].reindex(idx).to_numpy() - ref[f"{v}_newer"].reindex(idx).to_numpy())
    return out


def gap_tables(pairs, gaps, rel, tag):
    """T1 or T2 by vegetation group, T3 by group and years since fire, T4 by
    fifth of level, for each index; plus band gaps by group. `rel`: point_id,
    summer, rel_year."""
    p = pairs.merge(gaps, on=["point_id", "summer"], validate="one_to_one")
    for v in INDICES:
        p[f"raw_{v}"] = p[f"{v}_older"] - p[f"{v}_newer"]
        p[f"m_{v}"] = (p[f"{v}_older"] + p[f"{v}_newer"]) / 2
        p[f"fifth_{v}"] = hc.level_bins(p[f"m_{v}"], np.zeros(len(p)), 5) + 1
    for b in BANDS:
        p[f"raw_{b}"] = p[f"{b}_older"] - p[f"{b}_newer"]
    tables = {}
    for v in INDICES:
        tables[(tag, v, "group")] = nk.table_by(p, ["veg_group"], [f"raw_{v}", f"gap_{v}"])
        tables[(tag, v, "fifth")] = nk.table_by(p, [f"fifth_{v}"], [f"raw_{v}", f"gap_{v}"]).rename(
            columns={f"fifth_{v}": "fifth"})
        if tag == "T1":
            burned = p.merge(rel, on=["point_id", "summer"], how="left", validate="one_to_one")
            burned = burned[~burned["is_control"] & (burned["rel_year"] >= 1)].copy()
            burned["years_bin"] = nk.years_bin(burned["rel_year"])
            tables[(tag, v, "years")] = nk.table_by(burned, ["veg_group", "years_bin"], [f"raw_{v}", f"gap_{v}"]) \
                if len(burned) else pd.DataFrame(columns=["veg_group", "years_bin", "n", "clusters"])
    tables[(tag, "bands", "group")] = nk.table_by(p, ["veg_group"], [f"raw_{b}" for b in BANDS] + [f"gap_{b}" for b in BANDS])
    return tables


def tolerance_failures(tables):
    """The tolerance on T1 to T4 (module docstring) for both indices: |mean| at most 0.005
    per group (T1, T2, T3 cells with 1,000 pairs) and never above the raw gap;
    under 0.01 per fifth."""
    failures = []
    for (tag, v, kind), t in tables.items():
        if v == "bands":
            continue
        if kind == "group":
            ok, why = nk.group_rule(t, f"gap_{v}_mean", f"raw_{v}_mean")
            failures += [f"{tag} {v} {w}" for w in why]
        elif kind == "years":
            ok, why = nk.group_rule(t, f"gap_{v}_mean", f"raw_{v}_mean", label=("veg_group", "years_bin"), min_n=MIN_PAIRS)
            failures += [f"T3 {v} {w}" for w in why]
        elif kind == "fifth" and tag == "T1":
            for f, mean in zip(t["fifth"], t[f"gap_{v}_mean"]):
                if not abs(mean) < FIFTH_LIMIT:
                    failures.append(f"T4 {v} fifth {int(f)}: |mean| {abs(mean):.4f} not under {FIFTH_LIMIT}")
    return failures


# ------------------------------------------------------------------ applying
def corrected_medians(scenes, points, maps):
    """Per point and summer, the stored export's satellites and the mean-of-
    middles median of the per-scene NBR and NDVI from mapped bands.
    scenes: a DataFrame or a DuckDB parquet source string; points: point_id,
    veg_group; maps: satellite_maps()."""
    rows = []
    for g, per_sat in maps.items():
        for sat, lines in per_sat.items():
            rows.append({"veg_group": g, "satellite": sat, **{f"{b}_{k}": getattr(lines[b], k) for b in BANDS for k in "cd"}})
    coef = pd.DataFrame(rows)
    pooled = set(maps) == {"pooled"}
    con = duckdb.connect()
    con.register("coef", coef)
    con.register("points", points[["point_id", "veg_group"]])
    if isinstance(scenes, pd.DataFrame):
        con.register("scene_frame", scenes)
        source = "scene_frame"
    else:
        source = scenes
    spans = " OR ".join(f"(s.satellite = '{sat}' AND s.summer BETWEEN {lo} AND {hi})" for sat, (lo, hi) in si.STORED.items())
    join_group = "'pooled'" if pooled else "p.veg_group"
    pick = {"lower": "{x}_lower", "upper": "{x}_upper", "mean": "({x}_lower + {x}_upper) / 2"}[MEDIAN]
    # NBR and the count use scenes with non-negative raw NIR and SWIR2 (the
    # original export's rule, scene_export.nbr_valid); NDVI uses every scene.
    sql = f"""
        WITH mapped AS (
            SELECT s.point_id, s.summer, s.satellite,
                   c.red_c + c.red_d * s.red AS red, c.nir_c + c.nir_d * s.nir AS nir,
                   c.swir2_c + c.swir2_d * s.swir2 AS swir2,
                   (s.nir >= 0 AND s.swir2 >= 0) AS nbr_ok
            FROM {source} AS s
            JOIN points AS p USING (point_id)
            JOIN coef AS c ON c.satellite = s.satellite AND c.veg_group = {join_group}
            WHERE s.red IS NOT NULL AND s.nir IS NOT NULL AND s.swir2 IS NOT NULL AND ({spans})
        ),
        idx AS (
            SELECT point_id, summer, nbr_ok, (nir - swir2) / (nir + swir2) AS nbr, (nir - red) / (nir + red) AS ndvi
            FROM mapped
        ),
        ranked AS (
            SELECT *, row_number() OVER (PARTITION BY point_id, summer, nbr_ok ORDER BY nbr) AS r_nbr,
                      count(*) OVER (PARTITION BY point_id, summer, nbr_ok) AS n_nbr,
                      row_number() OVER (PARTITION BY point_id, summer ORDER BY ndvi) AS r_ndvi,
                      count(*) OVER (PARTITION BY point_id, summer) AS n_ndvi
            FROM idx
        ),
        middles AS (
            SELECT point_id, summer, count(*) FILTER (WHERE nbr_ok) AS clear_scenes,
                   max(CASE WHEN nbr_ok AND r_nbr = (n_nbr + 1) // 2 THEN nbr END) AS nbr_lower,
                   max(CASE WHEN nbr_ok AND r_nbr = n_nbr // 2 + 1   THEN nbr END) AS nbr_upper,
                   max(CASE WHEN r_ndvi = (n_ndvi + 1) // 2 THEN ndvi END) AS ndvi_lower,
                   max(CASE WHEN r_ndvi = n_ndvi // 2 + 1   THEN ndvi END) AS ndvi_upper
            FROM ranked GROUP BY point_id, summer
        )
        SELECT point_id, summer, clear_scenes, {pick.format(x='nbr')} AS nbr_bandmap, {pick.format(x='ndvi')} AS ndvi_bandmap
        FROM middles ORDER BY point_id, summer
    """
    out = con.execute(sql).df()
    con.close()
    out["clear_scenes"] = out["clear_scenes"].astype(int)
    return out


# ------------------------------------------------------------------ adoption
def lines_from_coefficients(coef):
    """{link: {group: {band: Line}}} from a saved coefficient table."""
    lines = {}
    for r in coef.itertuples():
        lines.setdefault(r.link, {}).setdefault(r.group, {})[r.band] = Line(c=float(r.c), d=float(r.d), a=float(r.a), b=float(r.b))
    return lines


def adopt(candidate, used_for, decided, out=None, maps_csv=None, corrected_dir=None):
    """Make a candidate the correction the build reads: its band lines go to
    calibration/band_maps.csv and its point-summer medians to
    data/raw/corrected/point_summer_corrected.parquet, both taken from the
    tables the calibration run saved. used_for: the indices the build takes
    from it; decided: who decided, when and on what basis (a candidate can be
    adopted as a recorded override although it did not qualify)."""
    out = Path(out or OUT)
    maps_csv, corrected_dir = Path(maps_csv or MAPS_CSV), Path(corrected_dir or CORRECTED_DIR)
    coef = pd.read_csv(out / f"{candidate}_coefficients.csv")
    medians = pd.read_parquet(out / f"{candidate}_point_summer_medians.parquet")
    maps = coef[["link", "group", "band", "a", "b", "c", "d", "n_pairs", "clusters"]].assign(
        candidate=candidate, normalized=is_normalized(candidate), used_for="+".join(used_for), decided=decided)
    maps_csv.parent.mkdir(parents=True, exist_ok=True)
    maps.to_csv(maps_csv, index=False)
    corrected_dir.mkdir(parents=True, exist_ok=True)
    medians.assign(candidate=candidate).to_parquet(corrected_dir / "point_summer_corrected.parquet", index=False)
    return maps, medians


# ------------------------------------------------------------------ selection
def select(evaluations):
    """The first candidate in CANDIDATES order meeting the tolerance and the
    passed list; None if none does."""
    for c in CANDIDATES:
        e = evaluations.get(c)
        if e and e.get("tolerance") and e.get("list_passes"):
            return c
    return None


# ------------------------------------------------------------------ data access
def point_info(con):
    return con.execute("""
        SELECT p.point_id, p.event_id, p.is_control, p.reburn_year, p.mgmt_year, p.prev_fire_year,
               p.latitude, p.longitude, f.veg_group, f.cluster_id, f.ignition_year, k.keep
        FROM stg_points AS p JOIN stg_fires AS f USING (event_id) JOIN stg_point_screen AS k USING (point_id)
        ORDER BY p.point_id
    """).df()


def rel_years(con):
    return con.execute("SELECT point_id, summer_year AS summer, rel_year FROM stg_point_summer "
                       "WHERE rel_year IS NOT NULL").df()


def scene_source(normalized):
    folder = NORMALIZED_DIR if normalized else SCENES_DIR
    files = sorted(folder.glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"no scene parquet under {folder}")
    return "read_parquet('" + str(folder / "*" / "*.parquet") + "')"


def older_scenes_for(con_duck, source, pairs, older):
    """The older satellite's scene rows of the pair point-summers."""
    con_duck.register("pair_keys", pairs[["point_id", "summer", "veg_group", "cluster_id", "is_control"]])
    return con_duck.execute(f"""
        SELECT s.point_id, s.summer, s.satellite, s.red, s.nir, s.swir2, k.veg_group, k.cluster_id, k.is_control
        FROM {source} AS s JOIN pair_keys AS k USING (point_id, summer)
        WHERE s.satellite = '{older}'
    """).df()


# ------------------------------------------------------------------ normalization
def normalize_rows(frame, target_sun):
    """c-factor normalization of each scene row's bands (brdf.py): observed
    sun and view geometry from the Level-1 angles (hundredths of a degree),
    target nadir view at the given solar zenith."""
    sun, view = frame["sza"].to_numpy(float) * 0.01, frame["vza"].to_numpy(float) * 0.01
    phi = brdf.relative_azimuth(frame["saa"].to_numpy(float) * 0.01, frame["vaa"].to_numpy(float) * 0.01)
    coef = brdf.coefficients()
    out = frame.copy()
    for band in BANDS:
        c = brdf.c_factor(band, sun, view, phi, np.asarray(target_sun, dtype=float), coef=coef)
        out[band] = frame[band].to_numpy(float) * c
        out[f"c_{band}"] = c
    return out


def normalize_scenes(info):
    """Write data/interim/scenes_normalized/<event_id>/<part>.parquet for every
    part of every fully exported fire (one with a manifest), dropping rows
    without angles (counted)."""
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    lat = info.set_index("point_id")["latitude"]
    dropped, rows = 0, 0
    for folder in sorted(SCENES_DIR.iterdir()):
        if not folder.is_dir() or not (folder / "manifest.json").exists():
            continue
        out_folder = NORMALIZED_DIR / folder.name
        out_folder.mkdir(exist_ok=True)
        for part in sorted(folder.glob("*.parquet")):
            target = out_folder / part.name
            if target.exists():
                continue
            t = pd.read_parquet(part)
            has = t["sza"].notna() & t["vza"].notna() & t["saa"].notna() & t["vaa"].notna()
            dropped += int((~has).sum())
            t = t[has].copy()
            if len(t):
                latitude = lat.reindex(t["point_id"]).to_numpy(float)
                doy = pd.to_datetime(t["date"]).dt.dayofyear.to_numpy()
                target_sun = brdf.solar_zenith_deg(latitude, doy, brdf.overpass_lmst_h(latitude))
                t = normalize_rows(t, target_sun)
                t["target_sza_deg"] = target_sun
            t.to_parquet(target, index=False)
            rows += len(t)
    return {"rows": rows, "dropped_without_angles": dropped}


# ------------------------------------------------------------------ one candidate
def evaluate_candidate(candidate, con, info, rel):
    """Fit both links, run T1 to T4 on the indices as applied, and return the
    maps, tables and failures."""
    started = time.time()
    source = scene_source(is_normalized(candidate))
    grouped = by_group(candidate)
    duck = duckdb.connect()
    duck.register("info_frame", info)
    result = {"candidate": candidate, "lines": {}, "coefficients": [], "tables": {}, "pairs": {}}
    for link in ("l7_to_l8", "l5_to_l7"):            # the 7 to 8 lines first: Landsat 5 chains through them
        older, newer, lo, hi = LINKS[link]
        medians = duck.execute(index_medians_sql(source, (older, newer), lo, hi)).df()
        pairs = pairs_from_medians(medians, older, newer, info)
        lines, table = fit_lines(pairs, grouped)
        result["lines"][link] = lines
        result["coefficients"].append(table.assign(link=link, candidate=candidate))
        result["pairs"][link] = pairs
        older_scenes = older_scenes_for(duck, source, pairs, older)
        if link == "l7_to_l8":
            reference = pairs[["point_id", "summer"] + [f"{v}_newer" for v in list(INDICES) + list(BANDS)]]
            chain = None
        else:
            # Reference as applied: the Landsat 7 scenes of these pairs mapped by
            # the 7 to 8 lines. The pairs keep their raw Landsat 7 medians, which
            # the 5 to 7 lines are fitted on; only the gaps use the mapped reference.
            l7 = older_scenes_for(duck, source, pairs, "L7")
            maps78 = {g: {"L7": result["lines"]["l7_to_l8"][g]} for g in result["lines"]["l7_to_l8"]}
            ref = mapped_index_medians(l7, maps78).reset_index()
            reference = ref.rename(columns={v: f"{v}_newer" for v in list(INDICES) + list(BANDS)})
            chain = result["lines"]["l7_to_l8"]
        for tag, by in (("T1", "cluster_id"), ("T2", "summer")):
            gaps = held_out_gaps(pairs, older_scenes, reference, grouped, by, chain_from=chain)
            for key, t in gap_tables(pairs, gaps, rel, tag).items():
                result["tables"][(link,) + key] = t
    result["monotone"] = all(bool(r) for t in result["coefficients"] for r in t["monotone"])
    failures = [] if result["monotone"] else ["a map is not strictly increasing"]
    for link in LINKS:
        sub = {k[1:]: v for k, v in result["tables"].items() if k[0] == link}
        failures += [f"{link} {w}" for w in tolerance_failures(sub)]
    result["failures"], result["tolerance"] = failures, not failures
    result["seconds"] = time.time() - started
    duck.close()
    return result


def maps_for(result):
    return satellite_maps(result["lines"]["l5_to_l7"], result["lines"]["l7_to_l8"], by_group(result["candidate"]))


def write_tables(result, folder):
    folder.mkdir(parents=True, exist_ok=True)
    c = result["candidate"]
    pd.concat(result["coefficients"], ignore_index=True).to_csv(folder / f"{c}_coefficients.csv", index=False)
    for (link, tag, v, kind), t in result["tables"].items():
        t.to_csv(folder / f"{c}_{link}_{tag}_{v}_{kind}.csv", index=False)
    (folder / f"{c}_failures.txt").write_text("\n".join(result["failures"]) + ("\n" if result["failures"] else "PASS\n"))


def main(argv=None):
    import argparse
    import correction_checks as cc
    import manifest
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    parser.add_argument("--no-apply", action="store_true", help="evaluate and select only")
    parser.add_argument("--adopt", default=None, metavar="CANDIDATE",
                        help="write an already evaluated candidate as the correction the build reads, and stop")
    parser.add_argument("--used-for", nargs="+", default=list(INDICES), choices=INDICES)
    parser.add_argument("--decided", default="", help="who decided, when and on what basis")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    if args.adopt:
        maps, medians = adopt(args.adopt, args.used_for, args.decided)
        # The saved medians must be what the saved lines give on the scenes.
        lines = lines_from_coefficients(pd.read_csv(OUT / f"{args.adopt}_coefficients.csv"))
        again = corrected_medians(scene_source(is_normalized(args.adopt)), point_info(con),
                                  satellite_maps(lines["l5_to_l7"], lines["l7_to_l8"], by_group(args.adopt)))
        con.close()
        both = medians.merge(again, on=["point_id", "summer"], suffixes=("", "_again"), validate="one_to_one")
        worst = max(float((both[f"{v}_bandmap"] - both[f"{v}_bandmap_again"]).abs().max()) for v in INDICES)
        if len(both) != len(medians) or len(again) != len(medians) or not worst < 1e-9:
            raise SystemExit(f"the saved medians do not match the saved lines (rows {len(medians)}, {len(again)}; worst {worst})")
        print(maps.round(5).to_string(index=False))
        print(f"adopted {args.adopt} for {' and '.join(args.used_for)}: {len(medians):,} point-summer medians, recomputed "
              f"from the saved lines with a largest difference of {worst:.1e}; wrote {MAPS_CSV.relative_to(ROOT)} and "
              f"{CORRECTED_DIR.relative_to(ROOT)}/point_summer_corrected.parquet")
        return
    info, rel = point_info(con), rel_years(con)
    if any(is_normalized(c) for c in args.candidates):
        print("normalizing scenes:", normalize_scenes(info), flush=True)
    results, evaluations, lines = {}, {}, []
    for candidate in CANDIDATES:
        if candidate not in args.candidates:
            continue
        r = evaluate_candidate(candidate, con, info, rel)
        write_tables(r, OUT)
        medians = corrected_medians(scene_source(is_normalized(candidate)), info, maps_for(r))
        medians.to_parquet(OUT / f"{candidate}_point_summer_medians.parquet", index=False)
        checks = cc.run_all(candidate, medians, r, con, info, rel, OUT)
        r["checks"] = checks
        evaluations[candidate] = {"tolerance": r["tolerance"], "list_passes": checks["list_passes"],
                                  "misses": checks["misses"], "failures": r["failures"]}
        results[candidate] = r
        lines.append(f"{candidate}: tolerance {'PASS' if r['tolerance'] else 'FAIL'} ({len(r['failures'])} failure(s)); "
                     f"passed list {'PASS' if checks['list_passes'] else 'FAIL'} ({len(checks['misses'])} miss(es): "
                     f"{checks['misses']}); {r['seconds'] / 60:.1f} min")
        print(lines[-1], flush=True)
    selected = select(evaluations)
    lines.append(f"selected: {selected or 'NONE (nothing applied; all four reported above)'}")
    print(lines[-1])
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    json.dump({c: {k: v for k, v in e.items()} for c, e in evaluations.items()} | {"selected": selected},
              open(OUT / "selection.json", "w"), indent=2, default=str)
    if selected and not args.no_apply:
        r = results[selected]
        rows = []
        for link, groups in r["lines"].items():
            for g, bands in groups.items():
                for b, line in bands.items():
                    rows.append({"link": link, "group": g, "band": b, "a": line.a, "b": line.b, "c": line.c, "d": line.d,
                                 "candidate": selected, "normalized": is_normalized(selected)})
        pd.DataFrame(rows).to_csv(MAPS_CSV, index=False)
        CORRECTED_DIR.mkdir(parents=True, exist_ok=True)
        medians = pd.read_parquet(OUT / f"{selected}_point_summer_medians.parquet")
        medians.assign(candidate=selected).to_parquet(CORRECTED_DIR / "point_summer_corrected.parquet", index=False)
        print(f"wrote {MAPS_CSV.relative_to(ROOT)} and {CORRECTED_DIR.relative_to(ROOT)}/point_summer_corrected.parquet")
    manifest.write(OUT, manifest.build({"main": WAREHOUSE}, {"candidates": args.candidates, "selected": selected,
                                                               "order": list(CANDIDATES), "median": MEDIAN},
                                       note="Band-level calibration, the amendment to the written plan for the second round of analysis."))
    con.close()


if __name__ == "__main__":
    main()
