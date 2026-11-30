"""Weather measures for the rain model (section 5.5 of the written plan for the
second round of analysis, kept outside the repository; docs/rain_model_spec.md,
sections 1, 2 and 5).

Two daily series per fire:
  fire-wide    the mean over the gridMET cells that intersect the perimeter
               (extract/weather_firewide.py)
  centre cell  the first-round extraction's series at the fire's centroid
               (stg_weather_daily)

Per fire and water year (October 1 to September 30, named by the year it
ends), with normals over water years 1991 to 2020:
  pct             100 x precipitation / its normal
  pct_octapr      100 x October-to-April precipitation / its normal
  p_minus_et0_z   precipitation minus Hargreaves reference evapotranspiration,
                  less its normal, over its 1991 to 2020 standard deviation
  temp_anomaly    mean daily mean temperature less its normal, deg C

Hargreaves, FAO Irrigation and Drainage Paper 56 (Allen et al. 1998),
Equation 52: ETo = 0.0023 (Tmean + 17.8) (Tmax - Tmin)^0.5 Ra, in mm a day,
with Ra the extraterrestrial radiation from latitude and day of year
(Equations 21 and 23 to 25) converted to mm a day by 0.408 (Equation 20).
Evapotranspiration is computed per cell and then averaged over the cells.

For H3's robustness rows, per fire:
  rain_y12_firewide   the registered measure (mean percent of normal over
                      the water years ending with summers 1 and 2) from the
                      fire-wide series
  rain_ignition_pct   centre cell: precipitation from the ignition date
                      through September 30 of summer 2's year, as a percent
                      of the mean over the same window shifted by whole years
                      to end in 1991 to 2020 (windows starting before the
                      record are left out)
  rain_24m_pct        the same for the 24 months starting on the ignition date
  rain_y12_centroid_cell  the registered measure from the cell that holds the
                      centroid (for five fires the stored centre-cell series is
                      the cell next to it; see weather_centre_check.csv)

Writes data/results_v2/rain/weather_water_year.csv, weather_comparison.csv,
h3_rain_measures.csv and weather_centre_check.csv (the stored centre-cell
series against the same cell of the fire-wide download).
Usage: RESULTS_DIR=data/results_v2 .venv/bin/python analysis/rain_measures.py

References (docs/references_checked.md):
  Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). Crop evapotranspiration:
    Guidelines for computing crop water requirements (FAO Irrigation and Drainage Paper 56).
    FAO.
  gridMET, Earth Engine IDAHO_EPSCOR/GRIDMET, daily precipitation and minimum and maximum
    temperature, 1990-10-01 to 2026-09-30: the cell at each fire's centroid read Nov 8, 2026;
    every cell touching each perimeter read Nov 16 to 17, 2026. Reference: Abatzoglou, J. T.
    (2013). Development of gridded surface meteorological data for ecological applications and
    modelling. International Journal of Climatology, 33(1), 121–131.
    https://doi.org/10.1002/joc.3413
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import result_paths  # noqa: E402

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
FIREWIDE_DIR = ROOT / "data" / "raw" / "weather_firewide"
RESULTS = result_paths.RESULTS
GSC = 0.0820                                   # solar constant, MJ m-2 min-1 (FAO-56)
NORMAL_YEARS = (1991, 2020)
RECORD_START = pd.Timestamp("1990-10-01")
OCT_TO_APR = (10, 11, 12, 1, 2, 3, 4)
MEASURES = ("pct", "pct_octapr", "p_minus_et0_z")


# ------------------------------------------------- evapotranspiration (FAO-56)

def ra_mj(lat_deg, day_of_year):
    """Extraterrestrial radiation, MJ m-2 a day (FAO-56 Equation 21)."""
    phi = np.radians(np.asarray(lat_deg, dtype=float))
    j = np.asarray(day_of_year, dtype=float)
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)                 # Equation 23
    delta = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)           # Equation 24
    ws = np.arccos(-np.tan(phi) * np.tan(delta))                 # Equation 25
    return (24 * 60 / np.pi) * GSC * dr * (ws * np.sin(phi) * np.sin(delta)
                                           + np.cos(phi) * np.cos(delta) * np.sin(ws))


def ra_mm(lat_deg, day_of_year):
    """The same as millimetres of evaporation a day (Equation 20)."""
    return 0.408 * ra_mj(lat_deg, day_of_year)


def hargreaves(tmin_c, tmax_c, lat_deg, day_of_year):
    """Reference evapotranspiration, mm a day (Equation 52). A day whose
    maximum is below its minimum contributes 0."""
    tmin, tmax = np.asarray(tmin_c, dtype=float), np.asarray(tmax_c, dtype=float)
    spread = np.clip(tmax - tmin, 0, None)
    return 0.0023 * ((tmin + tmax) / 2 + 17.8) * np.sqrt(spread) * ra_mm(lat_deg, day_of_year)


# ------------------------------------------------------------ daily and yearly

def water_year(dates):
    d = pd.DatetimeIndex(dates)
    return (d.year + (d.month >= 10)).to_numpy()


def fire_day_means(cells):
    """Per fire and day: the unweighted mean over the fire's cells of
    precipitation, minimum and maximum temperature and of each cell's own
    evapotranspiration; n_cells counts the cells."""
    doy = pd.DatetimeIndex(cells["date"]).dayofyear
    cells = cells.assign(et0_mm=hargreaves(cells["tmin_c"], cells["tmax_c"], cells["lat"], doy))
    return cells.groupby(["event_id", "date"], as_index=False).agg(
        pr_mm=("pr_mm", "mean"), tmin_c=("tmin_c", "mean"), tmax_c=("tmax_c", "mean"),
        et0_mm=("et0_mm", "mean"), n_cells=("pr_mm", "size"))


def water_year_measures(daily, normal_years=NORMAL_YEARS):
    """One row per fire and water year with the four measures. daily has
    event_id, date, pr_mm, tmin_c, tmax_c and et0_mm."""
    d = daily.assign(water_year=water_year(daily["date"]),
                     tmean_c=(daily["tmin_c"] + daily["tmax_c"]) / 2,
                     octapr=pd.DatetimeIndex(daily["date"]).month.isin(OCT_TO_APR))
    d["pr_octapr"] = d["pr_mm"].where(d["octapr"], 0.0)
    out = d.groupby(["event_id", "water_year"], as_index=False).agg(
        rain_mm=("pr_mm", "sum"), octapr_mm=("pr_octapr", "sum"), et0_mm=("et0_mm", "sum"),
        mean_temp_c=("tmean_c", "mean"), n_days=("pr_mm", "size"))
    out["p_minus_et0_mm"] = out["rain_mm"] - out["et0_mm"]
    normal = out[out["water_year"].between(*normal_years)].groupby("event_id").agg(
        rain_normal=("rain_mm", "mean"), octapr_normal=("octapr_mm", "mean"),
        balance_normal=("p_minus_et0_mm", "mean"), balance_sd=("p_minus_et0_mm", lambda v: v.std(ddof=1)),
        temp_normal=("mean_temp_c", "mean"))
    out = out.merge(normal, left_on="event_id", right_index=True, validate="many_to_one")
    out["pct"] = 100 * out["rain_mm"] / out["rain_normal"]
    out["pct_octapr"] = 100 * out["octapr_mm"] / out["octapr_normal"]
    out["p_minus_et0_z"] = (out["p_minus_et0_mm"] - out["balance_normal"]) / out["balance_sd"]
    out["temp_anomaly"] = out["mean_temp_c"] - out["temp_normal"]
    return out.sort_values(["event_id", "water_year"], ignore_index=True)


# --------------------------------------------------- rain from the ignition date

def ignition_window(ignition, summer2_year):
    """The ignition date through September 30 of summer 2's year."""
    return pd.Timestamp(ignition), pd.Timestamp(year=int(summer2_year), month=9, day=30)


def two_year_window(ignition):
    """The 24 months starting on the ignition date."""
    start = pd.Timestamp(ignition)
    return start, start + pd.DateOffset(years=2) - pd.DateOffset(days=1)


def shifted_windows(start, end, record_start=RECORD_START, end_years=NORMAL_YEARS):
    """The window moved by whole years so that it ends in each of end_years
    (the window itself when it ends there), leaving out any that would start
    before the record. February 29 moves to February 28."""
    out = []
    for year in range(end_years[0], end_years[1] + 1):
        shift = pd.DateOffset(years=year - end.year)
        if start + shift >= record_start:
            out.append((start + shift, end + shift))
    return out


def window_pct(pr, start, end, record_start=None, end_years=NORMAL_YEARS):
    """Precipitation from start to end as a percent of the mean over the
    shifted windows. pr is a daily series indexed by date."""
    record_start = pr.index.min() if record_start is None else record_start
    windows = shifted_windows(start, end, record_start, end_years)
    normal = np.mean([pr[a:b].sum() for a, b in windows])
    return 100 * pr[start:end].sum() / normal


# ------------------------------------------------------------------- the data

def load_firewide(folder=FIREWIDE_DIR, event_ids=None):
    """Every fire's cells and days, in mm and deg C."""
    frames = []
    for path in sorted(Path(folder).glob("*.parquet")):
        if event_ids is not None and path.stem not in event_ids:
            continue
        f = pd.read_parquet(path)
        frames.append(pd.DataFrame({"event_id": f["event_id"], "date": f["date"], "col": f["col"],
                                    "row": f["row"], "lat": f["lat"], "pr_mm": f["pr"],
                                    "tmin_c": f["tmmn"] - 273.15, "tmax_c": f["tmmx"] - 273.15}))
    return pd.concat(frames, ignore_index=True)


def load_centre(con):
    """The centre-cell series with its evapotranspiration, from the latitude
    stored with the series."""
    d = con.execute("""
        SELECT d.event_id, d.date, d.pr_mm, d.tmin_c, d.tmax_c, w.lat
        FROM stg_weather_daily AS d
        JOIN (SELECT event_id, any_value(latitude) AS lat, count(DISTINCT latitude) AS n
              FROM raw_weather GROUP BY event_id) AS w USING (event_id)
        ORDER BY d.event_id, d.date
    """).df()
    d["date"] = pd.to_datetime(d["date"])
    doy = pd.DatetimeIndex(d["date"]).dayofyear
    d["et0_mm"] = hargreaves(d["tmin_c"], d["tmax_c"], d["lat"], doy)
    return d


def load_fires(con):
    """Per fire: ignition date and the years of summers 1 and 2."""
    f = con.execute("""
        SELECT f.event_id, f.fire_name, f.ignition_date, f.veg_group, f.fire_group, s.rain_y12_pct,
               y.summer1, y.summer2
        FROM stg_fires AS f JOIN mart_fire_summary AS s USING (event_id)
        JOIN (SELECT event_id, min(summer_year) FILTER (WHERE rel_year = 1) AS summer1,
                     min(summer_year) FILTER (WHERE rel_year = 2) AS summer2
              FROM mart_point_year GROUP BY event_id) AS y USING (event_id)
        ORDER BY f.event_id
    """).df()
    f["ignition_date"] = pd.to_datetime(f["ignition_date"])
    return f


def centroid_cell_rows(cells, centre_cells):
    """The rows of each fire's own centroid cell (centre_cells: event_id -> (col, row))."""
    col = cells["event_id"].map(lambda e: centre_cells[e][0])
    row = cells["event_id"].map(lambda e: centre_cells[e][1])
    return cells[(cells["col"] == col) & (cells["row"] == row)]


def h3_measures(fires, firewide_wy, centre_daily, centroid_wy):
    """The replacement rain measures for H3, per fire, in percent."""
    wide = firewide_wy.set_index(["event_id", "water_year"])["pct"]
    own = centroid_wy.set_index(["event_id", "water_year"])["pct"]
    rows = []
    for f in fires.itertuples():
        pr = centre_daily.loc[centre_daily["event_id"] == f.event_id].set_index("date")["pr_mm"].sort_index()
        a, b = ignition_window(f.ignition_date, f.summer2)
        c, e = two_year_window(f.ignition_date)
        rows.append({"event_id": f.event_id, "fire_name": f.fire_name, "ignition_date": f.ignition_date.date(),
                     "summer1": f.summer1, "summer2": f.summer2, "rain_y12_pct": f.rain_y12_pct,
                     "rain_y12_firewide": (wide[(f.event_id, f.summer1)] + wide[(f.event_id, f.summer2)]) / 2,
                     "rain_y12_centroid_cell": (own[(f.event_id, f.summer1)] + own[(f.event_id, f.summer2)]) / 2,
                     "rain_ignition_pct": window_pct(pr, a, b, RECORD_START),
                     "ignition_window_end": b.date(), "ignition_window_days": (b - a).days + 1,
                     "ignition_normal_windows": len(shifted_windows(a, b)),
                     "rain_24m_pct": window_pct(pr, c, e, RECORD_START),
                     "window_24m_end": e.date(), "normal_windows_24m": len(shifted_windows(c, e))})
    return pd.DataFrame(rows)


def compare_sources(wy):
    """Per fire: how the fire-wide and centre-cell water years differ."""
    wide = wy[wy["source"] == "firewide"].set_index(["event_id", "water_year"])
    centre = wy[wy["source"] == "centre"].set_index(["event_id", "water_year"])
    rows = []
    for event_id, w in wide.groupby(level=0):
        c = centre.loc[w.index]
        row = {"event_id": event_id, "fire_name": w["fire_name"].iloc[0], "n_cells": int(w["n_cells"].iloc[0]),
               "rain_normal_firewide_mm": w["rain_normal"].iloc[0], "rain_normal_centre_mm": c["rain_normal"].iloc[0]}
        for m in MEASURES + ("temp_anomaly",):
            gap = w[m].to_numpy() - c[m].to_numpy()
            row[f"{m}_correlation"] = float(np.corrcoef(w[m], c[m])[0, 1])
            row[f"{m}_mean_abs_gap"] = float(np.abs(gap).mean())
            row[f"{m}_max_abs_gap"] = float(np.abs(gap).max())
        rows.append(row)
    return pd.DataFrame(rows)


def centre_check(cells, centre_daily, centre_cells):
    """Per fire: does the stored centre-cell series equal the same cell of the
    fire-wide download? centre_cells maps event_id to the (col, row) of the
    cell that holds the fire's centroid. Reports the days that differ."""
    rows = []
    for event_id, (col, row) in centre_cells.items():
        mine = cells[(cells["event_id"] == event_id) & (cells["col"] == col) & (cells["row"] == row)]
        out = {"event_id": event_id, "centre_col": col, "centre_row": row, "centre_cell_in_firewide": len(mine) > 0}
        if len(mine):
            stored = centre_daily[centre_daily["event_id"] == event_id]
            both = mine.merge(stored, on="date", suffixes=("", "_stored"), validate="one_to_one")
            gaps = {v: (both[v] - both[f"{v}_stored"]).abs() for v in ("pr_mm", "tmin_c", "tmax_c")}
            differs = (gaps["pr_mm"] > 0) | (gaps["tmin_c"] > 0) | (gaps["tmax_c"] > 0)
            out.update({"days_compared": len(both), "days_differing": int(differs.sum()),
                        "first_differing": both.loc[differs, "date"].min() if differs.any() else pd.NaT,
                        "last_differing": both.loc[differs, "date"].max() if differs.any() else pd.NaT,
                        **{f"max_abs_gap_{v}": float(g.max()) for v, g in gaps.items()}})
        rows.append(out)
    return pd.DataFrame(rows)


def centroid_cells(folder=FIREWIDE_DIR, fires_table=ROOT / "data" / "raw" / "fires_table.csv"):
    """The gridMET cell of each fire's centroid, on the grid saved with the download."""
    import json
    sys.path.insert(0, str(ROOT / "extract"))
    import weather_firewide as wf
    transform = json.loads((Path(folder) / "manifest.json").read_text())["grid"]["transform"]
    fires = pd.read_csv(fires_table)
    return {f.event_id: wf.cell_of(f.centroid_lon, f.centroid_lat, transform) for f in fires.itertuples()}


def build(con):
    """The water-year table of both sources, the comparison and H3's measures."""
    fires = load_fires(con)
    cells = load_firewide(event_ids=set(fires["event_id"]))
    if cells["event_id"].nunique() != len(fires):
        raise ValueError("fire-wide weather is missing for a fire")
    cold = int(((cells["tmin_c"] + cells["tmax_c"]) / 2 < -17.8).sum())
    inverted = int((cells["tmax_c"] < cells["tmin_c"]).sum())
    wide_daily = fire_day_means(cells)
    centre_daily = load_centre(con)
    n_cells = wide_daily.groupby("event_id")["n_cells"].agg(["min", "max"])
    if (n_cells["min"] != n_cells["max"]).any():
        raise ValueError("a fire's number of cells changes from day to day")
    wide = water_year_measures(wide_daily).assign(source="firewide")
    wide["n_cells"] = wide["event_id"].map(n_cells["max"])
    centre = water_year_measures(centre_daily).assign(source="centre", n_cells=1)
    wy = pd.concat([wide, centre], ignore_index=True)
    wy.insert(1, "fire_name", wy["event_id"].map(fires.set_index("event_id")["fire_name"]))
    notes = {"cell_days_tmean_below_-17.8": cold, "cell_days_tmax_below_tmin": inverted,
             "cell_days": len(cells)}
    centre_cells = centroid_cells()
    check = centre_check(cells, centre_daily, centre_cells)
    check.insert(1, "fire_name", check["event_id"].map(fires.set_index("event_id")["fire_name"]))
    centroid_wy = water_year_measures(fire_day_means(centroid_cell_rows(cells, centre_cells)))
    return fires, wy, compare_sources(wy), h3_measures(fires, wide, centre_daily, centroid_wy), notes, check


def main():
    if RESULTS == result_paths.ARCHIVE:
        raise SystemExit("the rain model belongs to the v2 results: set RESULTS_DIR=data/results_v2")
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fires, wy, comparison, h3, notes, check = build(con)
    stored = con.execute("SELECT event_id, water_year, rain_pct_normal FROM stg_weather_water_year").df()
    con.close()
    centre = wy[wy["source"] == "centre"].merge(stored, on=["event_id", "water_year"], validate="one_to_one")
    gap = float(np.abs(centre["pct"] - centre["rain_pct_normal"]).max())
    days = wy.groupby("source")["n_days"].agg(["min", "max"]).to_dict("index")
    out = RESULTS / "rain"
    out.mkdir(parents=True, exist_ok=True)
    wy.to_csv(out / "weather_water_year.csv", index=False)
    comparison.to_csv(out / "weather_comparison.csv", index=False)
    h3.to_csv(out / "h3_rain_measures.csv", index=False)
    check.to_csv(out / "weather_centre_check.csv", index=False)
    same = check["centre_cell_in_firewide"] & (check["days_differing"] == 0)
    print(f"centre cell against the fire-wide download: {int(check['centre_cell_in_firewide'].sum())} of {len(check)} "
          f"centre cells are among the fire's cells; {int(same.sum())} identical on every day")
    print(check[~same].to_string(index=False))
    print(f"water years: {wy.groupby('source').size().to_dict()}; days per water year {days}")
    print(f"centre-cell percent of normal against the warehouse's: largest gap {gap:.2e}")
    print(f"notes: {notes}")
    print(comparison[["fire_name", "n_cells", "pct_correlation", "pct_mean_abs_gap", "pct_max_abs_gap",
                      "temp_anomaly_correlation"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(h3[["fire_name", "ignition_date", "summer2", "rain_y12_pct", "rain_y12_firewide", "rain_y12_centroid_cell",
              "rain_ignition_pct", "ignition_normal_windows", "rain_24m_pct"]]
          .to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
