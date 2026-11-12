"""analysis/modis_diagnostics.py: the four diagnostics on the MODIS check that
Christian specified on Nov 12 after the Phase 2 results were seen (Q8 option
iv), written before the code. They reuse the Phase 2 design, test and
interval functions; nothing here is a registered test.

Hand-worked:
  1. Without the drought years: summers 2013 to 2016 are dropped and the
     step design is unchanged, so 2017 has post2013 = 1 and trend = 16, 2012
     keeps its own indicator. On a toy with a step of exactly +0.01 from 2013
     on (and no noise) the step is recovered exactly; dropping 2013 to 2016
     leaves it exactly +0.01.
  2. Rain control: the design is the step design plus rain per 10 points of
     normal (85% -> 8.5). On a toy where D = fire effect + 0.002 x rain10
     exactly, the rain coefficient is 0.002 and the step is 0 to rounding.
  3. Rain within a window: fire effects, trend (summer - 2001) and rain10;
     D = fire effect + 0.001 x (summer - 2001) + 0.003 x rain10 gives a rain
     coefficient of exactly 0.003 inside 2013 to 2019.
  4. Water-year rain: summer 2015 takes water year 2015's percent of normal;
     a fire-summer without a rain row stops the run (no interpolation).
  5. Never-disturbed controls: of three kept natural controls with raw NBR
     0.2, 0.4 (never disturbed) and 0.5 (reburned in 2015), the registered
     mean is 0.366667 and the never-disturbed mean is 0.3.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "extract"))
import modis_check as mc  # noqa: E402
import modis_diagnostics as md  # noqa: E402


def toy_frame(fires=("A", "B"), summers=range(2001, 2020)):
    rows = [{"event_id": f, "veg_group": "forest" if f == "A" else "shrubland", "cluster_id": f, "summer": s}
            for f in fires for s in summers]
    return pd.DataFrame(rows)


def test_drop_drought_years_keeps_design_by_hand():
    frame = toy_frame()
    kept = md.without_summers(frame, md.DROUGHT_SUMMERS).reset_index(drop=True)
    assert sorted(kept["summer"].unique()) == list(range(2001, 2013)) + [2017, 2018, 2019]
    X = mc.step_design(kept, trend=True)
    row_2017 = kept.index[(kept["event_id"] == "A") & (kept["summer"] == 2017)][0]
    row_2012 = kept.index[(kept["event_id"] == "A") & (kept["summer"] == 2012)][0]
    assert X.loc[row_2017, ["trend", "post2013", "y2012"]].tolist() == [16.0, 1.0, 0.0]
    assert X.loc[row_2012, ["trend", "post2013", "y2012"]].tolist() == [11.0, 0.0, 1.0]


def test_step_recovered_exactly_without_drought_years():
    frame = toy_frame()
    effect = frame["event_id"].map({"A": 0.10, "B": -0.05})
    frame["d"] = effect + 0.01 * (frame["summer"] >= 2013)
    kept = md.without_summers(frame, md.DROUGHT_SUMMERS).reset_index(drop=True)
    X = mc.step_design(kept, trend=True)
    beta = md.ols(kept["d"].to_numpy(), X.to_numpy())
    assert beta[list(X.columns).index("post2013")] == pytest.approx(0.01, abs=1e-12)
    assert beta[list(X.columns).index("trend")] == pytest.approx(0.0, abs=1e-12)


def test_rain_design_by_hand():
    frame = toy_frame(summers=[2011, 2012, 2013])
    frame["rain_pct_normal"] = [85.0, 120.0, 50.0] * 2
    X = md.rain_step_design(frame, trend=True)
    assert list(X.columns) == ["fire|A", "fire|B", "trend", "post2013", "y2012", "rain10"]
    assert X["rain10"].tolist() == [8.5, 12.0, 5.0] * 2
    assert list(md.rain_step_design(frame, trend=False).columns) == ["fire|A", "fire|B", "post2013", "y2012", "rain10"]


def test_rain_coefficient_recovered_exactly():
    frame = toy_frame()
    rng = np.random.default_rng(1)
    frame["rain_pct_normal"] = rng.uniform(40, 180, len(frame))
    frame["d"] = frame["event_id"].map({"A": 0.10, "B": -0.05}) + 0.002 * frame["rain_pct_normal"] / 10
    X = md.rain_step_design(frame, trend=True)
    beta = md.ols(frame["d"].to_numpy(), X.to_numpy())
    cols = list(X.columns)
    assert beta[cols.index("rain10")] == pytest.approx(0.002, abs=1e-12)
    assert beta[cols.index("post2013")] == pytest.approx(0.0, abs=1e-10)


def test_window_design_and_rain_coefficient_by_hand():
    frame = toy_frame(summers=range(2013, 2020))
    rng = np.random.default_rng(2)
    frame["rain_pct_normal"] = rng.uniform(40, 180, len(frame))
    X = md.rain_window_design(frame)
    assert list(X.columns) == ["fire|A", "fire|B", "trend", "rain10"]
    assert X["trend"].tolist() == [12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0] * 2
    frame["d"] = (frame["event_id"].map({"A": 0.10, "B": -0.05}) + 0.001 * (frame["summer"] - 2001)
                  + 0.003 * frame["rain_pct_normal"] / 10)
    beta = md.ols(frame["d"].to_numpy(), X.to_numpy())
    assert beta[list(X.columns).index("rain10")] == pytest.approx(0.003, abs=1e-12)
    assert beta[list(X.columns).index("trend")] == pytest.approx(0.001, abs=1e-12)


def test_windows_as_specified():
    assert md.WINDOWS == {"2001_2011": (2001, 2011), "2013_2019_landsat8": (2013, 2019)}
    frame = toy_frame()
    w = md.in_window(frame, md.WINDOWS["2013_2019_landsat8"])
    assert sorted(w["summer"].unique()) == list(range(2013, 2020))


def test_water_year_rain_join_by_hand():
    frame = toy_frame(summers=[2014, 2015])
    rain = pd.DataFrame({"event_id": ["A", "A", "B", "B"], "water_year": [2014, 2015, 2014, 2015],
                         "rain_pct_normal": [60.0, 90.0, 70.0, 110.0]})
    out = md.with_water_year_rain(frame, rain)
    assert out.loc[(out["event_id"] == "A") & (out["summer"] == 2015), "rain_pct_normal"].item() == 90.0
    assert out.loc[(out["event_id"] == "B") & (out["summer"] == 2014), "rain_pct_normal"].item() == 70.0
    with pytest.raises(ValueError, match="no water-year rain"):
        md.with_water_year_rain(frame, rain[rain["water_year"] == 2014])


def test_never_disturbed_controls_by_hand():
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE stg_points AS SELECT * FROM (VALUES
            ('a', 'F', TRUE, NULL, NULL), ('b', 'F', TRUE, NULL, NULL), ('c', 'F', TRUE, 2015, NULL),
            ('d', 'F', FALSE, NULL, NULL)) AS t(point_id, event_id, is_control, reburn_year, mgmt_year);
        CREATE TABLE stg_point_screen AS SELECT * FROM (VALUES ('a', TRUE), ('b', TRUE), ('c', TRUE), ('d', TRUE))
            AS t(point_id, keep);
        CREATE TABLE stg_point_summer AS SELECT * FROM (VALUES
            ('a', 2010, 0.2, 0.21, 0.5, 6, 3, TRUE, TRUE), ('b', 2010, 0.4, 0.41, 0.6, 6, 0, TRUE, TRUE),
            ('c', 2010, 0.5, 0.51, 0.7, 6, 6, TRUE, TRUE), ('d', 2010, 0.9, 0.91, 0.9, 6, 6, TRUE, TRUE))
            AS t(point_id, summer_year, nbr_raw, nbr, ndvi, clear_scenes, n_l5, valid, is_natural);
    """)
    registered = md.landsat_means(con, never_disturbed=False)
    fixed = md.landsat_means(con, never_disturbed=True)
    assert registered["landsat_nbr_raw"].item() == pytest.approx((0.2 + 0.4 + 0.5) / 3)
    assert registered["n_controls"].item() == 3
    assert fixed["landsat_nbr_raw"].item() == pytest.approx(0.3)
    assert fixed["landsat_nbr_corrected"].item() == pytest.approx(0.31)
    assert fixed["n_controls"].item() == 2
