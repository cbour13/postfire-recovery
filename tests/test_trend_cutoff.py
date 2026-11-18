"""run_sql.py --trend-cutoff X (Christian's Q1 answer, Nov 12: two robustness
builds that leave near-zero control summers, raw NBR at or below 0.03 and at
or below 0.05, out of the log trend fit; the main rule stays at 0). Written
before the code. Only the NBR fit is affected; NDVI keeps its cutoff of 0.

Hand-worked: three controls of one fire, equal weights, raw NBR 0.4 in every
summer except control C3 in 2008 (year -2), whose raw NBR is 0.02 (mapped
0.02 + 0.9 x 0.02 = 0.038).
  Cutoff 0 (the main rule): 0.02 > 0, the summer stays in; 2008's effect is
    pulled down, so the trend in 2008 is below 1 and the fit drops nothing.
  Cutoff 0.03: 0.02 <= 0.03, the summer is left out (1 dropped of 24); every
    remaining value is 0.4, so every trend is exactly 1.
  Cutoff 0.05: the same as 0.03 here.
The dropped-summers table carries the cutoff it used. Such a build goes to
data/warehouse_trend003.duckdb (0.03) or _trend005 (0.05) and never replaces
the main warehouse; it is only defined with the screens on the original scale.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sql"))
import intermediate_models as im  # noqa: E402
import run_sql  # noqa: E402

REL = {2004: -6, 2005: -5, 2006: -4, 2007: -3, 2008: -2, 2009: -1, 2011: 1, 2012: 2}
WEIGHTS = pd.DataFrame({"point_id": ["C1", "C2", "C3"], "weight": [1.0, 1.0, 1.0]})


def summers():
    rows = []
    for c in ("C1", "C2", "C3"):
        for year, rel in REL.items():
            raw = 0.02 if (c == "C3" and year == 2008) else 0.4
            rows.append({"point_id": c, "event_id": "F", "is_control": True, "summer_year": year,
                         "rel_year": rel, "nbr": 0.02 + 0.9 * raw, "nbr_raw": raw, "ndvi": 0.5,
                         "baseline_nbr": 0.38, "baseline_ndvi": 0.5})
    return pd.DataFrame(rows)


def test_main_rule_keeps_a_small_positive_summer():
    trends, dropped = im.fit_control_trends(summers(), WEIGHTS, cutoff={"nbr": 0.0, "ndvi": 0.0})
    d = dropped.set_index("idx")
    assert d.loc["nbr", "n_dropped_at_or_below_0"] == 0 and d.loc["nbr", "cutoff"] == 0.0
    nbr = trends[trends["idx"] == "nbr"].set_index("summer_year")["trend"]
    assert nbr[2008] < 0.95 and nbr[2007] > 1.0


@pytest.mark.parametrize("cutoff", [0.03, 0.05])
def test_cutoff_leaves_the_summer_out(cutoff):
    trends, dropped = im.fit_control_trends(summers(), WEIGHTS, cutoff={"nbr": cutoff, "ndvi": 0.0})
    d = dropped.set_index("idx")
    assert d.loc["nbr", "n_dropped_at_or_below_0"] == 1 and d.loc["nbr", "n_control_summers"] == 24
    assert d.loc["nbr", "cutoff"] == cutoff and d.loc["ndvi", "cutoff"] == 0.0
    assert d.loc["ndvi", "n_dropped_at_or_below_0"] == 0
    nbr = trends[trends["idx"] == "nbr"].set_index("summer_year")["trend"]
    assert nbr.to_numpy() == pytest.approx(np.ones(len(REL)), abs=1e-12)


def test_trend_inclusion_passes_the_cutoff_on_the_original_scale():
    con = duckdb.connect()
    # Inclusion reads the original NBR, nbr_raw, and for NDVI the corrected
    # value (rule of Nov 17, 2026, Christian's decision on entry B1; before
    # that this test expected ndvi_stored).
    assert im.trend_inclusion(con, "original", 0.03) == ({"nbr": "nbr_raw", "ndvi": "ndvi"},
                                                         {"nbr": 0.03, "ndvi": 0.0})
    assert im.trend_inclusion(con, "original") == ({"nbr": "nbr_raw", "ndvi": "ndvi"}, {"nbr": 0.0, "ndvi": 0.0})
    with pytest.raises(ValueError, match="original scale"):
        im.trend_inclusion(con, "corrected-registered", 0.03)


def test_output_paths_for_a_trend_cutoff():
    assert run_sql.output_path(0.10, None, trend_cutoff=0.03) == ROOT / "data" / "warehouse_trend003.duckdb"
    assert run_sql.output_path(0.10, None, trend_cutoff=0.05) == ROOT / "data" / "warehouse_trend005.duckdb"
    assert not run_sql.main_specification(0.10, "indexmap", "corrected", None, "original", trend_cutoff=0.03)
    with pytest.raises(SystemExit):
        run_sql.output_path(0.10, run_sql.WAREHOUSE, trend_cutoff=0.03)
    with pytest.raises(SystemExit):
        run_sql.output_path(0.10, None, screen_scale="corrected-registered", trend_cutoff=0.03)
