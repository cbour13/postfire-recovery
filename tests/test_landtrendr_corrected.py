"""analysis/landtrendr.py on corrected inputs (Christian's Q2 answer, option
a): the LandTrendr series takes the same NBR correction as the warehouse, the
index-level line for summers through 2012, and the saved raw-input run is
reported beside it. Written before the code.

Hand-worked: the line 0.02 + 0.9 x stored through 2012 turns a summer NBR of
0.4 into 0.38 in 2011 and 2012 and leaves 0.4 in 2013; with no line every
summer keeps 0.4. A warehouse whose NBR is the index-level line gives that
line; one on raw NBR gives none; one on the band lines is refused (the
series cannot follow it). The saved raw-input comparison is written beside
the corrected run, under its own names, when the results folder is not the
archive, and in place when it is.
"""
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import landtrendr as lt  # noqa: E402

LINE = (0.02, 0.9, 2012)


def test_line_value_by_hand():
    assert lt.line_value(0.4, 2011, LINE) == pytest.approx(0.38)
    assert lt.line_value(0.4, 2012, LINE) == pytest.approx(0.38)
    assert lt.line_value(0.4, 2013, LINE) == 0.4
    assert lt.line_value(0.4, 2011, None) == 0.4


def warehouse(nbr_correction, switch_on=True):
    con = duckdb.connect()
    con.execute(f"CREATE TABLE raw_nbr_calibration AS SELECT 0.02 AS intercept, 0.9 AS slope, 2012 AS last_summer, {switch_on} AS switch_on")
    con.execute(f"CREATE TABLE raw_correction_switches AS SELECT '{nbr_correction}' AS nbr_correction, 'corrected' AS ndvi")
    return con


def test_series_line_follows_the_warehouse():
    assert lt.series_line(warehouse("indexmap")) == LINE
    assert lt.series_line(warehouse("none")) is None
    assert lt.series_line(warehouse("indexmap", switch_on=False)) is None
    with pytest.raises(SystemExit, match="band"):
        lt.series_line(warehouse("bandmap"))


def test_saved_run_targets():
    archive = ROOT / "data" / "results"
    assert lt.saved_run_targets(archive, archive) == (archive / "landtrendr_points.csv", archive / "landtrendr_agreement.csv")
    v2 = ROOT / "data" / "results_v2"
    assert lt.saved_run_targets(v2, archive) == (v2 / "landtrendr_points_rawinput.csv", v2 / "landtrendr_agreement_rawinput.csv")
