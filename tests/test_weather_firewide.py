"""extract/weather_firewide.py: the gridMET cells that intersect a fire's
perimeter and their daily values (docs/rain_model_spec.md, section 1).
Written before the code; nothing here calls Earth Engine.

Hand-worked, on a toy grid of 1-degree cells whose top-left corner is at
longitude 0, latitude 10 (transform [1, 0, 0, 0, -1, 10] in Earth Engine's
order: cell width, 0, left edge, 0, minus cell height, top edge):
  The cell of the point (1.5, 9.5) is column 1, row 0; of (0.2, 7.9) column
    0, row 2. Cell (1, 0) is the square from (1, 9) to (2, 10) with its centre
    at (1.5, 9.5).
  A rectangle from (0.5, 8.5) to (2.5, 9.5) shares area with columns 0 to 2
    of rows 0 and 1: six cells. A rectangle that is exactly cell (1, 0)
    touches its neighbours only along edges and corners, which is no shared
    area: one cell.
  Date blocks: 10 cells x 3 bands with at most 300 values a request is 10
    days a block, so January 1 to 25, 2000 is January 1 to 10, 11 to 20 and
    21 to 25 (block ends are exclusive). One cell under the real limit gets
    blocks of 1,461 days, four years as in extract/weather.py: the record of
    13,149 days is 9 blocks, the first ending on 1994-10-01.
  Halving a block of January 1 to 10 gives January 1 to 5 and 6 to 10; a
    one-day block cannot be halved.
  Rows: an answer for two cells and two days is four rows with the cell, the
    date from the image id and the three bands unchanged.
  Completeness: a cell with no value on any day has no data and is left out
    and reported (a cell over the sea); a cell with a value missing on some
    days only is an error, since nothing is interpolated; so are a cell that
    was not asked for, a missing day and a repeated row.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import weather_firewide as wf  # noqa: E402

T = [1, 0, 0, 0, -1, 10]
HEADER = ["id", "longitude", "latitude", "time", "pr", "tmmn", "tmmx"]


def test_cells_by_hand():
    assert wf.cell_of(1.5, 9.5, T) == (1, 0) and wf.cell_of(0.2, 7.9, T) == (0, 2)
    assert wf.cell_square(1, 0, T).bounds == (1.0, 9.0, 2.0, 10.0)
    assert wf.cell_centre(1, 0, T) == (1.5, 9.5)


def test_cells_for_polygon_by_hand():
    assert wf.cells_for_polygon(box(0.5, 8.5, 2.5, 9.5), T) == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    assert wf.cells_for_polygon(box(1, 9, 2, 10), T) == [(1, 0)]


def test_date_blocks_by_hand():
    assert wf.date_blocks("2000-01-01", "2000-01-25", n_cells=10, max_values=300) == [
        ("2000-01-01", "2000-01-11"), ("2000-01-11", "2000-01-21"), ("2000-01-21", "2000-01-26")]
    record = wf.date_blocks("1990-10-01", "2026-09-30", n_cells=1)
    assert len(record) == 9 and record[0] == ("1990-10-01", "1994-10-01") and record[-1][1] == "2026-10-01"
    assert wf.date_blocks("2000-01-01", "2000-01-25", n_cells=300)[0] == ("2000-01-01", "2000-01-26")


def test_halve_by_hand():
    assert wf.halve("2000-01-01", "2000-01-11") == [("2000-01-01", "2000-01-06"), ("2000-01-06", "2000-01-11")]
    with pytest.raises(ValueError):
        wf.halve("2000-01-01", "2000-01-02")


def region(rows):
    return [HEADER] + rows


def answer():
    return region([["20000101", 1.5, 9.5, 946706400000, 0, 280.0, 290.0],
                   ["20000102", 1.5, 9.5, 946792800000, 1.5, 281.0, 291.0],
                   ["20000101", 2.5, 9.5, 946706400000, None, None, None],
                   ["20000102", 2.5, 9.5, 946792800000, None, None, None]])


def test_rows_by_hand():
    rows = wf.rows_from_region(answer(), T)
    assert len(rows) == 4 and list(zip(rows["col"], rows["row"])) == [(1, 0), (1, 0), (2, 0), (2, 0)]
    assert rows["date"].iloc[1] == pd.Timestamp("2000-01-02")
    assert (rows["pr"].iloc[1], rows["tmmn"].iloc[1], rows["tmmx"].iloc[1]) == (1.5, 281.0, 291.0)


def test_completeness_by_hand():
    days = pd.date_range("2000-01-01", "2000-01-02")
    rows = wf.rows_from_region(answer(), T)
    clean, no_data = wf.check_complete(rows, [(1, 0), (2, 0)], days)
    assert no_data == [(2, 0)] and len(clean) == 2 and set(zip(clean["col"], clean["row"])) == {(1, 0)}

    partly = answer()
    partly[2][4:] = [None, 280.0, 290.0]
    with pytest.raises(ValueError):
        wf.check_complete(wf.rows_from_region(partly, T), [(1, 0), (2, 0)], days)
    with pytest.raises(ValueError):
        wf.check_complete(rows, [(1, 0)], days)                               # cell (2, 0) was not asked for
    with pytest.raises(ValueError):
        wf.check_complete(rows.iloc[[0, 2, 3]], [(1, 0), (2, 0)], days)       # a missing day
    with pytest.raises(ValueError):
        wf.check_complete(pd.concat([rows, rows.iloc[[0]]]), [(1, 0), (2, 0)], days)
