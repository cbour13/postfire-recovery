"""extract/model_predictors.py: the windows read from the MTBS severity
mosaic (docs/model_spec.md, sections 3 and 11). Written before the code.

Hand-worked, a grid with origin (1000, 5000) and 30 m pixels:
  A perimeter with bounds x 1010 to 1100, y 4100 to 4990 and a 60 m margin
  spans x 950 to 1160 and y 4040 to 5050. Snapped outward to the grid: first
  column floor((950 - 1000) / 30) = -2, last column edge ceil((1160 - 1000) /
  30) = 6, so 8 columns; first row floor((5000 - 5050) / 30) = -2, last row
  edge ceil((5000 - 4040) / 30) = 32, so 34 rows. The window's top-left
  corner is x 1000 - 2 x 30 = 940, y 5000 + 2 x 30 = 5060.
  Row bands: a window 4,000 wide and 5,000 high read at most 16 million
  pixels at a time takes rows 0 to 4,000 and 4,000 to 5,000.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import model_predictors as mp  # noqa: E402

GRID = (30.0, 0.0, 1000.0, 0.0, -30.0, 5000.0)


def test_window_by_hand():
    w = mp.window_for((1010.0, 4100.0, 1100.0, 4990.0), GRID, margin=60.0)
    assert (w["col0"], w["row0"], w["width"], w["height"]) == (-2, -2, 8, 34)
    assert w["transform"] == (30.0, 0.0, 940.0, 0.0, -30.0, 5060.0)


def test_row_bands_by_hand():
    assert mp.row_bands(5000, 4000, max_pixels=16_000_000) == [(0, 4000), (4000, 5000)]
    assert mp.row_bands(100, 100, max_pixels=16_000_000) == [(0, 100)]
