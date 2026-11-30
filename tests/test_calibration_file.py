"""The NBR map lives in a tracked file, calibration/nbr_l7_to_l8.csv, that
run_sql.py reads (moved there when the first-round results were protected, at
the start of the second round of analysis; before this it sat only in the
git-ignored data/raw/nbr_calibration.csv).

The file holds the fitted line D = a + b M (D = Landsat 7 minus 8, M their
mean) as line_a, line_b, and the map Landsat 8 = intercept + slope x Landsat 7
that follows from it. Solving older - y = a + b (older + y) / 2 for y:

    y (1 + b/2) = older (1 - b/2) - a
    y = -a / (1 + b/2) + (1 - b/2) / (1 + b/2) x older

Hand-worked check with a = 0.02, b = 0.1: b/2 = 0.05, so intercept
= -0.02 / 1.05 = -0.0190476190 and slope = 0.95 / 1.05 = 0.9047619048.
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_sql  # noqa: E402

TRACKED = ROOT / "calibration" / "nbr_l7_to_l8.csv"


def line_to_map(a, b):
    return -a / (1 + b / 2), (1 - b / 2) / (1 + b / 2)


def test_line_to_map_by_hand():
    intercept, slope = line_to_map(0.02, 0.1)
    assert intercept == pytest.approx(-0.0190476190, abs=1e-10)
    assert slope == pytest.approx(0.9047619048, abs=1e-10)


def test_tracked_file_is_one_consistent_row():
    with TRACKED.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = {k: float(v) if k != "summers" else v for k, v in rows[0].items()}
    assert row["last_summer"] == 2012 and row["summers"] == "2013-2016"
    intercept, slope = line_to_map(row["line_a"], row["line_b"])
    assert row["intercept"] == pytest.approx(intercept, abs=1e-12)
    assert row["slope"] == pytest.approx(slope, abs=1e-12)
    # The values the first-round warehouse was built with (data/raw/nbr_calibration.csv).
    assert row["intercept"] == pytest.approx(0.02163514824889975, abs=1e-15)
    assert row["slope"] == pytest.approx(0.9779545608507764, abs=1e-15)
    assert row["n_pairs"] == 260551


def test_run_sql_reads_the_tracked_file():
    assert run_sql.NBR_CALIBRATION_CSV == TRACKED
    assert TRACKED.is_relative_to(ROOT) and not TRACKED.is_relative_to(ROOT / "data")
