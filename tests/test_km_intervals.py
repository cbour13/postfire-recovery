"""Part 4C step 1 helpers (analysis/km.py).

Percentile interval with "not reached" medians: an infinite median sorts
after every finite one (numpy's linear rule), and an end that lands beyond
the curve's last year is reported as infinite.
Hand-worked: draws (3, 4, inf, inf), 50% interval -> the 25th and 75th
percentiles of (3, 4, big, big): position 0.75 -> 3.75; position 2.25 -> big
-> infinite.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import km  # noqa: E402


def test_interval_with_infinite_medians():
    lo, hi = km.interval_with_infinite([3, 4, np.inf, np.inf], level=0.5, last_year=16)
    assert lo == pytest.approx(3.75)
    assert hi == np.inf


def test_interval_ignores_missing_draws():
    lo, hi = km.interval_with_infinite([np.nan, 2, 4, 6], level=0.5, last_year=16)
    assert (lo, hi) == pytest.approx((3.0, 5.0))
