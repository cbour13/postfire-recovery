"""analysis/curves.curve_table: the bootstrap result (one estimate per
"curve|veg_group|group|rel_year" key, with its interval and the count of
missing draws) joined to the point and fire counts, sorted by key. No
known-answer test existed (a finding of the code audit at the start of the
second round of analysis).

Hand-worked: two keys given out of order; the table comes back sorted
(severity curve before older_recent, forest before shrubland, year 1 before
2), each row carrying its own median, bounds, missing draws and counts.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import curves  # noqa: E402


def test_curve_table_by_hand():
    keys = ["severity|shrubland|4|2", "severity|forest|4|1"]
    result = SimpleNamespace(
        estimate=pd.Series([0.42, 0.30], index=keys),
        intervals=pd.DataFrame({"lower": [0.35, 0.20], "upper": [0.50, 0.40],
                                "n_missing": [0, 3]}, index=keys))
    n = pd.DataFrame({"curve": ["severity", "severity"], "veg_group": ["forest", "shrubland"],
                      "group": ["4", "4"], "rel_year": [1, 2], "n_points": [120, 80],
                      "n_fires": [9, 8]})
    table = curves.curve_table(result, n)
    assert table["veg_group"].tolist() == ["forest", "shrubland"]
    assert table["rel_year"].tolist() == [1, 2]
    assert table["median"].tolist() == [0.30, 0.42]
    assert table["lower"].tolist() == [0.20, 0.35] and table["upper"].tolist() == [0.40, 0.50]
    assert table["n_missing_draws"].tolist() == [3, 0]
    assert table["n_points"].tolist() == [120, 80] and table["n_fires"].tolist() == [9, 8]
    assert table["curve"].tolist() == ["severity"] * 2 and table["group"].tolist() == ["4", "4"]
