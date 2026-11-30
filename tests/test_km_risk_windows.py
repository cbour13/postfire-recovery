"""analysis/km.risk_window_counts: how many unrecovered points the
last-observed-summer rule shortens, by fire group and censor reason (the
code audit at the start of the second round of analysis found no
known-answer test). The rule (survival.risk_end): a
point's time at risk ends one summer before its last observed natural summer,
so an unrecovered point whose censor year is its last observed summer loses
one year; a recovered point is not counted.

Hand-worked, four points:
  A  older, not recovered, censored in year 10 (end of data), last observed 10:
     at risk through min(10, 9) = 9, one year removed
  B  older, not recovered, censored in year 8 (management), last observed 12:
     at risk through min(8, 11) = 8, nothing removed
  C  older, recovered in year 5, last observed 9: not counted
  D  recent, not recovered, never at risk (censor year 0, no observed summer,
     reason gap): nothing removed
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import km  # noqa: E402


def test_risk_window_counts_by_hand():
    pts = SimpleNamespace(last_observed=np.array([10, 12, 9, 0]),
                          df=pd.DataFrame({"fire_group": ["older", "older", "older", "recent"]}))
    out = {"recovered": np.array([False, False, True, False]),
           "recovery_upper": np.array([0, 0, 5, 0]),
           "censor_year": np.array([10, 8, 0, 0]),
           "censor_reason": np.array(["end_of_data", "management", "none", "gap"])}
    table = km.risk_window_counts(pts, out).set_index(["fire_group", "censor_reason"])
    assert len(table) == 3
    assert table.loc[("older", "end_of_data")].tolist() == [1, 1, 1]
    assert table.loc[("older", "management")].tolist() == [1, 0, 0]
    assert table.loc[("recent", "gap")].tolist() == [1, 0, 0]
    assert list(table.columns) == ["points", "shortened", "years_removed"]
