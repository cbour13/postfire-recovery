"""analysis/ipcw.numerator_design: the stabilizing (numerator) censoring
model has one column per years-since-fire bin and nothing else (the code
audit at the start of the second round of analysis found no known-answer
test). Rows in bins 3-5 and 16+ give the
one-hot rows 0 1 0 0 0 and 0 0 0 0 1 over the bins 1-2, 3-5, 6-10, 11-15, 16+.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import ipcw  # noqa: E402


def test_numerator_design_by_hand():
    X = ipcw.numerator_design(pd.DataFrame({"bin": ["3-5", "16+"]}))
    assert list(X.columns) == ["bin_1-2", "bin_3-5", "bin_6-10", "bin_11-15", "bin_16+"]
    assert X.to_numpy().tolist() == [[0, 1, 0, 0, 0], [0, 0, 0, 0, 1]]
    assert X.dtypes.eq(float).all()
