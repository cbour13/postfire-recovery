"""analysis/survival_plots.tipping_footnote: the result sentence under the
tipping-point figure is built from the result tables instead of being typed
in (a finding of the code audit at the start of the second round of
analysis). Hand-worked:
  no flip for either conclusion over a grid from -1 to 1, and a constant
    Holm-adjusted p: "Neither conclusion flips for delta in [-1, 1]." plus the
    sentence that the Holm-adjusted p is flat;
  H4 flipping at delta 0.40: the sentence names the flip and its delta and
    does not say "Neither";
  a Holm-adjusted p that varies: no "flat" sentence.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import survival_plots as dp  # noqa: E402


def grid(p):
    return pd.DataFrame({"delta": [-1.0, 0.0, 1.0], "h4_p_holm": p})


def test_no_flip_and_flat_p():
    text = dp.tipping_footnote(grid([0.0005, 0.0005, 0.0005]), {"h4": np.nan, "forest_sev4": np.nan})
    assert "Neither conclusion flips for delta in [-1, 1]." in text and "is flat" in text


def test_a_flip_is_named():
    text = dp.tipping_footnote(grid([0.0005, 0.0005, 0.2]), {"h4": 0.40, "forest_sev4": np.nan})
    assert "Neither" not in text and "H4's significance flips at delta 0.40" in text and "is flat" not in text
    text = dp.tipping_footnote(grid([0.0005, 0.0005, 0.0005]), {"h4": np.nan, "forest_sev4": -0.25})
    assert "the forest severity-4 share crosses 0.5 at delta -0.25" in text
