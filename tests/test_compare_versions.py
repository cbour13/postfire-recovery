"""analysis/compare_versions.py: the old-against-new table of Phase 5 (plan
brief v13): each quantity of the archived results beside the rerun's, with
three flags. Written before the code.

Flags, as fixed in the approved plan: sign change (old and new estimates of
opposite sign); 5% crossing (the p-value is under 0.05 in one version and not
in the other); a move beyond half the old interval (the estimate moved by
more than half the width of the old interval, |new - old| > (hi - lo) / 2).

Hand-worked:
  A  old 0.10 [0.00, 0.20] p 0.04, new 0.25 p 0.06: change +0.15 against half
     the old width 0.10, so the move is flagged (1.5 half-widths); p crosses
     5%; no sign change.
  B  old -0.02 (no interval, no p), new +0.01: sign change only.
  C  old 0.50 [0.40, 0.60] p 0.001, new 0.52 p 0.002: no flag (0.2 half-widths).
  D  only in the new results, E only in the old: reported as such, no flag.
  A move of exactly half the old width is not beyond it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import compare_versions as cv  # noqa: E402

Q = [cv.Quantity("estimate", lo="ci_lo", hi="ci_hi", p="p")]


def frames():
    old = pd.DataFrame({"term": ["A", "B", "C", "E"], "estimate": [0.10, -0.02, 0.50, 1.0],
                        "ci_lo": [0.00, np.nan, 0.40, 0.9], "ci_hi": [0.20, np.nan, 0.60, 1.1],
                        "p": [0.04, np.nan, 0.001, 0.5]})
    new = pd.DataFrame({"term": ["A", "B", "C", "D"], "estimate": [0.25, 0.01, 0.52, 2.0],
                        "ci_lo": [0.15, np.nan, 0.42, 1.9], "ci_hi": [0.35, np.nan, 0.62, 2.1],
                        "p": [0.06, np.nan, 0.002, 0.5]})
    return old, new


def test_compare_by_hand():
    old, new = frames()
    t = cv.compare(old, new, ["term"], Q, "toy.csv").set_index("key")
    a = t.loc["term=A"]
    assert a["change"] == pytest.approx(0.15) and a["change_in_old_half_widths"] == pytest.approx(1.5)
    assert bool(a["flag_move"]) and bool(a["flag_p_crosses_5pct"]) and not bool(a["flag_sign_change"])
    b = t.loc["term=B"]
    assert bool(b["flag_sign_change"]) and not bool(b["flag_move"]) and not bool(b["flag_p_crosses_5pct"])
    c = t.loc["term=C"]
    assert not (bool(c["flag_sign_change"]) or bool(c["flag_move"]) or bool(c["flag_p_crosses_5pct"]))
    assert c["change_in_old_half_widths"] == pytest.approx(0.2)
    assert t.loc["term=D", "status"] == "new only" and t.loc["term=E", "status"] == "old only"
    assert not bool(t.loc["term=D", "flagged"]) and bool(a["flagged"]) and bool(b["flagged"]) and not bool(c["flagged"])


def test_exactly_half_the_width_is_not_beyond():
    old = pd.DataFrame({"term": ["A"], "estimate": [0.0], "ci_lo": [-0.1], "ci_hi": [0.1], "p": [0.5]})
    new = pd.DataFrame({"term": ["A"], "estimate": [0.1], "ci_lo": [0.0], "ci_hi": [0.2], "p": [0.5]})
    t = cv.compare(old, new, ["term"], Q, "toy.csv")
    assert not bool(t["flag_move"].iloc[0]) and t["change_in_old_half_widths"].iloc[0] == pytest.approx(1.0)


def test_missing_file_is_reported_not_skipped(tmp_path):
    (tmp_path / "old").mkdir(); (tmp_path / "new").mkdir()
    frames()[0].to_csv(tmp_path / "old" / "toy.csv", index=False)
    spec = cv.Spec("toy.csv", ["term"], Q)
    t = cv.compare_file(spec, tmp_path / "old", tmp_path / "new")
    assert set(t["status"]) == {"new file missing"}
