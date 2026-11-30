"""analysis/compare_versions.py: the old-against-new table of the full rerun
(the written plan for the second round of analysis, kept outside the
repository): each quantity of the archived results beside the rerun's, with
three flags. Written before the code.

Flags, as fixed in that plan before the rerun: sign change (old and new estimates of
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


# ---- A second comparison beside the archive one (added for the change of the
# NDVI-screen rule): main(old, new, prefix=...) writes
# <prefix>.csv, <prefix>_flags.csv and <prefix>_headline.csv into the new
# folder and leaves comparison.csv alone; the rain model's tables are compared
# when the old folder has a rain folder. Written before the code.
# Hand-worked: a hypothesis row, old -0.60 [-0.70, -0.50], new -0.59: change
# +0.01, 0.1 of the old half-width 0.10, no flag. A rain row, old 0.014
# [0.005, 0.022], new 0.030: change 0.016 against the old half-width 0.0085,
# 1.882 half-widths, flagged as a move.

def _write_pair(tmp_path, with_rain=True):
    old, new = tmp_path / "old", tmp_path / "new"
    for d in (old, new):
        (d / "rain").mkdir(parents=True) if (with_rain or d == new) else d.mkdir(parents=True)

    def hyp(est):
        return pd.DataFrame({"hypothesis": ["H1"], "estimate": [est], "ci_lo": [est - 0.10], "ci_hi": [est + 0.10],
                             "p_raw": [0.001], "p_holm": [0.001]})

    def rain(est):
        return pd.DataFrame({"version": ["a"], "label": ["main"], "term": ["pct_per10"], "estimate": [est],
                             "ci_lo": [est - 0.009], "ci_hi": [est + 0.008], "p_wcr": [0.003]})
    hyp(-0.60).to_csv(old / "hypotheses_results.csv", index=False)
    hyp(-0.59).to_csv(new / "hypotheses_results.csv", index=False)
    if with_rain:
        rain(0.014).to_csv(old / "rain" / "rain_model_coefficients.csv", index=False)
    rain(0.030).to_csv(new / "rain" / "rain_model_coefficients.csv", index=False)
    (new / "comparison.csv").write_text("untouched\n")
    return old, new


def test_second_comparison_with_a_prefix_and_rain_tables(tmp_path):
    old, new = _write_pair(tmp_path)
    table = cv.main(old, new, prefix="comparison_registered_screens")
    assert (new / "comparison.csv").read_text() == "untouched\n"
    for suffix in ("", "_flags", "_headline"):
        assert (new / f"comparison_registered_screens{suffix}.csv").exists()
    h = table[(table["file"] == "hypotheses_results.csv") & (table["quantity"] == "estimate")].iloc[0]
    assert h["change"] == pytest.approx(0.01) and h["change_in_old_half_widths"] == pytest.approx(0.1)
    assert not bool(h["flagged"])
    r = table[table["file"] == "rain/rain_model_coefficients.csv"].iloc[0]
    assert r["change"] == pytest.approx(0.016) and r["change_in_old_half_widths"] == pytest.approx(0.016 / 0.0085)
    assert bool(r["flag_move"]) and r["key"] == "version=a; label=main; term=pct_per10"
    flags = pd.read_csv(new / "comparison_registered_screens_flags.csv")
    assert flags["file"].tolist() == ["rain/rain_model_coefficients.csv"]


def test_rain_tables_are_left_out_when_the_old_folder_has_none(tmp_path):
    old, new = _write_pair(tmp_path, with_rain=False)
    table = cv.main(old, new, prefix="x")
    assert not table["file"].str.startswith("rain/").any()


# ---- Like with like. A Spec with new_file was written for the
# archive comparison, where the old folder has only the first file (the
# archive's LandTrendr run against the rerun's raw-input run). When the old
# folder has the second file too, as a copy of an earlier rerun does, the
# second file is compared with itself across the two folders. Written before
# the code. Hand-worked: old toy.csv says 1.0, old toy_raw.csv says 2.0, new
# toy_raw.csv says 2.5: the change is 0.5 when the old folder has toy_raw.csv
# and 1.5 when it has only toy.csv.

def test_a_renamed_file_is_compared_with_itself_when_the_old_folder_has_it(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(); new.mkdir()
    pd.DataFrame({"term": ["A"], "estimate": [1.0]}).to_csv(old / "toy.csv", index=False)
    pd.DataFrame({"term": ["A"], "estimate": [2.5]}).to_csv(new / "toy_raw.csv", index=False)
    spec = cv.Spec("toy.csv", ["term"], [cv.Quantity("estimate")], new_file="toy_raw.csv")
    assert cv.compare_file(spec, old, new)["change"].iloc[0] == pytest.approx(1.5)
    pd.DataFrame({"term": ["A"], "estimate": [2.0]}).to_csv(old / "toy_raw.csv", index=False)
    t = cv.compare_file(spec, old, new)
    assert t["change"].iloc[0] == pytest.approx(0.5) and t["file"].iloc[0] == "toy_raw.csv"
