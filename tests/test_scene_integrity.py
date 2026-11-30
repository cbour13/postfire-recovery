"""extract/scene_integrity.py (the amendment to the written plan for the second
round of analysis, kept outside the repository, section 4; the integrity
check, which stops the run on any mismatch): the stored summer medians rebuilt
from the exported scenes with the original export's rules, compared with
raw_point_summer. Written before the code.

Hand-worked (reflectance red, nir, swir2):
  Satellites the stored medians used: Landsat 5 and 7 through 2011, 7 alone in
    2012, 8 from 2013, 8 and 9 from 2022.
  The stored NDVI's Landsat 5 and 7 band adjustment (extract/harmonize.py,
    "ols"): red' = 0.9047 red + 0.0061, nir' = 0.8462 nir + 0.0412. For red 0.1,
    nir 0.4: 0.09657 and 0.37968, NDVI (0.37968 - 0.09657) / (0.37968 + 0.09657)
    = 0.28311 / 0.47625 = 0.594457. NBR is unadjusted: (0.4 - 0.2) / 0.6 =
    0.333333. The same bands on Landsat 8 give NDVI 0.6.
  Point P, summer 2010, four scenes: L5 (0.1, 0.4, 0.2) clear; L5 (0.12, 0.42,
    0.22) cloudy (QA 8); L7 (0.1, 0.4, 0.2) clear; L7 (0.2, 0.5, 0.1) clear.
    Clear scenes 3 (n_l5 1, n_l7 2). NBR per clear scene 0.333333, 0.333333,
    0.666667: median 0.333333. NDVI 0.594457, 0.594457 and, for the third
    (red' 0.18704, nir' 0.4643), 0.27726 / 0.65134 = 0.425676: median 0.594457.
  Point P, summer 2013, two L8 scenes with NBR 0.2 and 0.4 (an even count):
    lower middle 0.2, upper middle 0.4, mean 0.3. A Landsat 7 scene in 2013 is
    not used.
  Compare: identical tables give no mismatch; a stored NBR off by 1e-5 is one
    mismatch, off by 1e-7 is none (tolerance 1e-6); a clear count off by one is
    a mismatch whatever the values. The convention chosen is the one with no
    value mismatch on even-count point-summers.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import scene_integrity as si  # noqa: E402


def scenes():
    rows = [("P", 2010, "L5", 0.10, 0.40, 0.20, 0), ("P", 2010, "L5", 0.12, 0.42, 0.22, 8),
            ("P", 2010, "L7", 0.10, 0.40, 0.20, 0), ("P", 2010, "L7", 0.20, 0.50, 0.10, 0),
            ("P", 2013, "L8", 0.10, 0.30, 0.20, 0), ("P", 2013, "L8", 0.10, 0.70, 0.30, 0),
            ("P", 2013, "L7", 0.10, 0.40, 0.20, 0)]
    return pd.DataFrame(rows, columns=["point_id", "summer", "satellite", "red", "nir", "swir2", "qa_pixel"])


def test_stored_satellites_by_summer():
    assert si.stored_satellites(2011) == ("L5", "L7") and si.stored_satellites(2012) == ("L7",)
    assert si.stored_satellites(2013) == ("L8",) and si.stored_satellites(2022) == ("L8", "L9")


def test_adjustment_and_indices_by_hand():
    assert si.ols_adjust(0.1, 0.4) == (pytest.approx(0.09657), pytest.approx(0.37968))
    ndvi, nbr = si.scene_indices(0.1, 0.4, 0.2, "L7")
    assert ndvi == pytest.approx(0.594457, abs=1e-6) and nbr == pytest.approx(1 / 3)
    ndvi8, nbr8 = si.scene_indices(0.1, 0.4, 0.2, "L8")
    assert ndvi8 == pytest.approx(0.6) and nbr8 == pytest.approx(1 / 3)


def test_rebuild_counts_and_medians_by_hand():
    r = si.rebuild(scenes(), convention="lower").set_index(["point_id", "summer"])
    row = r.loc[("P", 2010)]
    assert (row["clear_scenes"], row["n_l5"], row["n_l7"], row["n_l8"], row["n_l9"]) == (3, 1, 2, 0, 0)
    assert row["nbr"] == pytest.approx(1 / 3) and row["ndvi"] == pytest.approx(0.594457, abs=1e-6)
    even = r.loc[("P", 2013)]
    assert (even["clear_scenes"], even["n_l8"], even["n_l7"]) == (2, 2, 0)
    assert even["nbr"] == pytest.approx(0.2)
    assert si.rebuild(scenes(), "upper").set_index(["point_id", "summer"]).loc[("P", 2013), "nbr"] == pytest.approx(0.4)
    assert si.rebuild(scenes(), "mean").set_index(["point_id", "summer"]).loc[("P", 2013), "nbr"] == pytest.approx(0.3)


def test_negative_band_scene_leaves_nbr_and_counts_but_not_ndvi():
    # Earth Engine's normalizedDifference masks a negative input: the second
    # scene (nir -0.01) is out of NBR and the clear count, in the NDVI median:
    # NBR 0.1 / 0.5 = 0.2 from one scene; NDVI (0.5 + (-0.11 / 0.09)) / 2 = -0.361111.
    scenes = pd.DataFrame([("P", 2013, "L8", 0.10, 0.30, 0.20, 0), ("P", 2013, "L8", 0.10, -0.01, 0.20, 0)],
                          columns=["point_id", "summer", "satellite", "red", "nir", "swir2", "qa_pixel"])
    r = si.rebuild(scenes, "mean").set_index(["point_id", "summer"]).loc[("P", 2013)]
    assert (r["clear_scenes"], r["n_l8"]) == (1, 1)
    assert r["nbr"] == pytest.approx(0.2) and r["ndvi"] == pytest.approx(-0.361111, abs=1e-6)


def test_compare_and_convention_choice():
    rebuilt = si.rebuild(scenes(), "mean")
    stored = rebuilt.rename(columns={"clear_scenes": "clear_scenes"}).copy()
    assert len(si.compare(rebuilt, stored)) == 0
    off = stored.copy()
    off.loc[off["summer"] == 2010, "nbr"] += 1e-5
    assert len(si.compare(rebuilt, off)) == 1
    tiny = stored.copy()
    tiny.loc[tiny["summer"] == 2010, "nbr"] += 1e-7
    assert len(si.compare(rebuilt, tiny)) == 0
    count_off = stored.copy()
    count_off.loc[count_off["summer"] == 2010, "clear_scenes"] = 2
    assert len(si.compare(rebuilt, count_off)) == 1
    by_convention = {c: si.rebuild(scenes(), c) for c in ("lower", "upper", "mean")}
    assert si.choose_convention(by_convention, stored) == ["mean"]
