"""analysis/correction_comparison.py: means by sensor era, vegetation group
and side under each correction. Hand-worked: two Landsat 5/7 forest control
summers with nbr_raw 0.30 and 0.40, the index line (the main NBR) 0.32 and
0.42 and the band lines' NBR 0.31 and 0.43 give means 0.35, 0.37 and 0.37, so
the main NBR is 0.02 above the raw mean and the band lines 0.0 above the
index line; NDVI stored 0.5 and 0.6 against the band lines' 0.45 and 0.65
(the main NDVI) give 0.55 against 0.55, a difference of 0.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import correction_comparison as cmp  # noqa: E402


def test_era_group_means_by_hand():
    summers = pd.DataFrame({"sensor_era": ["L5/L7"] * 2, "veg_group": ["forest"] * 2, "is_control": [True] * 2,
                            "nbr_raw": [0.30, 0.40], "nbr_indexmap": [0.32, 0.42], "nbr_bandmap": [0.31, 0.43],
                            "nbr": [0.32, 0.42], "ndvi_stored": [0.5, 0.6], "ndvi_bandmap": [0.45, 0.65],
                            "ndvi": [0.45, 0.65]})
    out = cmp.era_group_means(summers).iloc[0]
    assert out["n"] == 2
    assert (out["nbr_raw"], out["nbr"], out["nbr_bandmap"]) == pytest.approx((0.35, 0.37, 0.37))
    assert out["main_minus_raw_nbr"] == pytest.approx(0.02) and out["bandmap_minus_indexmap_nbr"] == pytest.approx(0.0)
    assert out["main_minus_stored_ndvi"] == pytest.approx(0.0)
