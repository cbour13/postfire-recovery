"""Robustness check j's six-summer baseline (analysis/robustness.py) is the
geometric mean of the corrected index over the valid pre-fire summers whose
original value is above 0: inclusion on the raw value, the value itself
corrected (plan brief v13, D8). Written before the code change.

Hand-worked: three valid summers with corrected NBR 0.5, 0.5 and 0.011 (raw
-0.01). On raw inclusion the third is left out and b6 = sqrt(0.5 x 0.5) = 0.5;
with inclusion on the corrected value it stays and
b6 = (0.5 x 0.5 x 0.011)^(1/3) = 0.00275^(1/3) = 0.140102 (0.140102^3 = 0.002750).
(The first draft of this file said 0.140058, a cube-root slip caught by the
test itself before anything was committed.)
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import robustness as rb  # noqa: E402


def pre():
    return pd.DataFrame({"point_id": ["p"] * 3, "rel_year": [-3, -2, -1], "valid": [True] * 3,
                         "nbr": [0.5, 0.5, 0.011], "nbr_raw": [0.4, 0.4, -0.01]})


def test_six_summer_baseline_includes_on_raw():
    b6 = rb.six_summer_baselines(pre(), "nbr").set_index("point_id")["b6"]
    assert b6["p"] == pytest.approx(0.5, abs=1e-12)


def test_six_summer_baseline_without_a_raw_column():
    b6 = rb.six_summer_baselines(pre().drop(columns="nbr_raw"), "nbr").set_index("point_id")["b6"]
    assert b6["p"] == pytest.approx(0.140102, abs=1e-6)


# ---- NDVI in check j (Christian's ruling of Nov 17, 2026, after the NDVI
# screens moved to the corrected NDVI): a pre-fire summer enters the
# six-summer NDVI baseline when its corrected NDVI is above 0; the stored NDVI
# no longer decides. NBR is unchanged: inclusion on nbr_raw. Written before
# the code.
# Hand-worked, three valid pre-fire summers at two kept points:
#   p  corrected NDVI 0.5, 0.5, -0.02 (stored 0.5, 0.5, 0.3): the third summer
#      is left out, b6 = sqrt(0.5 x 0.5) = 0.5.
#   q  corrected NDVI 0.5, 0.5, 0.4 (stored 0.5, 0.5, -0.01): all three stay,
#      b6 = (0.5 x 0.5 x 0.4)^(1/3) = 0.1^(1/3) = 0.464159 (0.464159^3 = 0.1).
#   NBR at both points: corrected 0.5, 0.5, 0.011 with raw 0.4, 0.4, -0.01:
#      the third summer is left out on the raw value, b6 = 0.5, as before.
#   A point that is not kept gives no row.

def test_check_j_reads_corrected_ndvi_and_raw_nbr():
    import duckdb
    con = duckdb.connect()
    con.execute("CREATE TABLE stg_point_summer (point_id VARCHAR, rel_year INTEGER, valid BOOLEAN, is_natural BOOLEAN, "
                "nbr DOUBLE, nbr_raw DOUBLE, ndvi DOUBLE, ndvi_stored DOUBLE)")
    con.execute("CREATE TABLE stg_point_screen (point_id VARCHAR, keep BOOLEAN, baseline_nbr DOUBLE, baseline_ndvi DOUBLE)")
    ndvi = {"p": ([0.5, 0.5, -0.02], [0.5, 0.5, 0.3]), "q": ([0.5, 0.5, 0.4], [0.5, 0.5, -0.01]),
            "dropped": ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])}
    for point, (corrected, stored) in ndvi.items():
        con.execute("INSERT INTO stg_point_screen VALUES (?, ?, 0.5, 0.5)", [point, point != "dropped"])
        for rel, nbr, raw, c, s in zip((-3, -2, -1), (0.5, 0.5, 0.011), (0.4, 0.4, -0.01), corrected, stored):
            con.execute("INSERT INTO stg_point_summer VALUES (?, ?, true, true, ?, ?, ?, ?)", [point, rel, nbr, raw, c, s])
    pre = rb.six_summer_pre_fire(con)
    assert set(pre["point_id"]) == {"p", "q"}
    assert "ndvi_raw" not in pre.columns and "ndvi_stored" not in pre.columns and "nbr_raw" in pre.columns
    b_ndvi = rb.six_summer_baselines(pre, "ndvi").set_index("point_id")["b6"]
    assert b_ndvi["p"] == pytest.approx(0.5, abs=1e-12) and b_ndvi["q"] == pytest.approx(0.464159, abs=1e-6)
    b_nbr = rb.six_summer_baselines(pre, "nbr").set_index("point_id")["b6"]
    assert b_nbr["p"] == pytest.approx(0.5, abs=1e-12) and b_nbr["q"] == pytest.approx(0.5, abs=1e-12)
