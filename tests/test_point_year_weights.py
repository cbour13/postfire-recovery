"""The point-year weight matrix (analysis/points4c.Points) on a toy
warehouse built in memory.

W[i, t - 1] = area weight x censoring weight of point i at year t, 0 where
summer t is not natural (the censoring weights have no row there). The
number of columns is the last post-fire year of any kept burned point
(derived from the data; it was fixed at 24), controls not counted.

Toy: p1 area 2, summers 1-4 natural, 3 a gap (invalid); weights 1.0, 1.1,
1.2, 1.3. p2 area 0.5, summers 1-5, natural through 2 (reburned);
weights 0.9, 0.8. A control has summers to year 7.
  W = p1 (2.0, 2.2, 2.4, 2.6, 0), p2 (0.45, 0.4, 0, 0, 0); 5 columns.
  last observed: p1 4, p2 2; last natural: p1 4, p2 2.
A censoring weight beyond the last year is an error.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from points4c import Points  # noqa: E402


@pytest.fixture()
def con():
    c = duckdb.connect()
    rec = pd.DataFrame({"point_id": ["p1", "p2"], "event_id": "F", "fire_name": "F",
                        "cluster_id": "C", "fire_group": "older", "veg_group": "forest",
                        "severity_class": [4, 2], "area_weight": [2.0, 0.5],
                        "park_or_wilderness": False})
    years = pd.DataFrame(
        [("p1", False, t, t != 3, True, 0.5) for t in range(1, 5)]
        + [("p2", False, t, True, t <= 2, 0.6) for t in range(1, 6)]
        + [("c1", True, t, True, True, 1.0) for t in range(1, 8)],
        columns=["point_id", "is_control", "rel_year", "valid", "is_natural", "ri_nbr"])
    c.register("rec_df", rec)
    c.register("year_df", years)
    c.execute("CREATE TABLE mart_point_recovery AS SELECT * FROM rec_df")
    c.execute("CREATE TABLE mart_point_year AS SELECT * FROM year_df")
    yield c
    c.close()


def ipcw_rows():
    return pd.DataFrame({"point_id": ["p1"] * 4 + ["p2"] * 2, "rel_year": [1, 2, 3, 4, 1, 2],
                         "weight": [1.0, 1.1, 1.2, 1.3, 0.9, 0.8]})


def test_weight_matrix_by_hand(con):
    pts = Points(con, ipcw=ipcw_rows())
    assert pts.max_year == 5
    np.testing.assert_allclose(pts.W, [[2.0, 2.2, 2.4, 2.6, 0], [0.45, 0.4, 0, 0, 0]])
    np.testing.assert_allclose(pts.ipcw, [[1.0, 1.1, 1.2, 1.3, 0], [0.9, 0.8, 0, 0, 0]])
    assert pts.last_observed.tolist() == [4, 2]
    assert pts.last_natural.tolist() == [4, 2]
    assert pts.obs_year.tolist() == [1, 2, 4, 1, 2]


def test_weight_beyond_the_last_year_is_an_error(con):
    rows = pd.concat([ipcw_rows(), pd.DataFrame({"point_id": ["p1"], "rel_year": [6],
                                                 "weight": [1.0]})])
    with pytest.raises(ValueError):
        Points(con, ipcw=rows)
