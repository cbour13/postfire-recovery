"""The Rambachan-Roth case builder (analysis/pretrend.honestdid_cases;
decided during the first analysis): coefficients m(t) - m(-1), pre-fire
years -6 to -2, then
  years 1, 3 and 5: groups all, forest, shrubland with post-fire years 1-6
  year 10: older fires only (panel groups older, forest_older,
           shrubland_older) with post-fire years 1-10
M grid: 0, 0.005, 0.01, 0.02, 0.05 plus 0.5, 1 and 2 times the case's
largest pre-fire second difference.

Toy means (every group): post-fire m(t) = 0.40 + 0.05 t, and pre-fire
m(-6..-1) = 1.00 except in the older groups, where it is 1.03, 1.01, 1.00,
1.02, 0.99, 1.00 and post-fire m(t) = 0.50 + 0.03 t (so a year-10 case
read from the wrong group would show). Relative to -1, the older groups'
pre-fire coefficients are 0.03, 0.01, 0, 0.02, -0.01 (and 0 at -1), whose
largest absolute second difference is 0.05 (worked in
tests/test_pretrend.py): grid 0, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1.
Flat pre-fire years give 0: the plain grid.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import pretrend  # noqa: E402

GROUPS = ["all", "forest", "shrubland", "older", "forest_older", "shrubland_older"]
OLDER_PRE = [1.03, 1.01, 1.00, 1.02, 0.99, 1.00]


def means():
    m = {}
    for g in GROUPS:
        older = g.endswith("older")
        for year, v in zip(pretrend.PRE_YEARS, OLDER_PRE if older else [1.0] * 6):
            m[pretrend.key(g, "ipcw", "nbr", year)] = v
        for t in pretrend.POST_YEARS:
            m[pretrend.key(g, "ipcw", "nbr", t)] = (0.50 + 0.03 * t) if older else (0.40 + 0.05 * t)
    return pd.Series(m)


def fake_result():
    est = means()
    rng = np.random.default_rng(1)
    draws = pd.DataFrame([est + rng.normal(scale=0.01, size=len(est)) for _ in range(40)])
    return SimpleNamespace(estimate=est, draws=draws)


@pytest.fixture(scope="module")
def cases():
    return pretrend.honestdid_cases(fake_result())


def test_case_list(cases):
    got = [(c["group"], c["panel_group"], c["year"]) for c in cases]
    assert got == [("all", "all", 1), ("all", "all", 3), ("all", "all", 5),
                   ("forest", "forest", 1), ("forest", "forest", 3), ("forest", "forest", 5),
                   ("shrubland", "shrubland", 1), ("shrubland", "shrubland", 3),
                   ("shrubland", "shrubland", 5),
                   ("all", "older", 10), ("forest", "forest_older", 10),
                   ("shrubland", "shrubland_older", 10)]


def test_year_10_reads_older_fires_only(cases):
    c = [c for c in cases if c["year"] == 10 and c["group"] == "all"][0]
    assert (c["num_pre"], c["num_post"], c["target"]) == (5, 10, 10)
    pre = [0.03, 0.01, 0.00, 0.02, -0.01]
    post = [0.50 + 0.03 * t - 1.00 for t in range(1, 11)]
    assert c["betahat"] == pytest.approx(pre + post)
    assert np.asarray(c["sigma"]).shape == (15, 15)


def test_years_1_3_5_read_post_years_1_to_6(cases):
    for c in [c for c in cases if c["year"] in (1, 3, 5)]:
        assert (c["num_pre"], c["num_post"]) == (5, 6)
        assert c["target"] == c["year"]
        assert c["betahat"] == pytest.approx([0.0] * 5 + [0.40 + 0.05 * t - 1.0 for t in range(1, 7)])
        assert np.asarray(c["sigma"]).shape == (11, 11)


def test_m_grid(cases):
    older = [c for c in cases if c["year"] == 10][0]
    assert older["largest_second_difference"] == pytest.approx(0.05)
    assert older["m_grid"] == pytest.approx([0, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1])
    flat = [c for c in cases if c["year"] == 1][0]
    assert flat["largest_second_difference"] == pytest.approx(0.0)
    assert flat["m_grid"] == pytest.approx([0, 0.005, 0.01, 0.02, 0.05])
