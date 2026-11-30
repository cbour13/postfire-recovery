"""LandTrendr cross-check pieces (analysis/landtrendr.py; one of the robustness
checks of the first analysis).

1. Fire pick: 2 forest and 1 shrubland fire from the older fires, drawn with
   seed 42 from each group's event_ids in sorted order; the same call gives
   the same fires whatever the row order.
2. Y2R80: the first post-fire year whose fitted NBR is at or above 80% of the
   mean fitted NBR over years -3 to -1. Toy:
     A: pre 0.5, 0.5, 0.5 (target 0.4); post 0.1, 0.3, 0.4 -> year 3
     B: pre 0.5, 0.6, 0.7 (mean 0.6, target 0.48); post 0.2, 0.47, 0.479 -> never
     C: pre 0.1, -0.1, -0.3 (mean -0.1 <= 0) -> undefined
     D: pre 0.4, 0.4, 0.4 (target 0.32); post 0.35 at year 1 -> year 1
3. Agreement. Points recovered under both (ours, LandTrendr):
   (1, 2), (2, 1), (3, 4), (4, 3), (18, 9). Ranks of LandTrendr's years:
   2, 1, 4, 3, 5, so d = -1, 1, -1, 1, 0 and Spearman = 1 - 6 x 4 / (5 x 24)
   = 0.8. Differences (LandTrendr - ours): 1, -1, 1, -1, -9, median -1.
   Status by 15 (ours from year15_status; LandTrendr: year <= 15): points 1-4
   both recovered, point 5 ours not (18) but LandTrendr yes (9), point 6
   neither; point 7 (censored before 15) is left out. Agreement 5 of 6.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import landtrendr as lt  # noqa: E402


def test_pick_two_forest_one_shrubland_from_older_fires():
    fires = pd.DataFrame({
        "event_id": [f"F{i}" for i in range(6)] + [f"S{i}" for i in range(5)] + ["R1", "R2"],
        "fire_name": [f"forest {i}" for i in range(6)] + [f"shrub {i}" for i in range(5)]
                     + ["recent 1", "recent 2"],
        "veg_group": ["forest"] * 6 + ["shrubland"] * 5 + ["forest", "shrubland"],
        "fire_group": ["older"] * 11 + ["recent", "recent"],
    })
    picked = lt.pick_fires(fires, seed=42)
    assert len(picked) == 3
    assert (picked["fire_group"] == "older").all()
    assert picked["veg_group"].tolist() == ["forest", "forest", "shrubland"]
    assert picked["event_id"].is_unique
    again = lt.pick_fires(fires.sample(frac=1, random_state=3), seed=42)
    assert again["event_id"].tolist() == picked["event_id"].tolist()


def test_y2r80_known_answers():
    rows = []
    series = {
        "A": ([0.5, 0.5, 0.5], [0.1, 0.3, 0.4]),
        "B": ([0.5, 0.6, 0.7], [0.2, 0.47, 0.479]),
        "C": ([0.1, -0.1, -0.3], [0.2, 0.3, 0.4]),
        "D": ([0.4, 0.4, 0.4], [0.35, 0.2, 0.1]),
    }
    for pid, (pre, post) in series.items():
        for t, v in zip((-3, -2, -1), pre):
            rows.append({"point_id": pid, "rel_year": t, "fitted": v})
        for t, v in zip((1, 2, 3), post):
            rows.append({"point_id": pid, "rel_year": t, "fitted": v})
    out = lt.y2r80(pd.DataFrame(rows)).set_index("point_id")
    assert out.loc["A", "y2r80"] == 3
    assert np.isnan(out.loc["B", "y2r80"])
    assert out.loc["B", "pre_fitted"] == pytest.approx(0.6)
    assert np.isnan(out.loc["C", "y2r80"])
    assert not out.loc["C", "defined"]
    assert out.loc[["A", "B", "D"], "defined"].all()
    assert out.loc["D", "y2r80"] == 1


def test_agreement_known_answers():
    df = pd.DataFrame({
        "ours_year": [1, 2, 3, 4, 18, np.nan, np.nan],
        "lt_year": [2, 1, 4, 3, 9, np.nan, 5],
        "ours_status15": ["recovered_by_15"] * 4 + ["not_recovered_by_15"] * 2
                         + ["censored_before_15"],
    })
    a = lt.agreement(df)
    assert a["n_both_recovered"] == 5
    assert a["spearman"] == pytest.approx(0.8)
    assert a["median_diff"] == pytest.approx(-1.0)
    assert a["n_status"] == 6
    assert a["status_agreement"] == pytest.approx(5 / 6)
    assert a["both_recovered_by_15"] == 4
    assert a["neither_recovered_by_15"] == 1
    assert a["only_landtrendr_by_15"] == 1
    assert a["only_ours_by_15"] == 0
