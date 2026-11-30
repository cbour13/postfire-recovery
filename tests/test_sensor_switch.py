"""Sensor-switch check (analysis/sensor_switch.py; robustness check f).

1. Consecutive yearly changes: a point observed in 2011, 2012, 2013, 2015 and
   2016 gives changes for 2012, 2013 (the Landsat 7 -> 8 step, switch = 1)
   and 2016; 2015 has no observed summer the year before and gives none.
2. The jump regression recovers a known step: changes built exactly as
   0.1 x switch + a years-since-fire effect + a fire effect (no noise) give
   a switch coefficient of 0.1.
3. Era indicator for the hazard model: a fire whose year-1 summer is 2010
   has rel_year 3 in 2012 (Landsat 5/7 era, 0) and rel_year 4 in 2013
   (Landsat 8/9, 1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import sensor_switch as ss  # noqa: E402


def test_consecutive_changes():
    obs = pd.DataFrame({"point_id": "p", "event_id": "F",
                        "summer_year": [2011, 2012, 2013, 2015, 2016],
                        "rel_year": [2, 3, 4, 6, 7], "ri": [0.5, 0.6, 0.9, 0.7, 0.75]})
    ch = ss.consecutive_changes(obs)
    assert ch["summer_year"].tolist() == [2012, 2013, 2016]
    assert ch["change"].tolist() == pytest.approx([0.1, 0.3, 0.05])
    assert ch["switch"].tolist() == [0, 1, 0]
    assert ch["rel_year"].tolist() == [3, 4, 7]


def test_jump_regression_recovers_a_known_step():
    rows = []
    year_effect = {2: 0.20, 3: 0.10, 4: 0.05, 5: 0.02, 6: 0.0}
    fire_effect = {"A": 0.0, "B": -0.03, "C": 0.04}
    first = {"A": 2008, "B": 2009, "C": 2010}       # year-1 summers
    for fire, y1 in first.items():
        for k in range(3):
            for rel in range(2, 7):
                summer = y1 + rel - 1
                switch = int(summer == 2013)
                rows.append({"point_id": f"{fire}{k}", "event_id": fire, "cluster_id": fire,
                             "rel_year": rel, "summer_year": summer, "switch": switch,
                             "w": 1.0 + k,
                             "change": 0.1 * switch + year_effect[rel] + fire_effect[fire]})
    out = ss.jump_test(pd.DataFrame(rows), n_draws=9)
    assert out["switch"] == pytest.approx(0.1, abs=1e-12)


def test_era_indicator():
    rows = pd.DataFrame({"event_id": ["F", "F", "G"], "rel_year": [3, 4, 1]})
    first = pd.Series({"F": 2010, "G": 2018})
    assert ss.era_l8(rows, first).tolist() == [0, 1, 1]
