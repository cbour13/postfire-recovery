"""H4 weight wiring (analysis/h4.H4Data.build; fixes after the review of the
first analysis).

Sample: older fires, severity 3 and 4, status recovered_by_15,
not_recovered_by_15 or spans_15. Weight = area x the censoring weight at the
settling summer:
  counted recovered:     the observed summer after recovery_upper, the
                         summer that confirmed the recovery, in both runs
                         (changed by design: the lower-bound run used the
                         summer after recovery_lower)
  counted not recovered: 15 if 15 was observed and below the fire's 11-15
                         threshold, else the next observed summer after 15

Hand-worked toy (observed every year 1-20 unless noted; C = 1 unless noted):
  P0 forest F1, sev 4, recovered_by_15, R = 10; C(11) = 2, area 1
       both runs: y 1, settle 11, w 2
  P1 forest F1, sev 3, spans_15, E = 14, R = 16 (14 and 15 gaps);
       C(16) = 5, C(17) = 3, area 1
       upper: y 0, 15 not observed -> next after 15 = 16, w 5
       lower: y 1, the summer after R = 16 -> 17, w 3
  P2 shrub S1, sev 4, not_recovered_by_15, RI(15) 0.5 < tau 0.7;
       C(15) = 4, area 2: y 0, settle 15, w 8
  P3 shrub S1, sev 3, not_recovered_by_15 (recovers at 18), RI(15) 0.8 >= 0.7;
       C(16) = 1.5, area 2: y 0, settle 16, w 3
  P4 forest F1, sev 4, censored_before_15: left out
  P5 forest F1, sev 2, recovered_by_15: left out (severity)
  P6 recent forest F2, sev 4, too_recent: left out
  Shares: upper forest 2/7, shrubland 0, difference 2/7;
          lower forest (2 + 3)/5 = 1, shrubland 0, difference 1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import h4  # noqa: E402


class ToyPoints:
    def __init__(self):
        T = 20
        years = list(range(1, T + 1))
        obs = {0: years, 1: [t for t in years if t not in (14, 15)], 2: years, 3: years,
               4: [1, 2, 3], 5: years, 6: [1, 2, 3, 4, 5, 6]}
        self.n = 7
        self.obs_code = np.concatenate([[k] * len(v) for k, v in obs.items()])
        self.obs_year = np.concatenate([v for v in obs.values()])
        self.obs_ri = np.full(len(self.obs_year), 0.9)
        self.obs_ri[(self.obs_code == 2) & (self.obs_year == 15)] = 0.5
        self.obs_ri[(self.obs_code == 3) & (self.obs_year == 15)] = 0.8
        self.older = np.array([True] * 6 + [False])
        self.severity = np.array([4, 3, 4, 3, 4, 2, 4])
        self.area = np.array([1, 1, 2, 2, 1, 1, 1], dtype=float)
        self.df = pd.DataFrame({"veg_group": ["forest", "forest", "shrubland", "shrubland",
                                              "forest", "forest", "forest"],
                                "event_id": ["F1", "F1", "S1", "S1", "F1", "F1", "F2"]})
        C = np.ones((self.n, T))
        C[0, 10] = 2.0
        C[1, 15], C[1, 16] = 5.0, 3.0
        C[2, 14] = 4.0
        C[3, 15] = 1.5
        self.C = C

    def ri_at(self, year):
        out = np.full(self.n, np.nan)
        hit = self.obs_year == year
        out[self.obs_code[hit]] = self.obs_ri[hit]
        return out


def toy_inputs():
    pts = ToyPoints()
    out = {"year15_status": np.array(["recovered_by_15", "spans_15", "not_recovered_by_15",
                                      "not_recovered_by_15", "censored_before_15",
                                      "recovered_by_15", "too_recent"], dtype=object),
           "recovery_upper": np.array([10, 16, 0, 18, 0, 8, 3]),
           "recovery_lower": np.array([10, 14, 0, 18, 0, 8, 3]),
           "copies": np.ones(7)}
    thresholds = pd.DataFrame({"event_id": ["F1", "S1", "F2"], "idx": "nbr", "bin": "11-15",
                               "tau_pooled": [0.9, 0.7, 0.9]})
    return pts, out, thresholds


@pytest.mark.parametrize("bound,y,w,settle,diff", [
    ("upper", [1, 0, 0, 0], [2, 5, 8, 3], [11, 16, 15, 16], 2 / 7),
    ("lower", [1, 1, 0, 0], [2, 3, 8, 3], [11, 17, 15, 16], 1.0)])
def test_h4_weights_by_hand(bound, y, w, settle, diff):
    pts, out, thresholds = toy_inputs()
    d = h4.H4Data(pts).build(out, thresholds, pts.C, bound)
    assert d["code"].tolist() == [0, 1, 2, 3]
    assert d["y"].tolist() == y
    assert d["w"].tolist() == pytest.approx(w)
    assert d["settle"].tolist() == settle
    assert d["forest"].tolist() == [1, 1, 0, 0]
    assert h4.share_difference(d["y"], d["w"], d["forest"]) == pytest.approx(diff)


def test_h4_weights_count_copies():
    pts, out, thresholds = toy_inputs()
    out["copies"] = np.array([2, 1, 1, 1, 1, 1, 1], dtype=float)
    d = h4.H4Data(pts).build(out, thresholds, pts.C, "upper")
    assert d["w"].tolist() == pytest.approx([4, 5, 8, 3])


def test_h4_rejects_a_settling_summer_without_weight():
    pts, out, thresholds = toy_inputs()
    pts.C[2, 14] = 0.0
    with pytest.raises(ValueError):
        h4.H4Data(pts).build(out, thresholds, pts.C, "upper")
