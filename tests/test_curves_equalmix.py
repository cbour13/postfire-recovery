"""Older vs recent curves standardized to the plain average of the two fire
groups' severity mixes (analysis/curves_equalmix.py; Part 4C step 0b).

Each fire group's mix: its area-weighted severity shares (fires weighted by
their bootstrap copies). Target: the two groups' shares averaged with equal
weight. Factor for a point: target share of its class / its group's share.

Hand-worked, one vegetation panel, severity area sums per fire:
  f1 (older) (1, 1, 1, 1), f3 (older) (2, 0, 1, 1), f2 (recent) (1, 2, 3, 4)
  copies 1, 1, 1:
    older (3, 1, 2, 2) / 8 = (3/8, 1/8, 1/4, 1/4); recent (1/10, 2/10, 3/10, 4/10)
    target = (19/80, 13/80, 11/40, 13/40)
    older factors (19/30, 13/10, 11/10, 13/10); recent (19/8, 13/16, 11/12, 13/16)
  copies f3 = 2:
    older (5, 1, 3, 3) / 12; target sev 1 = (5/12 + 1/10) / 2 = 31/120
    older factor sev 1 = (31/120) / (5/12) = 0.62; sev 2 = ((1/12 + 2/10)/2) / (1/12) = 1.7
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "sql"))
import curves_equalmix as ce  # noqa: E402


def panel():
    area = pd.DataFrame([[1, 1, 1, 1], [2, 0, 1, 1], [1, 2, 3, 4]], index=["f1", "f3", "f2"],
                        columns=[1, 2, 3, 4], dtype=float)
    group = pd.Series({"f1": "older", "f3": "older", "f2": "recent"})
    return area, group


def test_equal_mix_factors_hand_answer():
    area, group = panel()
    f = ce.equal_mix_factors(area, group, pd.Series(1.0, index=area.index))
    assert f.loc["older"].tolist() == pytest.approx([19 / 30, 13 / 10, 11 / 10, 13 / 10])
    assert f.loc["recent"].tolist() == pytest.approx([19 / 8, 13 / 16, 11 / 12, 13 / 16])


def test_equal_mix_factors_count_copies():
    area, group = panel()
    f = ce.equal_mix_factors(area, group, pd.Series({"f1": 1.0, "f3": 2.0, "f2": 1.0}))
    assert f.loc["older", 1] == pytest.approx(0.62)
    assert f.loc["older", 2] == pytest.approx(1.7)


def test_reweighted_groups_share_the_target_mix():
    area, group = panel()
    f = ce.equal_mix_factors(area, group, pd.Series(1.0, index=area.index))
    by_group = area.groupby(group).sum()
    mixed = by_group * f
    shares = mixed.div(mixed.sum(axis=1), axis=0)
    assert shares.loc["older"].tolist() == pytest.approx(shares.loc["recent"].tolist())
