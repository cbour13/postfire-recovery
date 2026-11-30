"""The rule that leaves control summers at or below 0 out of the log trend fit
is a level rule that decides inclusion, so it reads the original value
(nbr_raw), while the fit itself uses the corrected value (decision D8,
docs/deviations.md, and section 5.4 of the written plan for the second round
of analysis, kept outside the repository). Written before the code change.

Hand-worked: three controls of one fire, equal weights, mapped NBR 0.4 in
every summer except control C3 in 2008 (year -2), whose raw NBR is -0.01 and
mapped NBR 0.02 + 0.9 x -0.01 = 0.011.
  Inclusion on raw: that summer is left out (counted as 1 dropped); every
    remaining value is 0.4, so every summer effect is 0 and the trend is 1.
  Inclusion on the corrected value: it stays in, and 2008's effect is pulled
    down: the trend in 2008 is below 1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sql"))
from intermediate_models import fit_control_trends  # noqa: E402

REL = {2004: -6, 2005: -5, 2006: -4, 2007: -3, 2008: -2, 2009: -1, 2011: 1, 2012: 2}


def summers():
    rows = []
    for c in ("C1", "C2", "C3"):
        for year, rel in REL.items():
            raw = -0.01 if (c == "C3" and year == 2008) else 0.4
            rows.append({"point_id": c, "event_id": "F", "is_control": True, "summer_year": year,
                         "rel_year": rel, "nbr": 0.02 + 0.9 * raw, "nbr_raw": raw, "ndvi": 0.5,
                         "baseline_nbr": 0.38, "baseline_ndvi": 0.5})
    return pd.DataFrame(rows)


WEIGHTS = pd.DataFrame({"point_id": ["C1", "C2", "C3"], "weight": [1.0, 1.0, 1.0]})


def test_inclusion_on_raw_values_is_the_default():
    trends, dropped = fit_control_trends(summers(), WEIGHTS)
    d = dropped.set_index("idx")
    assert d.loc["nbr", "n_dropped_at_or_below_0"] == 1 and d.loc["nbr", "n_control_summers"] == 24
    assert d.loc["ndvi", "n_dropped_at_or_below_0"] == 0
    nbr = trends[trends["idx"] == "nbr"].set_index("summer_year")["trend"]
    assert nbr.to_numpy() == pytest.approx(np.ones(len(REL)), abs=1e-12)


def test_inclusion_on_corrected_values_keeps_the_summer():
    trends, dropped = fit_control_trends(summers(), WEIGHTS, inclusion={"nbr": "nbr", "ndvi": "ndvi"})
    assert dropped.set_index("idx").loc["nbr", "n_dropped_at_or_below_0"] == 0
    nbr = trends[trends["idx"] == "nbr"].set_index("summer_year")["trend"]
    assert nbr[2008] < 0.95 and nbr[2007] > 1.0


def test_frames_without_a_raw_column_fall_back_to_the_index():
    s = summers().drop(columns="nbr_raw")
    trends, dropped = fit_control_trends(s, WEIGHTS)
    assert dropped.set_index("idx").loc["nbr", "n_dropped_at_or_below_0"] == 0


# ---- NDVI (the later change of rule, the decision on entry B1): a control
# summer leaves the NDVI trend fit when its corrected NDVI is at or below 0;
# the stored NDVI no longer decides. Written before the code change.
# Hand-worked: NDVI 0.5 everywhere. Control C3 in 2008 has stored NDVI -0.01
# and corrected 0.5: it stays in the fit. Control C2 in 2007 has corrected NDVI
# -0.02 and stored 0.5: it is left out (1 dropped). Every remaining value is
# 0.5, so the NDVI trend is 1 in every summer.

def summers_with_stored_ndvi():
    s = summers()
    s["ndvi_stored"] = 0.5
    s.loc[(s["point_id"] == "C3") & (s["summer_year"] == 2008), "ndvi_stored"] = -0.01
    s.loc[(s["point_id"] == "C2") & (s["summer_year"] == 2007), "ndvi"] = -0.02
    return s


def test_ndvi_inclusion_reads_the_corrected_value_by_default():
    trends, dropped = fit_control_trends(summers_with_stored_ndvi(), WEIGHTS)
    d = dropped.set_index("idx")
    assert d.loc["ndvi", "n_dropped_at_or_below_0"] == 1 and d.loc["ndvi", "n_control_summers"] == 24
    ndvi = trends[trends["idx"] == "ndvi"].set_index("summer_year")["trend"]
    assert ndvi.to_numpy() == pytest.approx(np.ones(len(REL)), abs=1e-12)
    assert trends[(trends["idx"] == "ndvi") & (trends["summer_year"] == 2007)]["n_controls_in_year"].iloc[0] == 2
    assert trends[(trends["idx"] == "ndvi") & (trends["summer_year"] == 2008)]["n_controls_in_year"].iloc[0] == 3
