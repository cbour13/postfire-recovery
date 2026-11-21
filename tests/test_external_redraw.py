"""extract/external_redraw.py and the era screens in extract/external_candidates.py
(docs/external_test_spec.md, amendment 1, committed first). Written before
the code.

Hand-worked:
  The recent recipe. A recent fire with mixed land cover (forest 40%, shrub
    45%), high severity 50 ha and 75% reburn within 6 years fails five
    written screens but passes the recipe: it is wholly in California and
    3% developed. Developed 10.1% fails the recipe and 10.0% passes; 2 m2
    outside California fails and 0.5 m2 passes; an MTBS ID beginning OR
    fails. An older fire with the same values fails, since older fires keep
    the written screens.
  Eligibility. Older fire O1 passes every written screen; O2 is 55% forest,
    so a forest fire that fails the 60% cover screen. Recent R1 is mixed but passes the recipe; R2
    is 12% developed; R3 passes the recipe but its 5 km area touches one of
    the 36; R4 is one of the 36. Eligible: O1 and R1.
  Placement by a point inside the fire. A U-shaped fire: the square 0 to 10
    by 0 to 10 less the notch 3 to 7 by 3 to 10. Area 100 - 28 = 72. Its
    centroid is at x = 5, y = (100 x 5 - 28 x 6.5) / 72 = 318 / 72 = 4.4167,
    inside the notch, outside the fire. With the fire as ecoregion "A" and
    the notch as ecoregion "B", the centroid would place it in B; the
    representative point lies inside the fire, in A.
"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import external_candidates as xc  # noqa: E402
import external_redraw as xr  # noqa: E402


def _fire(**change):
    row = {"event_id": "CA1", "fire_group": "recent", "ignition_date": "2018-07-21", "pct_evergreen_forest": 35.0,
           "pct_other_forest": 5.0, "pct_shrub": 45.0, "pct_grass": 10.0, "pct_developed": 3.0, "ha_sev1": 500.0,
           "ha_sev2": 800.0, "ha_sev3": 900.0, "ha_sev4": 50.0, "reburn_share_full": 0.75, "reburn_share_6yr": 0.75,
           "outside_california_m2": 0.0}
    row.update(change)
    return row


def failed(verdicts):
    return sorted(k for k, ok in verdicts.items() if not ok)


def test_recent_recipe_by_hand():
    assert xc.RECENT_SCREENS == ("wildfire_wholly_in_california", "developed_at_most_10")
    row = _fire()
    assert failed(xc.screens(row)) == ["conifer_or_chaparral", "dominant_cover_at_least_60", "full_reburn_at_most_0.5",
                                       "high_severity_at_least_100_ha", "reburn_6yr_at_most_0.1"]
    assert failed(xc.screens_by_era(row)) == []
    assert failed(xc.screens_by_era(_fire(pct_developed=10.1))) == ["developed_at_most_10"]
    assert failed(xc.screens_by_era(_fire(pct_developed=10.0))) == []
    assert failed(xc.screens_by_era(_fire(outside_california_m2=2.0))) == ["wildfire_wholly_in_california"]
    assert failed(xc.screens_by_era(_fire(outside_california_m2=0.5))) == []
    assert failed(xc.screens_by_era(_fire(event_id="OR1"))) == ["wildfire_wholly_in_california"]


def test_older_fires_keep_the_written_screens():
    row = _fire(fire_group="older", ignition_date="2008-07-21")
    assert xc.screens_by_era(row) == xc.screens(row)
    assert "dominant_cover_at_least_60" in failed(xc.screens_by_era(row))
    with pytest.raises(ValueError):
        xc.screens_by_era(_fire(fire_group="middle"))


def test_eligibility_by_hand():
    rows = [
        _fire(event_id="CAO1", fire_name="O1", fire_group="older", ignition_date="2008-07-21", pct_evergreen_forest=70.0,
              pct_other_forest=5.0, pct_shrub=20.0, pct_grass=2.0, ha_sev4=975.0, reburn_share_full=0.02,
              reburn_share_6yr=0.0),
        _fire(event_id="CAO2", fire_name="O2", fire_group="older", ignition_date="2008-07-21", pct_evergreen_forest=50.0,
              pct_other_forest=5.0, pct_shrub=40.0, pct_grass=2.0, ha_sev4=975.0, reburn_share_full=0.02,
              reburn_share_6yr=0.0),
        _fire(event_id="CAR1", fire_name="R1"),
        _fire(event_id="CAR2", fire_name="R2", pct_developed=12.0),
        _fire(event_id="CAR3", fire_name="R3"),
        _fire(event_id="CAR4", fire_name="R4"),
    ]
    pool = pd.DataFrame(rows)
    pool["is_one_of_the_36"] = pool["fire_name"] == "R4"
    pool["ring_touches_the_36"] = ["", "", "", "", "THOMAS", ""]
    out = xr.apply_screens(pool)
    assert out.loc[out["eligible"], "fire_name"].tolist() == ["O1", "R1"]
    assert out.set_index("fire_name").loc["O2", "failed_screens"] == "dominant_cover_at_least_60"
    assert out.set_index("fire_name").loc["R2", "failed_screens"] == "developed_at_most_10"
    assert out.set_index("fire_name").loc["R1", "screens_applied"] == "recent recipe (amendment 1)"
    assert out.set_index("fire_name").loc["O1", "screens_applied"] == "written screens"
    assert "dominant_cover_at_least_60" in out.set_index("fire_name").loc["R1", "written_screens_failed"]
    assert out.set_index("fire_name").loc["R3", "why_not"] == "5 km ring touches THOMAS"
    assert out.set_index("fire_name").loc["R4", "why_not"] == "one of the 36"
    assert list(out["group"]) == ["forest-older", "forest-older", "shrubland-recent", "shrubland-recent",
                                  "shrubland-recent", "shrubland-recent"]


def test_placement_by_a_point_inside_the_fire():
    fire = shapely.difference(shapely.box(0, 0, 10, 10), shapely.box(3, 3, 7, 10))
    assert fire.area == 72
    c = fire.centroid
    assert c.x == pytest.approx(5) and c.y == pytest.approx(318 / 72)
    assert not fire.contains(c)
    eco = gpd.GeoDataFrame({"US_L3CODE": ["A", "B"], "US_L3NAME": ["fire land", "notch"]},
                           geometry=[fire, shapely.box(3, 3, 7, 10)], crs="EPSG:3310")
    placed = xr.place({"CA1": fire}, eco)
    assert placed.loc["CA1", "l3_code"] == "A" and placed.loc["CA1", "l3_name"] == "fire land"


def test_the_three_ecoregions():
    assert xr.SHRUB_ECOREGIONS == ("6", "8", "85")
