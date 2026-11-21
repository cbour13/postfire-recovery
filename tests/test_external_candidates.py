"""extract/external_candidates.py: the external test's eligible list and draw
(docs/external_test_spec.md, committed first). Written before the code.

Hand-worked:
  Land-cover type (extract/check_veg_types.label): evergreen 70%, other
    forest 5%, shrub 20%: forest 75% is the largest group and at least 50%,
    evergreen at least other forest, so conifer. Evergreen 30%, other forest
    40%, shrub 20%: forest 70%, woodland. Shrub 66%: chaparral. Forest 45%,
    shrub 40%: no group reaches 50%, mixed. Vegetation group: forest share
    50.0% is forest, 49.9% shrubland.
  Screens. A forest fire of 2008, forest 75%, developed 4%, high severity
    975 ha, full reburn 0.02, 6-year reburn 0.00, wholly in California,
    conifer: passes all. Then one change at a time: developed 10.1% fails
    the developed screen (10.0% passes); ignition 2001 fails the land-cover
    screen; high severity 99.9 ha fails, 100 ha passes; full reburn 0.51
    fails, 0.50 passes; 6-year reburn 0.11 fails, 0.10 passes; forest 59.9%
    fails the 60% screen; woodland fails the type screen; no severity pixels
    fails; 2 m2 outside California fails, 0.5 m2 passes; an MTBS ID
    beginning OR fails. A shrubland fire with shrub 64% passes the 60% and
    type screens; with shrub 58% (forest 30%) it fails the 60% screen and,
    still chaparral, passes the type screen.
  Rings. Two 1 km squares whose facing edges are 9 km apart: their 5 km
    areas overlap, so they touch. 11 km apart: they do not. Exactly 10 km
    apart: the two flat sides meet, which counts as touching.
  Order. Within a group the fires are sorted by MTBS ID before the
    permutation, so the order they arrive in does not matter; the groups
    take the generator in rule c's order. The first 5 are drawn and the rest
    are the replacements; a group of 3 gives all 3 and a shortfall of 2.
  Clusters. A and B touch, C is far from both: two clusters, {A, B} and {C}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import external_candidates as xc  # noqa: E402


def test_land_cover_type_and_group():
    assert xc.label({"pct_evergreen_forest": 70, "pct_other_forest": 5, "pct_shrub": 20, "pct_grass": 5}) == "conifer"
    assert xc.label({"pct_evergreen_forest": 30, "pct_other_forest": 40, "pct_shrub": 20, "pct_grass": 5}) == "woodland"
    assert xc.label({"pct_evergreen_forest": 10, "pct_other_forest": 4, "pct_shrub": 66, "pct_grass": 10}) == "chaparral"
    assert xc.label({"pct_evergreen_forest": 40, "pct_other_forest": 5, "pct_shrub": 40, "pct_grass": 10}) == "mixed"
    assert xc.veg_group(50.0) == "forest" and xc.veg_group(49.9) == "shrubland"


def _forest(**change):
    row = {"event_id": "CA1", "fire_group": "older", "ignition_date": "2008-06-21", "pct_evergreen_forest": 70.0,
           "pct_other_forest": 5.0, "pct_shrub": 20.0, "pct_grass": 2.0, "pct_developed": 4.0, "ha_sev1": 500.0,
           "ha_sev2": 800.0, "ha_sev3": 900.0, "ha_sev4": 975.0, "reburn_share_full": 0.02, "reburn_share_6yr": 0.0,
           "outside_california_m2": 0.0}
    row.update(change)
    return row


def failed(row):
    return [k for k, ok in xc.screens(row).items() if not ok]


def test_a_clean_forest_fire_passes_every_screen():
    assert failed(_forest()) == []


@pytest.mark.parametrize("change, screen", [
    ({"pct_developed": 10.1}, "developed_at_most_10"),
    ({"ignition_date": "2001-08-01"}, "not_2000_or_2001"),
    ({"ha_sev4": 99.9}, "high_severity_at_least_100_ha"),
    ({"reburn_share_full": 0.51}, "full_reburn_at_most_0.5"),
    ({"reburn_share_6yr": 0.11}, "reburn_6yr_at_most_0.1"),
    ({"pct_evergreen_forest": 54.9}, "dominant_cover_at_least_60"),
    ({"pct_evergreen_forest": 30.0, "pct_other_forest": 40.0}, "conifer_or_chaparral"),
    ({"ha_sev1": 0.0, "ha_sev2": 0.0, "ha_sev3": 0.0, "ha_sev4": 0.0}, "severity_pixels"),
    ({"outside_california_m2": 2.0}, "wildfire_wholly_in_california"),
    ({"event_id": "OR1"}, "wildfire_wholly_in_california"),
])
def test_each_screen_fails_alone(change, screen):
    assert screen in failed(_forest(**change))


def test_the_edges_pass():
    for change in ({"pct_developed": 10.0}, {"ha_sev4": 100.0}, {"reburn_share_full": 0.50}, {"reburn_share_6yr": 0.10},
                   {"outside_california_m2": 0.5}, {"pct_evergreen_forest": 55.0}):
        assert failed(_forest(**change)) == [], change


def test_shrubland_screens():
    shrub = _forest(pct_evergreen_forest=8.0, pct_other_forest=2.0, pct_shrub=64.0, pct_grass=20.0)
    assert xc.veg_group(10.0) == "shrubland" and failed(shrub) == []
    low = _forest(pct_evergreen_forest=25.0, pct_other_forest=5.0, pct_shrub=58.0, pct_grass=8.0)
    assert failed(low) == ["dominant_cover_at_least_60"]


def test_rings_touch_by_hand():
    a = shapely.box(0, 0, 1000, 1000)
    near, far, edge = (shapely.box(1000 + g, 0, 2000 + g, 1000) for g in (9000, 11000, 10000))
    assert xc.rings_touch(a, near) and not xc.rings_touch(a, far) and xc.rings_touch(a, edge)


def test_seeded_orders_sort_first_and_follow_rule_c():
    groups = {"shrubland-recent": ["CA9", "CA8"], "forest-older": ["CA3", "CA1", "CA2"],
              "forest-recent": ["CA5", "CA4"], "shrubland-older": ["CA7", "CA6", "CA0"]}
    got = xc.seeded_orders(groups, seed=20261121)
    rng = np.random.default_rng(20261121)
    want = {}
    for g in xc.GROUP_ORDER:
        ids = sorted(groups[g])
        want[g] = [ids[i] for i in rng.permutation(len(ids))]
    assert got == want
    shuffled = {k: list(reversed(v)) for k, v in reversed(list(groups.items()))}
    assert xc.seeded_orders(shuffled, seed=20261121) == want


def test_draw_takes_the_first_five_and_reports_a_shortfall():
    orders = {"forest-older": [f"CA{i}" for i in range(7)], "forest-recent": ["CA7", "CA8", "CA9"],
              "shrubland-older": [], "shrubland-recent": [f"CB{i}" for i in range(5)]}
    drawn, short = xc.draw(orders)
    assert drawn["forest-older"] == orders["forest-older"][:5] and drawn["forest-recent"] == ["CA7", "CA8", "CA9"]
    assert short == {"forest-older": 0, "forest-recent": 2, "shrubland-older": 5, "shrubland-recent": 0}


def test_clusters_by_touching_rings():
    shapes = {"A": shapely.box(0, 0, 1000, 1000), "B": shapely.box(9000, 0, 10000, 1000),
              "C": shapely.box(100000, 0, 101000, 1000)}
    assert xc.clusters(shapes) == {"A": "A", "B": "A", "C": "C"}
