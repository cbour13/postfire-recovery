"""Land ownership of each sample point (added after the review of the built
data).

extract/point_ownership.py joins every point to the CAL FIRE public land
ownership layer (EPSG:3857, reprojected to California Albers as when the
points were sampled) and groups Own_Group into four owner groups; a point
outside the layer is private. Staging carries owner_group and
is_forest_service, and the private-land rule of the point sampling drops a
forest-fire point outside the public layer (drop_reason private_forest).
Non-profit conservancy land is in the layer, so the point sampling kept it; it
stays kept here although its owner_group is private.
"""
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon

from helpers import insert, new_db, run_staging, summer_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extract"))
from point_ownership import join_ownership, owner_group  # noqa: E402


@pytest.mark.parametrize("own_group, expected", [
    ("US Forest Service", "forest_service"),
    ("US Bureau of Land Management", "other_federal"),
    ("US National Park Service", "other_federal"),
    ("US Bureau of Reclamation", "other_federal"),
    ("US Fish and Wildlife Service", "other_federal"),
    ("US Department of Defense", "other_federal"),
    ("Other Federal Lands", "other_federal"),
    ("US Bureau of Indian Affairs / Tribal", "other_federal"),
    ("CA Dept. of Parks and Recreation", "state_local"),
    ("CA Dept. of Fish and Wildlife", "state_local"),
    ("Other State Lands", "state_local"),
    ("CA Dept. of Forestry and Fire Protection", "state_local"),
    ("Local Government", "state_local"),
    ("Non-Profit Conservancies and Trusts", "private"),
    (None, "private"),                       # outside the layer
])
def test_owner_group(own_group, expected):
    assert owner_group(own_group) == expected


def test_unknown_owner_group_stops():
    with pytest.raises(ValueError):
        owner_group("Some New Agency")


def square(x0, y0, size):
    return Polygon([(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)])


def layer_3857(records):
    """An ownership layer built in California Albers (metres) and saved in Web
    Mercator, as the real file is."""
    rows = [{"Own_Agency": a, "Own_Level": lv, "Own_Group": g, "geometry": geom}
            for a, lv, g, geom in records]
    return gpd.GeoDataFrame(rows, crs="EPSG:3310").to_crs("EPSG:3857")


def points_3310(xy):
    return gpd.GeoDataFrame({"point_id": list(xy)},
                            geometry=[Point(x, y) for x, y in xy.values()], crs="EPSG:3310")


# Near Sacramento in California Albers. The bowtie is invalid (its edges
# cross at (X - 1000, Y + 50)); repaired, it keeps both triangles.
X, Y = -200_000, 50_000
BOWTIE = Polygon([(X - 1100, Y), (X - 1100, Y + 100), (X - 900, Y), (X - 900, Y + 100)])
LAYER = [
    ("USFS", "Federal", "US Forest Service", square(X, Y, 1000)),
    ("Sierra Land Trust", "Non Profit", "Non-Profit Conservancies and Trusts",
     square(X + 2000, Y, 1000)),
    ("County Park", "County", "Local Government", BOWTIE),
]


def test_join_reprojects_and_labels_each_point():
    pts = points_3310({"in_usfs": (X + 500, Y + 500), "in_trust": (X + 2500, Y + 500),
                       "outside": (X + 1500, Y + 500), "in_bowtie": (X - 1080, Y + 50)})
    out = join_ownership(pts, layer_3857(LAYER)).set_index("point_id")
    assert list(out.reset_index().columns) == ["point_id", "owner_agency", "owner_level",
                                               "owner_group_raw", "owner_group"]
    assert tuple(out.loc["in_usfs"]) == ("USFS", "Federal", "US Forest Service", "forest_service")
    assert out.loc["in_trust", "owner_group"] == "private"
    assert out.loc["outside", "owner_group"] == "private"
    assert out.loc["outside"].iloc[:3].isna().all()
    assert out.loc["in_bowtie", "owner_group"] == "state_local"
    assert sorted(out.index) == ["in_bowtie", "in_trust", "in_usfs", "outside"]


def test_point_in_two_polygons_stops():
    overlapping = LAYER + [("BLM", "Federal", "US Bureau of Land Management", square(X, Y, 600))]
    with pytest.raises(ValueError):
        join_ownership(points_3310({"both": (X + 300, Y + 300)}), layer_3857(overlapping))


# Staging: owner_group and is_forest_service, and the private_forest drop.
IGNITION = date(2010, 7, 15)
WINDOW = range(2004, 2010)      # years -6 to -1, all clean

NONPROFIT = "Non-Profit Conservancies and Trusts"

# point_id -> (fire veg_group, is_control, nlcd_class, owner_group_raw, owner_group);
# owner_group_raw None means outside the layer.
STAGING_CASES = {
    "FOREST_USFS": ("forest", False, 42, "US Forest Service", "forest_service"),
    "FOREST_PRIVATE": ("forest", False, 42, None, "private"),
    "FOREST_PRIVATE_CTRL": ("forest", True, 42, None, "private"),
    "FOREST_PRIVATE_DEVELOPED": ("forest", False, 22, None, "private"),
    "FOREST_NONPROFIT": ("forest", False, 42, NONPROFIT, "private"),
    "SHRUB_PRIVATE": ("shrubland", False, 52, None, "private"),
    "SHRUB_STATE": ("shrubland", True, 52, "Local Government", "state_local"),
}


@pytest.fixture(scope="module")
def db():
    con = new_db()
    for point_id, (veg, is_control, nlcd, group_raw, group) in STAGING_CASES.items():
        insert(con, "raw_points", [{"point_id": point_id, "event_id": "F1", "veg_group": veg,
                                    "ignition_date": IGNITION, "is_control": is_control,
                                    "severity_class": None if is_control else 3,
                                    "nlcd_class": nlcd}])
        insert(con, "raw_point_ownership", [{"point_id": point_id, "owner_group_raw": group_raw,
                                             "owner_group": group}])
        insert(con, "raw_point_summer", summer_rows(point_id, WINDOW))
    run_staging(con, "stg_points", "stg_point_summer", "stg_point_screen")
    yield con
    con.close()


@pytest.mark.parametrize("point_id, group, is_fs", [
    ("FOREST_USFS", "forest_service", True),
    ("FOREST_PRIVATE", "private", False),
    ("SHRUB_STATE", "state_local", False),
])
def test_staging_carries_owner_group(db, point_id, group, is_fs):
    got = db.execute("SELECT owner_group, is_forest_service FROM stg_points WHERE point_id = ?",
                     [point_id]).fetchone()
    assert got == (group, is_fs)


@pytest.mark.parametrize("point_id, keep, reason", [
    ("FOREST_USFS", True, None),
    ("FOREST_PRIVATE", False, "private_forest"),
    ("FOREST_PRIVATE_CTRL", False, "private_forest"),       # controls too
    ("FOREST_PRIVATE_DEVELOPED", False, "private_forest"),  # the sampling rule is checked first
    ("FOREST_NONPROFIT", True, None),                       # in the layer: the sampling kept it
    ("SHRUB_PRIVATE", True, None),                          # shrubland fires keep private land
    ("SHRUB_STATE", True, None),
])
def test_private_land_dropped_in_forest_fires_only(db, point_id, keep, reason):
    got = db.execute("SELECT keep, drop_reason FROM stg_point_screen WHERE point_id = ?",
                     [point_id]).fetchone()
    assert got == (keep, reason)
