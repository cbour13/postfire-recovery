"""Point and fire labels: northness, severity labels, inference clusters."""
from datetime import date
import math

import pytest

from helpers import insert, new_db, run_staging


@pytest.fixture(scope="module")
def db():
    con = new_db()
    points = [
        # point_id, is_control, severity_class, slope_deg, aspect_deg
        ("NORTH", False, 1, 10, 0),
        ("EAST", False, 2, 10, 90),
        ("SOUTH", False, 3, 10, 180),
        ("FLAT", False, 4, 0, 0),
        ("CTRL", True, None, 10, 0),
    ]
    insert(con, "raw_points", [{"point_id": p, "event_id": "F1", "ignition_date": date(2010, 7, 15),
                                "is_control": c, "severity_class": s, "slope_deg": sl, "aspect_deg": a}
                               for p, c, s, sl, a in points])
    fires = ["CARR", "HIRZ", "DELTA", "APPLE", "EL DORADO", "THOMAS"]
    insert(con, "raw_fires_table", [{"event_id": f"E_{name}", "fire_name": name,
                                     "ignition_date": date(2018, 7, 23), "fire_group": "recent",
                                     "veg_group": "forest", "veg_type": "conifer"} for name in fires])
    run_staging(con, "stg_fires", "stg_points")
    yield con
    con.close()


def test_northness_is_cos_aspect_times_sin_slope(db):
    # Changed during the warehouse build: northness = cos(aspect) x sin(slope).
    north = dict(db.execute("SELECT point_id, northness FROM stg_points").fetchall())
    assert north["NORTH"] == pytest.approx(math.sin(math.radians(10)), abs=1e-12)
    assert north["EAST"] == pytest.approx(0.0, abs=1e-12)
    assert north["SOUTH"] == pytest.approx(-math.sin(math.radians(10)), abs=1e-12)


def test_flat_point_has_northness_0(db):
    # Decided with the northness rule: flat ground (slope_deg = 0) faces no
    # direction.
    north = db.execute("SELECT northness FROM stg_points WHERE point_id = 'FLAT'").fetchone()[0]
    assert north == 0.0


def test_severity_labels(db):
    labels = dict(db.execute("SELECT point_id, severity_label FROM stg_points").fetchall())
    assert labels == {"NORTH": "unburned to low", "EAST": "low", "SOUTH": "moderate",
                      "FLAT": "high", "CTRL": None}


def test_cluster_ids(db):
    clusters = dict(db.execute("SELECT fire_name, cluster_id FROM stg_fires").fetchall())
    assert clusters == {"CARR": "CARR_HIRZ_DELTA", "HIRZ": "CARR_HIRZ_DELTA",
                        "DELTA": "CARR_HIRZ_DELTA", "APPLE": "APPLE_ELDORADO",
                        "EL DORADO": "APPLE_ELDORADO", "THOMAS": "E_THOMAS"}


def test_fire_ignition_year(db):
    row = db.execute("SELECT ignition_date, ignition_year FROM stg_fires "
                     "WHERE fire_name = 'CARR'").fetchone()
    assert row == (date(2018, 7, 23), 2018)
