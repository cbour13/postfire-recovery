"""extract/scene_export.py (the amendment to the written plan for the second
round of analysis, kept outside the repository, section 4): every clear scene
of Landsat 5, 7, 8 and 9 at every sample point, with the bands after
the Collection 2 scale and offset, QA_PIXEL and the per-pixel sun and view
angles. Written before the code; nothing here calls Earth Engine.

Hand-worked:
  Satellite summers: Landsat 5 1995 to 2011, 7 1999 to 2023, 8 2013 to 2026,
    9 2022 to 2026. An older fire sampled from 1995 has 17 + 25 + 14 + 5 = 61
    (satellite, summer) requests; a recent fire sampled from 2010 has
    2 + 14 + 14 + 5 = 35.
  Clear rule, the original export's: QA_PIXEL bits 1 to 4 (dilated cloud,
    cirrus, cloud, cloud shadow) all zero. 0 is clear; 8 (cloud) is not; 32
    (snow only) is clear; 2, 4 and 16 are not.
  Scale and offset: DN 20,000 x 0.0000275 - 0.2 = 0.35.
  Angle bands are hundredths of a degree: 2,850 is 28.50 degrees. A scene
    whose mean solar zenith at the points disagrees with 90 minus the scene
    centre's SUN_ELEVATION by more than 1.5 degrees is flagged: 28.5 against
    90 - 61.5 = 28.5 passes; against 90 - 59.0 = 31.0 (2.5 off) is flagged.
  Resume: a request whose part file exists is skipped.
  Rows: two hand-made Earth Engine features become two rows with the point,
    the scene, the date 2013-06-27 from 1372291200000 ms, the bands and angles.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
import scene_export as se  # noqa: E402


def test_satellite_summers_and_request_counts():
    assert se.SUMMERS == {"L5": (1995, 2011), "L7": (1999, 2023), "L8": (2013, 2026), "L9": (2022, 2026)}
    older = se.fire_tasks(1995)
    recent = se.fire_tasks(2010)
    assert len(older) == 61 and len(recent) == 35
    assert ("L5", 1995) in older and ("L7", 2023) in older and ("L9", 2026) in older
    assert ("L5", 2009) not in recent and ("L5", 2010) in recent and ("L7", 2010) in recent
    assert all(1995 <= s <= 2026 for _, s in older)


@pytest.mark.parametrize("qa, clear", [(0, True), (8, False), (32, True), (2, False), (4, False), (16, False),
                                       (21824, True), (22280, False)])
def test_clear_rule_from_qa_bits(qa, clear):
    assert se.clear_from_qa(qa) is clear


def test_scale_offset_and_angle_units():
    assert se.scaled(20000) == pytest.approx(0.35)
    assert se.scaled(7273) == pytest.approx(0.0000075, abs=1e-12)
    assert se.angle_degrees(2850) == pytest.approx(28.5)


def test_angle_check_against_scene_centre():
    assert se.angle_check(2850, 61.5) == (pytest.approx(0.0), True)
    diff, ok = se.angle_check(2850, 59.0)
    assert diff == pytest.approx(2.5) and ok is False


def test_which_failures_are_retried():
    # A timeout or dropped connection is retried (an earlier run hung on a
    # request with no deadline); so are Earth Engine's temporary errors by
    # their wording; a real error is not.
    assert se.is_temporary(TimeoutError("read timed out")) is True
    assert se.is_temporary(ConnectionError("reset by peer")) is True
    assert se.is_temporary(Exception("Exceeded Earth Engine concurrency limit")) is True
    assert se.is_temporary(Exception("Computation timed out.")) is True
    assert se.is_temporary(Exception("Image.select: Band pattern 'SZA' did not match any bands")) is False
    assert se.REQUEST_DEADLINE_S == 600


def test_resume_skips_saved_parts(tmp_path):
    tasks = [("L5", 1995), ("L7", 1999), ("L8", 2013)]
    (tmp_path / se.part_name("L7", 1999)).write_bytes(b"")
    assert se.pending(tasks, tmp_path) == [("L5", 1995), ("L8", 2013)]


def test_rows_from_features_by_hand():
    features = [{"properties": {"point_id": "b_0001", "red": 0.05, "nir": 0.30, "swir2": 0.10, "QA_PIXEL": 21824,
                                "SZA": 2850, "SAA": 12345, "VZA": 350, "VAA": 10200, "scene": "LC08_L2SP_044034_20130627",
                                "index": "LC08_044034_20130627", "time": 1372291200000, "sun_elevation": 61.5,
                                "sun_azimuth": 120.0, "l1_joined": 1}},
                {"properties": {"point_id": "c_0002", "red": 0.07, "nir": 0.25, "swir2": 0.12, "QA_PIXEL": 21824,
                                "SZA": None, "SAA": None, "VZA": None, "VAA": None, "scene": "LC08_L2SP_044034_20130627",
                                "index": "LC08_044034_20130627", "time": 1372291200000, "sun_elevation": 61.5,
                                "sun_azimuth": 120.0, "l1_joined": 0}}]
    table = se.rows_from_features(features, "L8", 2013, "F")
    assert list(table.columns) == se.COLUMNS
    assert table["point_id"].tolist() == ["b_0001", "c_0002"]
    assert table["satellite"].tolist() == ["L8", "L8"] and table["summer"].tolist() == [2013, 2013]
    assert table["date"].astype(str).tolist() == ["2013-06-27", "2013-06-27"]
    assert table.loc[0, "red"] == 0.05 and table.loc[0, "sza"] == 2850 and table.loc[1, "l1_joined"] == 0
    assert table["sza"].isna().tolist() == [False, True]
