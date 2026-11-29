"""The demo page's data build (demo/build_demo_data.py; Christian's request
and decisions of Nov 28, added after the results). Written before the code.

Hand-worked:
  budgets       5% to 50% in steps of 1: 46 budgets, 0.05 first, 0.50 last,
                0.20 the 16th.
  tie rule      scores 3, 2, 2, 1, weights 1, 1, 1, 1, slow 1, 0, 1, 0. At
                a 50% budget (2 of the weight 4) the top point is taken
                whole (weight 1) and the tied pair at 2 is taken by half
                ((2 - 1) / 2): slow caught 1 + 0.5 x 1 = 1.5 of 2 = 0.75.
  repeats       one fire's recall in repeats 0 to 4: 0.2, 0.4, 0.6, 0.8,
                1.0; mean 0.6. A second fire: 0.1 in every repeat; 0.1.
  no slow       a fire whose slow weight is 0 has no recall at any budget
                (blank) and is marked no_slow.
  check at 20%  0.4137248635107887 against the stored text
                "0.4137248635107887": equal; 0.41372486351079 against it:
                not equal (they differ at the 14th significant digit);
                blank against blank: equal; 0.25 against blank: not equal.
                Christian's rule of Nov 29: equal within 1e-15. 0.25 + 8e-16
                against "0.25": equal; 0.25 + 2e-15: not equal; the 1.3e-15
                gap of the pair above: not equal.
  score image   risks 0.125, 0.12499, 0.5 (float32) and -9999: grey
                round_half_up(100 x risk) = 13 (12.5 up), 12, 50; the
                no-value pixel has alpha 0.
  reason image  codes 0, 5 / 255, 16: grey 0, 5, -, 16, alpha 255, 255, 0,
                255.
  outline       an L of three 30 m pixels, rows 0 to 1 and columns 0 to 1
                without (1, 1), upper-left corner (0, 90): area 3 x 900 =
                2,700 m2, six corners (0, 90), (60, 90), (60, 60), (30, 60),
                (30, 30), (0, 30). A 3 x 3 block without its centre: area
                8 x 900 = 7,200, one hole of 900.
  checksum      sha256 of the three bytes "abc" is ba7816bf...f20015ad.
  files         an external fire copies 7 files: rank, display, severity,
                disagreement, inputs, points, map, each under its export
                name; a training fire adds the frozen rank and display (9);
                no GeoTIFF is copied.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import build_demo_data as bd  # noqa: E402


def test_budgets():
    assert len(bd.BUDGETS) == 46 and bd.BUDGETS[0] == 0.05 and bd.BUDGETS[-1] == 0.5 and bd.BUDGETS[15] == 0.2
    assert bd.BUDGETS_PCT == list(range(5, 51))


def test_tie_rule_through_the_counter():
    t = bd.recall_table(np.array([3, 2, 2, 1.0]), np.array([1, 0, 1, 0.0]), np.ones(4), np.array(["a"] * 4))
    assert t.loc["a", "recall_50"] == pytest.approx(0.75, abs=1e-15)


def test_repeat_mean():
    rows = []
    for r, v in enumerate([0.2, 0.4, 0.6, 0.8, 1.0]):
        rows.append(pd.DataFrame({"recall_20": [v, 0.1]}, index=pd.Index(["a", "b"], name="event_id")).assign(repeat=r))
    m = bd.repeat_mean(rows)
    assert m.loc["a", "recall_20"] == pytest.approx(0.6, abs=1e-15)
    assert m.loc["b", "recall_20"] == pytest.approx(0.1, abs=1e-15)


def test_no_slow_fire():
    t = bd.recall_table(np.array([0.9, 0.1]), np.array([0, 0.0]), np.ones(2), np.array(["a", "a"]))
    entry = bd.counter_entry(t.loc["a"], t.loc["a"])
    assert entry["no_slow"] and all(v is None for v in entry["model"]) and len(entry["model"]) == 46


def test_equal_to_stored():
    assert bd.equal_to_stored(0.4137248635107887, "0.4137248635107887")
    assert not bd.equal_to_stored(0.41372486351079, "0.4137248635107887")
    assert bd.equal_to_stored(float("nan"), "")
    assert not bd.equal_to_stored(0.25, "")


def test_equal_within_1e15():
    assert bd.CHECK_TOL == 1e-15
    assert bd.equal_to_stored(0.25 + 8e-16, "0.25")
    assert not bd.equal_to_stored(0.25 + 2e-15, "0.25")


def test_score_image_values():
    risk = np.array([[0.125, 0.12499], [0.5, -9999]], dtype=np.float32)
    grey, alpha = bd.score_values(risk)
    assert grey.tolist() == [[13, 12], [50, 0]] and alpha.tolist() == [[255, 255], [255, 0]]


def test_reason_image_values():
    grey, alpha = bd.reason_values(np.array([[0, 5], [255, 16]], dtype=np.uint8))
    assert grey.tolist() == [[0, 5], [0, 16]] and alpha.tolist() == [[255, 255], [0, 255]]


def test_outline_of_an_l():
    poly = bd.outline(np.array([[True, True], [True, False]]), (0.0, 90.0), 30)
    assert poly.area == pytest.approx(2700)
    corners = {tuple(map(float, c)) for c in poly.exterior.coords}
    assert corners == {(0, 90), (60, 90), (60, 60), (30, 60), (30, 30), (0, 30)}


def test_outline_with_a_hole():
    m = np.ones((3, 3), dtype=bool)
    m[1, 1] = False
    poly = bd.outline(m, (0.0, 90.0), 30)
    from shapely.geometry import Polygon
    assert poly.area == pytest.approx(7200) and len(poly.interiors) == 1
    assert Polygon(poly.interiors[0]).area == pytest.approx(900)


def test_download_split():
    """Nov 29 (Christian, item 3): the hover file loads on the first hover or
    tap. Files of 10 (rank), 5 (rank, frozen), 7 (display, frozen), 100
    (hover), 1 (map.json, never loaded) and 3 (counter) bytes: on choosing
    10 + 3 = 13; frozen version 5 + 7 = 12; first hover 100."""
    sizes = {"rank_default.png": 10, "rank_frozen.png": 5, "display_frozen.png": 7, "inputs.bin.gz": 100,
             "map.json": 1, "counter.json": 3}
    assert bd.download_bytes(sizes) == {"on_choosing": 13, "frozen_version": 12, "on_first_hover": 100}


def test_label_disagreement():
    """Nov 29 (item 2, the 3.4%): final labels 1, 0, 1, 0. Fold A holds out
    points 0 and 1 with fold labels 1, 1 (point 1 differs); fold B holds out
    points 2 and 3 with fold labels 0, 0 (point 2 differs): 2 of 4
    point-repeats differ."""
    frozen = np.array([1, 0, 1, 0.0])
    folds = [(np.array([0, 1]), np.array([1, 1, np.nan, np.nan])), (np.array([2, 3]), np.array([np.nan, np.nan, 0, 0.0]))]
    assert bd.label_disagreement(frozen, folds) == {"differ": 2, "point_repeats": 4}


def test_checksum(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert bd.sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert bd.sha256(p) == hashlib.sha256(b"abc").hexdigest()


def test_files_copied():
    ext = {"fire_name": "HORSE", "event_id": "E1", "sample": "external"}
    got = bd.copied_files(ext)
    assert got == {"rank_default.png": "horse_E1_out-of-sample_rank.png",
                   "display_default.png": "horse_E1_out-of-sample_display.png",
                   "disagreement.png": "horse_E1_out-of-sample_disagreement.png",
                   "severity.png": "horse_E1_out-of-sample_severity.png",
                   "inputs.bin.gz": "horse_E1_out-of-sample_inputs.bin.gz",
                   "points.geojson": "horse_E1_out-of-sample_points.geojson",
                   "map.json": "horse_E1_out-of-sample_map.json"}
    tr = bd.copied_files({"fire_name": "SHEEP COMPLEX", "event_id": "E2", "sample": "training"})
    assert tr["rank_default.png"] == "sheep-complex_E2_held-out_rank.png"
    assert tr["rank_frozen.png"] == "sheep-complex_E2_frozen-in-sample_rank.png"
    assert tr["display_frozen.png"] == "sheep-complex_E2_frozen-in-sample_display.png"
    assert tr["severity.png"] == "sheep-complex_E2_training_severity.png"
    assert len(tr) == 9 and not any(v.endswith(".tif") for v in list(got.values()) + list(tr.values()))
