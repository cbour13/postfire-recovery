"""Risk maps for all 56 fires (docs/risk_map_predictions_spec.md, Nov 26; new
work added after the results). Written before analysis/risk_maps_all.py and
the new parts of extract/risk_map_pixels.py.

Christian's rulings of Nov 26:
  predictions  external fires: the frozen fit; training fires: the mean of the
               five held-out fits of the in-sample check (default) and the
               frozen fit (in-sample), both written
  rank         8-bit grey-plus-alpha PNG, 1 to 100
  hover        one gzipped binary per fire
  points       kept burned points; both risks at training fires
  severity     the ramp at the four class midpoints, every class 1 to 4 pixel
  disagreement definition 1 (outside the severity band), from the default risk

Hand-worked:
  strips       a 1,000 x 900 window at 72 bytes a cell, 30,000,000 bytes at
               most: 30,000,000 / 72,000 = 416.7, so 416 rows a strip: rows
               0-416, 416-832, 832-900. At 20 bytes a cell: 1,500 rows fit,
               one strip. A 12,000-wide window splits its columns at 10,000
               too: columns 0-10,000 and 10,000-12,000.
  locate       strips of rows 0-416, 416-832, 832-900: window row 500 is row
               84 of strip 1; row 0 is row 0 of strip 0.
  top share    risks 0.9, 0.5, 0.5, 0.1 (N = 4): at or above each: 1, 3, 3,
               4; ceil(100 x n / 4) = 25, 75, 75, 100. "Top 50%" = value <= 50
               = the 0.9 pixel only (the tied pair crosses the line).
  band         classes 1,1,2,2,2,3,3,3,4,4 with risk ranks 1,2,9,3,4,5,7,8,6,
               10 (risk = rank / 10). Bands: class 1 0-0.2, 2 0.2-0.5, 3
               0.5-0.8, 4 0.8-1. q = (rank - 0.5) / 10. The class-2 pixel
               ranked 9: q 0.85, above 0.5 by 0.35; the class-3 pixel ranked 5:
               q 0.45, below 0.5 by 0.05; the class-4 pixel ranked 6: q 0.55,
               below 0.8 by 0.25; the rest inside, 0. Encoded 128 + 100 d: 163,
               123, 103, others 128. Ties: risks 0.2, 0.2 with classes 1 and 2:
               both rank 1.5, q 0.5, which is the upper edge of class 1 and
               the lower edge of class 2: both 0.
  severity     the ramp at 0.125, 0.375, 0.625, 0.875 (positions 1.25, 3.75,
               6.25, 8.75 of the 11 stops): class 1 a quarter from #f4df53
               (244, 223, 83) to #fcb418 (252, 180, 24): (246, 212.25, 68.25)
               -> (246, 212, 68); class 2 three quarters from #f98b0b (249,
               139, 11) to #eb6628 (235, 102, 40): (238.5, 111.25, 32.75) ->
               (239, 111, 33); class 3 a quarter from #b73557 (183, 53, 87) to
               #952667 (149, 38, 103): (174.5, 49.25, 91) -> (175, 49, 91);
               class 4 three quarters from #721a6e (114, 26, 110) to #510e6c
               (81, 14, 108): (89.25, 17, 108.5) -> (89, 17, 109).
  hover        a predicted pixel with severity 3, slope 12, elevation 1530,
               northness -0.43215 (x 10,000 = -4321.5, half up -4321), distance
               152.5 m (153) and NDVI 0.61237 (6123.7 -> 6124); a pixel with no
               prediction holds 0, 255, -32768, -32768, 65535, -32768.
  held-out     five risks 0.1, 0.2, 0.3, 0.4, 0.5: mean 0.3.
  gate         0.25 against 0.25 and 0.5 against 0.5 + 2e-12: one equal, the
               largest difference 2e-12, so it fails at 1e-12.
"""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "model"))
import risk_map_pixels as rp  # noqa: E402
import risk_maps_all as ra  # noqa: E402


# ------------------------------------------------------------ downloads in strips
def test_strips():
    assert rp.strips(1000, 900, 72) == [(0, 1000, 0, 416), (0, 1000, 416, 832), (0, 1000, 832, 900)]
    assert rp.strips(1000, 900, 20) == [(0, 1000, 0, 900)]
    assert rp.strips(12000, 10, 20) == [(0, 10000, 0, 10), (10000, 12000, 0, 10)]


def test_strips_keep_to_the_row_limit():
    got = rp.strips(100, 25000, 1)
    assert [(a, b) for _, _, a, b in got] == [(0, 10000), (10000, 20000), (20000, 25000)]


def test_locate():
    tiles = rp.strips(1000, 900, 72)
    k, li, lj = rp.locate(np.array([5, 7]), np.array([500, 0]), tiles)
    assert k.tolist() == [1, 0] and li.tolist() == [5, 7] and lj.tolist() == [84, 0]


def test_halve():
    assert rp.halve((0, 1000, 0, 416)) == [(0, 1000, 0, 208), (0, 1000, 208, 416)]
    assert rp.halve((0, 1000, 0, 1)) == [(0, 500, 0, 1), (500, 1000, 0, 1)]


# ------------------------------------------------------------ rank, band, colours
def test_top_share():
    assert ra.top_share(np.array([0.9, 0.5, 0.5, 0.1])).tolist() == [25, 75, 75, 100]
    v = ra.top_share(np.array([0.9, 0.5, 0.5, 0.1]))
    assert (v <= 50).tolist() == [True, False, False, False]


def test_band_disagreement():
    sev = np.array([1, 1, 2, 2, 2, 3, 3, 3, 4, 4])
    risk = np.array([1, 2, 9, 3, 4, 5, 7, 8, 6, 10]) / 10
    d = ra.band_disagreement(risk, sev)
    assert d == pytest.approx([0, 0, 0.35, 0, 0, -0.05, 0, 0, -0.25, 0], abs=1e-12)
    assert ra.encode_disagreement(d).tolist() == [128, 128, 163, 128, 128, 123, 128, 128, 103, 128]
    assert ra.band_disagreement(np.array([0.2, 0.2]), np.array([1, 2])).tolist() == [0, 0]


def test_severity_colours():
    assert ra.severity_colours() == {1: (246, 212, 68), 2: (239, 111, 33), 3: (175, 49, 91), 4: (89, 17, 109)}


def test_round_half_up():
    assert ra.round_half_up(np.array([-4321.5, 152.5, 6123.7, -0.5, 2.5])).tolist() == [-4321, 153, 6124, 0, 3]


def test_hover_round_trip():
    pred = np.array([[True, False]])
    fields = {"severity_class": np.array([[3, 2]]), "slope_deg": np.array([[12, 5]]), "elevation_m": np.array([[1530, 99]]),
              "northness": np.array([[-0.43215, 0.1]]), "dist_to_edge_m": np.array([[152.5, 7.0]]),
              "baseline_ndvi": np.array([[0.61237, 0.3]])}
    blob = ra.hover_bytes(fields, pred)
    back = ra.hover_decode(gzip.decompress(blob), 2, 1)
    assert back["severity_class"].tolist() == [[3, 0]]
    assert back["slope_deg"].tolist() == [[12, 255]]
    assert back["elevation_m"].tolist() == [[1530, -32768]]
    assert back["northness"].tolist() == [[-4321, -32768]]
    assert back["dist_to_edge_m"].tolist() == [[153, 65535]]
    assert back["baseline_ndvi"].tolist() == [[6124, -32768]]
    assert len(gzip.decompress(blob)) == 2 * (1 + 1 + 2 + 2 + 2 + 2)


def test_grey_alpha_png_round_trip(tmp_path):
    from PIL import Image
    values = np.array([[25, 0], [100, 7]], dtype=np.uint8)
    shown = np.array([[True, False], [True, True]])
    p = tmp_path / "x.png"
    ra.write_grey_alpha(p, values, shown)
    im = Image.open(p)
    assert im.mode == "LA"
    a = np.asarray(im)
    assert a[..., 0].tolist() == [[25, 0], [100, 7]] and a[..., 1].tolist() == [[255, 0], [255, 255]]


# ------------------------------------------------------------ held-out risk and the gate
def test_heldout_mean():
    assert ra.heldout_mean([np.array([0.1]), np.array([0.2]), np.array([0.3]), np.array([0.4]), np.array([0.5])])[0] == \
        pytest.approx(0.3, abs=1e-15)
    with pytest.raises(ValueError):
        ra.heldout_mean([np.array([0.1])] * 4)


def test_fire_folds():
    folds = pd.DataFrame({"repeat": [0, 0, 1, 1], "fold": [0, 1, 1, 0], "event_id": ["a", "b", "a", "b"]})
    assert ra.fire_folds(folds) == {"a": [0, 1], "b": [1, 0]}


def test_gate_compare():
    g = ra.gate_compare(np.array([0.25, 0.5 + 2e-12]), np.array([0.25, 0.5]))
    assert g["compared"] == 2 and g["equal_within_tolerance"] == 1 and not g["passed"]
    assert g["max_abs_diff"] == pytest.approx(2e-12, rel=1e-3)
    assert ra.gate_compare(np.array([0.25]), np.array([0.25]))["passed"]


# ------------------------------------------------------------ names and points
def test_file_names():
    ext = {"fire_name": "HORSE", "event_id": "E1", "sample": "external"}
    tr = {"fire_name": "SHEEP COMPLEX", "event_id": "E2", "sample": "training"}
    assert ra.file_name(ext, "default", "risk.tif") == "horse_E1_out-of-sample_risk.tif"
    assert ra.file_name(ext, "none", "reason.tif") == "horse_E1_out-of-sample_reason.tif"
    assert ra.file_name(tr, "default", "risk.tif") == "sheep-complex_E2_held-out_risk.tif"
    assert ra.file_name(tr, "frozen", "risk.tif") == "sheep-complex_E2_frozen-in-sample_risk.tif"
    assert ra.file_name(tr, "none", "reason.tif") == "sheep-complex_E2_training_reason.tif"
    with pytest.raises(ValueError):
        ra.file_name(ext, "frozen", "risk.tif")


def test_point_properties():
    tr = ra.point_properties("p1", "E2", "SHEEP COMPLEX", "training", {"held_out": 0.3, "frozen_in_sample": 0.4},
                             False, np.nan, np.nan)
    assert tr == {"point_id": "p1", "event_id": "E2", "fire_name": "SHEEP COMPLEX", "sample": "training",
                  "risk_held_out": 0.3, "risk_frozen_in_sample": 0.4, "labeled": False, "slow": None, "label_weight": None}
    ex = ra.point_properties("p2", "E1", "HORSE", "external", {"out_of_sample": 0.2}, True, 1.0, 2.5)
    assert ex["risk_out_of_sample"] == 0.2 and ex["slow"] == 1 and ex["label_weight"] == 2.5 and ex["labeled"] is True


# ============================================================ Nov 28 (spec addendum)
"""Written before the Nov 28 code (addendum A2 to A6 of
docs/risk_map_predictions_spec.md). Hand-worked:
  validation fit  one binary column x; training rows 0 to 7: x = 0,0,0,0,1,1,1,1,
                  y = 1,0,0,0,1,1,1,0, weights 2,1,1,1,1,1,1,1. An unpenalized
                  logistic with an intercept and one binary column fits each
                  group's weighted share: x = 0: 2 / (2+1+1+1) = 0.4; x = 1:
                  3 / 4 = 0.75 (weights rescaled to mean 1 and the scaling of x
                  change neither). Rows 8 and 9 (x = 0 and 1, y = 1 and 0,
                  weight 50) are not training rows; if they were used, x = 0
                  would give (2+50) / (5+50) = 0.945.
  held-out mean   five repeats; the fire sits in folds 1,0,1,0,1; fit (r, k)
                  predicts 0.1 + 0.2 r + 0.1 k everywhere: 0.2, 0.3, 0.6, 0.7,
                  1.0, mean 2.8 / 5 = 0.56.
  pack folds      packs (0,0): a, b and (0,1): c against the fold table:
                  equal; c moved to fold 0 in the table: refused.
  same rows       a: (p1, 2010) 0.5, blank, 3; (p1, 2011) 0.25, 0.1, 4;
                  (p2, 2010) 1, 2, 5. b: (p1, 2011) 0.2500000000000001 (the
                  next double above 0.25), 0.1, 4; (p1, 2010) 0.5, blank, 3;
                  (p3, 2010) 1, 2, 5. Only in a: 1 (p2); only in b: 1 (p3);
                  a value differs: 1 (p1, 2011); blank against blank is equal:
                  3 differing rows. a against itself reversed: 0.
  gate rows       points.csv labeled T, T, F with risk 0.2, 0.3, blank; mine
                  0.2, 0.3, 0.9: 2 compared, both equal. A labeled point with a
                  blank risk stops.
  raster origin   grid origin (0, 900), 30 m pixels; a raster's upper-left
                  corner (60, 810) is column (60 - 0) / 30 = 2, row
                  (900 - 810) / 30 = 3. Upper left (65, 810): 65 / 30 is not a
                  whole number, refused.
  raster compare  raster 0.25, -9999 / 0.5, 0.75 (float32; 0.25, 0.5 and 0.75
                  are exact in float32), predicted T, F / T, T; recomputed
                  0.25, blank / 0.5 + 2^-30, 0.75 + 2^-20. Float32 steps are
                  2^-24 between 0.5 and 1, so 0.5 + 2^-30 rounds to 0.5 (equal)
                  and 0.75 + 2^-20 is itself a float32 (not equal): 3 compared,
                  2 equal, largest difference 2^-20 = 9.5367431640625e-07,
                  fails. Raster 0.25, 0.5 with the second pixel not predicted:
                  -9999 is missing there, fails. Raster 0.25, -9999 against
                  0.25 + 2^-30, blank: passes, largest difference 2^-30. A
                  predicted pixel with no recomputed risk is not equal.
  share           6 of 8 perimeter pixels predicted: 0.75; 0 perimeter
                  pixels: refused.
  move aside      a.parquet and b.json moved into failed_x/, missing.csv
                  skipped; a second move that would overwrite is refused.
"""


def test_validation_fit_uses_train_rows_only():
    X = np.array([[0], [0], [0], [0], [1], [1], [1], [1], [0], [1]], dtype=float)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0, 1, 0], dtype=float)
    w = np.array([2, 1, 1, 1, 1, 1, 1, 1, 50, 50], dtype=float)
    est = ra.validation_fit(X, y, w, np.arange(8), columns=["x"])
    p = est.predict_proba(np.array([[0.0], [1.0]]))[:, 1]
    assert p == pytest.approx([0.4, 0.75], abs=1e-4)


class _Const:
    def __init__(self, v):
        self.v = v

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.v), np.full(n, self.v)])


def test_mean_of_heldout_fits():
    fits = {(r, k): _Const(0.1 + 0.2 * r + 0.1 * k) for r in range(5) for k in range(2)}
    got = ra.mean_of_heldout_fits(fits, [1, 0, 1, 0, 1], np.zeros((3, 1)))
    assert got == pytest.approx([0.56] * 3, abs=1e-15)
    with pytest.raises(ValueError):
        ra.mean_of_heldout_fits(fits, [1, 0, 1, 0], np.zeros((3, 1)))


def test_check_pack_folds():
    folds = pd.DataFrame({"repeat": [0, 0, 0], "fold": [0, 0, 1], "event_id": ["a", "b", "c"]})
    ra.check_pack_folds({(0, 0): ["a", "b"], (0, 1): ["c"]}, folds)
    moved = folds.assign(fold=[0, 0, 0])
    with pytest.raises(SystemExit):
        ra.check_pack_folds({(0, 0): ["a", "b"], (0, 1): ["c"]}, moved)


def test_same_rows():
    a = pd.DataFrame({"point_id": ["p1", "p1", "p2"], "summer_year": [2010, 2011, 2010],
                      "v1": [0.5, 0.25, 1.0], "v2": [np.nan, 0.1, 2.0], "n": [3, 4, 5]})
    b = pd.DataFrame({"point_id": ["p1", "p1", "p3"], "summer_year": [2011, 2010, 2010],
                      "v1": [0.2500000000000001, 0.5, 1.0], "v2": [0.1, np.nan, 2.0], "n": [4, 3, 5]})
    assert 0.2500000000000001 != 0.25
    got = ra.same_rows(a, b, ["point_id", "summer_year"], ["v1", "v2", "n"])
    assert got == {"rows_a": 3, "rows_b": 3, "only_a": 1, "only_b": 1, "value_differs": 1, "differing": 3}
    assert ra.same_rows(a, a.iloc[::-1], ["point_id", "summer_year"], ["v1", "v2", "n"])["differing"] == 0


def test_corrected_twice_check():
    a = pd.DataFrame({"point_id": ["p1"], "summer_year": [2010], "nbr_bandmap": [0.5], "ndvi_bandmap": [np.nan],
                      "clear_scenes_corrected": [3]})
    ra.corrected_twice_check(a, a.copy())
    with pytest.raises(SystemExit):
        ra.corrected_twice_check(a, a.assign(clear_scenes_corrected=[2]))


def test_gate_rows():
    g = ra.gate_rows(np.array([0.2, 0.3, 0.9]), np.array([0.2, 0.3, np.nan]), np.array([True, True, False]))
    assert g["compared"] == 2 and g["passed"]
    with pytest.raises(SystemExit):
        ra.gate_rows(np.array([0.2, 0.3]), np.array([0.2, np.nan]), np.array([True, True]))


def test_raster_origin():
    assert ra.raster_origin((60.0, 810.0), 30, (0.0, 900.0)) == (3, 2)
    with pytest.raises(ValueError):
        ra.raster_origin((65.0, 810.0), 30, (0.0, 900.0))


def test_raster_compare():
    values = np.array([[0.25, -9999], [0.5, 0.75]], dtype=np.float32)
    pred = np.array([[True, False], [True, True]])
    rec = np.array([[0.25, np.nan], [0.5 + 2 ** -30, 0.75 + 2 ** -20]])
    g = ra.raster_compare(values, pred, rec)
    assert g["compared"] == 3 and g["equal_float32"] == 2 and g["nodata_ok"] and not g["passed"]
    assert g["max_abs_diff"] == 2 ** -20 == 9.5367431640625e-07
    g = ra.raster_compare(np.array([[0.25, 0.5]], dtype=np.float32), np.array([[True, False]]), np.array([[0.25, np.nan]]))
    assert g["equal_float32"] == 1 and not g["nodata_ok"] and not g["passed"]
    g = ra.raster_compare(np.array([[0.25, -9999]], dtype=np.float32), np.array([[True, False]]),
                          np.array([[0.25 + 2 ** -30, np.nan]]))
    assert g["passed"] and g["max_abs_diff"] == 2 ** -30
    g = ra.raster_compare(np.array([[0.25]], dtype=np.float32), np.array([[True]]), np.array([[np.nan]]))
    assert g["equal_float32"] == 0 and not g["passed"]


def test_with_share():
    doc = ra.with_share({"counts": {"perimeter_pixels": 8, "predicted_pixels": 6, "x": 1}, "other": "kept"})
    assert doc["counts"] == {"perimeter_pixels": 8, "predicted_pixels": 6, "x": 1, "share_predicted": 0.75}
    assert doc["other"] == "kept"
    with pytest.raises(ValueError):
        ra.with_share({"counts": {"perimeter_pixels": 0, "predicted_pixels": 0}})


def test_move_aside(tmp_path):
    (tmp_path / "a.parquet").write_text("a")
    (tmp_path / "b.json").write_text("b")
    moved = ra.move_aside(tmp_path, ["a.parquet", "b.json", "missing.csv"], "failed_x")
    assert moved == ["a.parquet", "b.json"]
    assert (tmp_path / "failed_x" / "a.parquet").read_text() == "a" and not (tmp_path / "a.parquet").exists()
    (tmp_path / "a.parquet").write_text("again")
    with pytest.raises(SystemExit):
        ra.move_aside(tmp_path, ["a.parquet"], "failed_x")
    assert (tmp_path / "a.parquet").read_text() == "again"
