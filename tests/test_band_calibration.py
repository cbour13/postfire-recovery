"""extract/band_calibration.py (the amendment to the written plan for the
second round of analysis, kept outside the repository, sections 5.1 to 5.4):
band lines between satellites fitted on same-point same-summer pairs, applied
per scene, tested on the indices as applied. Written before the code.

Hand-worked:
  Lines. If every band of the newer satellite is exactly 0.02 + 0.9 x the
    older, then D = older - newer = -0.02 + 0.1 older and M = 0.01 + 0.95
    older, so D = -0.0210526 + 0.105263 M; the closed-form map gives back
    c = 0.02 and d = 0.9 (c = -a / (1 + b/2), d = (1 - b/2) / (1 + b/2)).
  Chaining. Landsat 5 to 7 (c 0.01, d 0.95) then 7 to 8 (c 0.02, d 0.9):
    composite c = 0.02 + 0.9 x 0.01 = 0.029, d = 0.855. A Landsat 5 red of 0.1
    maps to 0.1145, a Landsat 7 red of 0.1 to 0.11, a Landsat 8 red stays 0.1.
  Index from mapped bands, lines (0.02, 0.9) on every band: a Landsat 7 scene
    with red 0.1, nir 0.4, swir2 0.2 maps to 0.11, 0.38, 0.20, so NBR
    = 0.18 / 0.58 = 0.310345 and NDVI = 0.27 / 0.49 = 0.551020; unmapped the
    scene has NBR 0.333333.
  Medians per satellite and summer: two scenes with NBR 0.2 and 0.4 give 0.3
    (the mean of the two middle values, Earth Engine's convention).
  Held-out gaps on exact data: when the newer satellite's scenes are exactly
    the band-mapped older scenes, every leave-one-cluster-out and
    leave-one-year-out gap is 0 (to 1e-9) while the raw gap is not.
  Pairs need at least 3 clear scenes from each satellite in the link's years
    and pass the calibration drop rules (a point-summer in or after a reburn
    year is dropped).
  Selection order 2, 1, 4, 3 (pooled normalized, pooled, per group
    normalized, per group): the first candidate meeting T1 to T4 for both
    indices and the passed list (at most one miss of at most 0.001) wins.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
sys.path.insert(0, str(ROOT / "analysis"))
import band_calibration as bc  # noqa: E402

BANDS = ("red", "nir", "swir2")


def exact_pairs():
    older = np.array([0.1, 0.2, 0.3, 0.4, 0.15, 0.25, 0.35, 0.45])
    rows = {"point_id": [f"p{i}" for i in range(8)], "summer": [2013] * 4 + [2014] * 4, "event_id": ["A"] * 4 + ["B"] * 4,
            "veg_group": ["forest"] * 4 + ["shrubland"] * 4, "cluster_id": ["A"] * 4 + ["B"] * 4,
            "is_control": [True] * 8}
    for b in BANDS:
        rows[f"{b}_older"] = older
        rows[f"{b}_newer"] = 0.02 + 0.9 * older
    return pd.DataFrame(rows)


def test_exact_lines_are_recovered():
    lines, table = bc.fit_lines(exact_pairs(), by_group=False)
    for b in BANDS:
        assert lines["pooled"][b].a == pytest.approx(-0.0210526, abs=1e-6)
        assert lines["pooled"][b].b == pytest.approx(0.105263, abs=1e-6)
        assert lines["pooled"][b].c == pytest.approx(0.02, abs=1e-9) and lines["pooled"][b].d == pytest.approx(0.9, abs=1e-9)
    assert set(table["group"]) == {"pooled"} and set(table["band"]) == set(BANDS)
    by_group, _ = bc.fit_lines(exact_pairs(), by_group=True)
    assert set(by_group) == {"forest", "shrubland"}
    assert by_group["forest"]["nir"].c == pytest.approx(0.02, abs=1e-9)


def test_chaining_and_mapping_by_hand():
    l57 = {b: bc.Line(c=0.01, d=0.95) for b in BANDS}
    l78 = {b: bc.Line(c=0.02, d=0.9) for b in BANDS}
    chained = bc.compose(l57, l78)
    assert chained["red"].c == pytest.approx(0.029) and chained["red"].d == pytest.approx(0.855)
    scenes = pd.DataFrame({"satellite": ["L5", "L7", "L8"], "veg_group": ["forest"] * 3,
                           "red": [0.1, 0.1, 0.1], "nir": [0.4, 0.4, 0.4], "swir2": [0.2, 0.2, 0.2]})
    maps = bc.satellite_maps({"pooled": l57}, {"pooled": l78}, by_group=False)
    mapped = bc.map_bands(scenes, maps)
    assert mapped["red"].tolist() == pytest.approx([0.1145, 0.11, 0.1])
    nbr, ndvi = bc.indices(mapped["red"], mapped["nir"], mapped["swir2"])
    assert nbr[1] == pytest.approx(0.310345, abs=1e-6) and ndvi[1] == pytest.approx(0.551020, abs=1e-6)
    assert nbr[2] == pytest.approx(1 / 3)


def test_index_medians_use_the_mean_of_the_middles():
    scenes = pd.DataFrame({"point_id": ["P", "P"], "summer": [2013, 2013], "satellite": ["L8", "L8"],
                           "red": [0.1, 0.1], "nir": [0.3, 0.7], "swir2": [0.2, 0.3]})
    m = bc.index_medians(scenes)
    assert m.loc[0, ["nbr", "ndvi"]].tolist() == pytest.approx([0.3, (0.5 + 0.75) / 2])
    assert m.loc[0, "clear"] == 2


def test_negative_band_scene_is_out_of_nbr_and_bands_but_in_ndvi():
    # As the original export (Earth Engine's normalizedDifference masks a
    # negative input): the second scene counts for NDVI only.
    scenes = pd.DataFrame({"point_id": ["P", "P"], "summer": [2013, 2013], "satellite": ["L8", "L8"],
                           "red": [0.1, 0.1], "nir": [0.3, -0.01], "swir2": [0.2, 0.2]})
    m = bc.index_medians(scenes).iloc[0]
    assert m["clear"] == 1 and m["nbr"] == pytest.approx(0.2) and m["nir"] == pytest.approx(0.3)
    assert m["ndvi"] == pytest.approx((0.5 + (-0.11 / 0.09)) / 2, abs=1e-9)
    maps = {"pooled": {"L8": bc.IDENTITY}}
    med = bc.mapped_index_medians(scenes, maps).iloc[0]
    assert med["nbr"] == pytest.approx(0.2) and med["ndvi"] == pytest.approx((0.5 + (-0.11 / 0.09)) / 2, abs=1e-9)
    out = bc.corrected_medians(scenes, pd.DataFrame({"point_id": ["P"], "veg_group": ["forest"]}), maps).iloc[0]
    assert out["clear_scenes"] == 1 and out["nbr_bandmap"] == pytest.approx(0.2)
    assert out["ndvi_bandmap"] == pytest.approx((0.5 + (-0.11 / 0.09)) / 2, abs=1e-9)


def scene_pairs_exact():
    """Pairs whose Landsat 8 scenes are exactly the band-mapped Landsat 7 scenes."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(12):
        cluster = "A" if i < 6 else "B"
        summer = 2013 + i % 4
        for k in range(3):
            base = {"red": rng.uniform(0.05, 0.2), "nir": rng.uniform(0.2, 0.5), "swir2": rng.uniform(0.1, 0.3)}
            rows.append({"point_id": f"p{i}", "summer": summer, "satellite": "L7", "event_id": cluster,
                         "veg_group": "forest" if cluster == "A" else "shrubland", "cluster_id": cluster, **base})
            rows.append({"point_id": f"p{i}", "summer": summer, "satellite": "L8", "event_id": cluster,
                         "veg_group": "forest" if cluster == "A" else "shrubland", "cluster_id": cluster,
                         **{b: 0.02 + 0.9 * v for b, v in base.items()}})
    return pd.DataFrame(rows)


def test_held_out_gaps_vanish_on_exact_data():
    scenes = scene_pairs_exact()
    info = scenes.drop_duplicates("point_id")[["point_id", "event_id", "veg_group", "cluster_id"]].assign(is_control=True)
    pairs = bc.pairs_from_medians(bc.index_medians(scenes), "L7", "L8", info)
    assert len(pairs) == 12
    older_scenes = scenes[scenes["satellite"] == "L7"].merge(info, on=["point_id", "event_id", "veg_group", "cluster_id"])
    reference = pairs[["point_id", "summer", "nbr_newer", "ndvi_newer"]]
    for by in ("cluster_id", "summer"):
        gaps = bc.held_out_gaps(pairs, older_scenes, reference, candidate_by_group=False, by=by, chain_from=None)
        assert np.abs(gaps["gap_nbr"]).max() < 1e-9 and np.abs(gaps["gap_ndvi"]).max() < 1e-9
    raw = pairs["nbr_older"] - pairs["nbr_newer"]
    assert np.abs(raw).mean() > 0.005


def test_pairs_need_three_scenes_and_pass_the_drop_rules():
    medians = pd.DataFrame({"point_id": ["P", "P", "Q", "Q", "R", "R"], "summer": [2013] * 6,
                            "satellite": ["L7", "L8"] * 3, "clear": [3, 3, 2, 3, 3, 3],
                            **{b: [0.2] * 6 for b in BANDS}, "nbr": [0.3] * 6, "ndvi": [0.5] * 6})
    info = pd.DataFrame({"point_id": ["P", "Q", "R"], "event_id": ["F"] * 3, "veg_group": ["forest"] * 3,
                         "cluster_id": ["F"] * 3, "is_control": [True, True, False], "ignition_year": [2005] * 3,
                         "reburn_year": [np.nan, np.nan, 2012.0], "mgmt_year": [np.nan] * 3, "prev_fire_year": [np.nan] * 3})
    pairs = bc.pairs_from_medians(medians, "L7", "L8", info)
    assert pairs["point_id"].tolist() == ["P"]


def test_candidate_order_and_selection():
    assert bc.CANDIDATES == ("pooled_normalized", "pooled", "group_normalized", "group")
    evaluations = {"pooled_normalized": {"tolerance": False, "list_passes": True},
                   "pooled": {"tolerance": True, "list_passes": False},
                   "group_normalized": {"tolerance": True, "list_passes": True},
                   "group": {"tolerance": True, "list_passes": True}}
    assert bc.select(evaluations) == "group_normalized"
    assert bc.select({c: {"tolerance": False, "list_passes": True} for c in bc.CANDIDATES}) is None


def test_adopt_writes_the_lines_and_medians_the_build_reads(tmp_path):
    out = tmp_path / "results"; out.mkdir()
    coef = pd.DataFrame({"link": ["l7_to_l8", "l5_to_l7"], "group": ["pooled"] * 2, "band": ["red"] * 2,
                         "n_pairs": [10, 20], "clusters": [3, 3], "a": [-0.021, 0.0], "b": [0.105, 0.0],
                         "c": [0.02, 0.01], "d": [0.9, 0.95]})
    coef.to_csv(out / "pooled_coefficients.csv", index=False)
    medians = pd.DataFrame({"point_id": ["P", "P"], "summer": [2010, 2013], "clear_scenes": [3, 2],
                            "nbr_bandmap": [0.31, 0.30], "ndvi_bandmap": [0.55, 0.62]})
    medians.to_parquet(out / "pooled_point_summer_medians.parquet", index=False)
    maps, _ = bc.adopt("pooled", ("ndvi",), "Christian, 2026-11-16, override", out=out,
                       maps_csv=tmp_path / "calibration" / "band_maps.csv", corrected_dir=tmp_path / "corrected")
    saved = pd.read_csv(tmp_path / "calibration" / "band_maps.csv")
    assert saved["c"].tolist() == [0.02, 0.01] and saved["d"].tolist() == [0.9, 0.95]
    assert set(saved["used_for"]) == {"ndvi"} and set(saved["candidate"]) == {"pooled"} and not saved["normalized"].any()
    assert set(saved["decided"]) == {"Christian, 2026-11-16, override"}
    written = pd.read_parquet(tmp_path / "corrected" / "point_summer_corrected.parquet")
    assert written["ndvi_bandmap"].tolist() == [0.55, 0.62] and set(written["candidate"]) == {"pooled"}
    lines = bc.lines_from_coefficients(coef)
    assert lines["l7_to_l8"]["pooled"]["red"].c == 0.02 and lines["l5_to_l7"]["pooled"]["red"].d == 0.95


def test_corrected_medians_sql_by_hand():
    scenes = pd.DataFrame({"point_id": ["P"] * 5, "summer": [2010, 2010, 2010, 2013, 2013],
                           "satellite": ["L5", "L7", "L7", "L8", "L8"],
                           "red": [0.1] * 5, "nir": [0.4, 0.4, 0.4, 0.3, 0.7], "swir2": [0.2, 0.2, 0.2, 0.2, 0.3]})
    points = pd.DataFrame({"point_id": ["P"], "veg_group": ["forest"]})
    l57 = {"pooled": {b: bc.Line(c=0.0, d=1.0) for b in BANDS}}       # Landsat 5 equals 7 here
    l78 = {"pooled": {b: bc.Line(c=0.02, d=0.9) for b in BANDS}}
    out = bc.corrected_medians(scenes, points, bc.satellite_maps(l57, l78, by_group=False)).set_index("summer")
    assert out.loc[2010, "nbr_bandmap"] == pytest.approx(0.310345, abs=1e-6)
    assert out.loc[2010, "ndvi_bandmap"] == pytest.approx(0.551020, abs=1e-6)
    assert out.loc[2013, "nbr_bandmap"] == pytest.approx(0.3) and out.loc[2010, "clear_scenes"] == 3
