"""analysis/robustness.py, the rows added for the full rerun (the written plan
for the second round of analysis, kept outside the repository, section 5.4,
and its amendment, section 5.6; and a row added after the build): one row per
robustness build with the headline set, and the NDVI results with the listed
points left out.

Hand-worked:
  Headline shares from a Kaplan-Meier statistic: for older fires, upper
    bound, the share recovered by year 15 and the share not recovered by 2026
    for each vegetation group and severity 1 to 4 and all, read by their keys
    (forest, severity 4: 0.61 and 0.30 in the toy dictionary).
  The listed points: read from the check's file; a missing file stops the run
    with the name of the script that writes it.
  Every build's warehouse appears in exactly one or two rows (NBR, and NDVI
    where the build changes NDVI), builds 6 and 10 are one row labelled as one
    build, and the added NDVI row leaves the listed points out.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import km  # noqa: E402
import robustness as rb  # noqa: E402


def test_km_headline_by_hand():
    stat = {}
    for veg in km.VEG_GROUPS:
        for sev in ("1", "2", "3", "4", "all"):
            stat[f"F|older|upper|{veg}|{sev}|15"] = 0.5
            stat[f"notrec2026|older|upper|{veg}|{sev}"] = 0.4
    stat["F|older|upper|forest|4|15"], stat["notrec2026|older|upper|forest|4"] = 0.61, 0.30
    out = rb.km_headline(stat)
    assert out["M2_forest_4"] == 0.61 and out["notrec2026_forest_4"] == 0.30
    assert out["M2_shrubland_all"] == 0.5 and out["notrec2026_shrubland_1"] == 0.4
    assert len(out) == 2 * 5 * 2


def test_listed_points_file(tmp_path):
    path = tmp_path / "points_large_change.csv"
    with pytest.raises(SystemExit, match="ndvi_change_check"):
        rb.read_listed_points(path)
    pd.DataFrame({"point_id": ["a", "b"], "is_control": [False, True]}).to_csv(path, index=False)
    assert rb.read_listed_points(path) == {"a", "b"}


def test_build_rows():
    by_name = {v.name: v for v in rb.VARIANTS}
    expected = {"era_consistent_cutoffs": "warehouse_screens-translated.duckdb",
                "registered_cutoffs_corrected": "warehouse_screens-registered.duckdb",
                "screen_nbr005": "warehouse_nbr005.duckdb", "screen_nbr015": "warehouse_nbr015.duckdb",
                "nbr_uncorrected": "warehouse_rawnbr.duckdb", "block_2500": "warehouse_block2500.duckdb",
                "ndvi_stored": "warehouse_ndvistored.duckdb", "corrections_forest_only": "warehouse_corrforest.duckdb",
                "corrections_forest_only_ndvi": "warehouse_corrforest.duckdb",
                "trend_cutoff_003": "warehouse_trend003.duckdb", "trend_cutoff_005": "warehouse_trend005.duckdb"}
    for name, warehouse in expected.items():
        assert by_name[name].warehouse.name == warehouse and by_name[name].weights == "refit"
    assert by_name["ndvi_stored"].idx == "ndvi" and "builds 6 and 10" in by_name["ndvi_stored"].label
    assert by_name["corrections_forest_only_ndvi"].idx == "ndvi" and by_name["corrections_forest_only"].idx == "nbr"
    left_out = by_name["ndvi_without_large_changes"]
    assert left_out.idx == "ndvi" and left_out.prepare is rb.without_listed_points and left_out.weights == "refit"
    assert left_out.warehouse == rb.WAREHOUSE and "added" in left_out.label
    assert len({v.name for v in rb.VARIANTS}) == len(rb.VARIANTS)
