"""run_sql.py --block-size M (robustness build 5 of the written plan for the
second round of analysis, kept outside the repository, section 5.4: the block
size held at 2,500 m). The build then skips the correlogram rule's
answer for the block size but keeps it in int_block_size as
block_size_rule_m, next to the block_size_m actually used. Such a build never
replaces the main warehouse.

Hand-worked: a correlogram table whose rule gives 2,250 m; fixed at 2,500 m,
block_size_m is 2,500 on every row and block_size_rule_m 2,250; without a
fixed value both are 2,250.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sql"))
import intermediate_models as im  # noqa: E402
import run_sql  # noqa: E402


def correlogram_table():
    return pd.DataFrame({"bin_lo_m": [0.0, 250.0, 500.0], "bin_hi_m": [250.0, 500.0, 750.0],
                         "n_pairs": [10, 20, 30], "corr": [0.5, 0.2, 0.05],
                         "corr_not_demeaned": [0.6, 0.3, 0.1], "block_size_m": [2250.0] * 3,
                         "block_size_not_demeaned_m": [2500.0] * 3})


def test_block_table_fixed_and_rule():
    table, size = im.block_table(correlogram_table(), 2500.0)
    assert size == 2500.0
    assert table["block_size_m"].tolist() == [2500.0] * 3
    assert table["block_size_rule_m"].tolist() == [2250.0] * 3
    table, size = im.block_table(correlogram_table(), None)
    assert size == 2250.0
    assert table["block_size_m"].tolist() == [2250.0] * 3
    assert table["block_size_rule_m"].tolist() == [2250.0] * 3
    assert table["corr"].tolist() == [0.5, 0.2, 0.05]


def test_output_paths_with_a_fixed_block_size():
    assert run_sql.output_path(0.10, None) == run_sql.WAREHOUSE
    assert run_sql.output_path(0.10, None, block_size=2500.0) == ROOT / "data" / "warehouse_block2500.duckdb"
    assert (run_sql.output_path(0.05, None, block_size=2500.0)
            == ROOT / "data" / "warehouse_nbr005_block2500.duckdb")
    assert (run_sql.output_path(0.10, None, nbr_correction="none", block_size=2500.0)
            == ROOT / "data" / "warehouse_rawnbr_block2500.duckdb")
    with pytest.raises(SystemExit):
        run_sql.output_path(0.10, run_sql.WAREHOUSE, block_size=2500.0)
