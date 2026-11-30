"""analysis/stage1.py reads the bootstrap block size from the warehouse's
int_block_size table instead of a typed-in 2,500 m (decision D10,
docs/deviations.md: the registered rule on each build's own data, no
hard-coded value). The
one-value check stays: the table carries the block size on every correlogram
row, so there must be exactly one distinct value.
"""
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import stage1  # noqa: E402


def table(con, sizes):
    con.execute("CREATE OR REPLACE TABLE int_block_size (bin_lo_m DOUBLE, block_size_m DOUBLE)")
    for i, s in enumerate(sizes):
        con.execute("INSERT INTO int_block_size VALUES (?, ?)", [250.0 * i, s])


def test_one_value_is_returned():
    con = duckdb.connect()
    table(con, [2250.0, 2250.0, 2250.0])
    assert stage1.read_block_size(con) == 2250.0
    table(con, [3000.0])
    assert stage1.read_block_size(con) == 3000.0


def test_two_values_or_none_raise():
    con = duckdb.connect()
    table(con, [2250.0, 2500.0])
    with pytest.raises(ValueError, match="exactly one"):
        stage1.read_block_size(con)
    table(con, [])
    with pytest.raises(ValueError, match="exactly one"):
        stage1.read_block_size(con)
