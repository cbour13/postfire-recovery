"""analysis/robustness.py stops when a variant's warehouse is missing instead
of carrying that variant's rows over from an older robustness.csv (the code
audit at the start of the second round of analysis found that nothing
systematic stopped a stale read)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import robustness as rb  # noqa: E402


def test_missing_warehouse_stops_the_run(monkeypatch, tmp_path):
    fake = [SimpleNamespace(name="screen_nbr005", warehouse=tmp_path / "warehouse_nbr005.duckdb"),
            SimpleNamespace(name="main", warehouse=tmp_path / "warehouse.duckdb")]
    monkeypatch.setattr(rb, "VARIANTS", fake)
    monkeypatch.setattr(rb, "RESULTS", tmp_path)
    with pytest.raises(SystemExit, match="screen_nbr005 .*warehouse_nbr005.duckdb.*main"):
        rb.main()
