"""analysis/manifest.py: the manifest every results folder carries (the
written plan for the second round of analysis, kept outside the repository,
section 8): git commit, the SHA-256 of each warehouse, the build switches, the
date and the package versions.

Known answers: SHA-256 of the bytes b"abc" is
ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad (FIPS 180-2
example); of the empty file,
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import manifest  # noqa: E402


def test_sha256_known_answers(tmp_path):
    abc = tmp_path / "abc.bin"
    abc.write_bytes(b"abc")
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert manifest.sha256_of(abc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert manifest.sha256_of(empty) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_manifest_contents_and_round_trip(tmp_path):
    wh = tmp_path / "warehouse.duckdb"
    wh.write_bytes(b"abc")
    m = manifest.build(warehouses={"main": wh}, switches={"harmonize_nbr": True, "nbr_screen": 0.10},
                       note="test")
    for key in ["git_commit", "git_branch", "date", "warehouses", "switches", "packages", "note"]:
        assert key in m
    assert m["warehouses"] == {"main": {"path": str(wh), "sha256": manifest.sha256_of(wh)}}
    assert m["switches"] == {"harmonize_nbr": True, "nbr_screen": 0.10}
    assert m["packages"]["python"] == sys.version.split()[0]
    for pkg in ["duckdb", "numpy", "pandas", "scipy", "statsmodels", "scikit-learn"]:
        assert pkg in m["packages"]
    assert len(m["git_commit"]) == 40
    out = manifest.write(tmp_path / "results", m)
    assert out == tmp_path / "results" / "manifest.json"
    assert json.loads(out.read_text()) == m


def test_missing_warehouse_is_recorded_not_hashed(tmp_path):
    m = manifest.build(warehouses={"gone": tmp_path / "none.duckdb"}, switches={})
    assert m["warehouses"]["gone"]["sha256"] is None
