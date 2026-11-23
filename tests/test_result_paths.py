"""analysis/result_paths.py: result and figure folders, by default the Nov 8
to 9 locations, moved by RESULTS_DIR and FIGURES_DIR for the Phase 5 rerun.

Hand-worked: unset or empty -> data/results and docs/archive/figures_v1;
"data/results_v2" -> <project>/data/results_v2; an absolute path is used as it is.
(Figure folder paths changed on Nov 23, Phase 9, with Christian's approval,
when docs/figures became docs/archive/figures_v1 and docs/figures_v2 became
docs/figures; nothing else in this test changed.)
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import result_paths  # noqa: E402


def test_resolve_by_hand():
    default = ROOT / "data" / "results"
    assert result_paths.resolve(None, default) == default
    assert result_paths.resolve("", default) == default
    assert result_paths.resolve("data/results_v2", default) == ROOT / "data" / "results_v2"
    assert result_paths.resolve("/tmp/somewhere", default) == Path("/tmp/somewhere")


def test_defaults_and_environment(monkeypatch):
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    monkeypatch.delenv("FIGURES_DIR", raising=False)
    m = importlib.reload(result_paths)
    assert m.RESULTS == ROOT / "data" / "results" == m.ARCHIVE and m.FIGURES == ROOT / "docs" / "archive" / "figures_v1"
    monkeypatch.setenv("RESULTS_DIR", "data/results_v2")
    monkeypatch.setenv("FIGURES_DIR", "docs/figures")
    m = importlib.reload(result_paths)
    assert m.RESULTS == ROOT / "data" / "results_v2" and m.FIGURES == ROOT / "docs" / "figures"
    assert m.ARCHIVE == ROOT / "data" / "results"
    monkeypatch.delenv("RESULTS_DIR")
    monkeypatch.delenv("FIGURES_DIR")
    importlib.reload(result_paths)
