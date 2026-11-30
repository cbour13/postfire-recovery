"""Where the analysis scripts read and write their result files and figures.

By default the first-round locations, data/results and
docs/archive/figures_v1, so every script and test behaves as before. The
second-round full rerun of the recovery analysis sets
RESULTS_DIR=data/results_v2 and FIGURES_DIR=docs/figures in the environment
(analysis/run_all.py does), so the corrected results never overwrite the old
ones: data/results holds the archived results that the
old-against-new table compares with. In a later clean-up, after the results,
the rerun's figures moved from docs/figures_v2 to docs/figures and the
first-round figures from docs/figures to docs/archive/figures_v1.

A relative path is taken from the project folder.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "results"             # the first-round results; a v2 run never writes here
ARCHIVE_FIGURES = ROOT / "docs" / "archive" / "figures_v1"


def resolve(value, default):
    """The folder named by an environment value, or the default when unset or empty."""
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


RESULTS = resolve(os.environ.get("RESULTS_DIR"), ARCHIVE)
FIGURES = resolve(os.environ.get("FIGURES_DIR"), ARCHIVE_FIGURES)
