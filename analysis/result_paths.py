"""Where the analysis scripts read and write their result files and figures.

By default the Nov 8 to 9 locations, data/results and docs/figures, so every
script and test behaves as before. The Phase 5 rerun (plan brief v13) sets
RESULTS_DIR=data/results_v2 and FIGURES_DIR=docs/figures_v2 in the
environment (analysis/run_all.py does), so the corrected results never
overwrite the old ones: data/results holds the archived results that the
old-against-new table compares with.

A relative path is taken from the project folder.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "results"             # the Nov 8 to 9 results; a v2 run never writes here
ARCHIVE_FIGURES = ROOT / "docs" / "figures"


def resolve(value, default):
    """The folder named by an environment value, or the default when unset or empty."""
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


RESULTS = resolve(os.environ.get("RESULTS_DIR"), ARCHIVE)
FIGURES = resolve(os.environ.get("FIGURES_DIR"), ARCHIVE_FIGURES)
