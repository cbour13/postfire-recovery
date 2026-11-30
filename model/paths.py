"""Where the model reads and writes (the model reads the new results only).

RESULTS         the results of the rerun on the corrected data and the
                new kept sample; the model reads its censoring weights there
MODEL_OUT       the model's own tables, checkpoints and manifest
FIGURES         the model's figures
REGISTERED_FOLDS  the fold assignment of the first-round model run, tracked, so the fold
                check reads nothing from the archived results

No other file in model/ names a results or figures folder
(tests/test_model_paths.py). The archive (data/results, data/archive_v1,
docs/archive/figures_v1) is never read or written by the model. In a later
clean-up the figures of the rerun moved from docs/figures_v2 to docs/figures,
and the first-round figures from docs/figures to docs/archive/figures_v1.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
RESULTS = ROOT / "data" / "results_v2"
MODEL_OUT = RESULTS / "model"
FIGURES = ROOT / "docs" / "figures"
IPCW_WEIGHTS = RESULTS / "ipcw_weights.parquet"
REGISTERED_FOLDS = ROOT / "model" / "registered_folds.csv"
