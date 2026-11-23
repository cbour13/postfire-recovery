"""Where the model reads and writes (Phase 8; Christian, Nov 17, 2026: the
model reads the new results only).

RESULTS         the results of the Nov 17 rerun on the corrected data and the
                new kept sample; the model reads its censoring weights there
MODEL_OUT       the model's own tables, checkpoints and manifest
FIGURES         the model's figures
REGISTERED_FOLDS  the fold assignment of the Nov 9 run, tracked, so the fold
                check reads nothing from the archived results

No other file in model/ names a results or figures folder
(tests/test_model_paths.py). The archive (data/results, data/archive_v1,
docs/archive/figures_v1) is never read or written by the model. On Nov 23
the figures of the rerun moved from docs/figures_v2 to docs/figures, and the
Nov 8 to 9 figures from docs/figures to docs/archive/figures_v1 (Phase 9).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
RESULTS = ROOT / "data" / "results_v2"
MODEL_OUT = RESULTS / "model"
FIGURES = ROOT / "docs" / "figures"
IPCW_WEIGHTS = RESULTS / "ipcw_weights.parquet"
REGISTERED_FOLDS = ROOT / "model" / "registered_folds.csv"
