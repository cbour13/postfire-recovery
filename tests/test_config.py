"""The registered inference settings (docs/hypotheses.md and the original
project plan, kept outside the repository: seed 42, 9,999 draws for the
family, 999 otherwise, 199 block refits, 95% intervals, 5% after Holm, year 15)
live in analysis/config.py, and the scripts
take them from there. This pins them; a change here is a change of
specification, not a technical fix.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import bootstrap  # noqa: E402
import config  # noqa: E402
import h4  # noqa: E402
import holm  # noqa: E402
import management  # noqa: E402
import stage1  # noqa: E402


def test_registered_values():
    assert config.SEED == 42
    assert config.LEVEL == 0.95
    assert config.ALPHA == 0.05
    assert config.HORIZON == 15
    assert config.N_DRAWS_WILD == 9999
    assert config.N_DRAWS_WILD_OTHER == 999
    assert config.N_DRAWS_CLUSTER == 999
    assert config.N_DRAWS_PIPELINE == 999
    assert config.N_DRAWS_BLOCK == 199


def test_scripts_take_their_settings_from_config():
    assert (stage1.SEED, stage1.LEVEL, stage1.N_DRAWS_FAMILY, stage1.N_DRAWS_OTHER,
            stage1.N_DRAWS_BLOCK) == (42, 0.95, 9999, 999, 199)
    assert (bootstrap.SEED, bootstrap.LEVEL, bootstrap.N_DRAWS) == (42, 0.95, 999)
    assert (h4.SEED, h4.LEVEL, h4.N_DRAWS, h4.N_PIPELINE_DRAWS, h4.HORIZON) == (42, 0.95, 9999, 999, 15)
    assert (management.SEED, management.HORIZON, management.ALPHA) == (42, 15, 0.05)
    assert holm.ALPHA == 0.05
    assert stage1.SEED is config.SEED and h4.N_DRAWS is config.N_DRAWS_WILD
