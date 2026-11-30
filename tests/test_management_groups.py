"""The targeting test's groups (analysis/management.treatment_groups;
decided before the time-to-recovery analysis was run):
  treated            record ended by management with years 1 and 2 natural
                     (last natural summer >= 2: first managed summer year 3+)
  never (main)       natural to the end of the data and no management record
  never (check)      no management record at all (reburned points included)

Hand-worked:
  management, last natural 5      -> treated
  management, last natural 2      -> treated (years 1 and 2 natural)
  management, last natural 1      -> neither (managed before summer 2 ended)
  none, no record                 -> never (main and check)
  none, a record dated after 2026 -> neither: the record exists
  reburn, no management record    -> check only
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import management  # noqa: E402


def test_treatment_groups_by_hand():
    natural_end = np.array(["management", "management", "management", "none", "none", "reburn"],
                           dtype=object)
    last_natural = np.array([5, 2, 1, 24, 24, 7])
    mgmt_year = np.array([2012, 2010, 2009, np.nan, 2030, np.nan])
    treated, never, check = management.treatment_groups(natural_end, last_natural, mgmt_year)
    assert treated.tolist() == [True, True, False, False, False, False]
    assert never.tolist() == [False, False, False, True, False, False]
    assert check.tolist() == [False, False, False, True, False, True]
