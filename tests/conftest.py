import sys
from pathlib import Path

# Lets the test files import helpers.py from this folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_addoption(parser):
    # Tests that call Earth Engine over the network run only when asked
    # (a finding of the code audit at the start of the second round of
    # analysis); the suite is otherwise offline.
    parser.addoption("--ee", action="store_true", default=False,
                     help="run the tests that call Earth Engine")
