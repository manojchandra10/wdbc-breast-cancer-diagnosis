"""Shared setup for the tests. They are run with `python -m pytest validation -q`."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def bundled_raw():
    """The data set in the layout of the raw file, built from the copy that ships with scikit-learn."""
    spec = importlib.util.spec_from_file_location("make_wdbc_csv", ROOT / "data" / "make_wdbc_csv.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build()
