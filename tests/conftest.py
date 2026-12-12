
import sys
from pathlib import Path

import pytest

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.main as main


@pytest.fixture(autouse=True)
def mock_model_loading(monkeypatch):
    """Use dummy model bundles during API tests."""

    monkeypatch.setattr(
        main,
        "load_criteo_models",
        lambda: {"test_mode": True}
    )

    monkeypatch.setattr(
        main,
        "load_hillstrom_models",
        lambda: {"test_mode": True}
    )
