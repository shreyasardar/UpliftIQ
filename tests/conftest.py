
import pytest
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
