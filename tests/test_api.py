
from fastapi.testclient import TestClient

from app.main import app


def test_root_endpoint():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "healthy"
    assert data["criteo_model_loaded"] is True
    assert data["hillstrom_model_loaded"] is True


def test_campaign_history_endpoint():
    with TestClient(app) as client:
        response = client.get("/campaigns")

    assert response.status_code == 200

    data = response.json()

    assert "total_returned" in data
    assert "campaigns" in data


def test_campaign_history_filter():
    with TestClient(app) as client:
        response = client.get(
            "/campaigns",
            params={"dataset": "Criteo", "limit": 10}
        )

    assert response.status_code == 200

    for campaign in response.json()["campaigns"]:
        assert campaign["dataset"].lower() == "criteo"
