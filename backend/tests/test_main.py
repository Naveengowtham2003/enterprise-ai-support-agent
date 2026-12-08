
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_root_endpoint_status_code():
    response = client.get("/")

    assert response.status_code == 200


def test_root_endpoint_response():
    response = client.get("/")

    data = response.json()

    assert data["application"] == "Enterprise AI Support & Operations Agent"
    assert data["status"] == "running"
    assert data["version"] == "0.1.0"
    assert data["environment"] == "development"


def test_health_endpoint_status_code():
    response = client.get("/health")

    assert response.status_code == 200


def test_health_endpoint_response():
    response = client.get("/health")

    assert response.json() == {
        "status": "healthy",
        "service": "backend",
    }
