
from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_query_rejects_short_question():
    response = client.post(
        "/query",
        json={"question": "Hi"}
    )

    assert response.status_code == 422


def test_query_rejects_missing_question():
    response = client.post("/query", json={})

    assert response.status_code == 422
