"""Tests de l'API avec le modèle publié dans models/."""

import pytest
from fastapi.testclient import TestClient

from src.serving.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "healthy"


def test_recommendation_respects_constraints():
    response = client.post(
        "/recommend_price",
        json={
            "product_id": "A",
            "current_price": 10,
            "constraints": {"min_price": 9.5, "max_price": 12, "max_change": 0.1},
        },
    )
    assert response.status_code == 200
    assert 9.5 <= response.json()["recommended_price"] <= 11


@pytest.mark.parametrize(
    "payload",
    [
        {"product_id": "A", "current_price": -5},
        {"product_id": "A", "current_price": 10, "constraints": {"min_price": 50}},
    ],
)
def test_invalid_request_is_rejected(payload):
    assert client.post("/recommend_price", json=payload).status_code == 422


def test_simulation_returns_one_result_per_variation():
    response = client.post(
        "/simulate",
        json={"product_id": "A", "current_price": 10, "price_variations": [-0.1, 0, 0.1]},
    )
    assert [s["price"] for s in response.json()["simulations"]] == [9, 10, 11]
