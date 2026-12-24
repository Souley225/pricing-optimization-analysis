"""Tests de l'API avec le modèle publié dans models/."""

import pytest
from fastapi.testclient import TestClient

from pricing.api import app

client = TestClient(app)


def test_every_store_gets_a_profitable_plan():
    for store in client.get("/stores").json():
        plan = client.post("/optimize", json={"store": store}).json()
        assert plan["gain_pct"] >= 0
        assert plan["price_index_change_pct"] <= 0.1
        assert not any(p["outside_observed_range"] for p in plan["products"])


def test_current_prices_change_nothing():
    products = client.post("/optimize", json={"store": 2}).json()["products"]
    prices = [p["current_price"] for p in products]
    plan = client.post("/simulate", json={"store": 2, "prices": prices}).json()
    assert plan["gain_pct"] == 0
    assert plan["profit"] == plan["current_profit"]


def test_product_effects_add_up_to_the_store_gain():
    plan = client.post("/optimize", json={"store": 2}).json()
    total = sum(p["profit_change"] for p in plan["products"])
    assert total == pytest.approx(plan["profit"] - plan["current_profit"], abs=0.1)


def test_network_matches_the_store_plans():
    network = client.post("/network", json={}).json()
    assert [row["store"] for row in network] == client.get("/stores").json()
    plan = client.post("/optimize", json={"store": network[0]["store"]}).json()
    assert network[0]["gain_pct"] == pytest.approx(plan["gain_pct"], abs=0.06)
    assert all(row["gain_pct_p5"] <= row["gain_pct"] <= row["gain_pct_p95"] for row in network)


def test_unusual_price_is_flagged():
    products = client.post("/optimize", json={"store": 2}).json()["products"]
    prices = [p["current_price"] for p in products]
    prices[0] = 15
    plan = client.post("/simulate", json={"store": 2, "prices": prices}).json()
    assert [p["outside_observed_range"] for p in plan["products"]] == [True] + [False] * 10
    assert plan["products"][0]["units"] < products[0]["current_units"]


@pytest.mark.parametrize(
    ("endpoint", "payload", "status"),
    [
        ("/optimize", {"store": 9999}, 404),
        ("/optimize", {"store": 2, "max_change": 2}, 422),
        ("/simulate", {"store": 2, "prices": [1.0]}, 422),
        ("/simulate", {"store": 2, "prices": [-1.0] * 11}, 422),
    ],
)
def test_invalid_requests(endpoint, payload, status):
    assert client.post(endpoint, json=payload).status_code == status
