import numpy as np
import pytest

from src.utils.metrics import expected_margin, price_elasticity, regression_metrics


def test_regression_metrics():
    metrics = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]))
    assert metrics == pytest.approx({"rmse": np.sqrt(2 / 3), "mae": 2 / 3, "r2": 0})


def test_margin():
    assert expected_margin(10, 100, cost_ratio=0.6) == pytest.approx(400)


def test_elasticity_recovers_known_value():
    prices = np.array([5.0, 10.0, 20.0, 40.0])
    assert price_elasticity(prices, 1000 * prices**-1.5) == pytest.approx(-1.5)


@pytest.mark.parametrize("prices", [[10.0], [10.0, 10.0]])
def test_elasticity_without_price_variation(prices):
    assert price_elasticity(np.array(prices), np.ones(len(prices))) == 0
