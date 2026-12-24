import numpy as np
import pytest

from pricing.data import N_PRODUCTS
from pricing.optimize import StoreState, optimize_range, price_weights, profits


@pytest.fixture
def state() -> StoreState:
    ones = np.ones(N_PRODUCTS)
    return StoreState(price=ones, cost=0.6 * ones, volume=100 * ones, low=0.5 * ones, high=2 * ones)


def elasticities(own: np.ndarray, cross: float = 0.0) -> np.ndarray:
    matrix = np.full((N_PRODUCTS, N_PRODUCTS), cross)
    np.fill_diagonal(matrix, own)
    return matrix[None]


def test_matches_textbook_price(state):
    # Sans report ni contrainte active, l'optimum est coût x e / (1 + e) = 0,6 x 3 / 2.
    price = optimize_range(state, elasticities(np.full(N_PRODUCTS, -3.0)), 0.3, 1.0)
    np.testing.assert_allclose(price, 0.9, atol=1e-3)


def test_respects_constraints_and_improves_profit(state):
    draws = elasticities(np.linspace(-4, -1.5, N_PRODUCTS), cross=0.1)
    price = optimize_range(state, draws, max_change=0.1, max_index_change=0.0)
    assert np.all(np.abs(price - 1) <= 0.1 + 1e-6)
    assert price_weights(state) @ np.log(price) <= 1e-6
    assert profits(state, price, draws)[0] > profits(state, state.price, draws)[0]


def test_never_leaves_observed_range(state):
    state.high[:] = 1.02
    price = optimize_range(state, elasticities(np.full(N_PRODUCTS, -1.1)), 0.3, 1.0)
    assert price.max() <= 1.02 + 1e-6
