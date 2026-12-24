"""Métriques de régression et métriques métier."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def price_elasticity(prices: np.ndarray, quantities: np.ndarray) -> float:
    """Pente de la régression log(quantité) ~ log(prix).

    Renvoie 0 s'il y a moins de deux points exploitables ou si le prix ne varie pas.
    """
    valid = (prices > 0) & (quantities > 0)
    if valid.sum() < 2:
        return 0.0
    cov = np.cov(np.log(prices[valid]), np.log(quantities[valid]))
    return float(cov[0, 1] / cov[0, 0]) if cov[0, 0] else 0.0


def expected_revenue(price: float, quantity: float) -> float:
    return price * quantity


def expected_margin(price: float, quantity: float, cost_ratio: float = 0.6) -> float:
    return price * (1 - cost_ratio) * quantity
