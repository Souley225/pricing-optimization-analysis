"""Cherche le prix qui maximise le revenu ou la marge selon la demande prédite."""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import hydra
import joblib
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy.optimize import minimize

from src.utils.metrics import expected_margin, expected_revenue
from src.utils.paths import CONFIG_DIR, MODELS_DIR

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    optimized_price: float
    expected_volume: float
    expected_revenue: float
    expected_margin: float


class PriceOptimizer:
    """Optimise un prix à partir d'un modèle de demande."""

    def __init__(
        self, model: Any, scaler: Any, feature_names: list[str], cost_ratio: float = 0.6
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
        self.cost_ratio = cost_ratio
        self._price_idx = feature_names.index("price")
        self._log_price_idx = feature_names.index("log_price")

    @classmethod
    def from_disk(cls, cost_ratio: float = 0.6) -> "PriceOptimizer":
        return cls(
            model=joblib.load(MODELS_DIR / "lightgbm_model.joblib"),
            scaler=joblib.load(MODELS_DIR / "scaler.joblib"),
            feature_names=joblib.load(MODELS_DIR / "feature_names.joblib"),
            cost_ratio=cost_ratio,
        )

    def predict_demand(self, features: np.ndarray, price: float) -> float:
        """Demande prédite si le produit était vendu à `price`."""
        features = features.copy()
        features[self._price_idx] = price
        features[self._log_price_idx] = np.log1p(price)
        return float(self.model.predict(self.scaler.transform(features.reshape(1, -1)))[0])

    def optimize(
        self,
        features: np.ndarray,
        current_price: float,
        objective: str = "revenue",
        min_price: float | None = None,
        max_price: float | None = None,
        max_change: float = 0.2,
    ) -> OptimizationResult:
        lower = max(current_price * (1 - max_change), min_price or 0.01)
        upper = min(current_price * (1 + max_change), max_price or current_price * 2)
        if lower > upper:
            raise ValueError(f"Contraintes incompatibles : aucun prix entre {lower} et {upper}")

        def loss(x: np.ndarray) -> float:
            demand = self.predict_demand(features, x[0])
            if objective == "margin":
                return -expected_margin(x[0], demand, self.cost_ratio)
            return -expected_revenue(x[0], demand)

        solution = minimize(
            loss,
            x0=[current_price],
            method="SLSQP",
            bounds=[(lower, upper)],
            options={"maxiter": 100, "ftol": 1e-6},
        )
        price = float(solution.x[0])
        volume = self.predict_demand(features, price)
        return OptimizationResult(
            optimized_price=round(price, 2),
            expected_volume=round(volume, 2),
            expected_revenue=round(expected_revenue(price, volume), 2),
            expected_margin=round(expected_margin(price, volume, self.cost_ratio), 2),
        )


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Recommande un prix pour un échantillon de couples magasin / famille."""
    settings = cfg.optimize
    optimizer = PriceOptimizer.from_disk(settings.cost_ratio)

    processed_dir = Path(cfg.data.processed_dir)
    products = (
        pd.read_parquet(processed_dir / "test_features.parquet")
        .assign(store=lambda df: df["store_nbr"])
        .groupby(["store", "family"], observed=True)[[*optimizer.feature_names, "sales"]]
        .mean()
    )
    products = products.sample(min(settings.n_products, len(products)), random_state=cfg.seed)

    rows = []
    for (store, family), product in products.iterrows():
        result = optimizer.optimize(
            product[optimizer.feature_names].to_numpy(),
            product["price"],
            objective=settings.objective,
            min_price=settings.min_price,
            max_price=settings.max_price,
            max_change=settings.max_change,
        )
        rows.append(
            {
                "product_id": f"{store}_{family}",
                "current_price": product["price"],
                "current_volume": product["sales"],
                **asdict(result),
            }
        )

    output = processed_dir / "recommendations.parquet"
    pd.DataFrame(rows).to_parquet(output, index=False)
    logger.info("%d recommandations écrites dans %s", len(rows), output)


if __name__ == "__main__":
    main()
