"""Évalue le modèle sur le jeu de test et mesure l'élasticité par famille."""

import logging
from pathlib import Path

import hydra
import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.features.build_features import FEATURES, load_xy
from src.utils.metrics import price_elasticity, regression_metrics
from src.utils.paths import CONFIG_DIR, FIGURES_DIR, MODELS_DIR

logger = logging.getLogger(__name__)


def plot_feature_importance(importance: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    pd.Series(importance, index=FEATURES).sort_values().plot.barh(ax=ax)
    ax.set(title="Importance des features", xlabel="Nombre de coupures")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: Path, seed: int) -> None:
    sample = np.random.default_rng(seed).permutation(len(y_true))[:10_000]
    y_true, y_pred = y_true[sample], y_pred[sample]
    limit = max(y_true.max(), y_pred.max())

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(y_true, y_pred, alpha=0.3, s=5)
    ax.plot([0, limit], [0, limit], "r--")
    ax.set(title="Ventes prédites et ventes réelles", xlabel="Réel", ylabel="Prédit")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    test_path = Path(cfg.data.processed_dir) / "test_features.parquet"
    X, y = load_xy(test_path)
    model = joblib.load(MODELS_DIR / "lightgbm_model.joblib")
    y_pred = model.predict(joblib.load(MODELS_DIR / "scaler.joblib").transform(X))
    metrics = regression_metrics(y, y_pred)
    logger.info("Test : %s", metrics)

    sales = pd.read_parquet(test_path, columns=["family", "price", "sales"])
    elasticities = {
        family: price_elasticity(group["price"].to_numpy(), group["sales"].to_numpy())
        for family, group in sales.groupby("family", observed=True)
    }

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_feature_importance(model.feature_importances_, FIGURES_DIR / "feature_importance.png")
    plot_predictions(y, y_pred, FIGURES_DIR / "predictions_vs_actual.png", cfg.seed)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
        mlflow.log_dict(elasticities, "elasticities.json")
        mlflow.log_artifacts(str(FIGURES_DIR), "figures")


if __name__ == "__main__":
    main()
