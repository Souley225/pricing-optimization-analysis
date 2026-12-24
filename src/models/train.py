"""Entraîne la baseline ElasticNet et le modèle LightGBM."""

import logging
from pathlib import Path
from typing import Any

import hydra
import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
from omegaconf import DictConfig, OmegaConf
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from src.features.build_features import FEATURES, load_xy
from src.utils.metrics import regression_metrics
from src.utils.paths import CONFIG_DIR, MODELS_DIR

logger = logging.getLogger(__name__)

Split = tuple[np.ndarray, np.ndarray]


def fit_lightgbm(
    train: Split, val: Split, params: dict[str, Any], early_stopping_rounds: int
) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**params).fit(
        *train,
        eval_set=[val],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )


def tune_lightgbm(train: Split, val: Split, params: dict[str, Any], cfg: DictConfig) -> dict:
    """Recherche Optuna sur le RMSE de validation, à partir des paramètres par défaut."""

    def objective(trial: optuna.Trial) -> float:
        candidate = params | {
            "num_leaves": trial.suggest_int("num_leaves", 16, 128),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        }
        model = fit_lightgbm(train, val, candidate, cfg.model.early_stopping_rounds)
        return regression_metrics(val[1], model.predict(val[0]))["rmse"]

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=cfg.seed))
    study.optimize(objective, n_trials=cfg.optuna.n_trials, timeout=cfg.optuna.timeout)
    return params | study.best_params


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    processed_dir = Path(cfg.data.processed_dir)
    X_train, y_train = load_xy(processed_dir / "train_features.parquet")
    X_val, y_val = load_xy(processed_dir / "val_features.parquet")

    scaler = StandardScaler().fit(X_train)
    train, val = (scaler.transform(X_train), y_train), (scaler.transform(X_val), y_val)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)

    with mlflow.start_run(run_name="elasticnet"):
        params = OmegaConf.to_container(cfg.model.elasticnet)
        baseline = ElasticNet(**params).fit(*train)
        metrics = regression_metrics(y_val, baseline.predict(val[0]))
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        logger.info("ElasticNet : %s", metrics)

    with mlflow.start_run(run_name="lightgbm"):
        params = OmegaConf.to_container(cfg.model.lightgbm)
        if cfg.optuna.enabled:
            params = tune_lightgbm(train, val, params, cfg)
        model = fit_lightgbm(train, val, params, cfg.model.early_stopping_rounds)
        metrics = regression_metrics(y_val, model.predict(val[0]))
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        logger.info("LightGBM : %s", metrics)

        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
        joblib.dump(FEATURES, MODELS_DIR / "feature_names.joblib")
        joblib.dump(model, MODELS_DIR / "lightgbm_model.joblib")
        mlflow.log_artifacts(str(MODELS_DIR), "model")


if __name__ == "__main__":
    main()
