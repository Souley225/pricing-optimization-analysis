"""Système de demande log-log, estimé produit par produit.

Pour le produit b, le magasin s et la semaine t :

    log(volume) = a_sb + somme_k E_bk log(prix_k) + effets des prix passés
                  + promotion + saison + tendance

`E` est la matrice des élasticités : la diagonale donne l'effet du prix d'un produit
sur ses propres ventes, le reste les reports d'un produit à l'autre.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from pricing.data import LOG_PRICES, N_PRODUCTS, PANEL

MODEL = Path("models/demand.npz")
SEASON = ["sin1", "cos1", "sin2", "cos2", "trend"]
PROMO = ["feature", "deal"]


def add_regressors(panel: pd.DataFrame, n_lags: int) -> pd.DataFrame:
    """Ajoute saison, tendance et prix passés. Une semaine manquante donne un lag manquant."""
    week = panel["week"]
    out = panel.assign(
        sin1=np.sin(2 * np.pi * week / 52),
        cos1=np.cos(2 * np.pi * week / 52),
        sin2=np.sin(4 * np.pi * week / 52),
        cos2=np.cos(4 * np.pi * week / 52),
        trend=(week - 100) / 52,
    )
    own = np.log(panel.set_index(["store", "product", "week"])["price"])
    for lag in range(1, n_lags + 1):
        index = pd.MultiIndex.from_arrays([panel["store"], panel["product"], week - lag])
        out[f"lag{lag}"] = own.reindex(index).to_numpy()
    return out.dropna(ignore_index=True)


def demean(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """Retire l'effet fixe magasin."""
    means = frame.groupby("store")[columns].mean()
    return frame[columns].to_numpy() - means.loc[frame["store"]].to_numpy(), means


def clustered_ols(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[Any, Any]:
    """Moindres carrés avec covariance robuste par grappe."""
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    scores = pd.DataFrame(X * (y - X @ beta)[:, None]).groupby(groups).sum().to_numpy()
    n = len(scores)
    return beta, n / (n - 1) * bread @ scores.T @ scores @ bread


def combine_with_prior(
    beta: np.ndarray, cov: np.ndarray, mean: np.ndarray, sd: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior normal : moyenne de l'estimation et de l'a priori, pondérée par leur précision."""
    precision = np.linalg.inv(cov)
    posterior_cov = np.linalg.inv(precision + np.diag(1 / sd**2))
    return posterior_cov @ (precision @ beta + mean / sd**2), posterior_cov


def store_deviations(X: np.ndarray, residuals: np.ndarray, stores: pd.Series) -> pd.Series:
    """Écart de sensibilité au prix de chaque magasin, rapproché de zéro s'il est imprécis."""
    frame = pd.DataFrame({"store": stores.to_numpy(), "xy": X * residuals, "xx": X**2})
    sums = frame.groupby("store").sum()
    slope = sums["xy"] / sums["xx"]
    fitted = slope.loc[stores].to_numpy() * X
    noise = pd.Series((residuals - fitted) ** 2).groupby(stores.to_numpy()).mean() / sums["xx"]
    between = max(slope.var() - noise.mean(), 0)
    return slope * between / (between + noise)


@dataclass
class DemandModel:
    stores: np.ndarray  # (S,)
    columns: list[str]
    beta: np.ndarray  # (P, K) moyenne a posteriori
    cov: np.ndarray  # (P, K, K)
    intercept: np.ndarray  # (P, S)
    own_deviation: np.ndarray  # (P, S)

    @classmethod
    def fit(cls, panel: pd.DataFrame, params: dict[str, Any]) -> "DemandModel":
        lags = [f"lag{i}" for i in range(1, params["n_lags"] + 1)]
        columns = [*LOG_PRICES, *lags, *PROMO, *SEASON]
        prior = params["prior"]
        kinds = ["cross"] * N_PRODUCTS + ["lag"] * len(lags) + ["promo"] * 2 + ["season"] * 5
        stores = np.sort(panel["store"].unique())

        betas, covs, intercepts, deviations = [], [], [], []
        for product, frame in add_regressors(panel, params["n_lags"]).groupby("product"):
            data, means = demean(frame, [*columns, "log_volume"])
            X, y = data[:, :-1], data[:, -1]
            kind = kinds.copy()
            kind[product] = "own"
            mean, sd = np.array([prior[k] for k in kind], dtype=float).T
            blocks = frame["week"].to_numpy() // params["block_weeks"]
            beta, cov = combine_with_prior(*clustered_ols(X, y, blocks), mean, sd)

            deviation = store_deviations(X[:, product], y - X @ beta, frame["store"])
            level = means["log_volume"] - means[columns] @ beta
            level -= deviation * means[LOG_PRICES[product]]
            betas.append(beta)
            covs.append(cov)
            intercepts.append(level.reindex(stores))
            deviations.append(deviation.reindex(stores))
        return cls(stores, columns, *map(np.array, (betas, covs, intercepts, deviations)))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """log(volume) pour un panel passé par `add_regressors`."""
        product = frame["product"].to_numpy()
        store = np.searchsorted(self.stores, frame["store"])
        own = np.log(frame["price"].to_numpy())
        return (
            self.intercept[product, store]
            + (frame[self.columns].to_numpy() * self.beta[product]).sum(axis=1)
            + self.own_deviation[product, store] * own
        )

    def _long_run_map(self) -> np.ndarray:
        """Matrices (P, P, K) qui passent des coefficients aux élasticités de long terme."""
        maps = np.zeros((N_PRODUCTS, N_PRODUCTS, len(self.columns)))
        maps[:, range(N_PRODUCTS), range(N_PRODUCTS)] = 1
        for i, column in enumerate(self.columns):
            if column.startswith("lag"):
                maps[range(N_PRODUCTS), range(N_PRODUCTS), i] = 1
        return maps

    def elasticities(self) -> np.ndarray:
        """Élasticités (P, P) d'un changement de prix durable, stockage compris."""
        return np.einsum("bpk,bk->bp", self._long_run_map(), self.beta)

    def sample_elasticities(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Tirages (n, P, P) dans la distribution a posteriori."""
        maps = self._long_run_map()
        return np.stack(
            [
                rng.multivariate_normal(self.beta[b], self.cov[b], size=n) @ maps[b].T
                for b in range(N_PRODUCTS)
            ],
            axis=1,
        )

    def save(self, path: Path = MODEL) -> None:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path = MODEL) -> "DemandModel":
        with np.load(path) as arrays:
            data = dict(arrays)
        return cls(**data | {"columns": data["columns"].tolist()})


def load_params() -> dict[str, Any]:
    return yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))


def main() -> None:
    model = DemandModel.fit(pd.read_parquet(PANEL), load_params()["model"])
    model.save()
    print(json.dumps(np.diag(model.elasticities()).round(2).tolist()))


if __name__ == "__main__":
    main()
