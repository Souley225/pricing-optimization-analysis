"""Choisit ensemble les prix des 11 produits d'un magasin.

Optimiser un produit isolément ignore que ses clients se reportent sur ses voisins de
rayon. Ici l'objectif est le profit de toute la gamme, moyenné sur les tirages du modèle,
avec une pénalité sur son incertitude.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from pricing.data import N_PRODUCTS
from pricing.demand import DemandModel


@dataclass
class StoreState:
    """Situation actuelle d'un magasin. Tableaux de taille P, prix en dollars par once."""

    price: np.ndarray
    cost: np.ndarray
    volume: np.ndarray
    low: np.ndarray  # plage de prix déjà observée dans ce magasin
    high: np.ndarray


def store_states(panel: pd.DataFrame, recent_weeks: int = 26) -> dict[int, StoreState]:
    """Médianes hors promotion des dernières semaines : le régime de croisière du magasin."""
    recent = panel[panel["week"] > panel["week"].max() - recent_weeks]
    regular = recent[(recent["feature"] == 0) & (recent["deal"] == 0)]
    keys = ["store", "product"]
    values = ["price", "cost", "log_volume"]
    # Les produits toujours en promotion gardent leur médiane toutes semaines confondues.
    state = regular.groupby(keys)[values].median()
    state = state.combine_first(recent.groupby(keys)[values].median())
    bounds = panel.groupby(keys)["price"].quantile([0.05, 0.95]).unstack()

    states = {}
    for store, frame in state.groupby(level="store"):
        if len(frame) < N_PRODUCTS:
            continue
        low, high = bounds.loc[store].to_numpy().T
        price = frame["price"].to_numpy()
        states[int(store)] = StoreState(
            price=price,
            cost=frame["cost"].to_numpy(),
            volume=np.exp(frame["log_volume"].to_numpy()),
            low=np.minimum(low, price),
            high=np.maximum(high, price),
        )
    return states


def store_draws(model: DemandModel, store: int, n: int = 500, seed: int = 0) -> np.ndarray:
    """Matrices d'élasticité (n, P, P) plausibles pour ce magasin."""
    draws = model.sample_elasticities(n, np.random.default_rng(seed))
    diagonal = np.arange(N_PRODUCTS)
    draws[:, diagonal, diagonal] += model.own_deviation[:, np.searchsorted(model.stores, store)]
    return draws


def volumes(state: StoreState, price: np.ndarray, elasticities: np.ndarray) -> np.ndarray:
    """Volumes (n, P) attendus si la gamme passe aux prix `price`."""
    return state.volume * np.exp(elasticities @ np.log(price / state.price))


def profits(state: StoreState, price: np.ndarray, elasticities: np.ndarray) -> np.ndarray:
    """Profit hebdomadaire (n,) de la gamme pour chaque tirage."""
    return volumes(state, price, elasticities) @ (price - state.cost)


def price_weights(state: StoreState) -> np.ndarray:
    """Part de chaque produit dans le chiffre d'affaires actuel du rayon."""
    revenue = state.price * state.volume
    return revenue / revenue.sum()


def optimize_range(
    state: StoreState,
    elasticities: np.ndarray,
    max_change: float = 0.1,
    max_index_change: float = 0.0,
    risk_aversion: float = 0.5,
) -> np.ndarray:
    """Prix qui maximisent profit moyen - risk_aversion x écart-type.

    Chaque prix reste à moins de `max_change` du prix actuel et dans la plage déjà
    pratiquée : le modèle n'a rien appris en dehors. Le prix moyen du rayon, pondéré par les
    ventes en valeur, ne monte pas de plus de `max_index_change` : les données ne disent pas
    combien de clients partiraient chez un concurrent si tout le rayon augmentait.
    """
    low = np.log(np.maximum(state.low / state.price, 1 - max_change))
    high = np.log(np.minimum(state.high / state.price, 1 + max_change))
    base = profits(state, state.price, elasticities[:1])[0]
    weights = price_weights(state)

    def loss(x: np.ndarray) -> tuple[float, np.ndarray]:
        price = state.price * np.exp(x)
        volume = state.volume * np.exp(elasticities @ x)
        margin = price - state.cost
        profit = volume @ margin
        gradient = volume * price + np.einsum("np,npk,p->nk", volume, elasticities, margin)
        centered = profit - profit.mean()
        sd = profit.std() + 1e-9
        slope = gradient.mean(0) - risk_aversion * (centered @ gradient) / len(profit) / sd
        return -(profit.mean() - risk_aversion * sd) / base, -slope / base

    solution = minimize(
        loss,
        np.zeros(N_PRODUCTS),
        jac=True,
        method="SLSQP",
        bounds=list(zip(low, high, strict=True)),
        constraints={
            "type": "ineq",
            "fun": lambda x: np.log1p(max_index_change) - weights @ x,
            "jac": lambda _: -weights,
        },
        options={"ftol": 1e-9, "maxiter": 300},
    )
    if not solution.success:
        raise RuntimeError(f"Optimisation interrompue : {solution.message}")
    return state.price * np.exp(solution.x)
