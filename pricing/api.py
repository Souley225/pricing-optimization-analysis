"""API : recommandation et simulation de prix pour un magasin."""

from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pricing.data import N_PRODUCTS, PRODUCTS, RAW, SIZES, build_panel
from pricing.demand import DemandModel
from pricing.optimize import (
    StoreState,
    optimize_range,
    price_weights,
    profits,
    store_draws,
    store_states,
    volumes,
)

app = FastAPI(
    title="Pricing API", description="Prix d'un rayon de jus d'orange, magasin par magasin"
)
model = DemandModel.load()
states = store_states(build_panel(pd.read_parquet(RAW)))

Price = Annotated[float, Field(gt=0, le=100)]


class OptimizeRequest(BaseModel):
    store: int
    max_change: float = Field(0.10, gt=0, le=0.30, description="Écart maximal par produit")
    max_index_change: float = Field(
        0.0, ge=0, le=0.10, description="Hausse autorisée du prix moyen du rayon"
    )


class SimulateRequest(BaseModel):
    store: int
    prices: list[Price] = Field(
        min_length=N_PRODUCTS, max_length=N_PRODUCTS, description="Prix en rayon, en dollars"
    )


class ProductPlan(BaseModel):
    name: str
    current_price: float
    price: float
    current_units: float
    units: float
    cost: float
    lowest_price: float
    highest_price: float
    profit_change: float
    profit_change_p5: float
    profit_change_p95: float
    outside_observed_range: bool


class NetworkRequest(BaseModel):
    max_change: float = Field(0.10, gt=0, le=0.30)
    max_index_change: float = Field(0.0, ge=0, le=0.10)


class StoreGain(BaseModel):
    store: int
    revenue: float
    current_profit: float
    profit_change: float
    gain_pct: float
    gain_pct_p5: float
    gain_pct_p95: float
    price_changes_pct: list[float] = Field(description="Un écart par produit")


class Plan(BaseModel):
    """Effet attendu d'un jeu de prix, par semaine. Fourchette à 90 % (p5 à p95)."""

    products: list[ProductPlan]
    current_profit: float
    profit: float
    gain_pct: float
    gain_pct_p5: float
    gain_pct_p95: float
    price_index_change_pct: float


def get_state(store: int) -> StoreState:
    if store not in states:
        raise HTTPException(status_code=404, detail=f"Magasin {store} inconnu")
    return states[store]


def build_plan(state: StoreState, price: np.ndarray, draws: np.ndarray) -> Plan:
    profit = profits(state, price, draws)
    current = float((state.price - state.cost) @ state.volume)
    gain = 100 * (profit / current - 1)
    all_volumes = volumes(state, price, draws)
    units = all_volumes.mean(axis=0) / SIZES
    change = all_volumes * (price - state.cost) - state.volume * (state.price - state.cost)
    low, high = np.quantile(change, [0.05, 0.95], axis=0)
    outside = (price < state.low * 0.999) | (price > state.high * 1.001)
    return Plan(
        products=[
            ProductPlan(
                name=name,
                current_price=round(state.price[i] * size, 2),
                price=round(price[i] * size, 2),
                current_units=round(state.volume[i] / size, 1),
                units=round(units[i], 1),
                cost=round(state.cost[i] * size, 2),
                lowest_price=round(state.low[i] * size, 2),
                highest_price=round(state.high[i] * size, 2),
                profit_change=round(change[:, i].mean(), 2),
                profit_change_p5=round(low[i], 2),
                profit_change_p95=round(high[i], 2),
                outside_observed_range=bool(outside[i]),
            )
            for i, (name, size) in enumerate(PRODUCTS)
        ],
        current_profit=round(current, 2),
        profit=round(profit.mean(), 2),
        gain_pct=round(gain.mean(), 1),
        gain_pct_p5=round(np.quantile(gain, 0.05), 1),
        gain_pct_p95=round(np.quantile(gain, 0.95), 1),
        price_index_change_pct=round(
            100 * np.expm1(price_weights(state) @ np.log(price / state.price)), 1
        ),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.get("/stores")
def stores() -> list[int]:
    return list(states)


@app.post("/optimize")
def optimize(request: OptimizeRequest) -> Plan:
    """Prix qui maximisent le profit du rayon, en tenant compte des reports entre produits."""
    state = get_state(request.store)
    draws = store_draws(model, request.store)
    price = optimize_range(state, draws, request.max_change, request.max_index_change)
    return build_plan(state, price, draws)


@app.post("/network")
def network(request: NetworkRequest) -> list[StoreGain]:
    """Le même calcul dans les 83 magasins, pour savoir où commencer."""
    gains = []
    for store, state in states.items():
        draws = store_draws(model, store)
        price = optimize_range(state, draws, request.max_change, request.max_index_change)
        current = float((state.price - state.cost) @ state.volume)
        change = profits(state, price, draws) - current
        low, high = np.quantile(change, [0.05, 0.95])
        gains.append(
            StoreGain(
                store=store,
                revenue=round(float(state.price @ state.volume), 2),
                current_profit=round(current, 2),
                profit_change=round(change.mean(), 2),
                gain_pct=round(100 * change.mean() / current, 2),
                gain_pct_p5=round(100 * low / current, 2),
                gain_pct_p95=round(100 * high / current, 2),
                price_changes_pct=(100 * (price / state.price - 1)).round(2).tolist(),
            )
        )
    return gains


@app.post("/simulate")
def simulate(request: SimulateRequest) -> Plan:
    """Effet attendu de prix choisis à la main."""
    state = get_state(request.store)
    # Un prix affiché au centime près est considéré comme inchangé.
    price = np.array(request.prices) / SIZES
    price = np.where(np.abs(price - state.price) * SIZES < 0.006, state.price, price)
    return build_plan(state, price, store_draws(model, request.store))
