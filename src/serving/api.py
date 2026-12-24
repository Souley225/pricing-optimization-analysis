"""API FastAPI de recommandation de prix."""

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.optimize_prices import PriceOptimizer
from src.utils.metrics import expected_margin, expected_revenue

VERSION = "1.0.0"

app = FastAPI(
    title="Pricing Optimization API",
    description="Recommandation de prix à partir de la demande estimée",
    version=VERSION,
)
optimizer = PriceOptimizer.from_disk()


class PriceConstraints(BaseModel):
    min_price: float | None = Field(None, ge=0, description="Prix minimum absolu")
    max_price: float | None = Field(None, ge=0, description="Prix maximum absolu")
    max_change: float = Field(0.2, ge=0, le=1, description="Variation maximale relative")


class RecommendRequest(BaseModel):
    product_id: str = Field(examples=["GROCERY_I_1"])
    current_price: float = Field(gt=0, examples=[4.50])
    current_volume: float = Field(100.0, ge=0)
    constraints: PriceConstraints = PriceConstraints()
    features: dict[str, float] = Field({}, description="Features du modèle, 0 par défaut")


class RecommendResponse(BaseModel):
    recommended_price: float
    expected_volume: float
    expected_revenue: float
    expected_margin: float
    price_change_pct: float
    revenue_uplift_pct: float
    model_version: str


class SimulateRequest(BaseModel):
    product_id: str
    current_price: float = Field(gt=0)
    price_variations: list[float] = [-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2]
    features: dict[str, float] = {}


class SimulationResult(BaseModel):
    price_variation: float
    price: float
    expected_volume: float
    expected_revenue: float
    expected_margin: float


class SimulateResponse(BaseModel):
    product_id: str
    current_price: float
    simulations: list[SimulationResult]


def feature_vector(values: dict[str, float]) -> np.ndarray:
    return np.array([values.get(name, 0.0) for name in optimizer.feature_names])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy", "version": VERSION}


@app.post("/recommend_price")
def recommend_price(request: RecommendRequest) -> RecommendResponse:
    """Prix qui maximise le revenu attendu, dans la limite des contraintes."""
    try:
        result = optimizer.optimize(
            feature_vector(request.features),
            request.current_price,
            **request.constraints.model_dump(),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    price = request.current_price
    revenue = expected_revenue(price, request.current_volume)
    uplift = (result.expected_revenue - revenue) / revenue * 100 if revenue else 0
    return RecommendResponse(
        recommended_price=result.optimized_price,
        expected_volume=result.expected_volume,
        expected_revenue=result.expected_revenue,
        expected_margin=result.expected_margin,
        price_change_pct=round((result.optimized_price - price) / price * 100, 2),
        revenue_uplift_pct=round(uplift, 2),
        model_version=VERSION,
    )


@app.post("/simulate")
def simulate(request: SimulateRequest) -> SimulateResponse:
    """Demande, revenu et marge attendus pour chaque variation de prix."""
    features = feature_vector(request.features)
    simulations = []
    for variation in request.price_variations:
        price = request.current_price * (1 + variation)
        volume = optimizer.predict_demand(features, price)
        simulations.append(
            SimulationResult(
                price_variation=variation,
                price=round(price, 2),
                expected_volume=round(volume, 2),
                expected_revenue=round(expected_revenue(price, volume), 2),
                expected_margin=round(expected_margin(price, volume, optimizer.cost_ratio), 2),
            )
        )
    return SimulateResponse(
        product_id=request.product_id,
        current_price=request.current_price,
        simulations=simulations,
    )
