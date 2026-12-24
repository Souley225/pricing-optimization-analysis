"""Évalue le modèle sur des semaines futures et compare les stratégies de prix."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pricing.data import N_PRODUCTS, PANEL, PRODUCTS, STORES
from pricing.demand import DemandModel, add_regressors, load_params
from pricing.optimize import optimize_range, profits, store_draws, store_states
from pricing.robustness import compare_estimators

RESULTS = Path("reports/results.json")
WEAKER = 0.65  # rapport entre l'estimation la plus prudente (-1,9) et le modèle (-2,9)


def backtest(panel: pd.DataFrame, params: dict[str, Any]) -> tuple[dict[str, float], pd.DataFrame]:
    """Entraîne sans les dernières semaines, puis compare variations prédites et réelles."""
    settings = params["evaluate"]
    cutoff = panel["week"].max() - settings["test_weeks"]
    model = DemandModel.fit(panel[panel["week"] <= cutoff], params["model"])

    test = add_regressors(panel, params["model"]["n_lags"]).query("week > @cutoff")
    test = test.assign(predicted=model.predict(test), log_price=np.log(test["price"]))
    changes = test.groupby(["product", "store"])[["log_price", "log_volume", "predicted"]].diff()
    changes = changes[changes["log_price"].abs() > settings["min_price_change"]]

    margin = test["price"] - test["cost"]
    profit = pd.DataFrame(
        {
            "store": test["store"],
            "week": test["week"],
            "actual": np.exp(test["log_volume"]) * margin,
            "predicted": np.exp(test["predicted"]) * margin,
        }
    )
    weekly = profit.groupby(["store", "week"]).sum()
    ranks = [g["actual"].corr(g["predicted"], "spearman") for _, g in weekly.groupby("store")]
    same_sign = np.sign(changes["predicted"]) == np.sign(changes["log_volume"])
    metrics = {
        "price_changes": len(changes),
        "slope": np.polyfit(changes["predicted"], changes["log_volume"], 1)[0],
        "correlation": changes["predicted"].corr(changes["log_volume"]),
        "direction_accuracy": same_sign.mean(),
        "profit_rank_correlation": np.mean(ranks),
    }
    return {name: round(float(value), 3) for name, value in metrics.items()}, changes


def compare_strategies(model: DemandModel, panel: pd.DataFrame) -> pd.DataFrame:
    """Gain de profit (%) par magasin selon ce que l'optimiseur prend en compte."""
    rows = []
    for store, state in store_states(panel).items():
        draws = store_draws(model, store)
        current = profits(state, state.price, draws)[0]
        plans = {
            "joint": optimize_range(state, draws),
            "one_by_one": optimize_range(state, draws * np.eye(N_PRODUCTS)),
        }
        row: dict[str, float] = {"store": store}
        for name, price in plans.items():
            gain = profits(state, price, draws) / current - 1
            row[name] = 100 * gain.mean()
            row[f"{name}_p5"] = 100 * np.quantile(gain, 0.05)
        weaker = profits(state, plans["joint"], draws * WEAKER) / current - 1
        row["joint_weaker_elasticities"] = 100 * weaker.mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("store").round(2)


def sensitivity_by_neighbourhood(model: DemandModel) -> dict[str, float]:
    """Corrélation entre la sensibilité au prix d'un magasin et le profil de son quartier.

    Les élasticités étant négatives, une corrélation positive désigne des clients moins
    sensibles au prix.
    """
    deviation = pd.Series(model.own_deviation.mean(axis=0), index=model.stores)
    profile = pd.read_csv(STORES, index_col="store")
    return profile.corrwith(deviation).round(2).to_dict()


def plot_elasticities(matrix: np.ndarray, path: Path) -> None:
    names = [name for name, _ in PRODUCTS]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.imshow(matrix, cmap="RdBu", vmin=-3, vmax=3)
    for (i, j), value in np.ndenumerate(matrix):
        color = "white" if abs(value) > 1.8 else "black"
        ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(range(N_PRODUCTS), names, rotation=45, ha="right")
    ax.set_yticks(range(N_PRODUCTS), names)
    ax.set(xlabel="Si le prix de ce produit augmente de 1 %", ylabel="Ventes de (en %)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_backtest(changes: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(changes["predicted"], changes["log_volume"], s=5, alpha=0.2, color="#163821")
    ax.axline((0, 0), slope=1, color="#8A1C1C", linestyle="--")
    ax.set(xlabel="Variation prédite (log)", ylabel="Variation réelle (log)")
    ax.set(xlim=(-3, 3), ylim=(-3, 3))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    params = load_params()
    panel = pd.read_parquet(PANEL)
    model = DemandModel.load()

    metrics, changes = backtest(panel, params)
    estimators = compare_estimators(
        panel, params["model"]["n_lags"], params["model"]["block_weeks"]
    )
    strategies = compare_strategies(model, panel)

    RESULTS.parent.mkdir(exist_ok=True)
    plot_elasticities(model.elasticities(), RESULTS.with_name("elasticities.png"))
    plot_backtest(changes, RESULTS.with_name("backtest.png"))
    results = {
        "backtest": metrics,
        "sensitivity_by_neighbourhood": sensitivity_by_neighbourhood(model),
        "elasticity_by_method": estimators.mean().round(2).to_dict(),
        "profit_gain_pct": strategies.mean().round(2).to_dict(),
        "stores_losing_money": {
            name: int((strategies[name] < 0).sum())
            for name in ("joint", "one_by_one", "joint_weaker_elasticities")
        },
    }
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(RESULTS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
