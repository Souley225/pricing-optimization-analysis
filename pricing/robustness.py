"""Compare plusieurs façons d'estimer l'élasticité-prix propre.

Si des méthodes aux hypothèses différentes donnent des valeurs proches, le résultat ne
tient pas à un choix de modélisation. Le placebo cherche un effet du prix de la semaine
suivante, qui devrait être proche de zéro si le prix est bien la cause des ventes.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from pricing.data import LOG_PRICES
from pricing.demand import PROMO, SEASON, add_regressors, demean


def slope(X: np.ndarray, y: np.ndarray) -> float:
    """Coefficient de la première colonne."""
    return float(np.linalg.lstsq(X, y, rcond=None)[0][0])


def double_ml(
    price: np.ndarray, volume: np.ndarray, controls: pd.DataFrame, groups: pd.Series
) -> float:
    """Double machine learning (Chernozhukov et al., 2018).

    LightGBM prédit le prix et le volume à partir des autres variables, sur des semaines
    qu'il n'a pas vues. L'élasticité est la pente entre les deux erreurs de prédiction.
    """
    residuals = np.empty((len(price), 2))
    for train, test in GroupKFold(5).split(controls, groups=groups):
        for i, target in enumerate((price, volume)):
            model = lgb.LGBMRegressor(
                n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, random_state=0
            )
            model.fit(controls.iloc[train], target[train])
            residuals[test, i] = target[test] - model.predict(controls.iloc[test])
    return float(residuals[:, 0] @ residuals[:, 1] / (residuals[:, 0] @ residuals[:, 0]))


def compare_estimators(panel: pd.DataFrame, n_lags: int, block_weeks: int) -> pd.DataFrame:
    """Une ligne par produit, une colonne par méthode."""
    frame = add_regressors(panel, n_lags)
    lead = np.log(panel.set_index(["store", "product", "week"])["price"])
    index = pd.MultiIndex.from_arrays([frame["store"], frame["product"], frame["week"] + 1])
    frame["lead"] = lead.reindex(index).to_numpy()
    frame = frame.dropna()
    lags = [f"lag{i}" for i in range(1, n_lags + 1)]

    rows = []
    for product, group in frame.groupby("product"):
        own = LOG_PRICES[product]
        cross = [c for c in LOG_PRICES if c != own]
        controls = [*cross, *lags, *PROMO, *SEASON]
        columns = [own, *controls, "lead", "log_volume"]
        within = pd.DataFrame(demean(group, columns)[0], columns=columns, index=group.index)
        two_way = within - within.groupby(group["week"]).transform("mean")
        y = within["log_volume"].to_numpy()
        raw = group[own].to_numpy()
        rows.append(
            {
                "product": product,
                "naive": slope(
                    np.column_stack([raw, np.ones(len(raw))]), group["log_volume"].to_numpy()
                ),
                "store_effects": slope(within[[own]].to_numpy(), y),
                "full_model": slope(within[[own, *controls]].to_numpy(), y),
                "store_and_week_effects": slope(
                    two_way[[own, *PROMO]].to_numpy(), two_way["log_volume"].to_numpy()
                ),
                "double_ml": double_ml(
                    within[own].to_numpy(), y, within[controls], group["week"] // block_weeks
                ),
                "placebo_next_week": slope(within[["lead", own, *controls]].to_numpy(), y),
            }
        )
    return pd.DataFrame(rows).set_index("product")
