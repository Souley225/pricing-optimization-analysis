"""Lecture économique de l'historique du rayon, pour l'interface."""

import numpy as np
import pandas as pd

from pricing.data import N_PRODUCTS, PRODUCTS, SIZES, build_panel

NAMES = [name for name, _ in PRODUCTS]
OUNCES_PER_LITRE = 33.814
FIRST_WEEK = pd.Timestamp("1989-09-14")  # semaine 1 du manuel de Dominick's


def load_history(sales: pd.DataFrame) -> pd.DataFrame:
    """Panel hebdomadaire avec chiffre d'affaires, profit et promotion, en dollars."""
    panel = build_panel(sales)
    volume = np.exp(panel["log_volume"])
    return panel.assign(
        volume=volume,
        revenue=panel["price"] * volume,
        profit=(panel["price"] - panel["cost"]) * volume,
        promo=(panel["feature"] + panel["deal"]) > 0,
        date=FIRST_WEEK + pd.to_timedelta(7 * (panel["week"] - 1), unit="D"),
    )


def product_economics(history: pd.DataFrame) -> pd.DataFrame:
    """Poids, marge et dépendance aux promotions de chaque produit."""
    groups = history.groupby("product")
    total = groups[["revenue", "profit", "volume"]].sum()
    promo = history[history["promo"]].groupby("product")["volume"].sum()
    average = history.groupby(["product", "promo"])[["price", "volume", "profit"]].mean().unstack()
    table = pd.DataFrame(
        {
            "revenue_share": total["revenue"] / total["revenue"].sum(),
            "profit_share": total["profit"] / total["profit"].sum(),
            "margin": total["profit"] / total["revenue"],
            "price_per_litre": total["revenue"] / total["volume"] * OUNCES_PER_LITRE,
            "promo_weeks": groups["promo"].mean(),
            "promo_volume": promo / total["volume"],
            "promo_price_change": average["price"][True] / average["price"][False] - 1,
            "promo_volume_ratio": average["volume"][True] / average["volume"][False],
            "promo_profit_ratio": average["profit"][True] / average["profit"][False],
        }
    )
    return table.set_axis(NAMES)


def weekly_totals(history: pd.DataFrame) -> pd.DataFrame:
    """Rayon entier, par semaine : moyenne par magasin présent, pour comparer les semaines."""
    weeks = history.groupby("date").agg(
        revenue=("revenue", "sum"), profit=("profit", "sum"), stores=("store", "nunique")
    )
    per_store = weeks[["revenue", "profit"]].div(weeks["stores"], axis=0)
    return per_store.assign(margin=weeks["profit"] / weeks["revenue"])


def discount_calendar(history: pd.DataFrame) -> pd.DataFrame:
    """Prix médian de chaque produit et semaine, en écart à son prix habituel (produits x dates).

    Le prix habituel est le prix hors promotion le plus élevé qui reste courant (80e centile)
    sur une année glissante, pour ne pas compter une hausse de tarif comme une remise.
    """
    prices = history.pivot_table(index="date", columns="product", values="price", aggfunc="median")
    usual = prices.rolling(53, center=True, min_periods=20).quantile(0.8)
    return (prices / usual - 1).T.set_axis(NAMES)


def promo_pressure(history: pd.DataFrame) -> pd.DataFrame:
    """Profit du rayon selon le nombre de produits en promotion, base 100 par magasin."""
    weeks = history.groupby(["store", "week"]).agg(
        profit=("profit", "sum"), promos=("promo", "sum"), products=("product", "size")
    )
    weeks = weeks[(weeks["products"] == N_PRODUCTS) & (weeks["promos"] < N_PRODUCTS)]
    index = 100 * weeks["profit"] / weeks.groupby("store")["profit"].transform("mean")
    bands = pd.cut(
        weeks["promos"], [-1, 2, 4, 6, 10], labels=["0 à 2", "3 ou 4", "5 ou 6", "7 à 10"]
    )
    return index.groupby(bands, observed=True).agg(["median", "size"])


def store_prices(history: pd.DataFrame, store: int, product: int) -> pd.DataFrame:
    """Historique d'un produit dans un magasin, prix et ventes par emballage."""
    rows = history[(history["store"] == store) & (history["product"] == product)]
    rows = rows.set_index("date")
    size = SIZES[product]
    return pd.DataFrame(
        {
            "price": rows["price"] * size,
            "cost": rows["cost"] * size,
            "units": rows["volume"] / size,
            "promo": rows["promo"],
        }
    ).asfreq("7D")
