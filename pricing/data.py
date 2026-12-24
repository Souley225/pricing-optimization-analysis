"""Prépare le panel hebdomadaire magasin x produit."""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/orange_juice.parquet")
PANEL = Path("data/panel.parquet")
STORES = Path("data/stores.csv")

# (nom, contenance en onces)
PRODUCTS = [
    ("Tropicana Premium 64 oz", 64),
    ("Tropicana Premium 96 oz", 96),
    ("Florida's Natural 64 oz", 64),
    ("Tropicana 64 oz", 64),
    ("Minute Maid 64 oz", 64),
    ("Minute Maid 96 oz", 96),
    ("Citrus Hill 64 oz", 64),
    ("Tree Fresh 64 oz", 64),
    ("Florida Gold 64 oz", 64),
    ("Dominick's 64 oz", 64),
    ("Dominick's 128 oz", 128),
]
N_PRODUCTS = len(PRODUCTS)
SIZES = np.array([size for _, size in PRODUCTS])
LOG_PRICES = [f"log_price_{k}" for k in range(N_PRODUCTS)]


def build_panel(sales: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par magasin, produit et semaine. Prix et coûts en dollars par once."""
    log_prices = np.log(sales[[f"price{k + 1}" for k in range(N_PRODUCTS)]].to_numpy())
    product = sales["brand"].to_numpy(dtype=int) - 1
    own = log_prices[np.arange(len(sales)), product]
    panel = pd.DataFrame(
        {
            "store": sales["store"],
            "product": product,
            "week": sales["week"],
            "log_volume": sales["logmove"],
            "price": np.exp(own),
            # `profit` est la marge brute en pourcentage du prix de vente.
            "cost": np.exp(own) * (1 - sales["profit"] / 100),
            "feature": sales["feat"],
            "deal": sales["deal"],
        }
    )
    panel[LOG_PRICES] = log_prices
    return panel.sort_values(["product", "store", "week"], ignore_index=True)


def main() -> None:
    build_panel(pd.read_parquet(RAW)).to_parquet(PANEL, index=False)


if __name__ == "__main__":
    main()
