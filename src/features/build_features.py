"""Découpage temporel et construction des features."""

import logging
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.utils.paths import CONFIG_DIR

logger = logging.getLogger(__name__)

TARGET = "sales"
CATEGORICAL = ["family", "city", "state", "type"]

# L'ordre compte : c'est celui attendu par le scaler et le modèle.
FEATURES = [
    "store_nbr",
    "onpromotion",
    "dcoilwtico",
    "price",
    "day_of_week",
    "month",
    "year",
    "is_weekend",
    "day_of_month",
    "week_of_year",
    "log_price",
    "is_promo",
    *(f"{col}_encoded" for col in CATEGORICAL),
]


def temporal_split(
    df: pd.DataFrame, train_ratio: float, val_ratio: float
) -> dict[str, pd.DataFrame]:
    """Coupe par date, sans mélange, pour éviter toute fuite de données."""
    if not 0 < train_ratio < train_ratio + val_ratio < 1:
        raise ValueError(f"Ratios invalides : train={train_ratio}, val={val_ratio}")

    dates = np.sort(df["date"].unique())
    train_end = dates[int(len(dates) * train_ratio)]
    val_end = dates[int(len(dates) * (train_ratio + val_ratio))]
    df = df.sort_values("date")
    return {
        "train": df[df["date"] <= train_end],
        "val": df[(df["date"] > train_end) & (df["date"] <= val_end)],
        "test": df[df["date"] > val_end],
    }


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    date = df["date"].dt
    df = df.assign(
        day_of_week=date.dayofweek,
        month=date.month,
        year=date.year,
        is_weekend=(date.dayofweek >= 5).astype(int),
        day_of_month=date.day,
        week_of_year=date.isocalendar().week.astype(int),
        log_price=np.log1p(df["price"]),
        is_promo=(df["onpromotion"] > 0).astype(int),
    )
    for col in CATEGORICAL:
        df[f"{col}_encoded"] = df[col].astype("category").cat.codes
    return df


def load_xy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Matrice de features et cible d'un fichier *_features.parquet."""
    df = pd.read_parquet(path, columns=[*FEATURES, TARGET])
    return df[FEATURES].fillna(0).to_numpy(), df[TARGET].to_numpy()


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    # Encodage avant la coupe : une catégorie garde le même code dans les trois jeux.
    df = add_features(pd.read_parquet(Path(cfg.data.interim_dir) / "sales_with_price.parquet"))

    processed_dir = Path(cfg.data.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, split in temporal_split(df, cfg.data.train_ratio, cfg.data.val_ratio).items():
        split.to_parquet(processed_dir / f"{name}_features.parquet", index=False)
        logger.info("%s : %d lignes", name, len(split))


if __name__ == "__main__":
    main()
