"""Télécharge le dataset Kaggle Store Sales, le fusionne et simule un prix."""

import logging
import subprocess
import zipfile
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.utils.paths import CONFIG_DIR

logger = logging.getLogger(__name__)


def download_kaggle_dataset(competition: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", competition, "-p", str(output_dir)],
        check=True,
    )
    archive = output_dir / f"{competition}.zip"
    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(output_dir)
    archive.unlink()


def load_sales(raw_dir: Path) -> pd.DataFrame:
    """Ventes enrichies du magasin, du prix du pétrole et des jours fériés nationaux."""
    sales = pd.read_csv(
        raw_dir / "train.csv",
        parse_dates=["date"],
        dtype={"store_nbr": "int32", "family": "category", "sales": "float32"},
    )
    stores = pd.read_csv(raw_dir / "stores.csv", dtype={"store_nbr": "int32"})
    oil = pd.read_csv(raw_dir / "oil.csv", parse_dates=["date"])
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate().ffill().bfill()
    holidays = pd.read_csv(raw_dir / "holidays_events.csv", parse_dates=["date"])
    national = holidays.loc[holidays["locale"] == "National", ["date"]].assign(is_holiday=True)

    df = (
        sales.merge(stores, on="store_nbr", how="left")
        .merge(oil, on="date", how="left")
        .merge(national, on="date", how="left")
    )
    df["is_holiday"] = df["is_holiday"].eq(True)
    return df


def add_synthetic_price(
    df: pd.DataFrame,
    base_by_family: dict[str, float],
    default: float,
    promotion_discount: float,
    store_coef_range: tuple[float, float],
    seed: int,
) -> pd.DataFrame:
    """Prix = base de la famille x coefficient du magasin, moins la remise en promotion."""
    rng = np.random.default_rng(seed)
    coefs = {store: rng.uniform(*store_coef_range) for store in df["store_nbr"].unique()}

    price = df["family"].astype(str).map(base_by_family).fillna(default)
    price *= df["store_nbr"].map(coefs)
    price = price.where(df["onpromotion"] == 0, price * (1 - promotion_discount))
    return df.assign(price=price.round(2))


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    raw_dir = Path(cfg.data.raw_dir)
    if not (raw_dir / "train.csv").exists():
        download_kaggle_dataset(cfg.data.kaggle_competition, raw_dir)

    df = add_synthetic_price(load_sales(raw_dir), **cfg.price, seed=cfg.seed)

    output = Path(cfg.data.interim_dir) / "sales_with_price.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, index=False)
    logger.info("%d lignes écrites dans %s", len(df), output)


if __name__ == "__main__":
    main()
