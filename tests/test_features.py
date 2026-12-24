import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FEATURES, add_features, temporal_split
from src.utils.paths import MODELS_DIR


@pytest.fixture
def sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=100),
            "store_nbr": 1,
            "onpromotion": [0, 2] * 50,
            "dcoilwtico": 50.0,
            "price": 10.0,
            "family": ["DAIRY", "EGGS"] * 50,
            "city": "Quito",
            "state": "Pichincha",
            "type": "A",
        }
    )


def test_features(sales):
    df = add_features(sales)
    assert set(FEATURES) <= set(df.columns)
    # Le 1er janvier 2023 est un dimanche.
    assert df["is_weekend"].head(3).tolist() == [1, 0, 0]
    assert df["is_promo"].head(2).tolist() == [0, 1]
    assert df["family_encoded"].head(2).tolist() == [0, 1]
    np.testing.assert_allclose(df["log_price"], np.log(11))


def test_features_match_published_model():
    assert joblib.load(MODELS_DIR / "feature_names.joblib") == FEATURES


def test_split_is_chronological(sales):
    splits = temporal_split(sales, 0.8, 0.1)
    assert sum(map(len, splits.values())) == len(sales)
    assert splits["train"]["date"].max() < splits["val"]["date"].min()
    assert splits["val"]["date"].max() < splits["test"]["date"].min()


def test_split_rejects_invalid_ratios(sales):
    with pytest.raises(ValueError):
        temporal_split(sales, 0.8, 0.3)
