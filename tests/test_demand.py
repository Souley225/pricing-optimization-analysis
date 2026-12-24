import numpy as np
import pandas as pd
import pytest

from pricing.data import LOG_PRICES, N_PRODUCTS, RAW, build_panel
from pricing.demand import DemandModel, add_regressors, combine_with_prior, load_params

TRUE_ELASTICITIES = np.full((N_PRODUCTS, N_PRODUCTS), 0.1) - 2.6 * np.eye(N_PRODUCTS)


@pytest.fixture(scope="module")
def synthetic_panel() -> pd.DataFrame:
    """Ventes générées avec des élasticités connues : -2,5 en propre, 0,1 en croisé."""
    rng = np.random.default_rng(0)
    rows = []
    for store in range(1, 13):
        log_prices = rng.normal(-3, 0.2, size=(120, N_PRODUCTS))
        volume = 8 + log_prices @ TRUE_ELASTICITIES.T + rng.normal(0, 0.1, log_prices.shape)
        for product in range(N_PRODUCTS):
            frame = pd.DataFrame(log_prices, columns=LOG_PRICES)
            rows.append(
                frame.assign(
                    store=store,
                    product=product,
                    week=np.arange(40, 160),
                    price=np.exp(log_prices[:, product]),
                    log_volume=volume[:, product],
                    feature=rng.integers(0, 2, 120),
                    deal=rng.integers(0, 2, 120),
                )
            )
    return pd.concat(rows, ignore_index=True)


def test_recovers_known_elasticities(synthetic_panel):
    model = DemandModel.fit(synthetic_panel, load_params()["model"])
    np.testing.assert_allclose(model.elasticities(), TRUE_ELASTICITIES, atol=0.12)


def test_save_and_load(synthetic_panel, tmp_path):
    model = DemandModel.fit(synthetic_panel, load_params()["model"])
    model.save(tmp_path / "model.npz")
    frame = add_regressors(synthetic_panel, 2)
    loaded = DemandModel.load(tmp_path / "model.npz")
    np.testing.assert_allclose(loaded.predict(frame), model.predict(frame))


def test_missing_week_is_not_used_as_lag(synthetic_panel):
    store = synthetic_panel.query("store == 1 and product == 0 and week != 60")
    weeks = add_regressors(store, 2)["week"]
    # Sans la semaine 60, les prix passés des semaines 61 et 62 sont inconnus.
    assert weeks.min() == 42
    assert not weeks.isin([60, 61, 62]).any()


def test_prior_wins_when_data_are_vague():
    beta, _ = combine_with_prior(
        np.array([5.0]), np.array([[100.0]]), np.array([-2.0]), np.array([0.1])
    )
    assert beta[0] == pytest.approx(-2.0, abs=0.01)


def test_panel_uses_the_price_of_each_product():
    raw = pd.read_parquet(RAW).query("store == 2 and week == 40")
    panel = build_panel(raw)
    expected = [raw[f"price{i + 1}"].iloc[0] for i in panel["product"]]
    np.testing.assert_allclose(panel["price"], expected)
    assert (panel["cost"] <= panel["price"]).all()
