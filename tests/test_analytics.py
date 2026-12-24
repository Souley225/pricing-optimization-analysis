"""Tests des indicateurs affichés dans l'interface."""

import numpy as np
import pandas as pd
import pytest

from pricing.analytics import (
    discount_calendar,
    load_history,
    product_economics,
    promo_pressure,
    store_prices,
    weekly_totals,
)
from pricing.data import RAW


@pytest.fixture(scope="module")
def history():
    return load_history(pd.read_parquet(RAW))


def test_shares_and_totals_add_up(history):
    economics = product_economics(history)
    assert economics["revenue_share"].sum() == pytest.approx(1)
    assert economics["profit_share"].sum() == pytest.approx(1)
    weeks = weekly_totals(history)
    stores = history.groupby("date")["store"].nunique()
    assert (weeks["profit"] * stores).sum() == pytest.approx(history["profit"].sum())


def test_dates_follow_the_dominicks_calendar(history):
    assert history["date"].min() == pd.Timestamp("1990-06-14")
    assert history["date"].max() == pd.Timestamp("1992-10-01")


def test_discount_is_measured_against_the_usual_price(history):
    flat = history[history["product"] == 0].assign(price=2.0)
    others = history[history["product"] != 0]
    calendar = discount_calendar(pd.concat([flat, others]))
    assert np.allclose(calendar.iloc[0], 0)
    assert calendar.min().min() < -0.2


def test_promo_pressure_ignores_weeks_where_everything_is_promoted(history):
    promos = history.groupby(["store", "week"])["promo"].agg(["sum", "size"])
    kept = (promos["size"] == 11) & (promos["sum"] < 11)
    assert promo_pressure(history)["size"].sum() == kept.sum()


def test_store_prices_are_per_package(history):
    series = store_prices(history, store=2, product=0)
    assert series["price"].median() == pytest.approx(64 * history["price"][:1].iloc[0], rel=0.5)
    assert (series["price"].dropna() > 1).all()
