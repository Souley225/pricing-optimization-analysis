"""Les plans attendent une demande, les analyses s'affichent, avec l'API branchée en direct."""

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from pricing.api import app


@pytest.fixture(autouse=True)
def local_api(monkeypatch):
    client = TestClient(app)
    monkeypatch.setattr(httpx, "get", lambda url, **_: client.get(url))
    monkeypatch.setattr(httpx, "post", lambda url, json, **_: client.post(url, json=json))


def open_page(page: str, **state: object) -> AppTest:
    defaults = {"store": None, "change": 10, "index": 0} | state
    script = f"""
import streamlit as st
from pricing import app
for key, value in {defaults}.items():
    st.session_state.setdefault(key, value)
app.{page}()
"""
    return AppTest.from_string(script, default_timeout=60).run()


def click(app: AppTest, name: str) -> AppTest:
    return next(button for button in app.button if button.label == name).click().run()


def charts(app: AppTest) -> int:
    return len(app.get("plotly_chart"))


@pytest.mark.parametrize(
    ("page", "store", "button"),
    [("network_page", None, "Calculer les prix"), ("store_page", 2, "Proposer les prix")],
)
def test_plans_wait_for_a_request_and_go_when_settings_change(page, store, button):
    app = open_page(page, store=store)
    assert charts(app) == 0
    click(app, button)
    assert not app.exception
    assert charts(app) > 0
    app.slider(key="change").set_value(15).run()
    assert charts(app) == 0


def test_my_prices_are_computed_on_request():
    app = open_page("store_page", store=2, mode="Choisis par moi")
    assert charts(app) == 0
    click(app, "Calculer l'effet de mes prix")
    assert not app.exception
    assert charts(app) > 0


def test_a_price_received_just_after_the_click_is_included():
    app = open_page("store_page", store=2, mode="Choisis par moi")
    click(app, "Calculer l'effet de mes prix")
    # Comme une case du tableau encore ouverte au moment de l'appui.
    app.session_state["prices_request"] = {"store": 2, "prices": []}
    app.run()
    assert charts(app) > 0
    app.session_state["prices_request"] = {"store": 2, "prices": []}
    app.session_state["prices_request_time"] -= 10
    app.run()
    assert charts(app) == 0


def test_no_store_is_chosen_at_first():
    app = open_page("store_page")
    assert app.selectbox[0].value is None
    assert not app.button


@pytest.mark.parametrize("page", ["shelf_page", "transfers_page", "project_page"])
def test_analysis_pages_show_their_charts_at_once(page):
    assert charts(open_page(page)) > 0


def test_raising_the_shelf_price_shows_a_warning():
    assert "concurrent" in open_page("store_page", store=2, index=3).info[0].value
