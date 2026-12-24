"""Chaque page de l'interface s'affiche, avec l'API branchée en direct."""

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


@pytest.mark.parametrize(
    "page", ["network_page", "store_page", "shelf_page", "transfers_page", "reliability_page"]
)
def test_page_renders(page):
    script = f"""
import streamlit as st
from pricing import app
for key, value in (("store", 2), ("change", 10), ("index", 0)):
    st.session_state.setdefault(key, value)
app.{page}()
"""
    result = AppTest.from_string(script, default_timeout=60).run()
    assert not result.exception
    assert not result.error
    assert result.title


def test_raising_the_shelf_price_shows_a_warning():
    script = """
import streamlit as st
from pricing import app
for key, value in (("store", 2), ("change", 10), ("index", 3)):
    st.session_state.setdefault(key, value)
app.store_page()
"""
    result = AppTest.from_string(script, default_timeout=60).run()
    assert "concurrent" in result.info[0].value
