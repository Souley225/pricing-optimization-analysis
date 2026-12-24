"""Interface Streamlit."""

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pricing.data import PRODUCTS
from pricing.demand import DemandModel

API_URL = os.getenv("API_URL", "http://localhost:8000")
RESULTS = Path("reports/results.json")
GITHUB_URL = "https://github.com/Souley225/pricing-optimization-analysis"
LINKEDIN_URL = "https://www.linkedin.com/in/souleymanes-sall"
NAMES = [name for name, _ in PRODUCTS]
INK, CRIMSON, GREEN = "#111111", "#8A1C1C", "#163821"

METHODS = {
    "naive": "Régression simple",
    "store_effects": "Effets magasin",
    "full_model": "Modèle complet",
    "double_ml": "Double machine learning",
    "store_and_week_effects": "Effets magasin et semaine",
    "placebo_next_week": "Placebo : prix de la semaine suivante",
}


@st.cache_data(show_spinner="Démarrage de l'API...")
def load_stores() -> list[int]:
    """Attend que l'API réponde, le temps que le Space sorte de veille."""
    for _ in range(45):
        try:
            return httpx.get(f"{API_URL}/stores", timeout=5).raise_for_status().json()
        except httpx.HTTPError:
            time.sleep(2)
    raise RuntimeError("L'API ne répond pas")


@st.cache_data
def load_elasticities() -> pd.DataFrame:
    return pd.DataFrame(DemandModel.load().elasticities(), index=NAMES, columns=NAMES)


def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def call_api(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = httpx.post(f"{API_URL}/{endpoint}", json=payload, timeout=30)
        return response.raise_for_status().json()
    except httpx.HTTPError as error:
        st.error(f"L'API n'a pas pu répondre : {error}")
        st.stop()


def number(value: float, decimals: int = 1, sign: bool = False) -> str:
    """Nombre au format français."""
    return f"{value:{'+' if sign else ''}.{decimals}f}".replace(".", ",").replace("-", "\u2212")


def show_plan(plan: dict[str, Any]) -> None:
    gain, profit, index = st.columns(3)
    gain.metric("Profit du rayon", f"{number(plan['gain_pct'], sign=True)} %")
    gain.caption(
        f"Fourchette à 90 % : {number(plan['gain_pct_p5'], sign=True)} % "
        f"à {number(plan['gain_pct_p95'], sign=True)} %"
    )
    profit.metric("Profit hebdomadaire", f"{number(plan['profit'], 0)} $")
    profit.caption(f"Aujourd'hui : {number(plan['current_profit'], 0)} $")
    index.metric("Prix moyen du rayon", f"{number(plan['price_index_change_pct'], sign=True)} %")

    df = pd.DataFrame(plan["products"])
    price_change = 100 * (df["price"] / df["current_price"] - 1)
    units_change = 100 * (df["units"] / df["current_units"] - 1)

    fig = go.Figure()
    fig.add_bar(y=df["name"], x=price_change, name="Prix", orientation="h", marker_color=INK)
    fig.add_bar(y=df["name"], x=units_change, name="Ventes", orientation="h", marker_color=CRIMSON)
    fig.update_layout(
        xaxis={"title": "Variation", "ticksuffix": " %"},
        yaxis={"autorange": "reversed"},
        legend={"orientation": "h", "y": 1.08},
        height=480,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        separators=", ",
    )
    fig.update_traces(hovertemplate="%{y} : %{x:+.1f} %")
    st.plotly_chart(fig, width="stretch")

    if df["outside_observed_range"].any():
        names = ", ".join(df.loc[df["outside_observed_range"], "name"])
        st.warning(f"Prix jamais pratiqués dans ce magasin, estimation peu fiable : {names}.")

    with st.expander("Détail par produit"):
        table = df.drop(columns="outside_observed_range")
        table.columns = ["Produit", "Prix actuel", "Nouveau prix", "Ventes actuelles", "Ventes"]
        st.dataframe(table.style.format(precision=2, decimal=","), width="stretch", hide_index=True)


def render_recommendation(store: int) -> None:
    left, right = st.columns(2, gap="large")
    max_change = left.slider("Variation maximale par produit (%)", 5, 30, 10, step=5)
    max_index = right.slider(
        "Hausse autorisée du prix moyen du rayon (%)",
        0,
        10,
        0,
        help="À 0, le profit ne peut venir que d'un meilleur équilibre entre les produits.",
    )
    show_plan(
        call_api(
            "optimize",
            {
                "store": store,
                "max_change": max_change / 100,
                "max_index_change": max_index / 100,
            },
        )
    )
    if max_index:
        st.info(
            "Le modèle ne voit pas les clients qui iraient chez un concurrent. "
            "Plus le prix moyen monte, plus le gain affiché est optimiste."
        )


def render_simulator(store: int) -> None:
    st.write("Modifiez un prix pour voir l'effet sur tout le rayon.")
    current = pd.DataFrame(call_api("optimize", {"store": store})["products"])
    table = pd.DataFrame({"Produit": current["name"], "Prix ($)": current["current_price"]})
    edited = st.data_editor(
        table,
        key=f"prices_{store}",
        hide_index=True,
        width="stretch",
        height="content",
        disabled=["Produit"],
        column_config={
            "Prix ($)": st.column_config.NumberColumn(
                min_value=0.5, max_value=20.0, step=0.01, format="%.2f", required=True
            )
        },
    )
    show_plan(call_api("simulate", {"store": store, "prices": edited["Prix ($)"].tolist()}))


def render_elasticities() -> None:
    st.write(
        "Chaque ligne montre comment les ventes d'un produit réagissent quand le prix du "
        "produit en colonne augmente durablement de 1 %. La diagonale est l'effet du prix sur "
        "le produit lui-même. Une valeur positive ailleurs signale un report de clientèle."
    )
    matrix = load_elasticities()
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=NAMES,
            y=NAMES,
            colorscale="RdBu",
            zmid=0,
            texttemplate="%{z:.1f}",
            showscale=False,
            hovertemplate="Prix de %{x} : +1 %<br>Ventes de %{y} : %{z:.2f} %<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis={"autorange": "reversed"},
        height=600,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        separators=", ",
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Tous les quartiers ne réagissent pas pareil")
    profile = load_results()["sensitivity_by_neighbourhood"]
    st.write(
        "Les clients sont moins sensibles au prix dans les quartiers où les logements sont chers "
        f"(corrélation de {number(profile['hval150'], 2, sign=True)}) et plus sensibles là où les "
        f"familles nombreuses sont fréquentes ({number(profile['hhlarge'], 2, sign=True)}). "
        "C'est pourquoi les prix recommandés diffèrent d'un magasin à l'autre."
    )


def render_reliability() -> None:
    results = load_results()
    backtest, gains = results["backtest"], results["profit_gain_pct"]

    st.subheader("Prévoit-il des semaines qu'il n'a pas vues ?")
    st.write(
        "Le modèle est entraîné sans les 25 dernières semaines. On regarde ensuite toutes les "
        "variations de prix de plus de 10 % qui ont eu lieu pendant cette période."
    )
    direction, slope, rank = st.columns(3)
    direction.metric(
        "Bon sens de variation", f"{number(100 * backtest['direction_accuracy'], 0)} %"
    )
    slope.metric("Réaction réelle / prédite", number(backtest["slope"], 2))
    slope.caption("1 serait parfait")
    rank.metric("Accord avec le profit", number(backtest["profit_rank_correlation"], 2))
    rank.caption("Corrélation des rangs, semaine par semaine")

    st.subheader("Le résultat dépend-il de la méthode ?")
    methods = pd.Series(results["elasticity_by_method"]).loc[list(METHODS)]
    fig = go.Figure(
        go.Bar(
            x=methods,
            y=list(METHODS.values()),
            orientation="h",
            marker_color=[GREEN] * 5 + ["#B8B2A7"],
            texttemplate="%{x:.2f}",
        )
    )
    fig.update_layout(
        xaxis={"title": "Élasticité-prix moyenne à court terme"},
        yaxis={"autorange": "reversed"},
        height=320,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        separators=", ",
    )
    st.plotly_chart(fig, width="stretch")
    st.write(
        "Quatre méthodes donnent environ −2,9. La plus stricte, qui ne compare que des magasins "
        "entre eux la même semaine, donne −1,9. Le placebo devrait valoir zéro : il en est "
        "proche mais pas tout à fait, donc une petite part de l'effet mesuré n'est sans doute "
        "pas causale."
    )

    st.subheader("Et si les clients étaient moins sensibles que prévu ?")
    joint, solo, weaker = st.columns(3)
    joint.metric("Rayon optimisé ensemble", f"{number(gains['joint'], sign=True)} %")
    solo.metric("Produit par produit", f"{number(gains['one_by_one'], sign=True)} %")
    solo.caption(
        f"{results['stores_losing_money']['one_by_one']} magasins sur 83 y perdraient de l'argent"
    )
    weaker.metric(
        "Avec des élasticités 35 % plus faibles",
        f"{number(gains['joint_weaker_elasticities'], sign=True)} %",
    )
    st.caption("Gain de profit estimé par le modèle, moyenne des 83 magasins, prix moyen constant.")


def main() -> None:
    st.set_page_config(page_title="Optimisation des prix", page_icon="🍊", layout="wide")
    st.title("Optimisation des prix")
    st.caption("11 jus d'orange, 83 supermarchés de Chicago")

    with st.sidebar:
        st.subheader("À propos")
        st.write(
            "Baisser le prix d'un jus prend des ventes aux autres. Le modèle estime ces reports "
            "à partir de 121 semaines de ventes réelles, puis choisit les 11 prix ensemble."
        )
        st.caption("Données : Dominick's Finer Foods, prix de l'époque (Montgomery, 1997).")
        st.link_button("Code source", GITHUB_URL, width="stretch")
        st.link_button("LinkedIn", LINKEDIN_URL, width="stretch")

    store = st.selectbox("Magasin", load_stores(), format_func=lambda s: f"Magasin n° {s}")
    tabs = st.tabs(["Recommandation", "Simulateur", "Reports entre produits", "Fiabilité"])
    with tabs[0]:
        render_recommendation(store)
    with tabs[1]:
        render_simulator(store)
    with tabs[2]:
        render_elasticities()
    with tabs[3]:
        render_reliability()


if __name__ == "__main__":
    main()
