"""Interface Streamlit de l'optimisation des prix."""

import os
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
GITHUB_URL = "https://github.com/Souley225/pricing-optimization-analysis"
LINKEDIN_URL = "https://www.linkedin.com/in/souleymanes-sall"

INK = "#111111"
CRIMSON = "#8A1C1C"


def wait_for_api(timeout: int = 90) -> bool:
    """Attend que l'API réponde, le temps que le Space sorte de veille."""
    deadline = time.time() + timeout
    with st.spinner("Connexion à l'API..."):
        while time.time() < deadline:
            try:
                if httpx.get(f"{API_URL}/health", timeout=5).is_success:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(2)
    return False


def call_api(endpoint: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        response = httpx.post(f"{API_URL}/{endpoint}", json=payload, timeout=10)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as error:
        st.error(f"L'API n'a pas pu répondre : {error}")
        return None


def simulate(params: dict[str, Any], variations: list[float]) -> pd.DataFrame | None:
    result = call_api(
        "simulate",
        {
            "product_id": params["product_id"],
            "current_price": params["current_price"],
            "price_variations": variations,
        },
    )
    return pd.DataFrame(result["simulations"]) if result else None


def section_title(text: str) -> None:
    st.markdown(f'<p class="section-label">{text}</p>', unsafe_allow_html=True)


def render_sidebar() -> None:
    with st.sidebar:
        st.subheader("À propos")
        st.write(
            "Un modèle LightGBM estime la demande à différents prix. L'application en déduit "
            "le prix qui maximise le revenu attendu. Les prix d'entraînement sont simulés, "
            "car le dataset Kaggle Store Sales n'en contient pas."
        )
        st.link_button("Code source", GITHUB_URL, width="stretch")
        st.link_button("LinkedIn", LINKEDIN_URL, width="stretch")


def render_header(api_ready: bool) -> None:
    color, status = ("#06D6A0", "API prête") if api_ready else ("#D62828", "API indisponible")
    st.markdown(
        f"""
        <div class="slim-header">
            <div class="slim-header-left">
                <span class="slim-header-title">Optimisation des prix</span>
                <span class="slim-header-sub">Aide à la décision tarifaire</span>
            </div>
            <div class="slim-header-right">
                <span class="status-dot" style="background:{color};"></span>
                <span class="status-label">{status}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_product_form() -> dict[str, Any]:
    section_title("Produit")
    left, right = st.columns(2, gap="large")

    with left:
        params: dict[str, Any] = {
            "product_id": st.text_input("Référence", value="GROCERY_I_1"),
            "current_price": st.number_input(
                "Prix actuel (EUR)", min_value=0.01, max_value=1000.0, value=4.50, step=0.10
            ),
            "current_volume": st.number_input(
                "Ventes actuelles (unités)", min_value=0.0, value=100.0, step=10.0
            ),
        }

    with right:
        price = params["current_price"]
        if st.checkbox("Limiter le prix recommandé"):
            params["constraints"] = {
                "min_price": st.number_input(
                    "Prix minimum (EUR)", 0.01, price, max(round(price * 0.7, 2), 0.01), step=0.10
                ),
                "max_price": st.number_input(
                    "Prix maximum (EUR)", price, price * 2, max(round(price * 1.3, 2), price)
                ),
                "max_change": st.slider("Variation maximale (%)", 5, 50, 20, step=5) / 100,
            }
    return params


def render_recommendation(params: dict[str, Any]) -> None:
    section_title("Recommandation")

    if st.button("Calculer le prix optimal", type="primary", width="stretch"):
        st.session_state.recommendation = (params, call_api("recommend_price", params))

    # Un résultat calculé pour d'autres paramètres n'est plus affiché.
    computed_for, result = st.session_state.get("recommendation", (None, None))
    if result is None or computed_for != params:
        return

    change = result["price_change_pct"]
    badge = "up" if change > 0 else "down" if change < 0 else "flat"
    st.markdown(
        f"""
        <div class="result-card">
            <p class="result-label">Prix recommandé</p>
            <div class="result-price-row">
                <span class="result-price">
                    {result["recommended_price"]:.2f}<span class="result-currency"> EUR</span>
                </span>
                <span class="result-badge result-badge-{badge}">{change:+.1f} %</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    revenue, volume, margin = st.columns(3)
    revenue.metric(
        "Revenu attendu",
        f"{result['expected_revenue']:.2f} EUR",
        f"{result['revenue_uplift_pct']:+.1f} %",
    )
    volume.metric("Ventes prévues", f"{result['expected_volume']:.0f} unités")
    margin.metric("Marge attendue", f"{result['expected_margin']:.2f} EUR")


def simulation_chart(df: pd.DataFrame, current_price: float, best_price: float) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(
        x=df["price"],
        y=df["expected_revenue"],
        name="Revenu (EUR)",
        mode="lines+markers",
        line={"color": INK, "width": 3},
        hovertemplate="%{y:.2f} EUR",
    )
    fig.add_scatter(
        x=df["price"],
        y=df["expected_volume"],
        name="Ventes (unités)",
        mode="lines+markers",
        yaxis="y2",
        line={"color": CRIMSON, "width": 3, "dash": "dot"},
        hovertemplate="%{y:.0f} unités",
    )
    fig.add_vline(x=current_price, line_dash="dash", line_color="gray", annotation_text="Actuel")
    fig.add_vline(x=best_price, line_color=CRIMSON, annotation_text="Optimal")
    fig.update_layout(
        font={"family": "Outfit, sans-serif", "color": INK},
        xaxis={"title": "Prix (EUR)", "gridcolor": "rgba(0,0,0,0.05)"},
        yaxis={"title": "Revenu (EUR)", "gridcolor": "rgba(0,0,0,0.05)"},
        yaxis2={"title": "Ventes", "overlaying": "y", "side": "right"},
        legend={"orientation": "h", "y": 1.15, "x": 0.5, "xanchor": "center"},
        hovermode="x unified",
        height=400,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_simulation(params: dict[str, Any]) -> None:
    section_title("Simulation de scénarios")
    left, right = st.columns(2, gap="large")
    n_points = left.slider("Nombre de prix testés", 5, 21, 11, step=2)
    spread = right.slider("Amplitude des variations (%)", 10, 50, 30, step=5) / 100

    if not st.button("Lancer la simulation", type="primary", width="stretch"):
        return

    step = 2 * spread / (n_points - 1)
    df = simulate(params, [round(-spread + i * step, 3) for i in range(n_points)])
    if df is None:
        return

    best = df.loc[df["expected_revenue"].idxmax()]
    st.success(
        f"Meilleur prix testé : {best['price']:.2f} EUR, "
        f"pour un revenu attendu de {best['expected_revenue']:.2f} EUR"
    )
    st.plotly_chart(simulation_chart(df, params["current_price"], best["price"]), width="stretch")

    with st.expander("Tableau des résultats"):
        df["price_variation"] = df["price_variation"].map("{:+.1%}".format)
        df.columns = ["Variation", "Prix", "Ventes", "Revenu", "Marge"]
        st.dataframe(df, width="stretch", hide_index=True)


def render_elasticity(params: dict[str, Any]) -> None:
    section_title("Sensibilité au prix")
    df = simulate(params, [-0.05, 0.05])
    if df is None:
        return

    low, high = df.iloc[0], df.iloc[1]
    mean_volume = (low["expected_volume"] + high["expected_volume"]) / 2
    if not mean_volume:
        st.info("Le modèle ne prévoit aucune vente à ce prix.")
        return
    volume_change = (high["expected_volume"] - low["expected_volume"]) / mean_volume
    price_change = (high["price"] - low["price"]) / ((high["price"] + low["price"]) / 2)
    elasticity = volume_change / price_change

    if abs(elasticity) > 1:
        style, title = "sensitive", "Forte sensibilité au prix"
        text = "Les ventes varient proportionnellement plus que le prix."
    else:
        style, title = "inelastic", "Faible sensibilité au prix"
        text = "Les ventes varient proportionnellement moins que le prix."
    st.markdown(
        f"""
        <div class="elasticity-card elasticity-{style}">
            <p class="elasticity-title">{title}</p>
            <p class="elasticity-body">{text}</p>
            <p class="elasticity-value">Élasticité : {elasticity:.2f}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Élasticité = variation relative des ventes / variation relative du prix, "
        "mesurée entre -5 % et +5 % autour du prix actuel."
    )


def main() -> None:
    st.set_page_config(page_title="Optimisation des prix", page_icon="🛒", layout="wide")
    css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    render_sidebar()
    if not st.session_state.get("api_ready"):
        st.session_state.api_ready = wait_for_api()
    render_header(st.session_state.api_ready)

    recommendation, simulation, elasticity = st.tabs(
        ["Recommandation", "Simulation", "Sensibilité"]
    )
    with recommendation:
        params = render_product_form()
        render_recommendation(params)
    with simulation:
        render_simulation(params)
    with elasticity:
        render_elasticity(params)


if __name__ == "__main__":
    main()
