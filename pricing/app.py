"""Interface Streamlit."""

import base64
import html
import json
import math
import os
import time
from pathlib import Path
from textwrap import wrap
from typing import Any

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pricing.analytics import (
    NAMES,
    discount_calendar,
    load_history,
    product_economics,
    promo_pressure,
    store_prices,
    weekly_totals,
)
from pricing.data import RAW, STORES
from pricing.demand import DemandModel

API_URL = os.getenv("API_URL", "http://localhost:8000")
RESULTS = Path("reports/results.json")
GITHUB_URL = "https://github.com/Souley225/pricing-optimization-analysis"
AUTHOR = "Souleymane Sall"
LINKEDIN = "https://www.linkedin.com/in/souleymanes-sall"

INK, MUTED, RULE = "#141414", "#63635F", "#D4D4D0"
YELLOW = "#FFD400"
CUT, RAISE = "#D0261C", "#1F3FBF"  # baisse de prix, hausse de prix

STYLE = f"""<style>
.block-container {{max-width:1180px; padding-top:4.5rem}}
h1 {{font-size:clamp(2.1rem,5vw,3.4rem)!important; line-height:1.02!important}}
h2 {{font-size:1.7rem!important; border-top:3px solid {INK}; padding-top:.7rem!important;
  margin-top:1.4rem!important}}
.lead {{font-size:1.15rem; max-width:46rem; margin:0}}
.kpis {{display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:0 1.6rem}}
.kpis div {{border-top:1px solid {RULE}; padding:.6rem 0}}
.kpis b {{font:700 2.1rem/1 'Barlow Condensed',sans-serif; display:block}}
.kpis span {{color:{MUTED}; font-size:.92rem}}
.kpis .main {{background:{YELLOW}; border:0; padding:.7rem .9rem}}
.kpis .main b {{font-size:3.1rem}} .kpis .main span {{color:{INK}}}
.shelf {{display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px}}
.tag {{border:1px solid {INK}; background:#fff; padding:.5rem .6rem .55rem; min-height:128px}}
.tag.cut {{background:{YELLOW}}}
.tag p {{margin:0; font-size:.86rem; line-height:1.15; min-height:2.1em}}
.tag strong {{font:700 2.2rem/1 'Barlow Condensed',sans-serif}}
.tag s {{color:{MUTED}; font-size:.95rem; margin-left:.35rem}}
.tag small {{display:block; font-size:.86rem; font-weight:600}}
.st-key-waiting {{border:2px dashed #A9A9A3; padding:1.2rem 1.4rem; margin-top:.6rem}}
.steps {{display:grid; grid-template-columns:12rem 1fr; margin:0; max-width:52rem}}
.steps dt, .steps dd {{margin:0; padding:.8rem 0; border-top:1px solid {RULE}}}
.steps dt {{font-weight:700}}
.st-key-profile {{position:fixed; top:.5rem; right:1.2rem; width:auto; z-index:999991}}
.st-key-profile button {{width:2.75rem; height:2.75rem; min-height:0; padding:0; border-radius:50%;
  background:{INK}!important; color:#fff!important; border:0}}
.st-key-profile button p {{font-weight:700; font-size:.95rem}}
.st-key-profile button > div > div + div {{display:none}}
.profile a {{display:flex; align-items:center; gap:.7rem; min-height:2.75rem; color:{INK};
  text-decoration:none}}
.profile a:hover {{text-decoration:underline}}
.profile a i {{width:1.25rem; height:1.25rem; background:currentColor}}
.profile span {{display:block; color:{MUTED}; font-size:.9rem; margin-bottom:.5rem}}
.st-key-tabs {{display:none}}
/* Certains graphiques ont une version pour écran étroit : une seule des deux est visible.
   L'autre garde sa largeur, sinon Plotly la dessine mal quand on tourne le téléphone. */
@media (min-width:601px) {{[class*=st-key-narrow-] {{position:absolute; width:100%; height:0;
  overflow:hidden; visibility:hidden}}}}
@media (max-width:600px) {{[class*=st-key-wide-] {{position:absolute; width:100%; height:0;
  overflow:hidden; visibility:hidden}}}}
/* Téléphone et petite tablette : onglets en bas, à portée de pouce. */
@media (max-width:768px) {{
  [data-testid=stHeader], [data-testid=stSidebar] {{display:none}}
  .block-container {{padding:1rem 1rem 7rem}}
  h1 {{padding:.4rem 3.4rem .6rem 0!important}}
  .st-key-profile {{position:absolute; top:.7rem; right:1rem}}
  [data-testid=stHorizontalBlock] {{gap:1rem}}
  .steps {{grid-template-columns:1fr}}
  .steps dt {{padding-bottom:0}}
  .steps dd {{border:0; padding-top:.2rem}}
  .stButton button, .stDownloadButton button, .stLinkButton a {{min-height:2.75rem}}
  /* Zone à toucher plus large que le curseur visible. */
  .stSlider [role=slider]::after {{content:""; position:absolute; inset:-1rem}}
  /* Sous 16 px, l'iPhone zoome dans la page quand on modifie un prix. */
  #portal input {{font-size:16px!important}}
  .stRadio label {{min-height:2.75rem; align-items:center}}
  [data-testid=stElementToolbar] {{display:none}}
  .kpis .main:nth-last-child(3) {{grid-column:1/-1}}
  .st-key-tabs {{display:flex; flex-flow:row nowrap; gap:0; position:fixed; left:0; right:0;
    bottom:0; width:100%; z-index:999990; background:#fff; border-top:1px solid {INK};
    padding:.25rem .25rem calc(.25rem + env(safe-area-inset-bottom))}}
  .st-key-tabs > * {{flex:1 1 0; min-width:0; width:auto!important}}
  .st-key-tabs a {{flex-direction:column; justify-content:center; gap:.1rem; min-height:3.2rem;
    padding:.2rem 0; background:none!important; width:100%}}
  .st-key-tabs a p {{font-size:.8rem; color:{MUTED}}}
  .st-key-tabs a span {{color:{MUTED}}}
}}
</style>"""


# Données ----------------------------------------------------------------------------------


@st.cache_data(show_spinner="Démarrage du calcul...")
def load_stores() -> list[int]:
    """Attend que l'API réponde, le temps que le Space sorte de veille."""
    for _ in range(45):
        try:
            return httpx.get(f"{API_URL}/stores", timeout=5).raise_for_status().json()
        except httpx.HTTPError:
            time.sleep(2)
    raise RuntimeError("L'API ne répond pas")


@st.cache_data
def history() -> pd.DataFrame:
    return load_history(pd.read_parquet(RAW))


@st.cache_data
def shelf_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = history()
    return (
        product_economics(data),
        weekly_totals(data),
        discount_calendar(data),
        promo_pressure(data),
    )


@st.cache_data
def load_elasticities() -> pd.DataFrame:
    return pd.DataFrame(DemandModel.load().elasticities(), index=NAMES, columns=NAMES)


def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


@st.cache_data(max_entries=300, show_spinner="Calcul des prix...")
def call_api(endpoint: str, payload: dict[str, Any]) -> Any:
    response = httpx.post(f"{API_URL}/{endpoint}", json=payload, timeout=60)
    return response.raise_for_status().json()


def ask(endpoint: str, payload: dict[str, Any]) -> Any:
    try:
        return call_api(endpoint, payload)
    except httpx.HTTPError as error:
        st.error(f"Le calcul n'a pas abouti : {error}")
        st.stop()


# Mise en forme ----------------------------------------------------------------------------


def number(value: float, decimals: int = 1, sign: bool = False) -> str:
    """Nombre au format français."""
    text = f"{value:{'+' if sign else ''},.{decimals}f}"
    if float(text.replace(",", "")) == 0:
        text = text.lstrip("+-")
    return text.replace(",", "\u202f").replace(".", ",").replace("-", "\u2212")


def percent(value: float, decimals: int = 1, sign: bool = False) -> str:
    return number(value, decimals, sign) + "\u00a0%"


def kpis(*items: tuple[str, str]) -> None:
    """Une ligne de chiffres. Le premier est le plus important."""
    cells = "".join(
        f'<div class="{"main" if i == 0 else ""}"><b>{value}</b><span>{label}</span></div>'
        for i, (value, label) in enumerate(items)
    )
    st.html(f'<div class="kpis">{cells}</div>')


def draw(fig: go.Figure, height: int, **layout: Any) -> Any:
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 12, "t": 8, "b": 4},
        font={"family": "Barlow, sans-serif", "size": 14, "color": INK},
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        showlegend=False,
        dragmode=False,
        separators=",\u202f",
        hoverlabel={"bgcolor": INK, "font": {"color": "#FFFFFF"}},
    )
    fig.update_xaxes(gridcolor="#ECECE8", zerolinecolor=INK, automargin=True)
    fig.update_yaxes(gridcolor="#ECECE8", zeroline=False, automargin=True, tickfont={"color": INK})
    fig.update_layout(**layout)
    return st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def draw_both(
    wide: go.Figure, narrow: go.Figure, name: str, heights: tuple[int, int], **layout: Any
) -> None:
    """Même graphique pour écran large et pour téléphone, avec sa hauteur pour chacun."""
    for size, fig, height in zip(("wide", "narrow"), (wide, narrow), heights, strict=True):
        with st.container(key=f"{size}-{name}"):
            draw(fig, height, **{"bargap": 0.4} | layout)


def folded(names: list[str]) -> dict[str, Any]:
    """Graduations sur plusieurs lignes, pour laisser la place aux valeurs sur téléphone."""
    return {"tickvals": names, "ticktext": ["<br>".join(wrap(name, 20)) for name in names]}


def direction(change: pd.Series) -> list[str]:
    return [CUT if value < 0 else RAISE for value in change]


def shelf(rows: list[tuple[str, float, float, str]]) -> None:
    """Le plan sous forme d'étiquettes de rayon : (produit, prix actuel, nouveau prix, note)."""
    tags = []
    for name, before, after, note in rows:
        change = after / before - 1
        old = f"<s>{number(before, 2)}</s>" if abs(change) > 0.002 else ""
        tags.append(
            f'<div class="tag {"cut" if change < -0.002 else ""}"><p>{html.escape(name)}</p>'
            f"<strong>{number(after, 2)}\u00a0$</strong>{old}<small>{note}</small></div>"
        )
    st.html(f'<div class="shelf">{"".join(tags)}</div>')


def limits() -> dict[str, float]:
    """Réglages communs au réseau et au magasin."""
    left, right = st.columns(2, gap="large")
    change = left.slider("Chaque prix peut bouger de", 5, 30, key="change", step=5, format="%d %%")
    index = right.slider(
        "Le prix moyen du rayon peut monter de",
        0,
        10,
        key="index",
        format="%d %%",
        help="Prix moyen pondéré par le chiffre d'affaires de chaque produit.",
    )
    if index:
        st.info(
            "Le modèle ne voit pas les clients qui iraient chez un concurrent. "
            "Plus le prix moyen monte, plus le gain affiché est optimiste."
        )
    return {"max_change": change / 100, "max_index_change": index / 100}


def requested(page: str, button: str, payload: dict[str, Any], text: str, grace: float = 0) -> bool:
    """Vrai si l'utilisateur a demandé le calcul avec exactement ces réglages.

    `grace` : secondes pendant lesquelles un réglage reçu après l'appui compte encore.
    """
    clicked = f"{page}_time"
    if st.button(button, type="primary"):
        st.session_state[page] = payload
        st.session_state[clicked] = time.monotonic()
    elif time.monotonic() - st.session_state.get(clicked, -math.inf) < grace:
        st.session_state[page] = payload
    asked = st.session_state.get(page)
    if asked == payload:
        return True
    with st.container(key="waiting"):
        st.write("Les réglages ont changé. Relancez le calcul." if asked else text)
    return False


# Pages ------------------------------------------------------------------------------------


def network_page() -> None:
    st.title("Quels prix changer, et dans quels magasins ?")
    st.html(
        '<p class="lead">11 jus d\'orange, 83 supermarchés de Chicago. Le modèle choisit les '
        "11 prix ensemble, car baisser un jus prend des ventes aux autres.</p>"
    )
    settings = limits()
    if not requested(
        "network_request",
        "Calculer les prix",
        settings,
        "Réglez les deux limites puis lancez le calcul. Vous verrez ici le gain estimé, les prix "
        "à changer et les magasins par lesquels commencer.",
    ):
        return
    stores = pd.DataFrame(ask("network", settings)).set_index("store")
    total, current = stores["profit_change"].sum(), stores["current_profit"].sum()
    kpis(
        (f"{number(total, 0, sign=True)}\u00a0$", "de profit estimé par semaine, tout le réseau"),
        (percent(100 * total / current, sign=True), f"sur {number(current, 0)}\u00a0$ aujourd'hui"),
        (
            f"{(stores['gain_pct_p5'] > 0).sum()} sur {len(stores)}",
            "magasins où le gain reste positif dans le cas défavorable",
        ),
    )
    st.caption("Estimation du modèle, pas un gain mesuré en magasin. Prix en dollars de 1992.")

    changes = pd.DataFrame(stores["price_changes_pct"].tolist(), index=stores.index, columns=NAMES)
    median = changes.median().sort_values()
    cuts = [name for name in median.index if (changes[name] < -1).mean() > 0.6]
    raises = [name for name in median.index[::-1] if (changes[name] > 1).mean() > 0.6]
    st.header("Le plan : quoi baisser, quoi remonter")
    if cuts and raises:
        st.write(f"À baisser presque partout : **{', '.join(cuts)}**.")
        st.write(f"À remonter presque partout : **{', '.join(raises)}**.")
    fig = go.Figure()
    rng = np.random.default_rng(0)
    for i, name in enumerate(median.index):
        fig.add_scatter(
            x=changes[name],
            y=i + rng.uniform(-0.28, 0.28, len(changes)),
            mode="markers",
            marker={"size": 5, "color": direction(changes[name]), "opacity": 0.35},
            customdata=changes.index,
            hovertemplate="Magasin %{customdata} : %{x:+.1f} %<extra>" + name + "</extra>",
        )
    fig.add_scatter(
        x=median,
        y=list(range(len(median))),
        mode="markers+text",
        marker={"symbol": "line-ns", "size": 22, "line": {"width": 3, "color": INK}},
        text=[percent(value, sign=True) for value in median],
        textposition="top center",
        textfont={"size": 12},
        hoverinfo="skip",
    )
    fig.update_yaxes(tickvals=list(range(len(median))), ticktext=list(median.index), showgrid=False)
    fig.update_xaxes(ticksuffix=" %", side="top")
    draw(fig, 560)
    st.caption("Un point par magasin. Le trait noir est le magasin médian.")

    st.header("Par où commencer")
    ranked = stores.sort_values("profit_change", ascending=False)
    half = int((ranked["profit_change"].cumsum() < total / 2).sum()) + 1
    st.write(
        f"**{half} magasins apportent la moitié du gain.** "
        "Choisissez une ligne pour ouvrir son plan."
    )
    profile = pd.read_csv(STORES, index_col="store")["hval150"]
    table = pd.DataFrame(
        {
            "Magasin": ranked.index,
            "Gain par semaine": ranked["profit_change"],
            "Gain": ranked["gain_pct"],
            "Cas défavorable": ranked["gain_pct_p5"],
            "Cas favorable": ranked["gain_pct_p95"],
            "Profit actuel": ranked["current_profit"],
            "Logements chers": 100 * profile.reindex(ranked.index),
        }
    )
    signed = st.column_config.NumberColumn(format="%+.1f %%")
    picked = st.dataframe(
        table,
        hide_index=True,
        height=390,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="ranking",
        column_config={
            "Gain par semaine": st.column_config.ProgressColumn(
                format="%.0f $", min_value=0, max_value=float(table["Gain par semaine"].max())
            ),
            "Gain": signed,
            "Cas défavorable": signed,
            "Cas favorable": signed,
            "Profit actuel": st.column_config.NumberColumn(format="%.0f $"),
            "Logements chers": st.column_config.NumberColumn(
                format="%.0f %%", help="Part des logements de plus de 150 000 $ dans le quartier"
            ),
        },
    )
    st.download_button(
        "Télécharger le plan des 83 magasins (CSV)",
        table.join(changes.round(2), on="Magasin").to_csv(index=False).encode("utf-8-sig"),
        "plan_reseau.csv",
        "text/csv",
    )
    if picked["selection"]["rows"]:
        store = int(table.iloc[picked["selection"]["rows"][0]]["Magasin"])
        st.session_state.update(
            store=store, mode=PROPOSED, store_request={"store": store, **settings}
        )
        st.switch_page(PAGES["store"])


def profit_bridge(products: pd.DataFrame) -> None:
    """Contribution de chaque produit au changement de profit du rayon."""
    ordered = products.sort_values("profit_change")
    fig = go.Figure(
        go.Bar(
            y=ordered["name"],
            x=ordered["profit_change"],
            orientation="h",
            marker_color=[INK if value >= 0 else "#B9B9B3" for value in ordered["profit_change"]],
            error_x={
                "type": "data",
                "symmetric": False,
                "array": ordered["profit_change_p95"] - ordered["profit_change"],
                "arrayminus": ordered["profit_change"] - ordered["profit_change_p5"],
                "color": MUTED,
                "thickness": 1.5,
                "width": 0,
            },
            hovertemplate="%{y} : %{x:+.1f} $ par semaine<extra></extra>",
        )
    )
    fig.update_xaxes(ticksuffix=" $")
    draw(fig, 400, bargap=0.4)


def show_plan(plan: dict[str, Any]) -> None:
    products = pd.DataFrame(plan["products"])
    change = plan["profit"] - plan["current_profit"]
    kpis(
        (percent(plan["gain_pct"], sign=True), "de profit estimé pour le rayon"),
        (
            f"{number(change, 0, sign=True)}\u00a0$",
            f"par semaine, sur {number(plan['current_profit'], 0)}\u00a0$ aujourd'hui",
        ),
        (
            " à ".join(percent(plan[key], sign=True) for key in ("gain_pct_p5", "gain_pct_p95")),
            "fourchette à 90 % du modèle",
        ),
        (percent(plan["price_index_change_pct"], sign=True), "sur le prix moyen du rayon"),
    )
    outside = products.loc[products["outside_observed_range"], "name"]
    if len(outside):
        st.warning(
            f"Prix jamais pratiqués dans ce magasin, estimation peu fiable : {', '.join(outside)}."
        )

    st.header("Les étiquettes")
    units = 100 * (products["units"] / products["current_units"] - 1)
    shelf(
        [
            (row.product, row.current_price, row.price, f"ventes {percent(sales, 0, sign=True)}")
            for row, sales in zip(
                products.rename(columns={"name": "product"}).itertuples(), units, strict=True
            )
        ]
    )
    st.caption("Fond jaune : prix en baisse. Prix actuel barré.")

    st.header("D'où vient le gain")
    best = products.loc[products["profit_change"].idxmax()]
    worst = products.loc[products["profit_change"].idxmin()]
    if change > 0.5:
        st.write(
            f"**{best['name']}** apporte le plus "
            f"({number(best['profit_change'], 0, sign=True)} $ par semaine)."
            + (
                f" **{worst['name']}** en coûte {number(-worst['profit_change'], 0)} : c'est le "
                "prix à payer pour l'équilibre du rayon."
                if worst["profit_change"] < -0.5
                else ""
            )
        )
    profit_bridge(products)
    st.caption("Barre : effet moyen sur le profit. Trait fin : fourchette à 90 %.")

    with st.expander("Tous les chiffres, produit par produit"):
        table = pd.DataFrame(
            {
                "Produit": products["name"],
                "Prix actuel": products["current_price"],
                "Nouveau prix": products["price"],
                "Coût d'achat": products["cost"],
                "Plus bas pratiqué": products["lowest_price"],
                "Plus haut pratiqué": products["highest_price"],
                "Ventes actuelles": products["current_units"],
                "Ventes prédites": products["units"],
                "Effet sur le profit": products["profit_change"],
            }
        )
        st.dataframe(table.style.format(precision=2, decimal=","), width="stretch", hide_index=True)
        st.download_button(
            "Télécharger (CSV)",
            table.to_csv(index=False).encode("utf-8-sig"),
            "plan_magasin.csv",
            "text/csv",
        )


PROPOSED, MY_PRICES = "Proposés par le modèle", "Choisis par moi"


def store_name(store: int) -> str:
    return f"Magasin n° {store}"


def store_page() -> None:
    st.title("Le plan d'un magasin")
    store = st.selectbox(
        "Magasin",
        load_stores(),
        index=None,
        key="store",
        placeholder="Choisir un magasin",
        format_func=store_name,
    )
    mode = st.radio(
        "Prix", [PROPOSED, MY_PRICES], horizontal=True, key="mode", label_visibility="collapsed"
    )
    if store is None:
        with st.container(key="waiting"):
            st.write(
                "Choisissez un magasin. Le modèle peut proposer ses 11 prix, ou calculer l'effet "
                "des vôtres."
            )
        return
    if mode == PROPOSED:
        payload = {"store": store, **limits()}
        if requested(
            "store_request",
            "Proposer les prix",
            payload,
            "Lancez le calcul pour voir les étiquettes à poser et le gain estimé.",
        ):
            show_plan(ask("optimize", payload))
        return
    current = pd.DataFrame(ask("optimize", {"store": store})["products"])
    st.write("Modifiez un ou plusieurs prix, puis lancez le calcul pour tout le rayon.")
    edited = st.data_editor(
        pd.DataFrame(
            {
                "Produit": current["name"],
                "Prix ($)": current["current_price"],
                "Coût ($)": current["cost"],
            }
        ),
        key=f"prices_{store}",
        hide_index=True,
        width="stretch",
        height="content",
        disabled=["Produit", "Coût ($)"],
        column_config={
            "Prix ($)": st.column_config.NumberColumn(
                min_value=0.5, max_value=20.0, step=0.01, format="%.2f", required=True
            ),
            "Coût ($)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    payload = {"store": store, "prices": edited["Prix ($)"].tolist()}
    if requested(
        "prices_request",
        "Calculer l'effet de mes prix",
        payload,
        "Le gain ou la perte de profit s'affichera ici.",
        # Une case encore ouverte n'envoie son prix qu'après l'appui sur le bouton.
        grace=2,
    ):
        show_plan(ask("simulate", payload))


def shelf_page() -> None:
    economics, weeks, calendar, pressure = shelf_tables()
    st.title("Le rayon, 121 semaines de ventes")
    st.html(
        '<p class="lead">De juin 1990 à octobre 1992. Ce que chaque jus rapporte, '
        "et ce que les promotions changent vraiment.</p>"
    )
    promo_volume = history().loc[lambda d: d["promo"], "volume"].sum() / history()["volume"].sum()
    kpis(
        (percent(100 * promo_volume, 0), "des volumes sont vendus pendant une promotion"),
        (f"{number(weeks['revenue'].median(), 0)}\u00a0$", "de ventes par magasin et par semaine"),
        (percent(100 * weeks["margin"].median(), 0), "de marge sur le prix de vente"),
    )

    st.header("Les promotions vendent plus, mais rapportent-elles plus ?")
    flat = economics[economics["promo_profit_ratio"] < 1.1]
    st.write(
        f"Pour **{len(flat)} produits sur 11**, les semaines de promotion ne rapportent presque "
        f"pas plus que les autres : {', '.join(flat.index)}."
    )
    ordered = economics.sort_values("promo_profit_ratio")
    fig = go.Figure()
    for name, row in ordered.iterrows():
        fig.add_shape(
            type="line",
            x0=row["promo_profit_ratio"],
            x1=row["promo_volume_ratio"],
            y0=name,
            y1=name,
            line={"color": RULE, "width": 3},
        )
    for column, color, label in (
        ("promo_volume_ratio", "#A9A9A3", "ventes"),
        ("promo_profit_ratio", INK, "profit"),
    ):
        fig.add_scatter(
            x=ordered[column],
            y=ordered.index,
            mode="markers",
            marker={"size": 13, "color": color},
            hovertemplate="%{y} : " + label + " x %{x:.1f}<extra></extra>",
        )
    top = ordered.index[-2]
    for column, label in (("promo_volume_ratio", "ventes"), ("promo_profit_ratio", "profit")):
        fig.add_annotation(
            x=ordered.loc[top, column], y=top, text=label, showarrow=False, yshift=16
        )
    fig.add_vline(x=1, line={"color": INK, "width": 1})
    fig.update_xaxes(tickprefix="x ", range=[0.7, 5.4])
    draw(fig, 430)
    st.caption(
        "Semaines en promotion comparées aux autres semaines du même produit. x 1 : aucun "
        "changement. Les promotions tombent souvent à des moments choisis (fêtes, tarif d'achat "
        "en baisse) : c'est un constat, pas l'effet pur de la promotion."
    )

    st.header("Multiplier les promotions n'enrichit pas le rayon")
    fig = go.Figure(
        go.Bar(
            x=pressure.index.astype(str),
            y=pressure["median"],
            marker_color=INK,
            width=0.55,
            text=[number(value, 0) for value in pressure["median"]],
            textposition="outside",
            customdata=pressure["size"],
            hovertemplate="%{customdata} semaines de magasin<extra></extra>",
        )
    )
    fig.add_hline(y=100, line={"color": MUTED, "width": 1, "dash": "dot"})
    fig.update_yaxes(visible=False, range=[0, 125])
    fig.update_xaxes(title="Produits en promotion la même semaine")
    draw(fig, 270)
    st.caption(
        "Profit du rayon entier, base 100 : la semaine moyenne du même magasin. Valeur médiane."
    )

    st.header("Le calendrier des remises")
    st.write("Plus la case est rouge, plus le prix est sous son niveau habituel cette semaine-là.")
    fig = go.Figure(
        go.Heatmap(
            z=100 * calendar.clip(upper=0),
            x=calendar.columns,
            y=calendar.index,
            colorscale=[[0, CUT], [0.5, "#F2A79F"], [1, "#F3F3F1"]],
            zmin=-40,
            zmax=0,
            xgap=1,
            ygap=3,
            showscale=False,
            hovertemplate="%{y}<br>semaine du %{x|%d/%m/%Y} : %{z:.0f} %<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(tickformat="%m/%Y", showgrid=False)
    draw(fig, 400)
    st.caption(
        "Prix médian des magasins, comparé au prix courant sur un an. Deux grandes marques sont "
        "rarement au même tarif réduit la même semaine."
        if calendar.loc["Tropicana Premium 64 oz"].corr(calendar.loc["Minute Maid 64 oz"]) < 0
        else "Prix médian des magasins, comparé au prix courant sur un an."
    )

    st.header("Qui rapporte quoi")
    table = pd.DataFrame(
        {
            "Produit": economics.index,
            "Prix au litre": economics["price_per_litre"],
            "Part des ventes": 100 * economics["revenue_share"],
            "Part du profit": 100 * economics["profit_share"],
            "Marge": 100 * economics["margin"],
            "Vendu en promotion": 100 * economics["promo_volume"],
            "Remise moyenne": 100 * economics["promo_price_change"],
        }
    ).sort_values("Part du profit", ascending=False)
    share = float(table[["Part des ventes", "Part du profit"]].max().max())
    bar = st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=share)
    plain = st.column_config.NumberColumn(format="%.0f %%")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height="content",
        column_config={
            "Prix au litre": st.column_config.NumberColumn(format="%.2f $"),
            "Part des ventes": bar,
            "Part du profit": bar,
            "Marge": plain,
            "Vendu en promotion": st.column_config.ProgressColumn(
                format="%.0f %%", min_value=0, max_value=100
            ),
            "Remise moyenne": plain,
        },
    )

    st.header("Un produit, un magasin")
    left, right = st.columns(2)
    stores = load_stores()
    chosen = st.session_state.get("store") or stores[0]
    store = left.selectbox("Magasin", stores, stores.index(chosen), format_func=store_name)
    product = right.selectbox("Produit", range(len(NAMES)), format_func=NAMES.__getitem__)
    series = store_prices(history(), store, product)
    fig = go.Figure()
    fig.add_scatter(
        x=series.index,
        y=series["price"],
        line={"color": INK, "width": 2, "shape": "hv"},
        hovertemplate="%{x|%d/%m/%Y} : %{y:.2f} $<extra>prix</extra>",
    )
    fig.add_scatter(
        x=series.index,
        y=series["cost"],
        line={"color": "#A9A9A3", "width": 2, "shape": "hv"},
        hovertemplate="%{x|%d/%m/%Y} : %{y:.2f} $<extra>coût d'achat</extra>",
    )
    fig.update_yaxes(ticksuffix=" $", rangemode="tozero")
    st.markdown("**Prix** en noir, coût d'achat en gris")
    draw(fig, 230)
    fig = go.Figure(
        go.Bar(
            x=series.index,
            y=series["units"],
            marker_color=[CUT if promo is True else "#C9C9C4" for promo in series["promo"]],
            hovertemplate="%{x|%d/%m/%Y} : %{y:.0f} emballages<extra></extra>",
        )
    )
    st.markdown("**Emballages vendus** par semaine, en rouge les semaines de promotion")
    draw(fig, 210, bargap=0.1)


def transfers_page() -> None:
    matrix = load_elasticities()
    st.title("Si ce prix monte, où vont les clients ?")
    product = st.selectbox("Le prix qui augmente de 10 %", NAMES)
    effect = 100 * (1.1 ** matrix[product] - 1)
    others = effect.drop(product).sort_values()
    winner = others.index[-1]
    kpis(
        (percent(effect[product], 0, sign=True), f"de ventes pour {product}"),
        (percent(others.iloc[-1], 0, sign=True), f"pour {winner}, le premier à en profiter"),
        (f"{(others > 1).sum()} sur 10", "autres jus gagnent plus de 1 % de ventes"),
    )
    st.header("Effet sur les ventes des dix autres")
    fig = go.Figure(
        go.Bar(
            x=others,
            y=others.index,
            orientation="h",
            marker_color=[INK if value > 0 else "#B9B9B3" for value in others],
            text=[percent(value, sign=True) for value in others],
            textposition="outside",
            cliponaxis=False,
            hoverinfo="skip",
        )
    )
    edge = 1.35 * others.abs().max()
    fig.update_xaxes(visible=False, range=[min(-edge / 2, 1.4 * others.min()), edge])
    narrow = go.Figure(fig).update_yaxes(folded(list(others.index)))
    low, high = min(others.min(), 0), others.max()
    narrow.update_xaxes(range=[low - 0.6 * (high - low), high + 0.3 * (high - low)])
    margin = {"l": 0, "r": 32, "t": 8, "b": 4}
    draw_both(fig, narrow, "transfers", (400, 420), bargap=0.35, margin=margin)
    st.caption(
        "Effet d'une hausse durable, estimé par le modèle. Une valeur négative veut dire que les "
        "deux produits baissent ensemble dans les données : cela n'a pas toujours d'explication "
        "commerciale."
    )

    st.header("La carte complète des reports")
    st.write(
        "En colonne, le jus dont le prix monte de 1 %. En ligne, l'effet sur les ventes, en %. "
        "Bleu : il gagne des clients. Rouge : il en perd."
    )
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=NAMES,
            y=NAMES,
            colorscale=[[0, CUT], [0.5, "#FFFFFF"], [1, RAISE]],
            zmin=-2,
            zmax=2,
            xgap=2,
            ygap=2,
            texttemplate="%{z:.1f}",
            showscale=False,
            hovertemplate="Prix de %{x} : +1 %<br>Ventes de %{y} : %{z:.2f} %<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(tickangle=-45, showgrid=False)
    narrow = go.Figure(fig).update_traces(texttemplate="").update_xaxes(tickangle=-90)
    draw_both(fig, narrow, "matrix", (640, 460))


def project_page() -> None:
    results = load_results()
    backtest, gains = results["backtest"], results["profit_gain_pct"]
    st.title("Le projet")
    st.html(
        '<p class="lead">Choisir les prix d\'un rayon à partir de ventes réelles, de la '
        "préparation des données à la mise en ligne. Projet de data science et de machine "
        f"learning réalisé par {AUTHOR}.</p>"
    )
    with st.container(horizontal=True):
        st.link_button("Code sur GitHub", GITHUB_URL)
        st.link_button("LinkedIn", LINKEDIN)

    st.header("Peut-on s'y fier ?")
    st.write(
        "Le modèle est entraîné sans les 25 dernières semaines, puis comparé à "
        f"{number(backtest['price_changes'], 0)} variations de prix de plus de 10 % survenues "
        "pendant ces semaines."
    )
    kpis(
        (
            percent(100 * backtest["direction_accuracy"], 0),
            "des ventes bougent dans le sens prédit",
        ),
        (
            number(backtest["slope"], 2),
            "réaction réelle pour 1 prédite. Au-dessus de 1, le modèle est prudent",
        ),
        (
            number(backtest["profit_rank_correlation"], 2),
            "d'accord entre semaines rentables prédites et réelles (1 serait parfait)",
        ),
    )

    st.header("Et si les clients étaient moins sensibles au prix ?")
    scenarios = {
        "Les 11 prix choisis ensemble": gains["joint"],
        "Le même plan, clients 35 % moins sensibles": gains["joint_weaker_elasticities"],
        "Chaque prix choisi séparément": gains["one_by_one"],
    }
    fig = go.Figure(
        go.Bar(
            x=list(scenarios.values()),
            y=list(scenarios),
            orientation="h",
            marker_color=[INK, INK, "#B9B9B3"],
            text=[percent(value, sign=True) for value in scenarios.values()],
            textposition="outside",
            cliponaxis=False,
            hoverinfo="skip",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(visible=False, range=[0, 1.25 * gains["joint"]])
    narrow = go.Figure(fig).update_yaxes(folded(list(scenarios)))
    narrow.update_xaxes(range=[0, 1.6 * gains["joint"]])
    draw_both(fig, narrow, "scenarios", (190, 230))
    st.write(
        "Choisir chaque prix séparément ferait perdre de l'argent à "
        f"{results['stores_losing_money']['one_by_one']} magasins sur 83. "
        "Avec un choix commun, aucun n'en perd selon le modèle."
    )
    st.caption("Gain de profit moyen des 83 magasins, prix moyen du rayon constant.")

    st.header("Le résultat dépend-il de la méthode ?")
    labels = {
        "naive": "Régression simple",
        "store_effects": "Comparaison dans le même magasin",
        "full_model": "Modèle retenu",
        "double_ml": "Double machine learning",
        "store_and_week_effects": "Magasins comparés la même semaine",
        "placebo_next_week": "Contrôle : prix de la semaine suivante",
    }
    methods = pd.Series(results["elasticity_by_method"]).loc[list(labels)]
    fig = go.Figure(
        go.Scatter(
            x=methods,
            y=list(labels.values()),
            mode="markers+text",
            marker={"size": 15, "color": ["#8E8E88"] * 2 + [INK] + ["#8E8E88"] * 2 + [CUT]},
            text=[number(value, 2) for value in methods],
            textposition="top center",
            hoverinfo="skip",
        )
    )
    fig.update_yaxes(range=[5.5, -0.9])
    fig.update_xaxes(range=[-3.4, 0.2], title="Effet de 1 % de hausse de prix sur les ventes (%)")
    narrow = go.Figure(fig).update_yaxes(folded(list(labels.values())))
    narrow.update_xaxes(range=[-3.7, 0.7], title="Effet de +1 % de prix (%)")
    draw_both(fig, narrow, "methods", (340, 400))
    st.write(
        "Quatre méthodes donnent environ −2,9 et la plus stricte −1,9. Le contrôle devrait "
        "tomber à zéro, puisqu'un prix futur ne peut pas influencer les ventes d'aujourd'hui. Il "
        "en est proche sans y être : une petite partie de l'effet mesuré vient d'autre chose que "
        "du prix."
    )

    st.header("Pourquoi les magasins n'ont pas tous les mêmes prix")
    profile = results["sensitivity_by_neighbourhood"]
    st.write(
        "Les clients sont moins sensibles au prix dans les quartiers où les logements sont chers "
        f"(corrélation de {number(profile['hval150'], 2, sign=True)}) et plus sensibles là où les "
        f"familles nombreuses sont fréquentes ({number(profile['hhlarge'], 2, sign=True)})."
    )

    st.header("Le modèle")
    st.write(
        "Pour chaque jus, une régression log-log relie les ventes aux 11 prix du rayon, aux prix "
        "des deux semaines précédentes, aux promotions et à la saison. Chaque magasin a sa propre "
        "sensibilité au prix, ramenée vers la moyenne quand ses données sont peu précises."
    )
    st.write(
        "Un optimiseur sous contraintes (SLSQP) choisit ensuite les 11 prix ensemble, sur 500 "
        "tirages du modèle, avec une pénalité sur le risque."
    )

    st.header("De l'entraînement à la mise en ligne")
    steps = {
        "Données et modèle": "Une commande DVC prépare les données, entraîne le modèle et "
        "enregistre les chiffres de cette page.",
        "Contrôles": "À chaque modification, GitHub Actions vérifie le style, les types et "
        "lance les tests.",
        "Mise en ligne": "Si tout passe, l'application est envoyée sur Hugging Face, où elle "
        "tourne dans Docker.",
        "API": "L'interface demande ses calculs à une API FastAPI, que d'autres programmes "
        "peuvent aussi appeler depuis le dépôt.",
    }
    rows = "".join(f"<dt>{name}</dt><dd>{text}</dd>" for name, text in steps.items())
    st.html(f'<dl class="steps">{rows}</dl>')
    st.caption(
        "Python, pandas, NumPy, SciPy, LightGBM, Streamlit, Plotly, FastAPI, DVC, pytest, ruff, "
        "mypy, Docker, GitHub Actions"
    )

    st.header("Avant de l'appliquer")
    st.markdown(
        "- Les ventes datent de 1990 à 1992 et ne couvrent qu'une enseigne.\n"
        "- Le modèle ignore les concurrents : un rayon plus cher ferait partir des clients qu'il "
        "ne voit pas.\n"
        "- Un gain estimé se vérifie par un test : la moitié des magasins applique le plan, "
        "l'autre garde ses prix."
    )
    st.caption(f"Données : Dominick's Finer Foods (Montgomery, 1997). [Code source]({GITHUB_URL}).")


PAGES = {
    "network": st.Page(network_page, title="Décider", default=True),
    "store": st.Page(store_page, title="Un magasin", url_path="magasin"),
    "shelf": st.Page(shelf_page, title="Le rayon", url_path="rayon"),
    "transfers": st.Page(transfers_page, title="Reports", url_path="reports"),
    "project": st.Page(project_page, title="Le projet", url_path="projet"),
}
# Nom court et icône de chaque page dans la barre du téléphone.
TABS = {
    "network": ("Décider", "sell"),
    "store": ("Magasin", "storefront"),
    "shelf": ("Rayon", "bar_chart"),
    "transfers": ("Reports", "swap_horiz"),
    "project": ("Projet", "info"),
}


def profile_menu() -> None:
    """Rond en haut à droite de chaque page. Il ouvre les liens de l'auteur."""
    links = ""
    for name, link, icon in (
        ("LinkedIn", LINKEDIN, "linkedin"),
        ("Code sur GitHub", GITHUB_URL, "github"),
    ):
        image = base64.b64encode(Path(f"assets/{icon}.svg").read_bytes()).decode()
        links += (
            f'<a href="{link}" target="_blank" rel="noopener"><i style="mask:'
            f'url(data:image/svg+xml;base64,{image}) center/contain no-repeat"></i>{name}</a>'
        )
    initials = "".join(word[0] for word in AUTHOR.split())
    with st.container(key="profile"), st.popover(initials):
        st.html(f'<div class="profile"><b>{AUTHOR}</b><span>Auteur du projet</span>{links}</div>')


def phone_tabs(current: Any) -> None:
    with st.container(key="tabs"):
        for key, (name, icon) in TABS.items():
            st.page_link(PAGES[key], label=name, icon=f":material/{icon}:")
    for place, page in enumerate(PAGES.values(), start=1):
        if page is current:
            active = f".st-key-tabs > :nth-child({place}) a"
            st.html(f"<style>{active} p, {active} span {{color:{INK}; font-weight:700}}</style>")


def main() -> None:
    st.set_page_config(page_title="Prix du rayon jus d'orange", page_icon="🍊", layout="wide")
    st.html(STYLE)
    # Réaffecter garde ces réglages d'une page à l'autre.
    for key, default in (("store", None), ("mode", PROPOSED), ("change", 10), ("index", 0)):
        st.session_state[key] = st.session_state.get(key, default)
    page = st.navigation(list(PAGES.values()), position="top")
    profile_menu()
    page.run()
    phone_tabs(page)


if __name__ == "__main__":
    main()
