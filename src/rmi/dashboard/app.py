"""Tableau de bord Streamlit.

Le tableau de bord lit les **sorties du pipeline**, il ne les recalcule pas.
Deux raisons : l'affichage reste instantane quand le pipeline met une minute,
et surtout un tableau de bord qui recalcule ses propres chiffres finit par
afficher autre chose que la note de synthese, ce qui ruine la confiance dans
les deux. Une seule execution du pipeline, une seule verite.

L'offre mentionne Power BI. Le pipeline exporte pour cela un modele en etoile
pret a importer (`outputs/powerbi/`) ; cette application sert a l'exploration
immediate et a la demonstration, sans dependre d'un poste equipe.

Lancement : `streamlit run src/rmi/dashboard/app.py`
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUTPUT_DIR = Path("outputs")
BI_DIR = OUTPUT_DIR / "powerbi"

st.set_page_config(
    page_title="Intelligence matieres premieres",
    page_icon="•",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_table(name: str) -> pd.DataFrame:
    path = BI_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_diagnostics() -> dict:
    import json

    path = OUTPUT_DIR / "diagnostics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def millions(value: float) -> str:
    return f"{value / 1e6:,.1f} M EUR".replace(",", " ")


prices = load_table("fait_prix.csv")
if prices.empty:
    st.error(
        "Aucune sortie trouvee dans `outputs/powerbi/`. "
        "Executez d'abord le pipeline : `rmi run`."
    )
    st.stop()

prices["date"] = pd.to_datetime(prices["date"])
exposure = load_table("fait_exposition.csv")
variance = load_table("fait_ecart.csv")
forecasts = load_table("fait_prevision.csv")
volatility = load_table("fait_volatilite.csv")
alerts = load_table("fait_alertes.csv")
scenarios = load_table("fait_scenarios.csv")
disruptions = load_table("fait_ruptures.csv")
cbam_path = load_table("fait_cbam_trajectoire.csv")
routes = load_table("fait_aluminium_voies.csv")
diagnostics = load_diagnostics()

st.title("Intelligence marche matieres premieres")
st.caption(
    f"Arrete au {diagnostics.get('as_of', 'n/a')} | "
    f"{diagnostics.get('months', 0)} mois d'historique | "
    f"source {diagnostics.get('source', 'n/a')} | "
    f"horizon {diagnostics.get('horizon_months', 0)} mois"
)

columns = st.columns(5)
columns[0].metric("Ecart net vs budget", millions(diagnostics.get("net_variance_eur", 0)))
columns[1].metric(
    "Exposition marche",
    millions(exposure["exposed_value"].sum()) if not exposure.empty else "n/a",
)
columns[2].metric(
    "CBAM a terme", millions(diagnostics.get("cbam_cost_full_eur", 0))
)
columns[3].metric("Alertes actives", int(diagnostics.get("alerts", 0)))
columns[4].metric(
    "Skill volatilite",
    f"{diagnostics.get('volatility_skill_ewma_vs_naive', 0):+.3f}",
    help="Gain de la prevision de volatilite sur le modele naif. "
         "Le skill de prevision de PRIX est, lui, nul ou negatif : "
         "le niveau de prix n'est pas previsible a cet horizon.",
)

tabs = st.tabs(
    ["Marche", "Ecart budgetaire", "Risque", "Carbone & CBAM", "Alertes", "Modeles"]
)

# --- Marche -------------------------------------------------------------
with tabs[0]:
    available = sorted(prices["index"].unique())
    selected = st.multiselect(
        "Indices", available, default=available[:4], key="market_indices"
    )
    normalise = st.checkbox("Base 100 au debut de periode", value=True)

    subset = prices[prices["index"].isin(selected)].copy()
    if normalise and not subset.empty:
        subset["prix"] = subset.groupby("index")["prix"].transform(
            lambda s: 100.0 * s / s.iloc[0]
        )

    figure = px.line(
        subset, x="date", y="prix", color="index",
        labels={"prix": "Base 100" if normalise else "Prix", "date": ""},
    )
    figure.update_layout(height=430, legend_title="", margin=dict(t=10))
    st.plotly_chart(figure, width="stretch")

    if not disruptions.empty:
        st.subheader("Evenements detectes")
        recent = disruptions[disruptions["index"].isin(selected)].head(25)
        st.dataframe(recent, width="stretch", hide_index=True)

# --- Ecart budgetaire ---------------------------------------------------
with tabs[1]:
    if not variance.empty:
        totals = {
            "Effet prix brut": variance["price_effect"].sum(),
            "Abattement couverture": variance["hedge_shield"].sum(),
            "Effet volume": variance["volume_effect"].sum(),
            "Effet mix": variance["mix_effect"].sum(),
            "Effet croise": variance["cross_effect"].sum(),
        }
        waterfall = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["relative"] * len(totals) + ["total"],
                x=[*totals.keys(), "Ecart net"],
                y=[*[v / 1e6 for v in totals.values()], 0],
                textposition="outside",
                texttemplate="%{y:+.1f}",
            )
        )
        waterfall.update_layout(
            height=420, yaxis_title="M EUR", margin=dict(t=10), showlegend=False
        )
        st.plotly_chart(waterfall, width="stretch")

        st.subheader("Decomposition par matiere")
        display = variance.set_index("material")[
            ["label", "price_effect", "hedge_shield", "net_price_effect",
             "volume_effect", "mix_effect", "net_variance"]
        ].copy()
        for column in display.columns[1:]:
            display[column] = (display[column] / 1e6).round(2)
        st.dataframe(display, width="stretch")
        st.caption(
            "Montants en M EUR. La somme des effets reconstitue exactement "
            "l'ecart total : la reconciliation est verifiee par le pipeline, "
            "qui echoue si elle ne tient pas."
        )

# --- Risque -------------------------------------------------------------
with tabs[2]:
    import json

    facts_path = OUTPUT_DIR / "faits.json"
    if facts_path.exists():
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
        risk = facts.get("risk", {})
        risk_columns = st.columns(3)
        risk_columns[0].metric("Decile bas (P10)", f"{risk.get('p10_meur', 0):+.1f} M EUR")
        risk_columns[1].metric("Mediane (P50)", f"{risk.get('p50_meur', 0):+.1f} M EUR")
        risk_columns[2].metric("Decile haut (P90)", f"{risk.get('p90_meur', 0):+.1f} M EUR")
        st.info(
            f"La prise en compte de la correlation entre matieres elargit la "
            f"fourchette P10-P90 de {risk.get('correlation_uplift_pct', 0):.0f} % "
            f"par rapport a une hypothese d'independance. Simuler les matieres "
            f"separement sous-estimerait donc nettement le risque du panier."
        )

    if not scenarios.empty:
        st.subheader("Scenarios << What if ? >>")
        chart = scenarios.copy()
        chart["net_variance_meur"] = (chart["net_variance"] / 1e6).round(2)
        figure = px.bar(
            chart, x="net_variance_meur", y="label", orientation="h",
            labels={"net_variance_meur": "Ecart net (M EUR)", "label": ""},
            color="net_variance_meur", color_continuous_scale="RdYlGn_r",
        )
        figure.update_layout(height=330, margin=dict(t=10), coloraxis_showscale=False)
        st.plotly_chart(figure, width="stretch")

    if not volatility.empty and not exposure.empty:
        st.subheader("Exposition et volatilite attendue")
        merged = exposure.merge(
            volatility, left_on="material", right_on="index", how="left"
        )
        figure = px.scatter(
            merged, x="vol_forecast_annual", y="exposed_value",
            size="budget_spend", text="material", hover_name="label",
            labels={
                "vol_forecast_annual": "Volatilite annualisee attendue",
                "exposed_value": "Exposition (EUR)",
            },
        )
        figure.update_traces(textposition="top center")
        figure.update_layout(height=430, margin=dict(t=10))
        st.plotly_chart(figure, width="stretch")
        st.caption(
            "Le quadrant haut-droit concentre les priorites de couverture : "
            "exposition elevee et volatilite elevee. Un classement par volume "
            "d'achat seul ne les ferait pas ressortir."
        )

# --- Carbone & CBAM -----------------------------------------------------
with tabs[3]:
    if not cbam_path.empty:
        figure = px.bar(
            cbam_path.assign(cout=lambda d: d["cbam_cost"] / 1e6),
            x="year", y="cout",
            labels={"cout": "Cout CBAM (M EUR)", "year": ""},
        )
        figure.update_layout(height=360, margin=dict(t=10))
        st.plotly_chart(figure, width="stretch")
        st.caption(
            "Trajectoire a sourcing inchange : la facture suit la montee en "
            "charge reglementaire. C'est la reference contre laquelle se juge "
            "la rentabilite d'un changement d'origine."
        )

    if not routes.empty:
        st.subheader("Voies d'approvisionnement aluminium")
        display = routes.set_index("route")[
            ["label", "emission_factor", "premium_eur_per_t",
             "cbam_saving_eur_per_t", "net_premium_eur_per_t",
             "abatement_cost_eur_per_t_co2", "availability"]
        ].round(1)
        st.dataframe(display, width="stretch")
        st.caption(
            "Le cout d'abattement (EUR par tonne de CO2 evitee) rend les voies "
            "comparables entre elles et au prix du quota. Negatif : la voie se "
            "finance d'elle-meme une fois le CBAM evite pris en compte."
        )

# --- Alertes ------------------------------------------------------------
with tabs[4]:
    if alerts.empty:
        st.success("Aucune alerte declenchee sur la periode.")
    else:
        for _, alert in alerts.iterrows():
            icon = {"critique": "!!!", "elevee": "!!", "moderee": "!"}.get(
                alert["severity"], "-"
            )
            with st.expander(
                f"[{icon}] {alert['label']} - {alert['severity']} - "
                f"{alert['budget_impact_eur'] / 1e6:+.1f} M EUR",
                expanded=alert["severity"] in {"critique", "elevee"},
            ):
                st.write(f"**Declencheurs** : {alert['triggers']}")
                st.write(f"**Action proposee** : {alert['recommendation']}")
                detail = st.columns(3)
                detail[0].metric("Z-score", f"{alert['return_zscore']:+.2f}")
                detail[1].metric(
                    "Prix vs budget", f"{alert['price_gap_vs_budget_pct']:+.1f} %"
                )
                detail[2].metric("Couverture", f"{alert['hedge_ratio'] * 100:.0f} %")

    note = OUTPUT_DIR / "note_synthese.md"
    if note.exists():
        with st.expander("Note de synthese complete", expanded=False):
            st.markdown(note.read_text(encoding="utf-8"))

# --- Modeles ------------------------------------------------------------
with tabs[5]:
    st.subheader("Ce que ce systeme sait prevoir, et ce qu'il ne sait pas prevoir")
    model_columns = st.columns(2)
    model_columns[0].metric(
        "Skill prevision de prix vs marche aleatoire",
        f"{diagnostics.get('price_skill_vs_random_walk', 0):+.3f}",
    )
    model_columns[1].metric(
        "Skill prevision de volatilite vs naif",
        f"{diagnostics.get('volatility_skill_ewma_vs_naive', 0):+.3f}",
    )
    st.markdown(
        """
Le **niveau de prix** d'une matiere premiere est tres proche d'une marche
aleatoire. Le backtest walk-forward le confirme : aucun des modeles testes
(derive, SARIMAX, gradient boosting) ne bat durablement la reference
<< le prix de demain est celui d'aujourd'hui >>. Les previsions de prix
servent donc de scenario central neutre, pas d'anticipation.

La **volatilite**, elle, est partiellement previsible : elle se regroupe dans
le temps. C'est la grandeur sur laquelle ce systeme apporte de l'information,
et c'est aussi celle dont un acheteur a besoin - la question n'est pas
<< le prix va-t-il monter ? >> mais << dois-je couvrir, et quelle part du
volume ? >>.

Resultat notable du backtest : sur cette taille d'echantillon, l'EWMA bat le
gradient boosting pour prevoir la volatilite. Avec environ 130 observations
mensuelles et une vingtaine de variables, le modele appris surapprend. Le
modele simple est le bon choix, et le mesurer valait mieux que le supposer.
        """
    )
    if not forecasts.empty:
        st.subheader("Previsions a l'horizon")
        display = forecasts.set_index("index")[
            ["model", "last_price", "forecast", "forecast_low80",
             "forecast_high80", "expected_change_pct"]
        ].round(2)
        st.dataframe(display, width="stretch")
        st.caption(
            "Intervalle a 80 % construit sur les residus de backtest, et non "
            "sur l'intervalle theorique du modele : il integre ainsi la "
            "mauvaise specification, pas seulement le bruit suppose."
        )
