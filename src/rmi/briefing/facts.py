"""Pack de faits : la seule entree autorisee du redacteur.

Toute la note de synthese est construite a partir de cette structure. Aucun
module de redaction n'a acces aux donnees brutes, aux modeles ou aux tables :
il recoit un dictionnaire de faits deja calcules, deja arrondis, deja
libelles.

Pourquoi cette contrainte
-------------------------
Un modele de langage auquel on donne un tableau de chiffres et la consigne
<< resume >> produit des phrases justes et des nombres faux : il interpole,
il arrondit a sa facon, il recalcule des pourcentages de tete. Le probleme
n'est pas qu'il se trompe souvent, c'est qu'il se trompe de maniere
indetectable dans un texte par ailleurs parfaitement credible - et qu'une
note destinee a un comite de direction est exactement le document ou cela ne
doit pas arriver.

La separation adoptee est donc stricte :
- le **calcul** produit des faits (ce module) ;
- la **redaction** les met en phrases, sans en creer (`llm.py`) ;
- la **verification** controle que le texte ne contient aucun nombre absent
  du pack (`llm.py`, `verify_numbers`).

Le pack expose aussi `numeric_whitelist`, l'ensemble des valeurs numeriques
legitimes, qui sert de reference a cette verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .numeric import collect_numbers


@dataclass
class FactPack:
    as_of: str
    horizon_months: int
    portfolio: dict[str, Any] = field(default_factory=dict)
    variance: dict[str, Any] = field(default_factory=dict)
    risk: dict[str, Any] = field(default_factory=dict)
    carbon: dict[str, Any] = field(default_factory=dict)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    movers: list[dict[str, Any]] = field(default_factory=list)
    scenarios: list[dict[str, Any]] = field(default_factory=list)
    model_quality: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of,
            "horizon_months": self.horizon_months,
            "portfolio": self.portfolio,
            "variance": self.variance,
            "risk": self.risk,
            "carbon": self.carbon,
            "alerts": self.alerts,
            "movers": self.movers,
            "scenarios": self.scenarios,
            "model_quality": self.model_quality,
        }

    @property
    def numeric_whitelist(self) -> set[float]:
        """Toutes les valeurs numeriques citables, pour la verification.

        Inclut les chiffres contenus dans les libelles : un redacteur qui
        ecrit << Nickel classe 1 >> ou << Acier inoxydable 304 >> reprend le
        libelle fourni, il n'invente pas une grandeur.
        """
        return collect_numbers(self.as_dict())


def _million(value: float) -> float:
    return round(float(value) / 1e6, 1)


def build_fact_pack(
    as_of: pd.Timestamp,
    horizon: int,
    exposure: pd.DataFrame,
    variance_totals: pd.Series,
    variance_by_material: pd.DataFrame,
    family_variance: pd.DataFrame,
    monte_carlo: Any,
    trend: pd.DataFrame,
    alerts: pd.DataFrame,
    scenarios: pd.DataFrame,
    carbon_summary: pd.DataFrame,
    cbam_year: int,
    cbam_cost_year: float,
    cbam_cost_full: float,
    aluminium_benchmark: pd.DataFrame,
    price_skill: float,
    vol_skill: float,
    top_n: int = 4,
) -> FactPack:
    """Assemble le pack de faits a partir des sorties du pipeline."""
    budget_spend = float(exposure["budget_spend"].sum())
    exposed_value = float(exposure["exposed_value"].sum())

    portfolio = {
        "budget_spend_meur": _million(budget_spend),
        "exposed_value_meur": _million(exposed_value),
        "exposed_share_pct": round(100.0 * exposed_value / budget_spend, 1),
        "material_count": int(len(exposure)),
        "largest_exposure": str(exposure.index[0]),
        "largest_exposure_meur": _million(float(exposure["exposed_value"].iloc[0])),
    }

    variance = {
        "net_variance_meur": _million(float(variance_totals["net_variance"])),
        "net_variance_pct_of_budget": round(
            100.0 * float(variance_totals["net_variance"]) / budget_spend, 2
        ),
        "gross_price_effect_meur": _million(float(variance_totals["price_effect"])),
        "hedge_shield_meur": _million(float(variance_totals["hedge_shield"])),
        "net_price_effect_meur": _million(float(variance_totals["net_price_effect"])),
        "volume_effect_meur": _million(float(variance_totals["volume_effect"])),
        "mix_effect_meur": _million(float(variance_totals["mix_effect"])),
        "top_contributors": [
            {
                "material": str(index),
                "label": str(row["label"]),
                "net_variance_meur": _million(float(row["net_variance"])),
            }
            for index, row in variance_by_material.head(top_n).iterrows()
        ],
        "worst_family": str(family_variance["label"].iloc[0]),
        "worst_family_meur": _million(float(family_variance["net_variance"].iloc[0])),
    }

    risk = {
        "p10_meur": _million(float(monte_carlo.quantiles["p10"])),
        "p50_meur": _million(float(monte_carlo.quantiles["p50"])),
        "p90_meur": _million(float(monte_carlo.quantiles["p90"])),
        "correlation_uplift_pct": round(100.0 * float(monte_carlo.correlation_uplift), 0),
        "top_risk_material": str(monte_carlo.contributions.index[0]),
        "top_risk_meur": _million(
            float(monte_carlo.contributions["standalone_risk_eur"].iloc[0])
        ),
        "second_risk_material": str(monte_carlo.contributions.index[1]),
        "second_risk_meur": _million(
            float(monte_carlo.contributions["standalone_risk_eur"].iloc[1])
        ),
    }

    best_route = aluminium_benchmark[
        aluminium_benchmark["emissions_avoided_t_per_t"] > 0
    ].sort_values("abatement_cost_eur_per_t_co2")

    carbon = {
        "footprint_ktco2e": round(
            float(carbon_summary["embedded_emissions_t"].sum()) / 1000.0, 0
        ),
        "largest_footprint_material": str(carbon_summary.index[0]),
        "largest_footprint_share_pct": round(
            float(carbon_summary["share_of_footprint_pct"].iloc[0]), 0
        ),
        "cbam_year": int(cbam_year),
        "cbam_cost_year_meur": _million(cbam_cost_year),
        "cbam_cost_full_meur": _million(cbam_cost_full),
        "best_abatement_route": (
            str(best_route.index[0]) if not best_route.empty else "n/a"
        ),
        "best_abatement_cost_eur_per_tco2": (
            round(float(best_route["abatement_cost_eur_per_t_co2"].iloc[0]), 0)
            if not best_route.empty else None
        ),
    }

    movers = [
        {
            "index": str(index),
            "last_price": round(float(row["last_price"]), 1),
            "chg_3m_pct": round(100.0 * float(row["chg_3m"]), 1),
            "chg_12m_pct": round(100.0 * float(row["chg_12m"]), 1),
        }
        for index, row in trend.reindex(
            trend["chg_3m"].abs().sort_values(ascending=False).index
        ).head(top_n).iterrows()
    ]

    alert_records = [
        {
            "material": str(row["material"]),
            "label": str(row["label"]),
            "severity": str(row["severity"]),
            "triggers": str(row["triggers"]),
            "budget_impact_meur": _million(float(row["budget_impact_eur"])),
            "price_gap_pct": round(float(row["price_gap_vs_budget_pct"]), 1),
            "hedge_ratio_pct": round(100.0 * float(row["hedge_ratio"]), 0),
            "recommendation": str(row["recommendation"]),
        }
        for _, row in alerts.iterrows()
    ]

    scenario_records = [
        {
            "scenario": str(index),
            "label": str(row["label"]),
            "net_variance_meur": _million(float(row["net_variance"])),
        }
        for index, row in scenarios.iterrows()
    ]

    model_quality = {
        "price_skill_vs_random_walk": round(float(price_skill), 3),
        "volatility_skill_vs_naive": round(float(vol_skill), 3),
    }

    return FactPack(
        as_of=as_of.strftime("%Y-%m"),
        horizon_months=int(horizon),
        portfolio=portfolio,
        variance=variance,
        risk=risk,
        carbon=carbon,
        alerts=alert_records,
        movers=movers,
        scenarios=scenario_records,
        model_quality=model_quality,
    )
