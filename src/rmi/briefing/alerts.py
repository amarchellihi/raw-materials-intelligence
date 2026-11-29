"""Moteur d'alertes a seuils.

Principe directeur : les alertes sont produites par des **regles
deterministes** sur des grandeurs calculees, jamais par un modele de langage.
Une alerte doit etre reproductible, auditable et explicable a un acheteur qui
demande pourquoi elle s'est declenchee - trois proprietes qu'un texte genere
ne garantit pas. Le modele de langage intervient plus tard, uniquement pour
rediger (cf. `llm.py`).

Les seuils sont **relatifs au risque de chaque matiere** la ou c'est possible
(z-score plutot que variation en pourcentage). Un seuil absolu de 5 % est
atteint tous les deux mois par le nickel et presque jamais par le verre : il
produirait un flux d'alertes inexploitable sur l'un et aveugle sur l'autre.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

SEVERITY_ORDER = {"critique": 0, "elevee": 1, "moderee": 2}


@dataclass
class Alert:
    material: str
    label: str
    severity: str
    triggers: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    recommendation: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "material": self.material,
            "label": self.label,
            "severity": self.severity,
            "triggers": "; ".join(self.triggers),
            "recommendation": self.recommendation,
            **self.metrics,
        }


def _recommendation(triggers: list[str], metrics: dict[str, float]) -> str:
    """Action proposee, deduite de la combinaison de declencheurs.

    Volontairement prudente : le systeme propose d'instruire une decision, il
    ne la prend pas. Une recommandation de couverture chiffree exigerait des
    elements que ce perimetre n'a pas (positions reelles, mandats, liquidite
    des instruments).
    """
    impact = metrics.get("budget_impact_eur", 0.0)
    hedge = metrics.get("hedge_ratio", 0.0)
    significant = "ecart budgetaire significatif" in triggers

    # L'ordre des regles importe : un ecart budgetaire defavorable significatif
    # doit toujours produire une action, meme si aucun mouvement ponctuel n'a
    # ete juge anormal. Une derive lente mais large est precisement le cas que
    # les seuils en z-score ne voient pas, et c'est le plus couteux.
    if significant and impact > 0:
        if "regime de volatilite haut" in triggers and hedge < 0.4:
            return (
                "Revalider l'hypothese budgetaire et instruire une couverture : "
                "ecart defavorable, volatilite elevee, part couverte faible."
            )
        return "Revalider l'hypothese budgetaire et notifier le controle de gestion."
    if "regime de volatilite haut" in triggers and hedge < 0.4:
        return (
            "Instruire une augmentation de la couverture : volatilite elevee "
            "et part couverte faible."
        )
    if significant and impact < 0:
        return "Opportunite : examiner une securisation du prix sur l'exercice suivant."
    if "rupture de regime detectee" in triggers:
        return "Analyser la cause de la rupture avant tout engagement de volume."
    if "mouvement de prix anormal" in triggers:
        return "Confirmer le mouvement sur la prochaine publication avant d'agir."
    return "Surveiller ; aucun element ne justifie une action immediate."


def build_alerts(
    trend: pd.DataFrame,
    volatility: pd.DataFrame,
    variance: pd.DataFrame,
    disruptions: pd.DataFrame,
    config: Any,
    alert_config: dict[str, Any],
    recent_months: int = 3,
) -> pd.DataFrame:
    """Evalue les regles d'alerte pour chaque matiere du portefeuille."""
    z_threshold = float(alert_config.get("price_move_z", 2.0))
    regime_trigger = str(alert_config.get("volatility_regime", "high"))
    impact_threshold = float(alert_config.get("budget_impact_eur", 3_000_000))
    use_disruptions = bool(alert_config.get("require_disruption", True))
    max_alerts = int(alert_config.get("max_alerts_in_brief", 6))

    recent_cutoff = None
    if not disruptions.empty:
        latest = pd.to_datetime(disruptions["date"]).max()
        recent_cutoff = latest - pd.DateOffset(months=recent_months)

    alerts: list[Alert] = []

    for material_key, position in config.positions.items():
        material = config.materials[material_key]
        index_name = material.market_index
        if index_name not in trend.index:
            continue

        triggers: list[str] = []
        z_score = float(trend.loc[index_name, "return_zscore"])
        regime = volatility.loc[index_name, "vol_regime"] if index_name in volatility.index else None
        impact = (
            float(variance.loc[material_key, "net_variance"])
            if material_key in variance.index else 0.0
        )

        if not np.isnan(z_score) and abs(z_score) > z_threshold:
            triggers.append("mouvement de prix anormal")
        if isinstance(regime, str) and regime == regime_trigger:
            triggers.append("regime de volatilite haut")
        if abs(impact) > impact_threshold:
            triggers.append("ecart budgetaire significatif")

        if use_disruptions and recent_cutoff is not None:
            recent = disruptions[
                (disruptions["index"] == index_name)
                & (pd.to_datetime(disruptions["date"]) >= recent_cutoff)
            ]
            if not recent.empty:
                triggers.append("rupture de regime detectee")

        if not triggers:
            continue

        if len(triggers) >= 3:
            severity = "critique"
        elif len(triggers) == 2:
            severity = "elevee"
        else:
            severity = "moderee"

        metrics = {
            "return_zscore": z_score,
            "chg_3m_pct": 100.0 * float(trend.loc[index_name, "chg_3m"]),
            "chg_12m_pct": 100.0 * float(trend.loc[index_name, "chg_12m"]),
            "price_gap_vs_budget_pct": 100.0
            * (float(trend.loc[index_name, "last_price"]) / position.budget_price - 1.0),
            "budget_impact_eur": impact,
            "hedge_ratio": position.hedge_ratio,
        }

        alerts.append(
            Alert(
                material=material_key,
                label=material.label,
                severity=severity,
                triggers=triggers,
                metrics=metrics,
                recommendation=_recommendation(triggers, metrics),
            )
        )

    if not alerts:
        return pd.DataFrame(
            columns=["material", "label", "severity", "triggers", "recommendation"]
        )

    frame = pd.DataFrame([alert.as_dict() for alert in alerts])
    frame["_rank"] = frame["severity"].map(SEVERITY_ORDER)
    frame = (
        frame.sort_values(
            ["_rank", "budget_impact_eur"],
            ascending=[True, False],
            key=lambda s: s.abs() if s.name == "budget_impact_eur" else s,
        )
        .drop(columns="_rank")
        .head(max_alerts)
        .reset_index(drop=True)
    )
    return frame
