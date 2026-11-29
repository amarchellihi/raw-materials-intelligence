"""Redaction de la note : gabarit deterministe ou modele de langage verifie.

Deux chemins, un seul contrat
-----------------------------
`llm_provider: none` produit la note par gabarit. Aucune cle d'API, aucun
appel reseau, sortie strictement reproductible. C'est le chemin par defaut :
un depot doit tourner pour quelqu'un qui n'a pas de cle.

`llm_provider: anthropic` ou `openai` fait rediger le texte par un modele, a
partir du **meme pack de faits**. Le modele recoit une consigne explicite :
mettre en phrases, hierarchiser, ne produire aucun nombre absent du pack.

Verification systematique
-------------------------
La consigne ne suffit pas, et c'est tout l'interet de `verify_numbers` : le
texte genere est analyse, chaque nombre qu'il contient est rapproche du pack
de faits, et tout nombre introuvable est signale. Selon la configuration, une
violation declenche soit un avertissement, soit le retour automatique au
gabarit.

C'est la seule garantie qui tienne devant un comite de direction. Interdire
au modele d'inventer un chiffre n'est pas une mesure de securite ; verifier
qu'il ne l'a pas fait en est une.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .facts import FactPack
from .numeric import (
    VerificationReport,
    extract_numbers,
    format_fr,
    verify_numbers,
)


@dataclass
class Brief:
    text: str
    provider: str
    verification: VerificationReport
    fell_back: bool = False


SYSTEM_PROMPT = """Tu rediges une note de synthese achats matieres premieres \
destinee a un comite de direction.

Regles absolues :
1. Tu n'utilises QUE les chiffres presents dans les faits fournis. Tu ne \
calcules aucun nouveau nombre, tu n'additionnes rien, tu ne convertis aucune \
unite, tu ne deduis aucun pourcentage.
2. Si un chiffre te manque pour formuler une idee, tu formules l'idee sans \
chiffre.
3. Tu ecris en francais, dans un style factuel et direct, sans superlatif ni \
formule d'accroche.
4. Tu structures en quatre parties : situation, ecart budgetaire, risque a \
l'horizon, carbone et CBAM. Tu termines par les actions proposees.
5. Tu reprends les recommandations telles qu'elles sont fournies, sans en \
inventer d'autres.
6. Longueur cible : 300 a 400 mots.
"""


def _render_template(pack: FactPack) -> str:
    """Note generee par gabarit deterministe, sans appel externe.

    Les nombres sont formates a la francaise (virgule decimale), ce qui est
    aussi le chemin que doit savoir relire la verification numerique : le
    gabarit sert donc de test permanent de l'extracteur.
    """
    facts = pack.as_dict()
    portfolio, variance = facts["portfolio"], facts["variance"]
    risk, carbon = facts["risk"], facts["carbon"]
    quality = facts["model_quality"]
    f1 = format_fr

    lines: list[str] = []
    lines.append(
        f"Situation au {pack.as_of}. Le portefeuille suivi represente "
        f"{f1(portfolio['budget_spend_meur'])} M EUR de depense budgetee sur "
        f"{portfolio['material_count']} matieres, dont "
        f"{f1(portfolio['exposed_value_meur'])} M EUR encore exposes au marche, soit "
        f"{f1(portfolio['exposed_share_pct'])} % du total. La premiere exposition est "
        f"{portfolio['largest_exposure']}, a "
        f"{f1(portfolio['largest_exposure_meur'])} M EUR."
    )

    lines.append(
        f"Ecart budgetaire. L'ecart net ressort a "
        f"{f1(variance['net_variance_meur'])} M EUR, soit "
        f"{f1(variance['net_variance_pct_of_budget'], 2)} % du budget matieres. "
        f"L'effet prix brut atteint {f1(variance['gross_price_effect_meur'])} M EUR, dont "
        f"{f1(variance['hedge_shield_meur'])} M EUR neutralises par les couvertures en "
        f"place, laissant {f1(variance['net_price_effect_meur'])} M EUR d'effet prix net. "
        f"Les effets volume et mix contribuent respectivement pour "
        f"{f1(variance['volume_effect_meur'])} M EUR et "
        f"{f1(variance['mix_effect_meur'])} M EUR. La famille la plus touchee est "
        f"{variance['worst_family']}, pour {f1(variance['worst_family_meur'])} M EUR."
    )

    contributors = ", ".join(
        f"{item['label']} ({f1(item['net_variance_meur'])} M EUR)"
        for item in variance["top_contributors"]
    )
    lines.append(f"Principaux contributeurs a l'ecart : {contributors}.")

    lines.append(
        f"Risque a {pack.horizon_months} mois. La distribution simulee de l'ecart situe le "
        f"decile bas a {f1(risk['p10_meur'])} M EUR, la mediane a "
        f"{f1(risk['p50_meur'])} M EUR et le decile haut a "
        f"{f1(risk['p90_meur'])} M EUR. La prise en compte de la correlation entre "
        f"matieres elargit cette fourchette de "
        f"{f1(risk['correlation_uplift_pct'], 0)} % par rapport a une hypothese "
        f"d'independance. Les deux premieres contributions au risque sont "
        f"{risk['top_risk_material']} ({f1(risk['top_risk_meur'])} M EUR) et "
        f"{risk['second_risk_material']} ({f1(risk['second_risk_meur'])} M EUR)."
    )

    lines.append(
        f"Carbone et CBAM. L'empreinte incorporee du panier est estimee a "
        f"{f1(carbon['footprint_ktco2e'], 0)} ktCO2e, dont "
        f"{f1(carbon['largest_footprint_share_pct'], 0)} % pour "
        f"{carbon['largest_footprint_material']}. L'obligation CBAM represente "
        f"{f1(carbon['cbam_cost_year_meur'])} M EUR pour {carbon['cbam_year']} et "
        f"{f1(carbon['cbam_cost_full_meur'])} M EUR a pleine montee en charge, a "
        f"sourcing inchange."
    )
    if carbon.get("best_abatement_cost_eur_per_tco2") is not None:
        lines.append(
            f"La voie d'abattement la moins couteuse sur l'aluminium est "
            f"{carbon['best_abatement_route']}, a "
            f"{f1(carbon['best_abatement_cost_eur_per_tco2'], 0)} EUR par tonne de CO2 "
            f"evitee."
        )

    if facts["alerts"]:
        lines.append("Actions proposees :")
        for alert in facts["alerts"]:
            lines.append(
                f"- {alert['label']} (severite {alert['severity']}, impact "
                f"{f1(alert['budget_impact_meur'])} M EUR) : {alert['recommendation']}"
            )

    lines.append(
        f"Note de fiabilite. Le skill de prevision de prix face a la marche aleatoire "
        f"est de {f1(quality['price_skill_vs_random_walk'], 3)} : le niveau de prix "
        f"n'est pas previsible a cet horizon et les scenarios doivent etre lus comme "
        f"des hypotheses, non comme des anticipations. Le skill de prevision de "
        f"volatilite face au modele naif est de "
        f"{f1(quality['volatility_skill_vs_naive'], 3)} : c'est sur le risque, et non "
        f"sur le prix, que ce systeme apporte de l'information."
    )

    return "\n\n".join(lines)


def _call_anthropic(pack: FactPack, model: str, temperature: float) -> str:
    import json

    import httpx

    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY absent de l'environnement.")

    response = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model or "claude-sonnet-4-5",
            "max_tokens": 1200,
            "temperature": temperature,
            "system": SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": "Faits a utiliser :\n"
                    + json.dumps(pack.as_dict(), ensure_ascii=False, indent=2),
                }
            ],
        },
        timeout=120.0,
    )
    response.raise_for_status()
    payload = response.json()
    return "".join(
        block.get("text", "") for block in payload.get("content", [])
    ).strip()


def _call_openai(pack: FactPack, model: str, temperature: float) -> str:
    import json

    import httpx

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY absent de l'environnement.")

    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {key}",
            "content-type": "application/json",
        },
        json={
            "model": model or "gpt-4o-mini",
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Faits a utiliser :\n"
                    + json.dumps(pack.as_dict(), ensure_ascii=False, indent=2),
                },
            ],
        },
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def write_brief(
    pack: FactPack,
    provider: str = "none",
    model: str = "",
    temperature: float = 0.2,
    fallback_on_violation: bool = True,
) -> Brief:
    """Produit la note et la soumet a la verification numerique."""
    whitelist = pack.numeric_whitelist

    if provider in {"", "none", "template"}:
        text = _render_template(pack)
        return Brief(text, "template", verify_numbers(text, whitelist))

    writers: dict[str, Any] = {"anthropic": _call_anthropic, "openai": _call_openai}
    if provider not in writers:
        raise ValueError(
            f"Fournisseur inconnu : '{provider}'. Valeurs admises : none, anthropic, openai."
        )

    try:
        text = writers[provider](pack, model, temperature)
    except Exception as exc:
        text = _render_template(pack)
        report = verify_numbers(text, whitelist)
        return Brief(
            f"{text}\n\n_Note : redaction par gabarit, l'appel au modele a echoue ({exc})._",
            "template",
            report,
            fell_back=True,
        )

    report = verify_numbers(text, whitelist)
    if not report.ok and fallback_on_violation:
        template = _render_template(pack)
        return Brief(
            template, "template", verify_numbers(template, whitelist), fell_back=True
        )
    return Brief(text, provider, report)


__all__ = [
    "Brief",
    "VerificationReport",
    "extract_numbers",
    "format_fr",
    "verify_numbers",
    "write_brief",
]
