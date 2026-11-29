"""Decomposition de l'ecart d'achats : prix, volume, mix, couverture.

Un acheteur a qui l'on annonce << +18 M EUR d'ecart sur les matieres >> ne peut
rien en faire. Ce qu'il doit savoir, c'est combien vient du marche (hors de
son controle), combien de l'evolution des volumes (S&OP), combien de la
recomposition du panier (mix produits), et combien a ete evite par la
couverture deja en place. Ces quatre reponses appellent quatre actions
differentes et quatre interlocuteurs differents.

La decomposition est **exacte** : la somme des effets egale l'ecart total, a
la precision machine. Ce n'est pas un detail cosmetique. Une decomposition
approximative laisse un residu inexplique dans lequel se logent les erreurs
de calcul, et personne ne s'en apercoit. La fonction verifie donc la
reconciliation et leve une exception si elle echoue.

Formulation
-----------
Avec `b` pour budget, `a` pour attendu, `V` volumes, `P` prix, `w` parts de
volume et `P_bar_b` le prix moyen budgete du panier :

    effet prix    = somme_i  V_b,i * (P_a,i - P_b,i)
    effet volume  = (somme V_a - somme V_b) * P_bar_b
    effet mix     = somme V_a * somme_i (w_a,i - w_b,i) * P_b,i
    effet croise  = somme_i (V_a,i - V_b,i) * (P_a,i - P_b,i)

dont la somme vaut identiquement `somme_i V_a,i P_a,i - somme_i V_b,i P_b,i`.

L'effet de couverture est presente separement, comme un abattement sur
l'effet prix : il ne modifie pas l'identite ci-dessus, il indique quelle part
de l'effet prix ne se materialisera pas cette annee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config

RECONCILIATION_TOLERANCE = 1e-6


class ReconciliationError(AssertionError):
    """La somme des effets ne reconstitue pas l'ecart total."""


def variance_decomposition(
    config: Config,
    scenario_prices: pd.Series,
    reference_prices: pd.Series | None = None,
    reference_volumes: pd.Series | None = None,
) -> pd.DataFrame:
    """Decomposition par matiere de l'ecart entre scenario et reference.

    Parameters
    ----------
    scenario_prices
        Prix attendus par indice (marche courant, prevision, ou scenario).
    reference_prices
        Prix de reference par indice. Par defaut, les prix budgetes - c'est
        la comparaison << vs budget >>. Passer la prevision centrale donne la
        comparaison << vs prevision >>, qui isole l'effet du seul scenario.
    reference_volumes
        Volumes de reference par matiere. Par defaut, les volumes budgetes.
        Les volumes du scenario sont toujours les volumes attendus
        (`volume_outlook`) : quand les deux coincident, les effets volume et
        mix s'annulent d'eux-memes, ce qui est le comportement voulu pour une
        comparaison a prevision constante.
    """
    rows = []
    for key, position in config.positions.items():
        material = config.materials[key]
        index_name = material.market_index

        price_b = (
            float(reference_prices.get(index_name, np.nan))
            if reference_prices is not None
            else position.budget_price
        )
        volume_b = (
            float(reference_volumes.get(key, np.nan))
            if reference_volumes is not None
            else position.annual_volume
        )

        rows.append(
            {
                "material": key,
                "label": material.label,
                "volume_budget": volume_b,
                "volume_expected": position.volume_outlook,
                "price_budget": price_b,
                "price_expected": float(scenario_prices.get(index_name, np.nan)),
                "hedge_ratio": position.hedge_ratio,
            }
        )

    frame = pd.DataFrame(rows).set_index("material")

    total_volume_b = frame["volume_budget"].sum()
    total_volume_a = frame["volume_expected"].sum()
    spend_budget = (frame["volume_budget"] * frame["price_budget"]).sum()
    mean_price_budget = spend_budget / total_volume_b

    weight_b = frame["volume_budget"] / total_volume_b
    weight_a = frame["volume_expected"] / total_volume_a

    frame["price_effect"] = frame["volume_budget"] * (
        frame["price_expected"] - frame["price_budget"]
    )
    frame["volume_effect"] = (
        (frame["volume_expected"] - frame["volume_budget"]).sum()
        * mean_price_budget
        * weight_b   # repartition de l'effet volume global au prorata budget
    )
    frame["mix_effect"] = total_volume_a * (weight_a - weight_b) * frame["price_budget"]
    frame["cross_effect"] = (frame["volume_expected"] - frame["volume_budget"]) * (
        frame["price_expected"] - frame["price_budget"]
    )

    # Abattement de couverture : part de l'effet prix neutralisee par les
    # positions deja figees.
    frame["hedge_shield"] = -frame["hedge_ratio"] * frame["price_effect"]
    frame["net_price_effect"] = frame["price_effect"] + frame["hedge_shield"]

    frame["total_variance"] = (
        frame["price_effect"]
        + frame["volume_effect"]
        + frame["mix_effect"]
        + frame["cross_effect"]
    )
    frame["net_variance"] = (
        frame["net_price_effect"]
        + frame["volume_effect"]
        + frame["mix_effect"]
        + frame["cross_effect"]
    )

    spend_expected = (frame["volume_expected"] * frame["price_expected"]).sum()
    expected_total = spend_expected - spend_budget
    computed_total = frame["total_variance"].sum()
    scale = max(abs(expected_total), 1.0)
    if abs(computed_total - expected_total) / scale > RECONCILIATION_TOLERANCE:
        raise ReconciliationError(
            "Decomposition non reconciliee : somme des effets "
            f"{computed_total:,.2f} vs ecart total {expected_total:,.2f}"
        )

    return frame.sort_values("net_variance", key=abs, ascending=False)


def variance_summary(decomposition: pd.DataFrame) -> pd.Series:
    """Totaux des effets, pour la note de synthese."""
    columns = [
        "price_effect", "hedge_shield", "net_price_effect",
        "volume_effect", "mix_effect", "cross_effect",
        "total_variance", "net_variance",
    ]
    return decomposition[columns].sum()


def variance_by_family(config: Config, decomposition: pd.DataFrame) -> pd.DataFrame:
    """Ecart net reventile sur les familles de produits."""
    accumulator: dict[str, float] = dict.fromkeys(config.product_families, 0.0)
    for key, position in config.positions.items():
        if key not in decomposition.index:
            continue
        net = float(decomposition.loc[key, "net_variance"])
        for family, share in position.allocation.items():
            accumulator[family] += net * share

    frame = pd.DataFrame(
        {"net_variance": pd.Series(accumulator)}
    )
    frame.index.name = "family"
    frame["label"] = [config.product_families[f] for f in frame.index]
    return frame.sort_values("net_variance", key=abs, ascending=False)
