"""Exposition du portefeuille d'achats.

Trois notions a ne pas confondre, et que l'on confond souvent :

- **Depense budgetee** : volume budget x prix budget. La reference.
- **Depense attendue** : volume attendu x prix de marche ou prix prevu.
- **Exposition** : la seule part de la depense qui bouge encore avec le
  marche, c'est-a-dire le volume NON couvert. Une matiere couverte a 70 %
  peut afficher une hausse de prix de 20 % sans produire plus de 6 % d'ecart
  sur sa ligne budgetaire.

C'est l'exposition, et non la depense, qui doit trier les priorites d'un
acheteur. Un classement par volume d'achat met l'acier lamine en tete ; un
classement par exposition peut mettre le nickel, cent fois plus petit en
volume mais non couvert et quatre fois plus volatil.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config


def exposure_table(
    config: Config,
    market_prices: pd.Series,
    volatility: pd.Series | None = None,
) -> pd.DataFrame:
    """Exposition par matiere, au prix de marche courant.

    Parameters
    ----------
    market_prices
        Dernier prix connu, indexe par nom d'indice.
    volatility
        Volatilite annualisee attendue par indice. Si fournie, la colonne
        `value_at_risk_80` donne le montant que l'exposition peut depasser
        avec 10 % de probabilite a un an - la grandeur a mettre en face d'une
        decision de couverture.
    """
    rows = []
    for key, position in config.positions.items():
        material = config.materials[key]
        price = float(market_prices.get(material.market_index, np.nan))

        exposed_value = position.exposed_volume * price
        row: dict[str, object] = {
            "material": key,
            "label": material.label,
            "category": material.category,
            "unit": material.unit,
            "budget_volume": position.annual_volume,
            "outlook_volume": position.volume_outlook,
            "budget_price": position.budget_price,
            "market_price": price,
            "price_gap_pct": 100.0 * (price / position.budget_price - 1.0),
            "hedge_ratio": position.hedge_ratio,
            "budget_spend": position.budget_spend,
            "outlook_spend_at_market": position.volume_outlook * price,
            "exposed_volume": position.exposed_volume,
            "exposed_value": exposed_value,
        }
        if volatility is not None:
            annual_vol = float(volatility.get(material.market_index, np.nan))
            row["annual_volatility"] = annual_vol
            # Quantile 90 % d'un mouvement log-normal a un an applique a la
            # seule part exposee.
            row["value_at_risk_80"] = (
                exposed_value * (float(np.exp(1.2816 * annual_vol)) - 1.0)
                if not np.isnan(annual_vol) else np.nan
            )
        rows.append(row)

    frame = pd.DataFrame(rows).set_index("material")
    total_exposed = frame["exposed_value"].sum()
    frame["share_of_exposure_pct"] = 100.0 * frame["exposed_value"] / total_exposed
    return frame.sort_values("exposed_value", ascending=False)


def exposure_by_family(config: Config, exposure: pd.DataFrame) -> pd.DataFrame:
    """Reventile l'exposition sur les familles de produits.

    C'est la vue qui permet a un acheteur de parler a un directeur de marque :
    << ce mouvement sur l'aluminium coute X sur les articles culinaires >>,
    plutot qu'un total agrege que personne ne s'approprie.
    """
    accumulator: dict[str, dict[str, float]] = {
        family: {"exposed_value": 0.0, "budget_spend": 0.0}
        for family in config.product_families
    }
    for key, position in config.positions.items():
        if key not in exposure.index:
            continue
        for family, share in position.allocation.items():
            accumulator[family]["exposed_value"] += (
                float(exposure.loc[key, "exposed_value"]) * share
            )
            accumulator[family]["budget_spend"] += position.budget_spend * share

    frame = pd.DataFrame(accumulator).T
    frame.index.name = "family"
    frame["label"] = [config.product_families[f] for f in frame.index]
    frame["exposure_intensity_pct"] = (
        100.0 * frame["exposed_value"] / frame["budget_spend"]
    )
    return frame.sort_values("exposed_value", ascending=False)
