"""Benchmark des voies d'approvisionnement en aluminium bas carbone.

La question posee par l'offre est un arbitrage cout/carbone, et la grandeur
qui permet d'y repondre n'est ni le prix ni l'empreinte, mais leur rapport :

    cout d'abattement (EUR/tCO2e) = surcout (EUR/t) / emissions evitees (tCO2e/t)

Cette grandeur rend les options comparables entre elles **et** comparables au
prix du quota europeen. C'est le point decisif : une voie dont le cout
d'abattement est inferieur au prix du CBAM evite se paie d'elle-meme, et
l'arbitrage cesse d'etre un choix entre economie et climat. Une voie dont le
cout d'abattement est de 200 EUR/tCO2e pour un quota a 78 EUR est un choix
d'engagement, qu'il faut assumer comme tel et budgeter.

Le calcul integre deux elements souvent omis :
- le **CBAM evite**, qui depend de l'origine de la voie consideree ;
- la **contrainte de disponibilite**, qui plafonne le volume adressable et
  qu'aucun cout d'abattement ne resout.

Perimetre : analyse marginale
-----------------------------
Ce benchmark raisonne **a la tonne marginale** : << si j'achete une tonne de
plus par cette voie, combien me coute-t-elle tout compris, et combien
d'emissions evite-t-elle ? >>. Chaque voie est donc chargee du CBAM de son
origine typique, independamment du panier d'origines actuel.

Il ne faut pas confondre ce resultat avec l'exposition CBAM du portefeuille
calculee dans `cbam.py`, qui pondere les origines reellement utilisees et
exclut la part europeenne. Les deux chiffres sont justes et repondent a deux
questions differentes : l'un oriente une decision de sourcing, l'autre
budgete une obligation. Un cout d'abattement negatif signifie que la voie se
finance d'elle-meme une fois le CBAM evite pris en compte - conclusion
sensible au prix du quota et au facteur de montee en charge, qui doivent donc
toujours etre affiches avec le resultat.
"""

from __future__ import annotations

import pandas as pd

from ..config import Config


def aluminium_route_benchmark(
    config: Config,
    spot_price: float,
    ets_price: float,
    phase_in: float,
    reference_route: str = "primary_global",
    cbam_applies_to_route: dict[str, bool] | None = None,
) -> pd.DataFrame:
    """Compare les voies d'aluminium en cout, carbone et cout d'abattement.

    Parameters
    ----------
    spot_price
        Prix de marche de la voie de reference, en EUR/t.
    phase_in
        Facteur de montee en charge CBAM de l'annee consideree.
    cbam_applies_to_route
        Par voie, si l'origine presumee est soumise au CBAM. Par defaut, le
        primaire mix mondial et l'anode inerte le sont, l'hydroelectricite
        scandinave et le recycle post-consommation non.
    """
    routes = {route.id: route for route in config.aluminium_routes}
    if reference_route not in routes:
        raise KeyError(f"Voie de reference inconnue : '{reference_route}'")

    cbam_flags = cbam_applies_to_route or {
        "primary_global": True,
        "primary_hydro": False,
        "primary_inert_anode": True,
        "recycled_post_consumer": False,
    }

    reference = routes[reference_route]
    rows = []

    for route in config.aluminium_routes:
        price = spot_price + route.premium_eur_per_t
        cbam_cost = (
            route.emission_factor * ets_price * phase_in
            if cbam_flags.get(route.id, False) else 0.0
        )
        avoided = reference.emission_factor - route.emission_factor
        premium = route.premium_eur_per_t

        reference_cbam = (
            reference.emission_factor * ets_price * phase_in
            if cbam_flags.get(reference.id, False) else 0.0
        )
        cbam_saving = reference_cbam - cbam_cost
        net_premium = premium - cbam_saving

        rows.append(
            {
                "route": route.id,
                "label": route.label,
                "emission_factor": route.emission_factor,
                "price_eur_per_t": price,
                "premium_eur_per_t": premium,
                "cbam_cost_eur_per_t": cbam_cost,
                "cbam_saving_eur_per_t": cbam_saving,
                "net_premium_eur_per_t": net_premium,
                "all_in_cost_eur_per_t": price + cbam_cost,
                "emissions_avoided_t_per_t": avoided,
                "abatement_cost_eur_per_t_co2": (
                    net_premium / avoided if avoided > 0 else float("nan")
                ),
                "cheaper_than_ets": (
                    (net_premium / avoided) < ets_price if avoided > 0 else False
                ),
                "availability": route.availability,
            }
        )

    frame = pd.DataFrame(rows).set_index("route")
    return frame.sort_values("all_in_cost_eur_per_t")


def substitution_impact(
    config: Config,
    benchmark: pd.DataFrame,
    route: str,
    substituted_share: float,
    reference_route: str = "primary_global",
) -> pd.Series:
    """Impact annuel du basculement d'une part du volume vers une voie donnee."""
    position = config.positions["aluminium"]
    volume = position.volume_outlook * float(substituted_share)

    reference = benchmark.loc[reference_route]
    target = benchmark.loc[route]

    cost_delta = volume * float(
        target["all_in_cost_eur_per_t"] - reference["all_in_cost_eur_per_t"]
    )
    emissions_delta = volume * float(
        target["emission_factor"] - reference["emission_factor"]
    )
    return pd.Series(
        {
            "route": route,
            "substituted_share": substituted_share,
            "substituted_volume_t": volume,
            "annual_cost_delta_eur": cost_delta,
            "annual_emissions_delta_t": emissions_delta,
            "implied_abatement_cost_eur_per_t_co2": (
                cost_delta / -emissions_delta if emissions_delta < 0 else float("nan")
            ),
            "availability": target["availability"],
        }
    )
