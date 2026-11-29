"""Exposition au mecanisme d'ajustement carbone aux frontieres (CBAM).

Modele de cout
--------------
Pour une matiere couverte et une origine non exemptee :

    cout = volume * emissions_incorporees_par_unite
           * max(prix_SEQE - prix_carbone_origine, 0)
           * facteur_de_montee_en_charge(annee)

Trois points que l'on simplifie souvent a tort :

1. **L'exemption des origines sous SEQE.** Un approvisionnement europeen (ou
   norvegien, islandais, liechtensteinois) supporte deja le prix du carbone
   europeen : le CBAM ne s'y applique pas. Appliquer le mecanisme a tout le
   volume d'une matiere couverte surestime l'exposition a proportion du
   sourcing europeen - soit, sur ce portefeuille, pres de la moitie du
   volume d'aluminium.

2. **La deduction du prix du carbone paye a l'origine.** Elle est prevue par
   le reglement et change l'ordre des fournisseurs : une origine chere en
   carbone local peut devenir moins exposee qu'une origine bon marche.

3. **La montee en charge.** L'obligation ne porte d'abord que sur une
   fraction des emissions incorporees, croissante jusqu'a 100 %. Raisonner
   directement a 100 % donne un chiffre juste pour la fin de la decennie,
   faux pour le budget de l'annee prochaine. Les deux ont leur usage, et le
   module fournit les deux.

Le perimetre CBAM retenu couvre l'aluminium, le fer et l'acier, et
l'electricite ; le cuivre, le zinc, le nickel, les polymeres et le verre n'y
sont pas soumis. Ce decoupage est porte par `config/materials.yaml`.
"""

from __future__ import annotations

import pandas as pd


def phase_in_factor(year: int, schedule: dict[int, float]) -> float:
    """Facteur de montee en charge pour une annee donnee.

    Avant la premiere annee du calendrier, l'obligation financiere est nulle
    (phase declarative). Au-dela de la derniere, le facteur reste a son
    niveau terminal.
    """
    if not schedule:
        return 1.0
    years = sorted(schedule)
    if year < years[0]:
        return 0.0
    applicable = max(y for y in years if y <= year)
    return float(schedule[applicable])


def cbam_exposure(
    database: pd.DataFrame,
    ets_price: float,
    schedule: dict[int, float],
    year: int,
) -> pd.DataFrame:
    """Cout CBAM par matiere x origine, pour l'annee demandee et a terme."""
    frame = database.copy()
    factor = phase_in_factor(year, schedule)

    # Prix net : la deduction du carbone paye a l'origine ne peut pas rendre
    # l'obligation negative.
    frame["net_carbon_price"] = (ets_price - frame["origin_carbon_price"]).clip(lower=0.0)
    frame["cbam_emissions_t"] = frame["embedded_emissions_t"].where(
        frame["cbam_in_scope"], 0.0
    )
    frame["cbam_cost_full"] = frame["cbam_emissions_t"] * frame["net_carbon_price"]
    frame["cbam_cost_year"] = frame["cbam_cost_full"] * factor
    frame["phase_in_factor"] = factor
    frame["year"] = year
    return frame


def cbam_summary(exposure: pd.DataFrame) -> pd.DataFrame:
    """Agregation par matiere du cout CBAM."""
    grouped = exposure.groupby("material", as_index=False).agg(
        label=("label", "first"),
        volume=("volume", "sum"),
        cbam_emissions_t=("cbam_emissions_t", "sum"),
        cbam_cost_year=("cbam_cost_year", "sum"),
        cbam_cost_full=("cbam_cost_full", "sum"),
        cbam_covered=("cbam_covered", "first"),
    )
    grouped["cost_per_unit_year"] = (
        grouped["cbam_cost_year"] / grouped["volume"].replace(0, pd.NA)
    )
    grouped["cost_per_unit_full"] = (
        grouped["cbam_cost_full"] / grouped["volume"].replace(0, pd.NA)
    )
    return grouped.set_index("material").sort_values("cbam_cost_full", ascending=False)


def cbam_trajectory(
    database: pd.DataFrame,
    ets_price: float,
    schedule: dict[int, float],
) -> pd.DataFrame:
    """Trajectoire du cout CBAM annee par annee, a sourcing inchange.

    Sert a la planification : c'est la facture qui arrive si rien ne change
    dans le panier d'origines. C'est aussi la reference contre laquelle se
    juge la rentabilite d'un changement de sourcing.
    """
    rows = []
    for year in sorted(schedule):
        exposure = cbam_exposure(database, ets_price, schedule, year)
        rows.append(
            {
                "year": year,
                "phase_in_factor": phase_in_factor(year, schedule),
                "cbam_cost": float(exposure["cbam_cost_year"].sum()),
                "cbam_emissions_t": float(exposure["cbam_emissions_t"].sum()),
            }
        )
    return pd.DataFrame(rows).set_index("year")


def ets_price_sensitivity(
    database: pd.DataFrame,
    schedule: dict[int, float],
    year: int,
    prices: tuple[float, ...] = (60.0, 78.0, 100.0, 130.0),
) -> pd.DataFrame:
    """Sensibilite du cout CBAM au prix du quota europeen."""
    rows = []
    for price in prices:
        exposure = cbam_exposure(database, price, schedule, year)
        rows.append(
            {
                "ets_price": price,
                "cbam_cost_year": float(exposure["cbam_cost_year"].sum()),
                "cbam_cost_full": float(exposure["cbam_cost_full"].sum()),
            }
        )
    return pd.DataFrame(rows).set_index("ets_price")
