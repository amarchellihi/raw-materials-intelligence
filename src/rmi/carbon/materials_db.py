"""Base de donnees matieres premieres : recycle, origine, carbone, CBAM.

Sortie principale : une table a la maille **matiere x origine**, qui est la
maille a laquelle se prennent les decisions de sourcing. Agreger par matiere
masque precisement ce qui compte - deux fournisseurs d'aluminium peuvent
differer d'un facteur quatre en empreinte et de plusieurs dizaines d'euros
par tonne en exposition CBAM.
"""

from __future__ import annotations

import pandas as pd

from ..config import Config


def materials_database(config: Config, exempt_origins: set[str] | None = None) -> pd.DataFrame:
    """Table matiere x origine avec volumes, empreinte et statut CBAM."""
    exempt = exempt_origins or set()
    rows = []

    for key, material in config.materials.items():
        position = config.positions.get(key)
        volume = position.volume_outlook if position else 0.0

        for origin in material.origins:
            origin_volume = volume * origin.share
            rows.append(
                {
                    "material": key,
                    "label": material.label,
                    "category": material.category,
                    "unit": material.unit,
                    "origin": origin.country,
                    "origin_share": origin.share,
                    "volume": origin_volume,
                    "recycled_content_share": material.recycled_content_share,
                    "recycled_route_available": material.recycled_route_available,
                    "emission_factor_primary": material.emission_factor,
                    "emission_factor_recycled": material.recycled_emission_factor,
                    "emission_factor_blended": material.blended_emission_factor,
                    # kgCO2e/kg et tCO2e/t sont numeriquement identiques.
                    "embedded_emissions_t": origin_volume * material.blended_emission_factor,
                    "cbam_covered": material.cbam_covered,
                    "cbam_cn_codes": ", ".join(material.cbam_cn_codes),
                    "origin_carbon_price": origin.carbon_price_eur_per_t,
                    "cbam_exempt_origin": origin.country in exempt,
                    "cbam_in_scope": material.cbam_covered
                    and origin.country not in exempt,
                }
            )

    return pd.DataFrame(rows)


def footprint_summary(database: pd.DataFrame) -> pd.DataFrame:
    """Empreinte agregee par matiere, avec part d'origine hors UE."""
    grouped = database.groupby("material", as_index=False).agg(
        label=("label", "first"),
        volume=("volume", "sum"),
        emission_factor_blended=("emission_factor_blended", "first"),
        recycled_content_share=("recycled_content_share", "first"),
        embedded_emissions_t=("embedded_emissions_t", "sum"),
        cbam_covered=("cbam_covered", "first"),
    )
    non_exempt = (
        database[~database["cbam_exempt_origin"]]
        .groupby("material")["origin_share"].sum()
        .rename("non_eu_share")
    )
    grouped = grouped.merge(non_exempt, on="material", how="left")
    grouped["non_eu_share"] = grouped["non_eu_share"].fillna(0.0)
    total = grouped["embedded_emissions_t"].sum()
    grouped["share_of_footprint_pct"] = 100.0 * grouped["embedded_emissions_t"] / total
    return grouped.set_index("material").sort_values(
        "embedded_emissions_t", ascending=False
    )


def recycled_content_gap(database: pd.DataFrame, target: float = 0.40) -> pd.DataFrame:
    """Ecart au taux d'incorporation de recycle cible, et gain carbone associe.

    Le gain est calcule a volume constant : passer du taux actuel au taux
    cible, pour chaque matiere ou le recycle est moins emissif.
    """
    # Seules les matieres pour lesquelles une voie recyclee existe reellement
    # entrent dans l'analyse. Sans ce filtre, un flux d'energie se verrait
    # attribuer un objectif d'incorporation et un gain carbone purement
    # fictif - ici pres de 85 kt, soit le deuxieme poste du classement.
    eligible = database[database["recycled_route_available"]]
    summary = (
        eligible.groupby("material", as_index=False)
        .agg(
            label=("label", "first"),
            volume=("volume", "sum"),
            current=("recycled_content_share", "first"),
            primary_ef=("emission_factor_primary", "first"),
            recycled_ef=("emission_factor_recycled", "first"),
        )
    )
    summary["target"] = target
    summary["gap"] = (summary["target"] - summary["current"]).clip(lower=0.0)
    summary["abatement_t"] = (
        summary["volume"] * summary["gap"] * (summary["primary_ef"] - summary["recycled_ef"])
    ).clip(lower=0.0)
    return summary.set_index("material").sort_values("abatement_t", ascending=False)
