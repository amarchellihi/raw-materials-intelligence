"""Chargement et validation de la configuration.

Toute la parametrisation metier (matieres, volumes, seuils, scenarios) vit
dans `config/*.yaml`. Ce module les charge, verifie les invariants qui
casseraient silencieusement les calculs en aval (parts qui ne somment pas a
1, matiere du portefeuille absente du referentiel) et expose des accesseurs
types.

Le choix de valider tot est deliberes : une part d'origine a 0.95 au lieu de
1.0 ne leve aucune exception plus loin, elle produit juste un cout CBAM
sous-estime de 5 % que personne ne remarque.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_TOLERANCE = 1e-6


class ConfigError(ValueError):
    """Configuration incoherente - levee au chargement, pas a l'usage."""


def _load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Fichier de configuration introuvable : {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"{path} ne contient pas un mapping YAML.")
    return data


@dataclass(frozen=True)
class Origin:
    country: str
    share: float
    carbon_price_eur_per_t: float


@dataclass(frozen=True)
class Material:
    key: str
    label: str
    category: str
    unit: str
    market_index: str
    emission_factor: float
    recycled_emission_factor: float
    recycled_content_share: float
    recycled_route_available: bool
    cbam_covered: bool
    cbam_cn_codes: list[str]
    origins: list[Origin]

    @property
    def blended_emission_factor(self) -> float:
        """Facteur d'emission du mix reellement achete (vierge + recycle).

        C'est cette valeur, et non le facteur primaire, qui doit servir au
        calcul d'empreinte : un inox a 60 % de recycle n'emet pas 6,15 kg/kg.
        """
        r = self.recycled_content_share
        return (1.0 - r) * self.emission_factor + r * self.recycled_emission_factor

    @property
    def weighted_origin_carbon_price(self) -> float:
        """Prix du carbone deja acquitte a l'origine, pondere par les parts.

        Deductible de l'obligation CBAM (art. 9 du reglement).
        """
        return sum(o.share * o.carbon_price_eur_per_t for o in self.origins)


@dataclass(frozen=True)
class AluminiumRoute:
    id: str
    label: str
    emission_factor: float
    premium_eur_per_t: float
    availability: str


@dataclass(frozen=True)
class Position:
    material: str
    annual_volume: float        # volume retenu au budget
    volume_outlook: float       # volume attendu a date (revision S&OP)
    budget_price: float
    hedge_ratio: float
    allocation: dict[str, float]

    @property
    def budget_spend(self) -> float:
        return self.annual_volume * self.budget_price

    @property
    def exposed_volume(self) -> float:
        """Volume non couvert, seul reellement sensible au marche."""
        return self.volume_outlook * (1.0 - self.hedge_ratio)


@dataclass
class Config:
    settings: dict[str, Any]
    materials: dict[str, Material]
    aluminium_routes: list[AluminiumRoute]
    positions: dict[str, Position]
    product_families: dict[str, str]
    root: Path = field(default_factory=Path.cwd)

    # -- acces thematiques ------------------------------------------------
    @property
    def ingestion(self) -> dict[str, Any]:
        return self.settings["ingestion"]

    @property
    def analytics(self) -> dict[str, Any]:
        return self.settings["analytics"]

    @property
    def impact(self) -> dict[str, Any]:
        return self.settings["impact"]

    @property
    def carbon(self) -> dict[str, Any]:
        return self.settings["carbon"]

    @property
    def alerts(self) -> dict[str, Any]:
        return self.settings["alerts"]

    @property
    def briefing(self) -> dict[str, Any]:
        return self.settings["briefing"]

    def path(self, key: str) -> Path:
        return self.root / self.settings["paths"][key]

    @property
    def index_names(self) -> list[str]:
        return [m.market_index for m in self.materials.values()]

    def material_for_index(self, index_name: str) -> Material:
        for material in self.materials.values():
            if material.market_index == index_name:
                return material
        raise KeyError(f"Aucune matiere ne reference l'indice '{index_name}'.")


def _parse_materials(raw: dict[str, Any]) -> tuple[dict[str, Material], list[AluminiumRoute]]:
    materials: dict[str, Material] = {}
    for key, spec in raw["materials"].items():
        origins = [Origin(**o) for o in spec["origins"]]
        total = sum(o.share for o in origins)
        if abs(total - 1.0) > _TOLERANCE:
            raise ConfigError(f"Matiere '{key}' : parts d'origine = {total:.4f}, attendu 1.0")
        if not 0.0 <= spec["recycled_content_share"] <= 1.0:
            raise ConfigError(f"Matiere '{key}' : contenu recycle hors [0, 1].")
        materials[key] = Material(
            key=key,
            label=spec["label"],
            category=spec["category"],
            unit=spec["unit"],
            market_index=spec["market_index"],
            emission_factor=float(spec["emission_factor_kgco2e_per_kg"]),
            recycled_emission_factor=float(spec["recycled_emission_factor_kgco2e_per_kg"]),
            recycled_content_share=float(spec["recycled_content_share"]),
            recycled_route_available=bool(spec.get("recycled_route_available", True)),
            cbam_covered=bool(spec["cbam_covered"]),
            cbam_cn_codes=list(spec.get("cbam_cn_codes", [])),
            origins=origins,
        )

    routes = [
        AluminiumRoute(
            id=r["id"],
            label=r["label"],
            emission_factor=float(r["emission_factor_kgco2e_per_kg"]),
            premium_eur_per_t=float(r["premium_eur_per_t"]),
            availability=r["availability"],
        )
        for r in raw.get("aluminium_routes", [])
    ]
    return materials, routes


def _parse_positions(
    raw: dict[str, Any], materials: dict[str, Material]
) -> dict[str, Position]:
    positions: dict[str, Position] = {}
    families = set(raw["product_families"])
    for key, spec in raw["positions"].items():
        if key not in materials:
            raise ConfigError(
                f"Position '{key}' absente du referentiel matieres : "
                f"impossible de calculer son empreinte."
            )
        allocation = {str(k): float(v) for k, v in spec["allocation"].items()}
        unknown = set(allocation) - families
        if unknown:
            raise ConfigError(f"Position '{key}' : familles inconnues {sorted(unknown)}")
        total = sum(allocation.values())
        if abs(total - 1.0) > _TOLERANCE:
            raise ConfigError(f"Position '{key}' : affectation = {total:.4f}, attendu 1.0")
        if not 0.0 <= spec["hedge_ratio"] <= 1.0:
            raise ConfigError(f"Position '{key}' : taux de couverture hors [0, 1].")
        positions[key] = Position(
            material=key,
            annual_volume=float(spec["annual_volume"]),
            volume_outlook=float(spec.get("volume_outlook", spec["annual_volume"])),
            budget_price=float(spec["budget_price"]),
            hedge_ratio=float(spec["hedge_ratio"]),
            allocation=allocation,
        )
    return positions


def load_config(settings_path: str | Path = "config/settings.yaml") -> Config:
    """Charge la configuration complete et verifie sa coherence."""
    settings_path = Path(settings_path)
    root = settings_path.resolve().parent.parent
    settings = _load_yaml(settings_path)

    materials_raw = _load_yaml(root / settings["paths"]["materials"])
    portfolio_raw = _load_yaml(root / settings["paths"]["portfolio"])

    materials, routes = _parse_materials(materials_raw)
    positions = _parse_positions(portfolio_raw, materials)

    indices = [m.market_index for m in materials.values()]
    if len(indices) != len(set(indices)):
        raise ConfigError("Deux matieres pointent vers le meme indice de marche.")

    return Config(
        settings=settings,
        materials=materials,
        aluminium_routes=routes,
        positions=positions,
        product_families=dict(portfolio_raw["product_families"]),
        root=root,
    )
