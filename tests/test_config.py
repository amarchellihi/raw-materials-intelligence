"""La configuration doit echouer au chargement, pas a l'usage."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from rmi.config import ConfigError, load_config


def _write_project(tmp_path: Path, materials: dict, portfolio: dict) -> Path:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "materials.yaml").write_text(
        yaml.safe_dump(materials, allow_unicode=True), encoding="utf-8"
    )
    (config_dir / "portfolio.yaml").write_text(
        yaml.safe_dump(portfolio, allow_unicode=True), encoding="utf-8"
    )
    settings = config_dir / "settings.yaml"
    settings.write_text(
        textwrap.dedent(
            """
            paths:
              materials: config/materials.yaml
              portfolio: config/portfolio.yaml
              cache_dir: data/cache
              processed_dir: data/processed
              output_dir: outputs
            """
        ),
        encoding="utf-8",
    )
    return settings


def _materials(origin_shares=(0.5, 0.5)) -> dict:
    return {
        "meta": {"version": "test"},
        "materials": {
            "alu": {
                "label": "Alu",
                "category": "metal",
                "unit": "t",
                "market_index": "aluminium",
                "emission_factor_kgco2e_per_kg": 16.5,
                "recycled_emission_factor_kgco2e_per_kg": 0.6,
                "recycled_content_share": 0.2,
                "cbam_covered": True,
                "cbam_cn_codes": ["7601"],
                "origins": [
                    {"country": "FR", "share": origin_shares[0],
                     "carbon_price_eur_per_t": 75.0},
                    {"country": "CN", "share": origin_shares[1],
                     "carbon_price_eur_per_t": 8.0},
                ],
            }
        },
    }


def _portfolio(allocation=None, material="alu") -> dict:
    return {
        "meta": {"fiscal_year": 2026},
        "product_families": {"cookware": "Culinaire", "home_care": "Entretien"},
        "positions": {
            material: {
                "annual_volume": 1000.0,
                "volume_outlook": 1100.0,
                "budget_price": 2450.0,
                "hedge_ratio": 0.4,
                "allocation": allocation or {"cookware": 0.6, "home_care": 0.4},
            }
        },
    }


def test_loads_valid_project(tmp_path):
    settings = _write_project(tmp_path, _materials(), _portfolio())
    config = load_config(settings)
    assert set(config.materials) == {"alu"}
    assert config.positions["alu"].volume_outlook == 1100.0


def test_rejects_origin_shares_that_do_not_sum_to_one(tmp_path):
    settings = _write_project(tmp_path, _materials((0.5, 0.4)), _portfolio())
    with pytest.raises(ConfigError, match="parts d'origine"):
        load_config(settings)


def test_rejects_allocation_that_does_not_sum_to_one(tmp_path):
    settings = _write_project(
        tmp_path, _materials(), _portfolio({"cookware": 0.6, "home_care": 0.2})
    )
    with pytest.raises(ConfigError, match="affectation"):
        load_config(settings)


def test_rejects_position_without_material(tmp_path):
    settings = _write_project(tmp_path, _materials(), _portfolio(material="inconnu"))
    with pytest.raises(ConfigError, match="referentiel matieres"):
        load_config(settings)


def test_rejects_unknown_product_family(tmp_path):
    settings = _write_project(tmp_path, _materials(), _portfolio({"inexistant": 1.0}))
    with pytest.raises(ConfigError, match="familles inconnues"):
        load_config(settings)


def test_blended_emission_factor_accounts_for_recycled_content(tmp_path):
    settings = _write_project(tmp_path, _materials(), _portfolio())
    material = load_config(settings).materials["alu"]
    expected = 0.8 * 16.5 + 0.2 * 0.6
    assert material.blended_emission_factor == pytest.approx(expected)


def test_weighted_origin_carbon_price(tmp_path):
    settings = _write_project(tmp_path, _materials(), _portfolio())
    material = load_config(settings).materials["alu"]
    assert material.weighted_origin_carbon_price == pytest.approx(0.5 * 75.0 + 0.5 * 8.0)


def test_exposed_volume_uses_outlook_not_budget(tmp_path):
    settings = _write_project(tmp_path, _materials(), _portfolio())
    position = load_config(settings).positions["alu"]
    assert position.exposed_volume == pytest.approx(1100.0 * 0.6)
