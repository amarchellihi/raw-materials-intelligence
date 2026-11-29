"""Carbone et CBAM : perimetre, exemptions, montee en charge, abattement."""

from __future__ import annotations

import pytest
import yaml

from rmi.carbon.aluminium import aluminium_route_benchmark, substitution_impact
from rmi.carbon.cbam import (
    cbam_exposure,
    cbam_summary,
    cbam_trajectory,
    ets_price_sensitivity,
    phase_in_factor,
)
from rmi.carbon.materials_db import (
    footprint_summary,
    materials_database,
    recycled_content_gap,
)

SCHEDULE = {2026: 0.025, 2027: 0.05, 2028: 0.10, 2030: 0.485, 2034: 1.0}


@pytest.fixture(scope="module")
def exempt_origins(config):
    raw = yaml.safe_load(config.path("materials").read_text(encoding="utf-8"))
    return set(raw["meta"]["cbam_exempt_origins"])


@pytest.fixture(scope="module")
def database(config, exempt_origins):
    return materials_database(config, exempt_origins)


# --- montee en charge ----------------------------------------------------

def test_phase_in_before_schedule_is_zero():
    """Avant la premiere annee, l'obligation financiere est nulle."""
    assert phase_in_factor(2024, SCHEDULE) == 0.0


def test_phase_in_uses_last_applicable_year():
    assert phase_in_factor(2029, SCHEDULE) == 0.10     # 2028 reste applicable
    assert phase_in_factor(2027, SCHEDULE) == 0.05


def test_phase_in_beyond_schedule_stays_terminal():
    assert phase_in_factor(2040, SCHEDULE) == 1.0


def test_phase_in_is_monotone():
    factors = [phase_in_factor(year, SCHEDULE) for year in range(2026, 2035)]
    assert factors == sorted(factors)


# --- base matieres -------------------------------------------------------

def test_database_is_at_material_origin_grain(config, database):
    expected = sum(len(material.origins) for material in config.materials.values())
    assert len(database) == expected


def test_origin_volumes_sum_to_material_volume(config, database):
    for key, position in config.positions.items():
        subset = database[database["material"] == key]
        assert subset["volume"].sum() == pytest.approx(position.volume_outlook)


def test_blended_factor_is_between_primary_and_recycled(database):
    recyclable = database[database["recycled_route_available"]]
    assert (
        recyclable["emission_factor_blended"] <= recyclable["emission_factor_primary"]
    ).all()
    assert (
        recyclable["emission_factor_blended"] >= recyclable["emission_factor_recycled"]
    ).all()


def test_footprint_shares_sum_to_one_hundred(database):
    summary = footprint_summary(database)
    assert summary["share_of_footprint_pct"].sum() == pytest.approx(100.0)


# --- exemptions CBAM -----------------------------------------------------

def test_eu_origins_are_out_of_cbam_scope(database, exempt_origins):
    """Regression : exemption des origines deja soumises au SEQE.

    Un approvisionnement europeen (ou norvegien, islandais,
    liechtensteinois) supporte deja le prix du carbone europeen. Appliquer le
    CBAM a tout le volume d'une matiere couverte surestime l'exposition a
    proportion du sourcing europeen - pres de la moitie du volume
    d'aluminium de ce portefeuille.
    """
    european = database[database["origin"].isin(exempt_origins)]
    assert not european.empty, "le portefeuille doit contenir des origines UE"
    assert not european["cbam_in_scope"].any()


def test_non_covered_materials_never_pay_cbam(database):
    exposure = cbam_exposure(database, 78.0, SCHEDULE, 2027)
    uncovered = exposure[~exposure["cbam_covered"]]
    assert not uncovered.empty
    assert (uncovered["cbam_cost_full"] == 0.0).all()


def test_fully_european_covered_material_pays_nothing(database):
    """L'electricite est couverte par le CBAM mais sourcee en UE : cout nul."""
    exposure = cbam_exposure(database, 78.0, SCHEDULE, 2027)
    electricity = exposure[exposure["material"] == "electricity"]
    assert electricity["cbam_covered"].all()
    assert electricity["cbam_cost_full"].sum() == pytest.approx(0.0)


def test_origin_carbon_price_is_deducted_and_floored(database):
    """La deduction est prevue par le reglement et ne peut pas rendre le cout negatif."""
    exposure = cbam_exposure(database, 5.0, SCHEDULE, 2027)   # SEQE sous le prix local
    assert (exposure["net_carbon_price"] >= 0.0).all()
    assert (exposure["cbam_cost_full"] >= 0.0).all()


def test_cbam_cost_scales_with_phase_in(database):
    early = cbam_exposure(database, 78.0, SCHEDULE, 2027)["cbam_cost_year"].sum()
    late = cbam_exposure(database, 78.0, SCHEDULE, 2034)["cbam_cost_year"].sum()
    assert late > early
    assert late == pytest.approx(
        cbam_exposure(database, 78.0, SCHEDULE, 2034)["cbam_cost_full"].sum()
    )


def test_cbam_trajectory_is_monotone(database):
    path = cbam_trajectory(database, 78.0, SCHEDULE)
    assert path["cbam_cost"].is_monotonic_increasing
    assert path["cbam_emissions_t"].nunique() == 1   # sourcing inchange


def test_cbam_cost_is_linear_in_ets_price(database):
    sensitivity = ets_price_sensitivity(database, SCHEDULE, 2034, prices=(50.0, 100.0))
    low = sensitivity.loc[50.0, "cbam_cost_full"]
    high = sensitivity.loc[100.0, "cbam_cost_full"]
    assert high > low
    # Non exactement double a cause du plancher sur le prix net deduit.
    assert 1.5 < high / low < 2.5


def test_cbam_summary_cost_per_unit(database):
    exposure = cbam_exposure(database, 78.0, SCHEDULE, 2034)
    summary = cbam_summary(exposure)
    aluminium = summary.loc["aluminium"]
    assert aluminium["cost_per_unit_full"] == pytest.approx(
        aluminium["cbam_cost_full"] / aluminium["volume"]
    )


# --- contenu recycle -----------------------------------------------------

def test_recycled_gap_excludes_materials_without_a_recycled_route(database):
    """Regression : objectif d'incorporation applique a un flux d'energie.

    L'electricite n'a pas de voie << recyclee >>. Sans filtre, elle recevait
    un objectif de 40 % et un gain carbone purement fictif de pres de 85 kt,
    qui la placait au deuxieme rang du classement des gisements.
    """
    gap = recycled_content_gap(database, 0.40)
    assert "electricity" not in gap.index
    assert "aluminium" in gap.index


def test_recycled_gap_is_zero_when_target_already_met(database):
    gap = recycled_content_gap(database, 0.40)
    # L'inox est deja a 60 % de recycle, au-dela de la cible.
    assert gap.loc["stainless_steel", "gap"] == pytest.approx(0.0)
    assert gap.loc["stainless_steel", "abatement_t"] == pytest.approx(0.0)


def test_recycled_gap_abatement_formula(database):
    gap = recycled_content_gap(database, 0.50)
    row = gap.loc["aluminium"]
    expected = row["volume"] * row["gap"] * (row["primary_ef"] - row["recycled_ef"])
    assert row["abatement_t"] == pytest.approx(expected)


# --- benchmark aluminium -------------------------------------------------

@pytest.fixture
def benchmark(config):
    return aluminium_route_benchmark(config, 2725.0, 78.0, phase_in=1.0)


def test_benchmark_covers_all_configured_routes(config, benchmark):
    assert set(benchmark.index) == {route.id for route in config.aluminium_routes}


def test_reference_route_has_no_avoided_emissions(benchmark):
    assert benchmark.loc["primary_global", "emissions_avoided_t_per_t"] == 0.0
    assert benchmark.loc["primary_global", "premium_eur_per_t"] == 0.0


def test_abatement_cost_is_net_premium_over_avoided_emissions(benchmark):
    for _route, row in benchmark.iterrows():
        if row["emissions_avoided_t_per_t"] > 0:
            assert row["abatement_cost_eur_per_t_co2"] == pytest.approx(
                row["net_premium_eur_per_t"] / row["emissions_avoided_t_per_t"]
            )


def test_low_carbon_routes_avoid_emissions(benchmark):
    for route in ("primary_hydro", "recycled_post_consumer", "primary_inert_anode"):
        assert benchmark.loc[route, "emissions_avoided_t_per_t"] > 0


def test_avoided_cbam_lowers_the_net_premium(config):
    """Le CBAM evite doit reduire la prime nette, d'autant plus a pleine charge."""
    early = aluminium_route_benchmark(config, 2725.0, 78.0, phase_in=0.05)
    late = aluminium_route_benchmark(config, 2725.0, 78.0, phase_in=1.0)
    assert (
        late.loc["primary_hydro", "net_premium_eur_per_t"]
        < early.loc["primary_hydro", "net_premium_eur_per_t"]
    )


def test_substitution_impact_is_proportional_to_share(config, benchmark):
    small = substitution_impact(config, benchmark, "primary_hydro", 0.10)
    large = substitution_impact(config, benchmark, "primary_hydro", 0.20)
    assert large["annual_emissions_delta_t"] == pytest.approx(
        2.0 * small["annual_emissions_delta_t"]
    )
    assert large["substituted_volume_t"] == pytest.approx(
        2.0 * small["substituted_volume_t"]
    )


def test_substitution_reduces_emissions(config, benchmark):
    result = substitution_impact(config, benchmark, "recycled_post_consumer", 0.10)
    assert result["annual_emissions_delta_t"] < 0
