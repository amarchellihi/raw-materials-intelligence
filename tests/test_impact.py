"""Impact economique : exactitude de la decomposition et role de la correlation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rmi.analytics.features import to_log_returns
from rmi.impact.exposure import exposure_by_family, exposure_table
from rmi.impact.scenarios import (
    apply_shocks,
    monte_carlo_variance,
    run_scenarios,
    sensitivity_coefficients,
)
from rmi.impact.variance import (
    ReconciliationError,
    variance_by_family,
    variance_decomposition,
    variance_summary,
)


@pytest.fixture
def spot(prices):
    return prices.iloc[-1]


# --- exposition ----------------------------------------------------------

def test_exposure_uses_unhedged_volume_only(config, spot):
    frame = exposure_table(config, spot)
    for key, position in config.positions.items():
        expected = position.volume_outlook * (1.0 - position.hedge_ratio)
        assert frame.loc[key, "exposed_volume"] == pytest.approx(expected)


def test_exposure_shares_sum_to_one_hundred(config, spot):
    frame = exposure_table(config, spot)
    assert frame["share_of_exposure_pct"].sum() == pytest.approx(100.0)


def test_exposure_ranking_differs_from_spend_ranking(config, spot):
    """L'exposition, et non la depense, doit trier les priorites.

    Une matiere fortement couverte peut dominer la depense sans dominer le
    risque. Si les deux classements coincidaient toujours, le calcul
    d'exposition n'apporterait rien.
    """
    frame = exposure_table(config, spot)
    by_spend = list(frame.sort_values("budget_spend", ascending=False).index)
    by_exposure = list(frame.sort_values("exposed_value", ascending=False).index)
    assert by_spend != by_exposure


def test_value_at_risk_requires_volatility(config, spot):
    volatility = pd.Series(0.25, index=spot.index)
    frame = exposure_table(config, spot, volatility=volatility)
    assert (frame["value_at_risk_80"] > 0).all()
    assert (frame["value_at_risk_80"] < frame["exposed_value"]).all()


def test_exposure_by_family_conserves_total(config, spot):
    frame = exposure_table(config, spot)
    families = exposure_by_family(config, frame)
    assert families["exposed_value"].sum() == pytest.approx(
        frame["exposed_value"].sum()
    )


# --- decomposition d'ecart -----------------------------------------------

def test_decomposition_reconciles_exactly(config, spot):
    """La somme des effets doit reconstituer l'ecart total.

    Une decomposition approximative laisse un residu inexplique dans lequel
    se logent les erreurs de calcul, sans que personne ne s'en apercoive.
    La fonction leve une exception si la reconciliation echoue ; ce test
    verifie qu'elle tient sur les donnees reelles du projet.
    """
    frame = variance_decomposition(config, spot)
    totals = variance_summary(frame)

    spend_expected = sum(
        position.volume_outlook * float(spot[config.materials[key].market_index])
        for key, position in config.positions.items()
    )
    spend_budget = sum(position.budget_spend for position in config.positions.values())

    assert totals["total_variance"] == pytest.approx(
        spend_expected - spend_budget, rel=1e-9
    )


def test_decomposition_is_zero_when_nothing_changes(config, spot):
    """Prix et volumes de reference identiques au scenario : ecart nul."""
    volumes = pd.Series(
        {key: position.volume_outlook for key, position in config.positions.items()}
    )
    frame = variance_decomposition(
        config, spot, reference_prices=spot, reference_volumes=volumes
    )
    totals = variance_summary(frame)
    for effect in ("price_effect", "volume_effect", "mix_effect", "cross_effect"):
        assert totals[effect] == pytest.approx(0.0, abs=1e-6)


def test_hedge_shield_scales_with_hedge_ratio(config, spot):
    frame = variance_decomposition(config, spot)
    for key, position in config.positions.items():
        gross = float(frame.loc[key, "price_effect"])
        shield = float(frame.loc[key, "hedge_shield"])
        assert shield == pytest.approx(-position.hedge_ratio * gross)


def test_reconciliation_error_is_raised_on_broken_input(config, spot):
    """Un prix manquant doit faire echouer la reconciliation, pas passer."""
    broken = spot.copy()
    broken.iloc[0] = np.nan
    with pytest.raises((ReconciliationError, ValueError)):
        variance_decomposition(config, broken)


def test_variance_by_family_conserves_total(config, spot):
    frame = variance_decomposition(config, spot)
    families = variance_by_family(config, frame)
    assert families["net_variance"].sum() == pytest.approx(
        frame["net_variance"].sum(), rel=1e-9
    )


# --- scenarios -----------------------------------------------------------

def test_apply_shocks_translates_material_to_index(config, spot):
    shocked = apply_shocks(spot, {"aluminium": 0.15}, config)
    index_name = config.materials["aluminium"].market_index
    assert shocked[index_name] == pytest.approx(spot[index_name] * 1.15)
    others = [name for name in spot.index if name != index_name]
    pd.testing.assert_series_equal(shocked[others], spot[others])


def test_apply_shocks_rejects_unknown_material(config, spot):
    with pytest.raises(KeyError, match="inconnue"):
        apply_shocks(spot, {"vibranium": 0.2}, config)


def test_scenarios_order_by_severity(config, spot):
    scenarios = run_scenarios(config, spot, scenarios=config.impact["scenarios"])
    assert "base" in scenarios.index
    squeeze = scenarios.loc["alu_squeeze", "net_variance"]
    base = scenarios.loc["base", "net_variance"]
    assert squeeze > base, "un choc haussier doit degrader l'ecart"
    selloff = scenarios.loc["metals_selloff", "net_variance"]
    assert selloff < base, "une detente doit ameliorer l'ecart"


# --- Monte Carlo ---------------------------------------------------------

def test_sensitivity_matches_unhedged_volume_plus_revision(config):
    coefficients = sensitivity_coefficients(config)
    for key, position in config.positions.items():
        expected = (1.0 - position.hedge_ratio) * position.annual_volume + (
            position.volume_outlook - position.annual_volume
        )
        assert coefficients[key] == pytest.approx(expected)


def test_linear_form_matches_exact_decomposition(config, spot):
    """Regression : le Monte Carlo suppose l'ecart affine en prix.

    La simulation n'applique pas la decomposition complete a chaque tirage,
    elle exploite le fait que l'ecart net est affine en prix. Si cette forme
    ne coincidait pas avec la decomposition exacte, les quantiles simules
    seraient faux sans qu'aucun test de la simulation ne le montre.
    """
    coefficients = sensitivity_coefficients(config)
    reference = variance_decomposition(config, spot)
    constant = float(
        reference["volume_effect"].sum() + reference["mix_effect"].sum()
    )
    linear = constant + sum(
        coefficients[key]
        * (float(spot[config.materials[key].market_index]) - position.budget_price)
        for key, position in config.positions.items()
    )
    exact = float(variance_summary(reference)["net_variance"])
    assert linear == pytest.approx(exact, rel=1e-9)


@pytest.fixture
def monte_carlo(config, prices, spot):
    sigma = pd.Series(0.15, index=prices.columns)
    return monte_carlo_variance(
        config, spot, sigma, to_log_returns(prices).dropna().corr(),
        n_simulations=20_000, seed=7,
    )


def test_monte_carlo_quantiles_are_ordered(monte_carlo):
    quantiles = monte_carlo.quantiles
    assert quantiles["p10"] < quantiles["p50"] < quantiles["p90"]


def test_correlation_widens_the_distribution(monte_carlo):
    """Ignorer la correlation sous-estime le risque du panier.

    C'est le resultat qui justifie d'avoir modelise la structure de
    dependance : les matieres partagent des facteurs communs, donc leurs
    mouvements ne se compensent pas comme le supposerait l'independance.
    """
    correlated = monte_carlo.quantiles["p90"] - monte_carlo.quantiles["p10"]
    independent = (
        monte_carlo.independent_quantiles["p90"]
        - monte_carlo.independent_quantiles["p10"]
    )
    assert correlated > independent
    assert monte_carlo.correlation_uplift > 0.2


def test_monte_carlo_is_reproducible(config, prices, spot):
    sigma = pd.Series(0.15, index=prices.columns)
    correlation = to_log_returns(prices).dropna().corr()
    first = monte_carlo_variance(
        config, spot, sigma, correlation, n_simulations=5_000, seed=42
    )
    second = monte_carlo_variance(
        config, spot, sigma, correlation, n_simulations=5_000, seed=42
    )
    np.testing.assert_allclose(first.samples, second.samples)


def test_risk_contributions_are_ranked_and_positive(monte_carlo):
    contributions = monte_carlo.contributions["standalone_risk_eur"]
    assert (contributions >= 0).all()
    assert contributions.is_monotonic_decreasing
